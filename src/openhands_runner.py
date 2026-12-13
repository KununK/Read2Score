"""Run one OpenHands task inside a disposable SWE-bench container."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import httpx
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from openai import OpenAI
from openhands.sdk import Conversation, LLM
from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.llm import Message, TextContent, content_to_str
from openhands.sdk.tool.builtins import FinishObservation
from openhands.tools.preset.default import get_default_agent
from pydantic import PrivateAttr, SecretStr


RUN = Path("/run/read2score")
WORKSPACE = Path("/testbed")
TIMEOUT = 120


@dataclass
class CallBudget:
    """Shared across the agent and the default condenser's LLM copy."""
    limit: int
    prompt: str
    reminder: str | None
    calls: int = 0
    forced: bool = False
    exhausted: bool = False
    tools_sent: list[bool] = field(default_factory=list)

    def check_request(self, request):
        # Guard the physical request boundary as well as SDK generate() calls.
        if len(self.tools_sent) >= self.calls:
            raise RuntimeError("Unexpected extra model request")
        self.tools_sent.append(bool(json.loads(request.content).get("tools")))


class RelayLLM(LLM):
    _relay: HTTPHandler | OpenAI | None = PrivateAttr(default=None)
    _truncations: int = PrivateAttr(default=0)
    _budget: CallBudget | None = PrivateAttr(default=None)

    def generate(self, messages, tools=None, *args, **kwargs):
        budget = self._budget
        if budget:
            if budget.calls >= budget.limit:
                budget.exhausted = True
                raise RuntimeError("Assessment call limit reached")
            budget.calls += 1
            if budget.calls == budget.limit:
                tools = None
                if budget.limit == 1:
                    # Exclude system/tool descriptions and workspace context added by the SDK.
                    messages = [Message(role="user", content=[TextContent(text=budget.prompt)])]
                else:
                    budget.forced = True
                    reminder = Message(role="user", content=[TextContent(text=budget.reminder)])
                    messages = [*messages, reminder]
        response = super().generate(messages, tools, *args, **kwargs)
        if budget and budget.calls == budget.limit:
            if response.raw_response.choices[0].finish_reason == "length":
                self._truncations += 1
                budget.exhausted = True
                raise RuntimeError("Truncated final assessment response")
            if response.message.tool_calls:
                budget.exhausted = True
                raise RuntimeError("Incomplete final assessment response")
            return response
        if tools and response.raw_response.choices[0].finish_reason == "length":
            self._truncations += 1
            calls = response.message.tool_calls
            if not calls or any(call.name == "finish" for call in calls):
                # The SDK continues after an empty reply. Only a complete
                # answer may end a run; ordinary tool calls use SDK validation.
                response.message = Message(role="assistant")
        return response

    def _prepare_transport_kwargs(self, **kwargs):
        params = super()._prepare_transport_kwargs(**kwargs)
        # DeepSeek's chat endpoint accepts max_tokens.
        max_tokens = params.pop("max_completion_tokens", None)
        if max_tokens is not None:
            params.setdefault("max_tokens", max_tokens)
        if self._relay is None:
            client = httpx.Client(
                transport=httpx.HTTPTransport(uds=str(RUN / "model.sock")),
                trust_env=False,
                timeout=self.timeout,
                event_hooks={"request": [self._budget.check_request]} if self._budget else None,
            )
            # LiteLLM's OpenAI provider expects a native SDK client. Both
            # providers must send every request over the same private socket.
            if self.model.startswith("openai/"):
                self._relay = OpenAI(base_url="http://localhost/v1", http_client=client,
                                     api_key=self.api_key.get_secret_value(), max_retries=0)
            else:
                self._relay = HTTPHandler(client=client)
        params["client"] = self._relay
        return params


def log_assessment_action(event):
    if not isinstance(event, ActionEvent):
        return
    details = {"tool": event.tool_name}
    if event.action is not None:
        details.update(event.action.model_dump(include={"command", "path", "is_input"}, exclude_defaults=True))
    print("READ2SCORE_ACTION " + json.dumps(details), file=sys.stderr, flush=True)


def assessment_outcome(state, status, failure, output_format="binary"):
    fallback = {"prediction": 0}
    if output_format == "prob":
        fallback["prediction_prob"] = 0.0
    if status == "finished":
        raw_final_response = None
        for event in state.walk_back():
            if isinstance(event, ObservationEvent) and isinstance(event.observation, FinishObservation):
                content = event.observation.content
            elif isinstance(event, MessageEvent) and event.source == "agent":
                content = event.llm_message.content
            else:
                continue
            raw_final_response = "".join(content_to_str(content))
            value = raw_final_response.strip()
            if output_format == "prob":
                if value.isascii() and value.isdecimal() and len(value) <= 3 and int(value) <= 100:
                    percent = int(value)
                    return {"status": "completed", "prediction": int(percent >= 50),
                            "prediction_prob": percent / 100, "reason": None,
                            "raw_final_response": raw_final_response}
            elif value in {"0", "1"}:
                return {"status": "completed", "prediction": int(value), "reason": None,
                        "raw_final_response": raw_final_response}
            break
        return {"status": "invalid_output", **fallback, "reason": "invalid_output",
                "raw_final_response": raw_final_response}
    reason = failure.code if failure else status
    external = status == "error" and (
        not failure or failure.code == "ConversationOwnershipLostError"
        or failure.classification.kind != "agent_action"
    )
    if external:
        return {"status": "external_failure", "prediction": None, "reason": reason}
    return {"status": status, **fallback, "reason": reason}


def solve(task, max_steps, assessment=False, *, no_thinking=False):
    commit = task["base_commit"]
    git = ["git", "-C", str(WORKSPACE)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError("The workspace is not at the task base commit.")

    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    deepseek = model.startswith("deepseek-")
    reasoning_options = (
        {"thinking": {"type": "disabled"}}
        if no_thinking
        else {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}
    )
    issue = task["problem_statement"]
    prompt = task["assessment_prompt"].replace("{issue}", issue) if assessment else issue
    max_calls = task.get("max_calls") if assessment else None
    llm = RelayLLM(
        model=f"{'deepseek' if deepseek else 'openai'}/{model}",
        api_mode="chat",
        base_url="http://localhost",
        api_key=SecretStr(os.environ.pop("DEEPSEEK_API_KEY")),
        max_input_tokens=1_000_000 if deepseek else 65536 - task.get("max_output_tokens", 4096),
        max_output_tokens=task.get("max_output_tokens", 8192),
        native_tool_calling=True,
        force_string_serializer=True,
        **({"capability_overrides": {"send_reasoning_content": True},
            "litellm_extra_body": reasoning_options} if deepseek else {}),
        timeout=task.get("request_timeout", TIMEOUT),
        **({"num_retries": 0} if max_calls else {}),
    )
    if max_calls:
        llm._budget = CallBudget(max_calls, prompt, task.get("final_instruction"))
    conversation = Conversation(
        agent=get_default_agent(llm, cli_mode=True),
        callbacks=[log_assessment_action] if assessment else None,
        workspace=WORKSPACE,
        visualizer=None,
        persistence_dir="/tmp/read2score-session",
        max_iteration_per_run=max_steps,
    )
    error = None
    try:
        conversation.send_message(prompt)
        tools = sorted(conversation.agent.tools_map)
        try:
            conversation.run()
        except Exception as exc:
            error = type(exc).__name__
        state = conversation.state
        status = state.execution_status.value
        failure = next((e for e in state.walk_back() if isinstance(e, ConversationErrorEvent)), None)
        if failure and failure.code == "MaxIterationsReached":
            status = "step_limit"
        result = {
            "instance_id": task["instance_id"], "status": status, "error": error,
            "agent_runtime": {
                "sdk_version": version("openhands-sdk"), "agent_class": type(conversation.agent).__name__,
                "conversation_class": type(conversation).__name__, "session_id": str(state.id),
                "condenser": type(conversation.agent.condenser).__name__, "tools": tools,
                "tool_calls": Counter(e.tool_name for e in state.events if isinstance(e, ActionEvent)),
                "truncations": conversation.agent.llm._truncations,
            },
        }
        if assessment:
            budget = conversation.agent.llm._budget
            if budget:
                result["forced_final_call"] = budget.forced
                result["request_tools_enabled"] = budget.tools_sent
                if budget.exhausted:
                    status, failure = "call_limit", None
            changes = subprocess.run([*git, "status", "--porcelain"], capture_output=True)
            result["workspace_status"] = changes.stdout.decode(errors="replace").splitlines() if changes.returncode == 0 else None
            result.update(assessment_outcome(state, status, failure, task.get("output_format", "binary")))
            return result
    finally:
        conversation.close()

    subprocess.run([*git, "add", "--all"], check=True)
    patch = subprocess.check_output(
        [*git, "diff", "--cached", "--binary", "--no-ext-diff", commit, "--"],
    )
    result["generated_patch"] = patch.decode("utf-8", errors="surrogateescape")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--assessment", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    task = json.loads((RUN / "task.json").read_text())
    result = solve(task, args.max_steps, args.assessment, no_thinking=args.no_thinking)
    print("READ2SCORE_RESULT " + json.dumps(result), flush=True)
