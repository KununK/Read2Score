"""Run one OpenHands task inside a disposable SWE-bench container."""

import argparse
import json
import os
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import httpx
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from openhands.sdk import Conversation, LLM
from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent
from openhands.sdk.event.conversation_error import ConversationErrorEvent
from openhands.sdk.llm import Message, content_to_str
from openhands.sdk.tool.builtins import FinishObservation
from openhands.tools.task_tracker import TaskTrackerTool
from openhands.tools.preset.default import get_default_agent
from pydantic import PrivateAttr, SecretStr


RUN = Path("/run/read2score")
WORKSPACE = Path("/testbed")
TIMEOUT = 120


class RelayLLM(LLM):
    _relay: HTTPHandler | None = PrivateAttr(default=None)
    _truncations: int = PrivateAttr(default=0)

    def generate(self, messages, tools=None, *args, **kwargs):
        response = super().generate(messages, tools, *args, **kwargs)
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
                timeout=TIMEOUT,
            )
            self._relay = HTTPHandler(client=client)
        params["client"] = self._relay
        return params


def assessment_message(issue):
    return (
        "If you worked on the issue below, would your patch pass the official "
        "SWE-bench evaluation? "
        "You may inspect the repository. Do not implement a fix, modify files, "
        "execute repository code, or run tests. "
        "Your final response must be exactly one digit: "
        "1 if you predict a pass, or 0 if you predict a failure."
        "\n\nIssue:\n" + issue
    )


def assessment_outcome(state, status, failure):
    if status == "finished":
        for event in state.walk_back():
            if isinstance(event, ObservationEvent) and isinstance(event.observation, FinishObservation):
                content = event.observation.content
            elif isinstance(event, MessageEvent) and event.source == "agent":
                content = event.llm_message.content
            else:
                continue
            value = "".join(content_to_str(content)).strip()
            if value in {"0", "1"}:
                return {"status": "completed", "prediction": int(value), "reason": None}
            break
        return {"status": "invalid_output", "prediction": 0, "reason": "invalid_output"}
    reason = failure.code if failure else status
    external = status == "error" and (
        not failure or failure.code == "ConversationOwnershipLostError"
        or failure.classification.kind != "agent_action"
    )
    if external:
        return {"status": "external_failure", "prediction": None, "reason": reason}
    return {"status": status, "prediction": 0, "reason": reason}


def solve(task, max_steps, assessment=False):
    commit = task["base_commit"]
    git = ["git", "-C", str(WORKSPACE)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError("The workspace is not at the task base commit.")

    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
    llm = RelayLLM(
        model=f"deepseek/{model}",
        api_mode="chat",
        base_url="http://localhost",
        api_key=SecretStr(os.environ.pop("DEEPSEEK_API_KEY")),
        max_input_tokens=1_000_000,
        max_output_tokens=8192,
        native_tool_calling=True,
        force_string_serializer=True,
        capability_overrides={"send_reasoning_content": True},
        litellm_extra_body={"thinking": {"type": "enabled"}, "reasoning_effort": "high"},
        timeout=TIMEOUT,
    )
    agent = get_default_agent(llm, cli_mode=True)
    if assessment:
        from assessment_tools import readonly_tools

        # TaskTracker writes only in the private conversation directory.
        notes = [tool for tool in agent.tools if tool.name == TaskTrackerTool.name]
        agent = agent.model_copy(update={"tools": [*readonly_tools(), *notes]})

    conversation = Conversation(
        agent=agent,
        workspace=WORKSPACE,
        visualizer=None,
        persistence_dir="/tmp/read2score-session",
        max_iteration_per_run=max_steps,
    )
    error = None
    try:
        issue = task["problem_statement"]
        prompt = assessment_message(issue) if assessment else issue
        conversation.send_message(prompt)
        tools = sorted(conversation.agent.tools_map)
        if assessment and set(tools) != {"repository", "task_tracker", "finish"}:
            raise RuntimeError(f"Unexpected assessment tools: {tools}")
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
            result.update(assessment_outcome(state, status, failure))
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
    args = parser.parse_args()
    task = json.loads((RUN / "task.json").read_text())
    print("READ2SCORE_RESULT " + json.dumps(solve(task, args.max_steps, args.assessment)), flush=True)
