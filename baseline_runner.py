"""Run OpenHands within one disposable SWE-bench container."""

from hashlib import sha256
from inspect import getfile
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, "/runner/site-packages")

import httpx
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from openhands.sdk import Agent, Conversation, LLM
from openhands.sdk.event import SystemPromptEvent
from openhands.sdk.event.llm_convertible import ActionEvent, AgentErrorEvent
from openhands.sdk.llm.utils.openhands_provider import OPENHANDS_SYSTEM_IDENTITY
from openhands.tools.preset.default import get_default_agent
from openhands.tools.terminal.definition import TerminalAction
from pydantic import PrivateAttr, SecretStr


class UnixRelayTransport(httpx.HTTPTransport):
    def handle_request(self, request):
        request.url = httpx.URL("http://localhost").copy_with(path=request.url.path)
        return super().handle_request(request)


class DeepSeekLLM(LLM):
    _relay_client: HTTPHandler | None = PrivateAttr(default=None)

    def _prepare_transport_kwargs(self, **kwargs):
        params = super()._prepare_transport_kwargs(**kwargs)
        max_tokens = params.pop("max_completion_tokens", None)
        if max_tokens is not None:
            params.setdefault("max_tokens", max_tokens)
        if self._relay_client is None:
            relay = UnixRelayTransport(uds="/runner/model.sock", retries=0)
            self._relay_client = HTTPHandler(client=httpx.Client(transport=relay, trust_env=False))
        params["client"] = self._relay_client
        return params


class DeepSeekAgent(Agent):
    @property
    def prompt_dir(self):
        return str(Path(getfile(Agent)).parent / "prompts")

    @property
    def name(self):
        return Agent.__name__

    def _handle_tool_calls(self, message, llm_response, conversation, state, on_event, stream=None):
        remaining = len(message.tool_calls or ())
        pending = []

        def flush_errors():
            errors = tuple(pending)
            pending.clear()
            for event in errors:
                on_event(event)

        def emit(event):
            nonlocal remaining
            # DeepSeek requires the actions from one reply to remain contiguous.
            if isinstance(event, AgentErrorEvent) and remaining > 0:
                pending.append(event)
                return
            on_event(event)
            if isinstance(event, ActionEvent) and event.llm_response_id == llm_response.id:
                remaining -= 1
                if remaining == 0:
                    flush_errors()

        try:
            return super()._handle_tool_calls(message, llm_response, conversation, state, emit, stream)
        finally:
            flush_errors()


def create_agent(model):
    body = {"thinking": {"type": "enabled" if model["thinking"] else "disabled"}}
    if model["thinking"]:
        body["reasoning_effort"] = model["reasoning_effort"]
    llm = DeepSeekLLM(
        api_mode="chat", model=f"deepseek/{model['model_id']}", base_url=model["base_url"],
        api_key=SecretStr(os.environ["DEEPSEEK_API_KEY"]),
        temperature=None if model["thinking"] else model["temperature"], top_p=model["top_p"],
        max_input_tokens=model["context_limit"], max_output_tokens=model["max_output_tokens"],
        native_tool_calling=True, force_string_serializer=True,
        capability_overrides={"send_reasoning_content": model["thinking"], "supports_sampling_params": True},
        litellm_extra_body=body, reasoning_effort=None, timeout=model["timeout_seconds"],
        num_retries=model["max_attempts"], retry_min_wait=model["retry_min_wait_seconds"],
        retry_max_wait=model["retry_max_wait_seconds"], usage_id="baseline", log_completions_to_file=False,
    )
    default = get_default_agent(llm, cli_mode=True)
    fields = {name: getattr(default, name) for name in Agent.model_fields}
    fields["system_prompt_kwargs"] = {**default.system_prompt_kwargs, "soul_content": OPENHANDS_SYSTEM_IDENTITY}
    return DeepSeekAgent(**fields)


def visible(value):
    if isinstance(value, dict):
        return {key: visible(item) for key, item in value.items() if key != "reasoning_content"}
    if isinstance(value, list):
        return [visible(item) for item in value]
    return value


def preflight(conversation, task, environment):
    commands = ["pwd", "command -v python"]
    for module in environment["python_imports"]:
        code = "import importlib, sys; importlib.import_module(sys.argv[1])"
        commands.append(f"python -c {shlex.quote(code)} {shlex.quote(module)}")
    expected = ["/testbed", environment["task_python"], *(None for _ in environment["python_imports"])]
    for command, match in zip(commands, expected, strict=True):
        observed = conversation.execute_tool("terminal", TerminalAction(command=command))
        if observed.exit_code != 0 or (match is not None and match not in observed.text):
            raise RuntimeError("OpenHands terminal setup did not match the task image.")

    with NamedTemporaryFile(dir="/testbed", prefix=".r2s-write-probe-") as probe:
        probe.write(b"test")
        probe.flush()
    return {
        "task_id": task["task_id"], "base_commit": task["base_commit"], "status": "ready",
        "sdk_python": sys.version.split()[0], "task_python": environment["task_python"],
        "python_imports": environment["python_imports"],
    }


def execute(inputs, check_only):
    task, environment, budget = inputs["task"], inputs["environment"], inputs["normal_execution"]
    workspace = Path("/testbed")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    if commit != task["base_commit"]:
        raise RuntimeError("The disposable checkout does not match the task base commit.")
    agent = create_agent(inputs["model"])
    conversation = Conversation(
        agent=agent, workspace=workspace, visualizer=None, persistence_dir="/tmp/baseline-session",
        max_iteration_per_run=budget["max_steps"],
    )
    try:
        # The pinned SDK initializes the local Agent on its first queued message.
        conversation.send_message(task["issue_description"])
        event = next(event for event in conversation.state.events if isinstance(event, SystemPromptEvent))
        prompt = agent.llm.format_messages_for_llm([event.to_llm_message()])[0]["content"]
        tools = sorted(tool.name for tool in event.tools)
        if (
            not isinstance(prompt, str)
            or sha256(prompt.encode()).hexdigest() != inputs["system_prompt_sha256"]
            or tools != sorted(tool.split(" — ", 1)[0] for tool in budget["tools"])
        ):
            raise RuntimeError("The OpenHands system prompt or toolset differs from the recorded profile.")
        if check_only:
            return {
                **preflight(conversation, task, environment),
                "tools": tools, "system_prompt_sha256": inputs["system_prompt_sha256"],
            }
        error_type = None
        try:
            conversation.run()
        except Exception as error:
            error_type = type(error).__name__
        status = conversation.state.execution_status.value
        trace = [visible(json.loads(event.model_dump_json(exclude_none=True))) for event in conversation.state.events]
    finally:
        conversation.close()

    subprocess.run(["git", "add", "-A"], cwd=workspace, check=True)
    patch = subprocess.check_output(
        ["git", "diff", "--cached", "--binary", "--no-ext-diff", task["base_commit"], "--"], cwd=workspace,
    ).decode("utf-8", errors="surrogateescape")
    return {
        "generated_patch": patch, "execution_trace": trace,
        "openhands_status": status, "agent_error_type": error_type,
    }


if __name__ == "__main__":
    result = execute(json.loads(Path("/runner/input.json").read_bytes()), sys.argv[1:] == ["--check"])
    print("READ2SCORE_BASELINE_RESULT " + json.dumps(result), flush=True)
