"""Run OpenHands in a disposable SWE-bench image and return a patch for grading.

Requires a local Linux Docker daemon. Only the host relay knows the model
endpoint and API credential. Use trusted images and dedicated, secret-free
Python and package trees. Executing a candidate is separate from profiling.
"""

from __future__ import annotations

import inspect
import json
import re
import subprocess
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from os import environ, getenv
from pathlib import Path
from socketserver import UnixStreamServer
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from ..adapters import AgentAdapter
from ..profiler import chat_url


@contextmanager
def _relay(path, url, model, key, limit):
    """Expose only non-streaming chat on a private per-container socket."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with httpx.Client(timeout=360, follow_redirects=False, trust_env=False) as upstream:
        class Handler(BaseHTTPRequestHandler):
            timeout = 10

            def log_message(self, *_):
                pass

            def do_POST(self):
                nonlocal limit
                if self.path != "/v1/chat/completions":
                    return self.send_error(404)
                if limit <= 0:
                    return self.send_error(429)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8 * 1024**2:
                        raise ValueError
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict) or body.get("model") != model or body.get("stream"):
                        raise ValueError
                    payload = {k: body[k] for k in ("messages", "tools", "tool_choice") if k in body}
                    payload.update(model=model, max_tokens=8192)
                except (ValueError, RecursionError):
                    return self.send_error(400)
                limit -= 1
                try:
                    reply = upstream.post(url, headers=headers, json=payload)
                    reply.raise_for_status()
                    content = reply.content
                    if key:
                        content = content.replace(key.encode(), b"[redacted]")
                except httpx.HTTPError:
                    return self.send_error(502)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        with UnixStreamServer(str(path), Handler) as server:
            # The host ancestor is private. The guest has no DAC override capability.
            path.chmod(0o666)
            thread = Thread(target=server.serve_forever, args=(0.1,), daemon=True)
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()


def _worker():
    """Standalone code copied into the sandbox. All commands run inside Docker."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    sys.path.insert(0, "/opt/packages")
    import httpx
    from openai import OpenAI
    from openhands.sdk import LLM, Conversation
    from openhands.sdk.event.conversation_error import ConversationErrorEvent
    from openhands.tools.preset.default import get_default_agent
    from pydantic import SecretStr

    task = json.loads(Path("/run/reader/issue.json").read_text())
    git = ["git", "-c", "core.hooksPath=/dev/null"]
    commit = task["base_commit"]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != commit:
        raise RuntimeError("Unexpected checkout")

    client = OpenAI(
        base_url="http://localhost/v1",
        api_key="local-relay",
        max_retries=0,
        http_client=httpx.Client(
            transport=httpx.HTTPTransport(uds="/run/reader/model.sock"),
            trust_env=False,
            timeout=360,
        ),
    )

    class SocketLLM(LLM):
        def _prepare_transport_kwargs(self, **kwargs):
            params = super()._prepare_transport_kwargs(**kwargs)
            params["client"] = client
            return params

    llm = SocketLLM(
        model="openai/" + task["model"],
        api_mode="chat",
        api_key=SecretStr("local-relay"),
        base_url="http://localhost/v1",
        native_tool_calling=True,
        force_string_serializer=True,
        max_input_tokens=57344,
        max_output_tokens=8192,
        timeout=360,
        num_retries=0,
    )
    session = Conversation(
        agent=get_default_agent(llm, cli_mode=True),
        workspace=Path("/testbed"),
        visualizer=None,
        persistence_dir="/tmp/session",
        max_iteration_per_run=task["steps"],
    )
    try:
        session.send_message(task["problem_statement"])
        session.run()
        if session.state.execution_status.value == "error":
            failure = next(
                (event for event in session.state.walk_back()
                 if isinstance(event, ConversationErrorEvent)), None
            )
            if failure is None or failure.code != "MaxIterationsReached":
                raise RuntimeError("OpenHands execution failed")
    finally:
        session.close()
        client.close()

    subprocess.run([*git, "add", "--all"], check=True)
    patch = subprocess.check_output(
        [*git, "diff", "--cached", "--binary", "--no-ext-diff", commit, "--"]
    )
    result = {"id": task["instance_id"], "patch": patch.decode(errors="surrogateescape")}
    print("READ2SCORE_RESULT " + json.dumps(result), flush=True)


# The image already contains the checkout. Retain only its local base revision.
_SETUP = """
git -c core.hooksPath=/dev/null reset --quiet --hard "$1"
git clone --quiet --depth=1 --no-tags --no-checkout file:///testbed /tmp/base
if [ -d .git/modules ]; then mv .git/modules /tmp/base/.git/; fi
rm -rf -- .git
mv /tmp/base/.git .git
git reset --quiet --mixed "$1"
git clean -qfd -- build/
test -z "$(git status --porcelain)"
source /opt/miniconda3/bin/activate testbed
exec /opt/runtime/bin/python3.12 -I -B /run/reader/worker.py
"""


def _mount(path, target):
    path = Path(path).resolve(strict=True)
    if not path.is_dir() or "," in str(path) or path == Path("/"):
        raise ValueError("Expected a dedicated runtime directory")
    return ["--mount", f"type=bind,source={path},target={target},readonly"]


class OpenHandsRunner(AgentAdapter):
    """Solve issues with the default CLI agent. A separate verifier grades patches."""

    def __init__(
        self,
        rows: Iterable[Mapping[str, str]],
        *,
        python_runtime: str | Path,
        site_packages: str | Path,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_steps: int = 150,
        timeout: int = 1800,
    ):
        self.model = model or getenv("READ2SCORE_MODEL")
        self.url = chat_url(base_url or getenv("READ2SCORE_BASE_URL", ""))
        self._key = api_key if api_key is not None else getenv("READ2SCORE_API_KEY")
        if not self._key and urlsplit(self.url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Remote execution requires a model API key")
        if not self.model or min(max_steps, timeout) <= 0:
            raise ValueError("Set the model and positive step and time budgets")
        self.steps, self.timeout = max_steps, timeout
        self.mounts = _mount(python_runtime, "/opt/runtime") + _mount(site_packages, "/opt/packages")
        if not (Path(python_runtime) / "bin/python3.12").is_file():
            raise ValueError("Supply a portable Linux Python 3.12 runtime")

        self.tasks = {}
        for row in rows:
            uid, image, commit = row["instance_id"], row["image"], row["base_commit"]
            if uid in self.tasks or not re.fullmatch(r"[a-z0-9][a-z0-9_./:@-]*", image):
                raise ValueError("Expected unique instance IDs and local image names")
            if not re.fullmatch("[0-9a-f]{40}", commit):
                raise ValueError("Expected a full base commit hash")
            task = {k: row[k] for k in ("instance_id", "base_commit", "problem_statement")}
            self.tasks[uid] = (image, task)

    def run(self, task_id: str) -> str:
        image, task = self.tasks[task_id]
        name = "read2score-" + uuid4().hex
        env = {k: environ[k] for k in ("PATH", "HOME", "XDG_RUNTIME_DIR") if k in environ}
        with TemporaryDirectory(prefix="read2score-") as tmp:
            root = Path(tmp) / "public"
            root.mkdir()
            root.chmod(0o755)
            payload = dict(task, model=self.model, steps=self.steps)
            (root / "issue.json").write_text(json.dumps(payload), encoding="utf-8")
            (root / "worker.py").write_text(inspect.getsource(_worker) + "\n_worker()\n", encoding="utf-8")
            for path in root.iterdir():
                path.chmod(0o444)
            command = [
                "docker", "run", "--pull=never", "--name", name, "--network=none",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--workdir", "/testbed",
                "--env", "LITELLM_LOCAL_MODEL_COST_MAP=True", "--env", "OPENHANDS_SUPPRESS_BANNER=1",
                *self.mounts, *_mount(root, "/run/reader"),
                "--entrypoint", "/bin/bash", image, "-ec", _SETUP, "read2score", task["base_commit"],
            ]
            with _relay(root / "model.sock", self.url, self.model, self._key, self.steps):
                try:
                    proc = subprocess.run(
                        command, capture_output=True, check=True, env=env, timeout=self.timeout
                    )
                finally:
                    subprocess.run(
                        ["docker", "rm", "--force", name], env=env, capture_output=True, timeout=30
                    )
            for line in reversed(proc.stdout.splitlines()):
                if line.startswith(b"READ2SCORE_RESULT "):
                    result = json.loads(line.split(b" ", 1)[1])
                    if result["id"] == task_id and isinstance(result["patch"], str):
                        return result["patch"]
                    break
            raise RuntimeError("No matching patch returned by the sandbox")
