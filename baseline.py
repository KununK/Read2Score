"""Host orchestration for the pinned, isolated OpenHands Baseline."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import hmac
from http.server import BaseHTTPRequestHandler
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from secrets import token_urlsafe
import shutil
from socketserver import UnixStreamServer
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import httpx


REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
READY = {"completed", "step_limit"}
RESULT_PREFIX = b"READ2SCORE_BASELINE_RESULT "
DOCKER = [
    "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
    "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
]


def _environment(session=None):
    env = {name: value for name, value in os.environ.items() if name != "DEEPSEEK_API_KEY"}
    if session is not None:
        env["DEEPSEEK_API_KEY"] = session
    return env


def _mount(source, target, *, readonly=True):
    if "," in str(source):
        raise ValueError("Docker mount source may not contain commas.")
    mode = ",readonly" if readonly else ""
    return ["--mount", f"type=bind,source={source},target={target},bind-recursive=disabled{mode}"]


def _git(checkout, *args):
    env = {name: value for name, value in _environment().items() if not name.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(checkout), "-c", "core.fsmonitor=false", *args],
        env=env, timeout=30, text=True,
    ).strip()


def _restore_artifacts(image, checkout, artifacts, log):
    if not artifacts:
        return
    for name in artifacts:
        path = Path(name)
        if not path.parts or path.is_absolute() or {".git", ".."} & set(path.parts):
            raise ValueError("Build artifact paths must be relative to the checkout.")
    subprocess.run([
        *DOCKER, *_mount(checkout, "/checkout", readonly=False),
        "--entrypoint", "/bin/bash", image, "-euc", """
        cd /testbed
        for file in "$@"; do
            test -f "$file" && test ! -L "$file"
            git -C /checkout check-ignore -q -- "$file"
            test ! -e "/checkout/$file" && test ! -L "/checkout/$file"
            test "$(realpath -- "/checkout/$(dirname -- "$file")")" = "/checkout/$(dirname -- "$file")"
            cp -- "$file" "/checkout/$file"
        done
        """, "restore-build-artifacts", *artifacts,
    ], env=_environment(), timeout=60, check=True, stdout=log, stderr=log)
    if _git(checkout, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("Runtime artifacts changed the checkout.")


def _task_settings(project, task, profile):
    data = project / "data"
    image = json.loads((data / "manifests" / "baseline" / (task["task_id"] + ".json")).read_bytes())
    if any(image[key] != task[key] for key in ("task_id", "base_commit", "repository")):
        raise ValueError("Task and image identities differ.")
    if image["dataset_revision"] != REVISION or "@sha256:" not in image["image"]:
        raise ValueError("Expected the pinned SWE-bench dataset revision and image digest.")
    model = profile["model"]
    budget = profile["normal_execution"]
    if model["base_url"] != "https://api.deepseek.com" or budget["model_id"] != model["model_id"]:
        raise ValueError("Expected the frozen DeepSeek configuration.")
    if budget["token_budget"] is not None or budget["network_access"]:
        raise ValueError("Expected the formal Baseline budget and isolated tool environment.")
    return {
        **image, "model": model, "baseline_budget": {key: budget[key] for key in (
            "max_steps", "max_runtime_seconds", "token_budget",
        )},
        "system_prompt_sha256": sha256(profile["system_prompt"].encode()).hexdigest(),
        "openhands_version": version("openhands-sdk"), "swebench_version": version("swebench"),
    }


@contextmanager
def _prepared(project, task, config, profile, log):
    source = project / "data" / "workspaces" / task["task_id"] / "checkout"
    if source.resolve(strict=True) != source or _git(source, "rev-parse", "HEAD") != task["base_commit"]:
        raise ValueError("The checkout does not match the frozen base commit.")
    if _git(source, "status", "--porcelain=v1", "--untracked-files=all", "--ignored"):
        raise ValueError("The frozen checkout contains unexpected changes.")
    python = project / "data" / "runtime" / "python" / "cpython-3.12.3-linux-x86_64-gnu"
    packages = Path(sysconfig.get_path("purelib")).resolve()
    if not (python / "bin" / "python3.12").is_file() or not packages.is_relative_to(project / ".venv"):
        raise ValueError("Use the Read2Score .venv and project-local Baseline Python runtime.")
    with TemporaryDirectory(prefix="r2s-baseline-") as directory:
        workdir = Path(directory)
        checkout = workdir / "checkout"
        shutil.copytree(source, checkout, symlinks=True)
        _restore_artifacts(config["image"], checkout, config.get("restore_build_artifacts", ()), log)
        task_file = workdir / "task.json"
        task_file.write_text(json.dumps({
            "task": task, "model": profile["model"], "normal_execution": profile["normal_execution"],
            "system_prompt_sha256": config["system_prompt_sha256"],
            "environment": {key: config[key] for key in ("task_python", "python_imports")},
        }), encoding="utf-8")
        task_bin = str(Path(config["task_python"]).parent)
        command = [
            *DOCKER, "--tmpfs", "/tmp:rw,exec,mode=1777", "--workdir", "/testbed",
            "--env", "HOME=/tmp", "--env", "OH_PERSISTENCE_DIR=/tmp/openhands",
            "--env", "OPENHANDS_SUPPRESS_BANNER=1", "--env", "LITELLM_LOCAL_MODEL_COST_MAP=True",
            "--env", "PYTHONDONTWRITEBYTECODE=1",
            "--env", "HF_HUB_OFFLINE=1", "--env", f"PATH={task_bin}:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
            "--env", "DEEPSEEK_API_KEY", *_mount(checkout, "/testbed", readonly=False),
            *_mount(python, "/runner/python"), *_mount(packages, "/runner/site-packages"),
            *_mount(project / "baseline_runner.py", "/runner/baseline_runner.py"),
            *_mount(task_file, "/runner/input.json"),
        ]
        entrypoint = [
            "--entrypoint", "/runner/python/bin/python3.12", config["image"],
            "-B", "/runner/baseline_runner.py",
        ]
        yield workdir, command, entrypoint


@contextmanager
def _relay(socket_path, config, api_key, session, requests):
    model = config["model"]
    upstream_url = model["base_url"] + "/chat/completions"
    with httpx.Client(timeout=model["timeout_seconds"], follow_redirects=False) as upstream:
        class Relay(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def forward(self):
                if self.path != "/chat/completions":
                    return 404, None, "Unknown relay endpoint."
                if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {session}"):
                    return 401, None, "Invalid session credential."
                try:
                    size = int(self.headers["Content-Length"])
                    if not 0 < size <= 8 * 1024 * 1024:
                        raise ValueError
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict) or payload.get("model") != model["model_id"] or payload.get("stream"):
                        raise ValueError
                    if not requests:
                        prompt = payload["messages"][0]["content"]
                        if not isinstance(prompt, str) or sha256(prompt.encode()).hexdigest() != config["system_prompt_sha256"]:
                            requests.append({"http_status": 400, "error_type": "profile_mismatch"})
                            return 400, None, "The system prompt differs from the frozen profile."
                except (ValueError, TypeError, IndexError, KeyError, RecursionError):
                    return 400, None, "Invalid model request."
                start = perf_counter()
                record = {"requested_model": model["model_id"]}
                requests.append(record)
                try:
                    response = upstream.post(upstream_url, json=payload, headers={"Authorization": f"Bearer {api_key}"})
                    record["http_status"] = response.status_code
                    if not response.is_success:
                        self.retry_after = response.headers.get("Retry-After", "")
                        return response.status_code, None, "DeepSeek rejected the request."
                    result = response.json()
                    record.update(
                        returned_model=result["model"], response_id=result.get("id"),
                        finish_reason=result["choices"][0]["finish_reason"], token_usage=result["usage"],
                    )
                    return 200, result, None
                except (httpx.RequestError, ValueError, KeyError, IndexError, TypeError) as error:
                    record.update(http_status=502, error_type=type(error).__name__)
                    return 502, None, "DeepSeek response unavailable."
                finally:
                    record["latency_seconds"] = perf_counter() - start

            def do_POST(self):
                status, response, error = self.forward()
                body = json.dumps({"error": {"message": error}} if error else response).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if getattr(self, "retry_after", "").isdecimal():
                    self.send_header("Retry-After", self.retry_after)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except BrokenPipeError:
                    pass

        with UnixStreamServer(str(socket_path), Relay) as server:
            socket_path.chmod(0o600)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()


def _container(command, session, timeout, log, cidfile=None):
    try:
        process = subprocess.run(
            command, env=_environment(session), timeout=timeout, stdout=subprocess.PIPE, stderr=log, check=False,
        )
    except subprocess.TimeoutExpired:
        if cidfile is not None and cidfile.is_file():
            container_id = cidfile.read_text(encoding="ascii").strip()
            if re.fullmatch(r"[0-9a-f]{64}", container_id):
                try:
                    subprocess.run(
                        ["docker", "rm", "--force", container_id], env=_environment(),
                        stdout=log, stderr=log, timeout=30, check=False,
                    )
                except subprocess.TimeoutExpired:
                    log.write(b"Baseline container cleanup timed out.\n")
        return None, "baseline_timeout"
    result = None
    for line in process.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            result = json.loads(line.removeprefix(RESULT_PREFIX))
        else:
            log.write(line + b"\n")
    return result, f"container_exit_{process.returncode}" if process.returncode else None


def check_baseline(project, task, profile):
    """Exercise the pinned baseline container and OpenHands setup without model calls."""
    config = _task_settings(project, task, profile)
    with TemporaryDirectory(prefix="r2s-preflight-") as directory:
        with (Path(directory) / "preflight.log").open("w+b") as log:
            with _prepared(project, task, config, profile, log) as (_, command, entrypoint):
                result, error = _container([*command, *entrypoint, "--check"], "offline-preflight", 120, log)
            if error or result is None:
                log.seek(0)
                raise RuntimeError(f"Baseline preflight failed ({error}): {log.read().decode(errors='replace')[-2000:]}")
    return result


def _execution_status(execution, error, requests):
    latest = requests[-1] if requests else {}
    if latest.get("error_type") == "profile_mismatch":
        return "profile_mismatch"
    if error == "baseline_timeout":
        return "baseline_timeout"
    if execution is None or error:
        return "docker_error"
    if latest.get("http_status", 0) >= 400:
        return "api_error"
    if any(
        event.get("kind") == "ConversationErrorEvent" and event.get("code") == "MaxIterationsReached"
        for event in execution["execution_trace"]
    ):
        return "step_limit"
    if execution["agent_error_type"] or execution["openhands_status"].lower() != "finished":
        return "agent_error"
    return "completed"


def _attempt(project, task, profile, config, api_key, log):
    started = perf_counter()
    execution, error, requests = None, None, []
    stage = "container_preparation"
    try:
        with _prepared(project, task, config, profile, log) as (workdir, command, entrypoint):
            stage = "container_execution"
            with TemporaryDirectory(prefix="r2s-relay-", dir="/tmp") as directory:
                socket_path = Path(directory) / "model.sock"
                session = token_urlsafe(24)
                cidfile = workdir / "container.cid"
                with _relay(socket_path, config, api_key, session, requests):
                    execution, error = _container([
                        *command, "--cidfile", str(cidfile), *_mount(socket_path, "/runner/model.sock"), *entrypoint,
                    ], session, config["baseline_budget"]["max_runtime_seconds"], log, cidfile)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as failure:
        error = f"{stage}:{type(failure).__name__}"
    return {
        **(execution or {}), "status": _execution_status(execution, error, requests),
        "container_error": error, "requests": requests, "latency_seconds": perf_counter() - started,
    }


def _retry(record):
    if record["status"] in {"docker_error", "baseline_timeout"}:
        return True
    latest = record["requests"][-1] if record["requests"] else {}
    return record["status"] == "api_error" and latest.get("http_status") not in {400, 401, 402, 403, 404}


def _write(path, data):
    staged = path.with_suffix(".tmp")
    staged.write_bytes(data)
    staged.replace(path)


def run_baselines(project, tasks, profile, output, workers, api_key):
    """Record one selected OpenHands execution and its original patch per task."""
    project = project.resolve()

    def run(task):
        task_id = task["task_id"]
        target = output / "baseline" / task_id
        result_path = target / "results.jsonl"
        if result_path.is_file():
            return
        target.mkdir(mode=0o700, exist_ok=True, parents=True)
        config = _task_settings(project, task, profile)
        attempt_statuses = []
        for attempt in (1, 2):
            attempt_dir = target / f"attempt-{attempt}"
            attempt_dir.mkdir(exist_ok=True)
            record_path = attempt_dir / "result.json"
            if record_path.is_file():
                result = json.loads(record_path.read_bytes())
            else:
                with (attempt_dir / "container.log").open("wb") as log:
                    result = _attempt(project, task, profile, config, api_key, log)
                _write(record_path, json.dumps(result).encode())
            attempt_statuses.append(result["status"])
            if not _retry(result):
                break
        patch = result.get("generated_patch")
        if patch is not None:
            _write(target / "generated.patch", patch.encode("utf-8", errors="surrogateescape"))
        selected = {
            **task, **result, "agent_config": config, "agent_model": config["model"]["model_id"],
            "run_id": f"{output.name}-{task_id}", "attempt_statuses": attempt_statuses,
        }
        _write(result_path, (json.dumps(selected) + "\n").encode())
        print(f"baseline {task_id} {selected['status']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(run, tasks):
            pass
