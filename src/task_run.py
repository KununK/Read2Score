"""Shared task configuration, container execution and usage recording."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from secrets import token_urlsafe
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .model_relay import ENDPOINT, MODEL, chat_endpoint, model_relay, usage_totals


SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
PORTABLE_PYTHON = Path.home() / ".local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu"
DEFAULT_STEPS = 150
DEFAULT_TIMEOUT = 1800
BUDGETED_OUTPUT_TOKENS = 32768
BUDGETED_REQUEST_TIMEOUT = 360
RESULT_PREFIX = b"READ2SCORE_RESULT "

RESET = """
    git -c core.hooksPath=/dev/null reset --quiet --hard "$1"
"""

SHALLOW_HISTORY = """
    # Keep the exact base commit without the image's later Git history.
    git init --quiet /tmp/read2score-base
    git -C /tmp/read2score-base fetch --quiet --depth=1 --no-tags file:///testbed HEAD
    git -C /tmp/read2score-base update-ref --no-deref HEAD FETCH_HEAD
    if [ -d .git/modules ]; then
        mv .git/modules /tmp/read2score-base/.git/
    fi
    rm -rf -- .git
    mv /tmp/read2score-base/.git .git
    git reset --quiet --mixed "$1"
"""

CHECK_CLEAN = """
    checkout_status=$(git status --porcelain)
    # Some images leave an untracked packaging tree after the base reset.
    if [ "$checkout_status" = "?? build/" ]; then
        git clean -qfd -- build/
        checkout_status=$(git status --porcelain)
    fi
    if [ -n "$checkout_status" ]; then
        echo 'Unexpected changes in the task checkout' >&2
        exit 1
    fi
"""

TASK_SETUP = RESET + SHALLOW_HISTORY + CHECK_CLEAN + """
    source /opt/miniconda3/bin/activate testbed
    touch .git/read2score-ready
"""


def add_run_arguments(parser):
    parser.add_argument("--tasks", type=Path, default=ROOT / "data/verified-first100.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="Maximum seconds per task")
    parser.add_argument("--python-runtime", type=Path, default=PORTABLE_PYTHON)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-base", default=ENDPOINT, help="OpenAI base URL or full chat endpoint")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--no-thinking", action="store_true", help="Disable DeepSeek thinking")
    parser.add_argument("--task-ids", nargs="+", metavar="ID", help="Run selected IDs from the manifest")


def configure_run(parser, args):
    if min(args.workers, args.max_steps, args.timeout) < 1:
        parser.error("Worker count, runtime and step budget must be positive.")
    try:
        args.api_base = chat_endpoint(args.api_base)
    except ValueError as exc:
        parser.error(str(exc))
    hosted = args.api_base in (ENDPOINT, "https://api.deepseek.com/v1/chat/completions")
    credential = os.environ.get("DEEPSEEK_API_KEY" if hosted else "READ2SCORE_API_KEY", "")
    if hosted and not credential:
        parser.error("Load DEEPSEEK_API_KEY from .env before running.")
    if args.max_output_tokens is None:
        args.max_output_tokens = (4096 if not args.model.startswith("deepseek-") else
                                  BUDGETED_OUTPUT_TOKENS if getattr(args, "max_calls", None) else 8192)
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive.")
    args.python_runtime = args.python_runtime.resolve()
    if not (args.python_runtime / "bin/python3.12").is_file():
        parser.error("--python-runtime must point to a portable Python 3.12 installation.")

    args.output = args.output.resolve()
    manifest = args.tasks.read_bytes()
    tasks = json.loads(manifest)
    if args.limit is not None and not 1 <= args.limit <= len(tasks):
        parser.error("--limit must be within the task count.")
    tasks = tasks[:args.limit]
    ids = [task["instance_id"] for task in tasks]
    if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[\w-]+", name, re.ASCII) for name in ids):
        parser.error("Expected unique, valid task IDs.")
    if args.task_ids:
        selected = set(args.task_ids)
        if args.limit is not None or len(selected) != len(args.task_ids) or not selected.issubset(ids):
            parser.error("Use unique manifest --task-ids without --limit.")
        tasks = [task for task in tasks if task["instance_id"] in selected]
        ids = [task["instance_id"] for task in tasks]
    configuration = {
        "agent": {"factory": "openhands.tools.preset.default.get_default_agent", "cli_mode": True,
                  "sdk_version": version("openhands-sdk"), "tools_version": version("openhands-tools")},
        "model": args.model, "api_base": args.api_base, "max_output_tokens": args.max_output_tokens,
        "thinking": ("disabled" if args.no_thinking else "enabled") if args.model.startswith("deepseek-") else "not_applicable",
        "manifest_sha256": sha256(manifest).hexdigest(), "task_ids": ids,
        "max_steps": args.max_steps, "timeout": args.timeout, "workers": args.workers,
    }
    return tasks, configuration, credential


def run_tasks(tasks, args, configuration, credential, worker):
    args.output.mkdir(parents=True, mode=0o700)
    (args.output / "tasks").mkdir()
    write_json(args.output / "run.json", configuration)

    def run_one(task):
        task_id = task["instance_id"]
        (args.output / "tasks" / task_id).mkdir()
        result = worker(task, args, credential)
        write_json(args.output / "tasks" / task_id / "result.json", result)
        print(f"{task_id} {result['status']} ({result['model_calls']} model calls)", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(run_one, tasks))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_summary(output, summary, results, started):
    calls = [call for result in results for call in result["model_requests"]]
    summary.update(elapsed_seconds=round(perf_counter() - started, 3), **usage_totals(calls))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def mount(source, target):
    return ["--mount", f"type=bind,source={source},target={target},readonly"]


def remove_container(container, environment, log):
    try:
        subprocess.run(["docker", "rm", "--force", container], env=environment,
                       stdout=subprocess.DEVNULL, stderr=log, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        log.write(f"Container cleanup failed: {type(error).__name__}\n".encode())


def task_command(task, args, container, session_token, scratch, assessment):
    return [
        "docker", "run", "--pull=never", "--name", container, "--network=none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--workdir", "/testbed",
        "--env", f"DEEPSEEK_API_KEY={session_token}", "--env", f"DEEPSEEK_MODEL={args.model}",
        "--env", "PYTHONPATH=/opt/read2score-packages", "--env", "LITELLM_LOCAL_MODEL_COST_MAP=True",
        "--env", "OPENHANDS_SUPPRESS_BANNER=1", "--env", "PYTHONDONTWRITEBYTECODE=1",
        *mount(args.python_runtime, "/opt/read2score-python"),
        *mount(sysconfig.get_path("purelib"), "/opt/read2score-packages"),
        *mount(SOURCE / "openhands_runner.py", "/run/read2score/openhands_runner.py"),
        *mount(scratch / "task.json", "/run/read2score/task.json"),
        *mount(scratch / "model.sock", "/run/read2score/model.sock"),
        "--entrypoint", "/bin/bash", task["image"], "-ec",
        TASK_SETUP + '\nexec /opt/read2score-python/bin/python3.12 -B /run/read2score/openhands_runner.py --max-steps "$2" "${@:3}"',
        "read2score", task["base_commit"], str(args.max_steps), *(["--assessment"] if assessment else []),
        *(["--no-thinking"] if args.no_thinking else []),
    ]


def run_task(task, args, credential, *, assessment=False, recover=None):
    public_task = {key: task[key] for key in ("instance_id", "base_commit", "problem_statement")}
    public_task["max_output_tokens"] = args.max_output_tokens
    if assessment:
        public_task.update(assessment_prompt=args.assessment_prompt, max_calls=args.max_calls,
                           output_format=args.output_format, final_instruction=args.final_instruction)
        if args.max_calls is not None:
            public_task["request_timeout"] = BUDGETED_REQUEST_TIMEOUT
    task_id = task["instance_id"]
    directory = args.output / "tasks" / task_id
    started = perf_counter()
    elapsed = None
    calls = []
    environment = {key: value for key, value in os.environ.items() if key != "DEEPSEEK_API_KEY"}
    container = f"read2score-{uuid4().hex}"
    session_token = token_urlsafe(24)
    result = {"status": "container_error"}
    with TemporaryDirectory(prefix="read2score-") as temporary, (directory / "container.log").open("wb") as log:
        scratch = Path(temporary)
        (scratch / "task.json").write_text(json.dumps(public_task), encoding="utf-8")
        socket = scratch / "model.sock"
        command = task_command(task, args, container, session_token, scratch, assessment)
        try:
            with model_relay(socket, credential, session_token, calls, model=args.model, endpoint=args.api_base,
                             timeout=public_task.get("request_timeout", 120)):
                try:
                    try:
                        process = subprocess.run(
                            command, env=environment, stdout=subprocess.PIPE, stderr=log, timeout=args.timeout,
                        )
                    except subprocess.TimeoutExpired as error:
                        elapsed = perf_counter() - started
                        log.write(error.stdout or b"")
                        result["status"] = "execution_timeout"
                    else:
                        elapsed = perf_counter() - started
                        for line in process.stdout.splitlines():
                            if process.returncode == 0 and line.startswith(RESULT_PREFIX):
                                response = json.loads(line[len(RESULT_PREFIX):])
                                if response.get("instance_id") != task_id:
                                    raise ValueError("Worker result task ID differs")
                                result = response
                            else:
                                log.write(line + b"\n")
                    if recover is not None and result["status"] in {"execution_timeout", "container_error"}:
                        recover(result, container, task, environment, log, calls)
                finally:
                    remove_container(container, environment, log)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result["error"] = type(error).__name__

    result.update(instance_id=task_id, **usage_totals(calls), model_requests=calls,
                  elapsed_seconds=round(elapsed if elapsed is not None else perf_counter() - started, 3))
    return result
