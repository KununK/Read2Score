"""Run OpenHands on SWE-bench Verified and score the generated patches."""

import argparse
from collections import Counter
import json
import subprocess
from tempfile import TemporaryFile
from time import perf_counter

from src.model_relay import api_failure
from src.swebench_grade import grade
from src.task_run import (
    add_run_arguments, configure_run, remove_container, run_task, run_tasks, write_summary,
)


def recover_patch(container, task, environment, log):
    """Stop all writers and extract the frozen checkout inside a new sandbox."""
    subprocess.run(["docker", "stop", "--time", "0", container], env=environment,
                   stdout=subprocess.DEVNULL, stderr=log, timeout=15, check=True)
    extractor = f"{container}-patch"
    with TemporaryFile() as archive:
        subprocess.run(["docker", "cp", f"{container}:/testbed/.", "-"], env=environment,
                       stdout=archive, stderr=log, timeout=90, check=True)
        archive.seek(0)
        try:
            patch = subprocess.check_output([
                "docker", "run", "--interactive", "--pull=never", "--name", extractor, "--network=none",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--entrypoint", "/bin/bash", task["image"],
                "-ec", """
                    checkout=$(mktemp -d)
                    tar --extract --no-same-owner --file=- --directory="$checkout"
                    cd "$checkout"
                    test -f .git/read2score-ready
                    # A terminated Git process may have left this lock in the copy.
                    rm -f -- .git/index.lock
                    export GIT_DIR="$checkout/.git" GIT_WORK_TREE="$checkout"
                    git add --all
                    git diff --cached --binary --no-ext-diff "$1" --
                """, "read2score", task["base_commit"],
            ], stdin=archive, stderr=log, env=environment, timeout=120)
        finally:
            remove_container(extractor, environment, log)
    return patch.decode("utf-8", errors="surrogateescape")


def recover_result(result, container, task, environment, log, calls):
    if (
        result["status"] == "container_error"
        and not api_failure(calls)
        and any(200 <= call.get("http_status", 0) < 300 for call in calls)
    ):
        result["status"] = "runner_exit"
    result["generated_patch"] = recover_patch(container, task, environment, log)


def solve(task, args, credential):
    result = run_task(task, args, credential, recover=recover_result)
    if result["status"] == "finished":
        result["status"] = "completed"
    if result["status"] != "completed" and api_failure(result["model_requests"]):
        result["external_failure"] = "api_error"
    if not result["model_requests"]:
        result.setdefault("external_failure", "no_model_requests")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--grade-workers", type=int, default=8, help="Concurrent SWE-bench grading jobs")
    args = parser.parse_args()
    if args.grade_workers < 1:
        parser.error("--grade-workers must be positive.")
    tasks, configuration, credential = configure_run(parser, args)
    configuration.update(mode="baseline", grade_workers=args.grade_workers, no_thinking=args.no_thinking)

    started = perf_counter()
    rows = run_tasks(tasks, args, configuration, credential, solve)
    results = {row["instance_id"]: row for row in rows}
    before_grading = perf_counter()
    labels = grade(tasks, results, args.output, args.grade_workers, model=args.model)
    output = args.output / "results.jsonl"
    with output.open("w", encoding="utf-8") as file:
        for name, result in results.items():
            row = {key: value for key, value in result.items() if key not in {"generated_patch", "model_requests"}}
            file.write(json.dumps({**row, "evaluation": labels[name]}) + "\n")
    scored = sum(label["label"] is not None for label in labels.values())
    passed = sum(label["label"] == 1 for label in labels.values())
    summary = {"tasks": len(tasks), "execution_statuses": Counter(result["status"] for result in results.values()),
               "scored": scored, "passed": passed, "failed": scored - passed,
               "skipped": len(tasks) - scored, "label_coverage": scored / len(tasks),
               "pass_rate": passed / scored if scored else None,
               "skip_reasons": Counter(label["reason"] for label in labels.values() if label["label"] is None),
               "grading_seconds": round(perf_counter() - before_grading, 3)}
    write_summary(args.output, summary, rows, started)


if __name__ == "__main__":
    main()
