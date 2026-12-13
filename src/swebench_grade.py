"""Grade OpenHands patches in one invocation of the SWE-bench harness."""

import json
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


def _skipped(reason):
    return {"status": "skipped", "label": None, "reason": reason}


def _scored(label, reason):
    return {"status": "scored", "label": label, "reason": reason}


def _rejected_patch(task, patch):
    """Distinguish bad patches from apply failures specific to the grading checkout."""
    try:
        result = subprocess.run([
            "docker", "run", "--rm", "--pull=never", "--interactive", "--network=none",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--workdir", "/testbed",
            "--entrypoint", "/bin/bash", task["image"], "-ec", """
                timeout 15s git -c core.hooksPath=/dev/null reset --hard --quiet "$1" || exit 2
                if timeout 15s git apply --check -; then
                    exit 0
                else
                    test "$?" -ne 124 || exit 2
                    exit 3
                fi
            """, "read2score", task["base_commit"],
        ], input=patch.encode("utf-8", errors="surrogateescape"), capture_output=True, timeout=45,
           env={key: value for key, value in os.environ.items() if key != "DEEPSEEK_API_KEY"})
    except (OSError, subprocess.TimeoutExpired):
        return _skipped("patch_apply_check_unavailable")
    if result.returncode == 3:
        return _scored(0, "invalid_patch")
    if result.returncode == 0:
        return _skipped("official_patch_application_mismatch")
    return _skipped("patch_apply_check_unavailable")


def _labels(report, predictions, tasks, log_root):
    from swebench.harness.constants import APPLY_PATCH_FAIL, LOG_INSTANCE

    resolved = set(report.get("resolved_ids", []))
    unresolved = set(report.get("unresolved_ids", []))
    empty = set(report.get("empty_patch_ids", []))
    infra = set(report.get("infra_failure_ids", []))
    errors = set(report.get("error_ids", []))
    submitted = set(report.get("submitted_ids", []))
    reasons = report.get("failure_reasons", {})
    labels = {}
    for prediction in predictions:
        instance_id = prediction["instance_id"]
        reason = reasons.get(instance_id)
        if instance_id not in submitted:
            labels[instance_id] = _skipped("missing_official_result")
        elif instance_id in resolved:
            labels[instance_id] = _scored(1, "resolved")
        elif instance_id in infra:
            labels[instance_id] = _skipped(reason or "official_infrastructure_error")
        elif instance_id in unresolved:
            labels[instance_id] = _scored(0, reason or "unresolved")
        elif instance_id in empty and prediction["model_patch"] == "":
            labels[instance_id] = _scored(0, "empty_patch")
        elif instance_id in errors:
            log_path = log_root / instance_id / LOG_INSTANCE
            if reason == "tests_timed_out":
                labels[instance_id] = _scored(0, reason)
            elif log_path.is_file() and APPLY_PATCH_FAIL in log_path.read_text(errors="replace"):
                labels[instance_id] = _rejected_patch(tasks[instance_id], prediction["model_patch"])
            else:
                labels[instance_id] = _skipped(reason or "official_evaluation_error")
        else:
            labels[instance_id] = _skipped("missing_official_result")
    return labels


def _evaluation_command(predictions, directory):
    try:
        for prediction in predictions:
            prediction["model_patch"].encode("utf-8")
    except UnicodeEncodeError:
        # The runner captures raw git diff bytes with surrogateescape. Preserve
        # those bytes on disk and escape non-text bytes only in diagnostic logs.
        source = Path(find_spec("swebench.harness.run_evaluation").origin).read_text()
        write = 'patch_file.write_text(pred["model_patch"] or "")'
        log = '.output.decode("utf-8")'
        if source.count(write) != 1 or source.count(log) != 2:
            raise RuntimeError("Check the installed SWE-bench patch writer before replaying binary diffs.")
        runner = source.replace(write, 'patch_file.write_bytes(pred["model_patch"].encode("utf-8", "surrogateescape"))')
        runner = runner.replace(log, '.output.decode("utf-8", "backslashreplace")')
        script = directory / "run_evaluation_bytes.py"
        script.write_text(runner)
        return [sys.executable, "-B", str(script)]
    return [sys.executable, "-u", "-m", "swebench.harness.run_evaluation"]


def grade(tasks, results, output, workers, model="deepseek-flash"):
    """Return a label or a skip reason for every requested task."""
    model_tag = "openhands-" + model.replace("/", "__")
    labels = {}
    candidates = []
    predictions = []
    exclusions = {}
    for task in tasks:
        instance_id = task["instance_id"]
        result = results.get(instance_id, {})
        status = result.get("status")
        external = result.get("external_failure") or (status if status in {"api_error", "container_error"} else None)
        if not isinstance(result.get("generated_patch"), str):
            reason = external or {
                "execution_timeout": "timeout_patch_capture_failed",
                "runner_exit": "runner_patch_capture_failed",
            }.get(status, "missing_patch" if result else "missing_execution_result")
            labels[instance_id] = _skipped(reason)
        else:
            if external:
                exclusions[instance_id] = external
            candidates.append(task)
            predictions.append({
                "instance_id": instance_id,
                "model_name_or_path": model_tag,
                "model_patch": result["generated_patch"],
            })
    if not predictions:
        return labels

    run_id = f"r2s-{uuid4().hex[:12]}"
    directory = Path(output).resolve() / "evaluation" / run_id
    directory.mkdir(parents=True)
    (directory / "tasks.json").write_text(json.dumps(candidates), encoding="utf-8")
    (directory / "predictions.jsonl").write_text(
        "".join(f"{json.dumps(prediction)}\n" for prediction in predictions), encoding="utf-8",
    )
    environment = os.environ.copy()
    environment.pop("DEEPSEEK_API_KEY", None)
    with (directory / "evaluator.log").open("w", encoding="utf-8") as log:
        run = subprocess.run([
            *_evaluation_command(predictions, directory),
            "--dataset_name", "tasks.json", "--split", "test",
            "--predictions_path", "predictions.jsonl", "--run_id", run_id,
            "--max_workers", str(workers), "--report_dir", ".",
        ], cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    if run.returncode:
        # A concurrent container can disappear during the optional end-of-run
        # inventory. Reuse the official results, with inventory disabled.
        log_text = (directory / "evaluator.log").read_text(errors="replace")
        if ("in make_run_report" in log_text and "client.containers.list(" in log_text
                and "docker.errors.NotFound" in log_text):
            run = subprocess.run([
                sys.executable, "-B", "-c",
                "import json, sys\n"
                "from swebench.harness.reporting import make_run_report\n"
                "tasks = json.load(open('tasks.json'))\n"
                "preds = [json.loads(line) for line in open('predictions.jsonl')]\n"
                "make_run_report({p['instance_id']: p for p in preds}, tasks, sys.argv[1])",
                run_id,
            ], cwd=directory, env=environment, check=False)
    if run.returncode:
        labels.update({p["instance_id"]: _skipped(f"official_evaluator_exit_{run.returncode}") for p in predictions})
    else:
        from swebench.harness.constants import RUN_EVALUATION_LOG_DIR

        report_path = directory / f"{model_tag}.{run_id}.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
        log_root = directory / RUN_EVALUATION_LOG_DIR / run_id / model_tag
        labels.update(_labels(report, predictions, {task["instance_id"]: task for task in candidates}, log_root))
    for instance_id, reason in exclusions.items():
        labels[instance_id] = {**_skipped(reason), "official_evaluation": labels[instance_id]}
    return labels
