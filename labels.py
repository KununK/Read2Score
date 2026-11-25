"""Submit each saved OpenHands patch unchanged to the pinned SWE-bench evaluator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4


REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
DATASET_SHA256 = "030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25"
SWEBENCH_VERSION = "5.0.2"
TIMEOUT_SECONDS = 1800


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _write(path: Path, record: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        json.dump(record, temp)
        temp.write("\n")
    Path(temp.name).replace(path)


def _instances(dataset: Path, task_ids: set[str]) -> dict[str, dict]:
    if version("swebench") != SWEBENCH_VERSION:
        raise ValueError(f"Regrading requires SWE-bench {SWEBENCH_VERSION}.")
    from pyarrow import BufferReader
    from pyarrow.parquet import read_table

    data = dataset.read_bytes()
    if sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("SWE-bench Verified parquet SHA256 differs from the archived revision.")
    instances = {
        row["instance_id"]: row for row in read_table(BufferReader(data)).to_pylist()
        if row["instance_id"] in task_ids
    }
    if instances.keys() != task_ids:
        raise ValueError("Pinned SWE-bench Verified parquet lacks archived tasks.")
    return instances


def _official_label(task_id: str, report: dict, instance: dict, patch: bytes) -> tuple[int | None, str]:
    if task_id not in report.get("submitted_ids", ()):
        return None, "official_report_missing_or_failed"
    for key in ("infra_failure_ids", "ambiguous_failure_ids", "error_ids"):
        if task_id in report.get(key, ()):
            return None, report.get("failure_reasons", {}).get(task_id) or key
    if instance.get("infra_failure"):
        return None, "evaluation_infra_error"
    if not patch and task_id in report.get("empty_patch_ids", ()):
        return 0, "official_empty_patch"
    resolved = instance.get("resolved")
    group = "resolved_ids" if resolved else "unresolved_ids"
    if type(resolved) is bool and isinstance(instance.get("tests_status"), dict) and task_id in report.get(group, ()):
        return int(resolved), "official_instance_report"
    return None, "official_outcome_unconfirmed"


def _grade(output: Path, label: dict, patch: bytes, config: dict, instance: dict) -> None:
    task_id = label["task_id"]
    if instance["base_commit"] != label["base_commit"] or instance["image"] != config["image_tag"]:
        raise ValueError(f"Task base commit or image tag differs for {task_id}.")
    evaluation_dir = output / "evaluation" / task_id / uuid4().hex
    evaluation_dir.mkdir(parents=True)
    run_id = evaluation_dir.name
    model_tag = "read2score-original"
    predictions = evaluation_dir / "predictions.jsonl"
    _write(predictions, {
        "instance_id": task_id,
        "model_name_or_path": model_tag,
        "model_patch": patch.decode("utf-8", errors="surrogateescape"),
    })
    log_path = evaluation_dir / "evaluator.log"
    report_path = evaluation_dir / f"{model_tag}.{run_id}.json"
    case_path = evaluation_dir / "logs" / "run_evaluation" / run_id / model_tag / task_id / "report.json"
    label.update(source="official_original_patch", evidence=str(log_path))

    try:
        images = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", config["image_tag"], config["image"]],
            text=True, timeout=30, stderr=subprocess.DEVNULL,
        ).splitlines()
        if len(images) != 2 or images[0] != images[1]:
            label["reason"] = "evaluation_image_mismatch"
            return
        with TemporaryDirectory(prefix="read2score-grading-") as staging, log_path.open("wb") as log:
            task_file = Path(staging) / "verified-task.json"
            task_file.write_text(json.dumps([instance]), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, "-m", "swebench.harness.run_evaluation",
                    "--dataset_name", str(task_file), "--split", "test",
                    "--predictions_path", str(predictions), "--instance_ids", task_id,
                    "--max_workers", "1", "--run_id", run_id, "--timeout", str(TIMEOUT_SECONDS),
                    "--report_dir", str(evaluation_dir),
                ],
                cwd=evaluation_dir, stdout=log, stderr=subprocess.STDOUT,
                env={key: value for key, value in os.environ.items() if key != "DEEPSEEK_API_KEY"},
                timeout=TIMEOUT_SECONDS + 180, check=False,
            )
        label["evaluator_exit_code"] = result.returncode
        if result.returncode or not report_path.is_file():
            label["reason"] = "official_report_missing_or_failed"
            return
        report = _read(report_path)
        case = _read(case_path).get(task_id, {}) if case_path.is_file() else {}
        y, reason = _official_label(task_id, report, case, patch)
        label.update(y=y, reason=reason, evidence=str(report_path))
        if y is not None:
            label["status"] = "scored"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        label["reason"] = f"evaluation_error:{type(exc).__name__}"


def score_baselines(tasks: list[dict], output: Path, workers: int, dataset: Path) -> None:
    """Grade existing Baseline outputs and record unavailable labels explicitly."""
    label_dir = output / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for task in tasks:
        task_id = task["task_id"]
        label_path = label_dir / f"{task_id}.json"
        if label_path.exists():
            saved = _read(label_path)
            if saved["task_id"] != task_id or saved["base_commit"] != task["base_commit"]:
                raise ValueError(f"Saved label identity differs for {task_id}.")
            continue
        baseline = output / "baseline" / task_id / "results.jsonl"
        if not baseline.is_file():
            raise ValueError(f"Run Baseline for {task_id} before scoring.")
        result = _read(baseline)
        if (result["task_id"], result["base_commit"]) != (task_id, task["base_commit"]):
            raise ValueError(f"Baseline task or commit mismatch for {task_id}.")
        label = {
            "task_id": task_id, "base_commit": task["base_commit"], "y": None,
            "status": "skipped", "source": "baseline", "evidence": str(baseline),
        }
        if result["status"] not in {"completed", "step_limit", "token_budget_exhausted"}:
            label["reason"] = result["status"]
            _write(label_path, label)
            continue
        patch_path = baseline.with_name("generated.patch")
        patch = patch_path.read_bytes()
        if patch != result["generated_patch"].encode("utf-8", errors="surrogateescape"):
            raise ValueError(f"Patch mismatch for {task_id}.")
        config = result["agent_config"]
        if config["dataset_revision"] != REVISION:
            raise ValueError(f"Dataset revision mismatch for {task_id}.")
        label.update(patch_sha256=sha256(patch).hexdigest(), baseline_patch=str(patch_path))
        pending.append((label_path, label, patch, config))

    if not pending:
        return
    instances = _instances(dataset, {label["task_id"] for _, label, _, _ in pending})

    def grade(item):
        path, label, patch, config = item
        _grade(output, label, patch, config, instances[label["task_id"]])
        _write(path, label)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(grade, pending):
            pass
