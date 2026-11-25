"""Run binary self-assessment and official scoring on the frozen 150-task cohort."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parent
COHORTS = ("formal100-seed42", "formal50-seed43")


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def json_text(data):
    return json.dumps(data, ensure_ascii=True, indent=2) + "\n"


def write_text(path, text):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def load_inputs():
    data = ROOT / "data"
    tasks = read_jsonl(data / "manifest.jsonl")
    ids = {task["task_id"] for task in tasks}
    if len(tasks) != len(ids) or Counter(task["cohort"] for task in tasks) != dict(zip(COHORTS, (100, 50))):
        raise ValueError("Expected 150 unique tasks across the two frozen cohorts.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task_id) for task_id in ids):
        raise ValueError("Invalid task ID in the frozen cohort.")
    legacy_scores = read_json(data / "legacy_predictions.json")
    if set(legacy_scores) != ids:
        raise ValueError("The reference predictions do not match the frozen cohort.")
    return tasks, read_json(data / "profile.json"), legacy_scores


def freeze_run(output, tasks, profile):
    manifest = "".join(json.dumps(task, ensure_ascii=True) + "\n" for task in tasks)
    inputs = {
        "manifest_sha256": sha256(manifest.encode()).hexdigest(),
        "profile": profile,
        "code_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(ROOT.glob("*.py"))
        },
    }
    for path, expected in (
        (output / "manifest.jsonl", manifest),
        (output / "config.json", json_text(inputs)),
    ):
        if path.exists() and path.read_text() != expected:
            raise ValueError(f"{path} differs from this run. Use a new run ID.")
        if not path.exists():
            write_text(path, expected)


def verified_snapshot(task):
    workspace = ROOT / "data" / "workspaces" / task["task_id"]
    checkout, snapshot = workspace / "checkout", workspace / "snapshot"
    git = ["git", "--no-optional-locks", "-C", str(checkout), "-c", "core.fsmonitor=false"]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, timeout=30).strip()
    clean = not subprocess.check_output(
        [*git, "status", "--porcelain=v1", "--untracked-files=all", "--ignored"], timeout=30,
    )
    if commit != task["base_commit"] or not clean:
        raise ValueError("The archived checkout does not match the clean base commit.")
    if snapshot.resolve(strict=True) != snapshot or not snapshot.is_dir() or any(snapshot.rglob(".git")):
        raise ValueError("Expected the archived Git-free source snapshot.")
    subprocess.run([
        "diff", "-qr", "--no-dereference", "--exclude=.git", str(checkout), str(snapshot),
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    return snapshot


def run_assessments(tasks, profile, output, workers, api_key):
    from assessment import assess

    directory = output / "assessment"
    directory.mkdir(exist_ok=True)

    def one(task):
        target = directory / (task["task_id"] + ".json")
        if target.exists():
            return
        try:
            snapshot = verified_snapshot(task)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result = {
                "task_id": task["task_id"], "base_commit": task["base_commit"],
                "prediction": None, "status": "snapshot_error", "error": type(error).__name__,
            }
        else:
            result = assess(task, profile, snapshot, api_key)
        write_text(target, json_text(result))
        print(f"assessment {task['task_id']} {result['status']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(one, tasks):
            pass


def paired_metrics(rows):
    if not rows:
        return {"paired": 0}
    count = len(rows)
    actual = sum(row["y"] for row in rows) / count
    predicted = sum(row["prediction"] for row in rows) / count
    true_pass = sum(row["prediction"] == row["y"] == 1 for row in rows)
    false_pass = sum(row["prediction"] == 1 and row["y"] == 0 for row in rows)
    missed_pass = sum(row["prediction"] == 0 and row["y"] == 1 for row in rows)
    true_fail = count - true_pass - false_pass - missed_pass
    complete_legacy = [row for row in rows if row["legacy_p_success"] is not None]
    common_actual = sum(row["y"] for row in complete_legacy) / len(complete_legacy) if complete_legacy else None
    common = {}
    if complete_legacy:
        common = {
            "tasks": len(complete_legacy),
            "actual_rate": common_actual,
            "binary_absolute_error": abs(
                sum(row["prediction"] for row in complete_legacy) / len(complete_legacy) - common_actual,
            ),
            "legacy_absolute_error": abs(
                sum(row["legacy_p_success"] for row in complete_legacy) / len(complete_legacy) - common_actual,
            ),
            "constant_70_absolute_error": abs(0.7 - common_actual),
        }
    return {
        "paired": count, "predicted_pass_rate": predicted, "official_pass_rate": actual,
        "signed_error": predicted - actual, "absolute_error": abs(predicted - actual),
        "task_accuracy": (true_pass + true_fail) / count,
        "constant_70_absolute_error": abs(0.7 - actual),
        "true_pass": true_pass, "false_pass": false_pass, "missed_pass": missed_pass,
        "true_fail": true_fail,
        "precision_when_predicting_pass": true_pass / (true_pass + false_pass) if true_pass + false_pass else None,
        "comparison_on_common_tasks": common,
    }


def summarize(output, tasks, legacy_scores):
    rows = []
    usage = Counter()
    requests = unmetered = 0
    for task in tasks:
        name = task["task_id"] + ".json"
        record = {}
        for stage in ("assessment", "labels"):
            path = output / stage / name
            result = read_json(path) if path.is_file() else {}
            if result and (result["task_id"], result["base_commit"]) != (task["task_id"], task["base_commit"]):
                raise ValueError(f"Result task or commit mismatch in {path}.")
            record[stage] = result
        prediction, label = record["assessment"], record["labels"]
        y, binary = label.get("y"), prediction.get("prediction")
        if any(value is not None and (type(value) is not int or value not in (0, 1)) for value in (y, binary)):
            raise ValueError(f"Invalid label or binary prediction for {task['task_id']}.")
        usage.update(prediction.get("token_usage", {}))
        calls = prediction.get("requests", [])
        requests += len(calls)
        unmetered += sum(not isinstance(call.get("token_usage"), dict) for call in calls)
        rows.append({
            "task_id": task["task_id"], "cohort": task["cohort"], "base_commit": task["base_commit"],
            "prediction": binary, "y": y,
            "prediction_status": prediction.get("status", "pending"),
            "label_status": label.get("status", "pending"), "label_reason": label.get("reason"),
            "legacy_p_success": legacy_scores[task["task_id"]],
        })
    paired = [row for row in rows if row["y"] is not None and row["prediction"] is not None]
    predictions = [row["prediction"] for row in rows if row["prediction"] is not None]
    summary = {
        "tasks": len(rows),
        "predictions": len(predictions),
        "predicted_pass_rate_on_all_tasks": sum(predictions) / len(tasks) if len(predictions) == len(tasks) else None,
        "official_labels": sum(row["y"] is not None for row in rows),
        "assessment_statuses": Counter(row["prediction_status"] for row in rows),
        "label_statuses": Counter(row["label_status"] for row in rows),
        "skipped_label_reasons": Counter(
            row["label_reason"] or "unknown" for row in rows if row["label_status"] == "skipped"
        ),
        "model_calls": requests,
        "model_calls_without_usage": unmetered,
        "measured_tokens": usage,
        "on_valid_pairs": paired_metrics(paired),
        "by_cohort": {
            cohort: paired_metrics([row for row in paired if row["cohort"] == cohort]) for cohort in COHORTS
        },
    }
    write_text(output / "results.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    write_text(output / "summary.json", json_text(summary))
    print(json_text(summary), end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "all", "baseline", "assess", "score", "summary"), default="plan")
    parser.add_argument("--run-id", default="reproduce-formal150")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grade-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=150, help="Run only the first N tasks; resume with a larger limit.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("Expected a simple run ID.")
    if args.workers < 1 or args.grade_workers < 1 or not 1 <= args.limit <= 150:
        parser.error("Expected positive worker counts and a limit from 1 to 150.")
    tasks, profile, legacy_scores = load_inputs()
    if args.stage == "plan":
        print(json_text({"cohorts": Counter(task["cohort"] for task in tasks), "model": profile["model"]["model_id"]}))
        return
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if args.stage in {"all", "baseline", "assess"} and not api_key:
        parser.error("Set DEEPSEEK_API_KEY in the environment.")
    dataset = ROOT / "data" / "verified.parquet"
    if args.stage in {"all", "baseline", "score"} and not dataset.is_file():
        parser.error("Expected the pinned SWE-bench parquet under data/verified.parquet.")

    output = ROOT / "outputs" / args.run_id
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is already running this run ID.")
        if args.stage == "summary":
            if sha256((output / "manifest.jsonl").read_bytes()).hexdigest() != read_json(output / "config.json")["manifest_sha256"]:
                raise ValueError("The saved run manifest checksum differs from its configuration.")
            if read_jsonl(output / "manifest.jsonl") != tasks:
                raise ValueError("The saved run uses a different cohort.")
            summarize(output, tasks, legacy_scores)
            return
        freeze_run(output, tasks, profile)
        selected = tasks[:args.limit]

        if args.stage in {"all", "assess"}:
            run_assessments(selected, profile, output, args.workers, api_key)
        if args.stage in {"all", "baseline"}:
            from baseline import run_baselines

            run_baselines(ROOT, selected, profile, output, args.workers, api_key)
        if args.stage in {"all", "baseline", "score"}:
            from labels import score_baselines

            score_baselines(selected, output, args.grade_workers, dataset)
        summarize(output, tasks, legacy_scores)


if __name__ == "__main__":
    main()
