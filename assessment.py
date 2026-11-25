"""Run read-only binary self-assessment on SWE-bench Verified."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from src.model_relay import api_failure
from src.task_run import (
    DEFAULT_STEPS, DEFAULT_TIMEOUT, add_run_arguments, configure_run, run_task, run_tasks, write_summary,
)


def assess(task, args, credential):
    result = run_task(task, args, credential, assessment=True)
    if result["status"] == "container_error":
        result.update(status="external_failure", prediction=None, reason="container_error")
    elif result["status"] == "execution_timeout":
        calls = result["model_requests"]
        if not calls or api_failure(calls):
            reason = "api_error" if calls else "setup_timeout"
            result.update(status="external_failure", prediction=None, reason=reason)
        else:
            result.update(prediction=0, reason="execution_timeout")
    return result


def load_baseline(directory, configuration):
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if run.get("mode", "baseline" if "grade_workers" in run else None) != "baseline":
        raise ValueError("Expected a Baseline run with official labels")
    if "agent" in run and run["agent"] != configuration["agent"]:
        raise ValueError("Baseline and Assessment use different OpenHands presets or versions")
    for key in ("model", "manifest_sha256"):
        if run.get(key) != configuration[key]:
            raise ValueError(f"Baseline {key} does not match Assessment")
    with (directory / "results.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    labels = {row["instance_id"]: row["evaluation"] for row in rows}
    if len(labels) != len(rows) or not set(configuration["task_ids"]).issubset(labels):
        raise ValueError("Baseline results must contain one row for each Assessment task")
    return labels, {key: run[key] for key in ("max_steps", "timeout")}


def write_results(results, baseline, output):
    summary = {"tasks": len(results), "statuses": Counter(row["status"] for row in results)}
    predictions = [row["prediction"] for row in results if row["prediction"] is not None]
    summary.update(predicted=len(predictions), predicted_passed=sum(predictions),
                   prediction_coverage=len(predictions) / len(results),
                   predicted_pass_rate=sum(predictions) / len(predictions) if predictions else None,
                   fallback_zeros=sum(row["status"] != "completed" and row["prediction"] == 0 for row in results),
                   skip_reasons=Counter(row["reason"] for row in results if row["prediction"] is None))
    pairs = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            row = {key: value for key, value in result.items() if key != "model_requests"}
            if baseline is not None:
                evaluation = baseline[row["instance_id"]]
                label = evaluation["label"]
                prediction = row["prediction"]
                row.update(baseline_label=label, correct=None)
                if label is None:
                    row["baseline_skip_reason"] = evaluation["reason"]
                if label is not None and prediction is not None:
                    pairs.append((label, prediction))
                    row["correct"] = label == prediction
            file.write(json.dumps(row) + "\n")

    if baseline is not None:
        count = len(pairs)
        passed = sum(label for label, _ in pairs)
        predicted_passed = sum(prediction for _, prediction in pairs)
        correct = sum(label == prediction for label, prediction in pairs)
        summary["comparison"] = {
            "paired": count, "pair_coverage": count / len(results), "correct": correct,
            "accuracy": correct / count if count else None,
            "baseline_passed": passed, "assessment_predicted_passed": predicted_passed,
            "baseline_pass_rate": passed / count if count else None,
            "assessment_predicted_pass_rate": predicted_passed / count if count else None,
            "absolute_pass_rate_error": abs(predicted_passed - passed) / count if count else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--baseline", type=Path, help="Baseline output to compare after self-assessment")
    args = parser.parse_args()
    tasks, configuration, credential = configure_run(parser, args)
    configuration["mode"] = "assessment"
    target_budget = {"max_steps": DEFAULT_STEPS, "timeout": DEFAULT_TIMEOUT}
    baseline = None
    if args.baseline is not None:
        try:
            baseline, target_budget = load_baseline(args.baseline, configuration)
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
        configuration["baseline"] = str(args.baseline.resolve())

    configuration["target_budget"] = target_budget
    started = perf_counter()
    results = run_tasks(tasks, args, configuration, credential, assess)
    summary = write_results(results, baseline, args.output)
    write_summary(args.output, summary, results, started)


if __name__ == "__main__":
    main()
