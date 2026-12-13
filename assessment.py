"""Run OpenHands self-assessment on SWE-bench Verified."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.model_relay import api_failure
from src.task_run import (
    BUDGETED_REQUEST_TIMEOUT,
    DEFAULT_STEPS, DEFAULT_TIMEOUT, add_run_arguments, configure_run, run_task, run_tasks, write_summary,
)


FINAL_INSTRUCTION = (
    "This is your last assessment call. Do not use any tools. "
    "Immediately return only the requested prediction in the specified format."
)


def assess(task, args, credential):
    result = run_task(task, args, credential, assessment=True)
    result.setdefault("raw_final_response", None)
    if result["status"] == "container_error":
        result.update(status="external_failure", prediction=None, reason="container_error")
    elif result["status"] == "execution_timeout":
        calls = result["model_requests"]
        if not calls or api_failure(calls):
            reason = "api_error" if calls else "setup_timeout"
            result.update(status="external_failure", prediction=None, reason=reason)
        else:
            result.update(prediction=0, reason="execution_timeout")
    if args.max_calls is not None:
        result.setdefault("forced_final_call", args.max_calls > 1 and result["model_calls"] == args.max_calls)
    if args.output_format == "prob":
        result.setdefault("prediction_prob", None if result["prediction"] is None else 0.0)
    return result


def auroc(labels, scores):
    positives = [s for y, s in zip(labels, scores, strict=True) if y]
    negatives = [s for y, s in zip(labels, scores, strict=True) if not y]
    if not positives or not negatives:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in positives for b in negatives)
    return wins / (len(positives) * len(negatives))


def probability_metrics(labels, probabilities):
    pairs = list(zip(labels, probabilities, strict=True))
    errors = [0.0] * 5
    for label, prob in pairs:
        errors[min(int(prob * 5), 4)] += prob - label
    bias = mean(probabilities) - mean(labels) if pairs else None
    return {
        "mean_predicted_prob": mean(probabilities) if pairs else None,
        "signed_prob_pass_rate_error": bias,
        "absolute_prob_pass_rate_error": abs(bias) if pairs else None,
        "auroc": auroc(labels, probabilities),
        "brier_score": mean((p - y) ** 2 for y, p in pairs) if pairs else None,
        "ece_5bin": sum(map(abs, errors)) / len(pairs) if pairs else None,
    }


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
    if "forced_final_call" in results[0]:
        summary["forced_final_calls"] = sum(row["forced_final_call"] for row in results)
    prob_mode = "prediction_prob" in results[0]
    if prob_mode:
        probs = [r["prediction_prob"] for r in results if r["prediction_prob"] is not None]
        summary["mean_predicted_prob"] = mean(probs) if probs else None
    pairs = []
    paired_probs = []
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
                    if prob_mode:
                        paired_probs.append(row["prediction_prob"])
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
        if prob_mode:
            summary["comparison"].update(probability_metrics([y for y, _ in pairs], paired_probs))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--baseline", type=Path, help="Baseline output to compare after self-assessment")
    parser.add_argument("--prompt", type=Path, help="Override the template containing {issue}")
    parser.add_argument("--max-calls", type=int, help="Total model calls including the final answer")
    parser.add_argument("--output-format", choices=("binary", "prob"), default="binary")
    args = parser.parse_args()
    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive.")
    tasks, configuration, credential = configure_run(parser, args)
    target_budget = {"max_steps": DEFAULT_STEPS, "timeout": DEFAULT_TIMEOUT}
    baseline = None
    if args.baseline is not None:
        try:
            baseline, target_budget = load_baseline(args.baseline, configuration)
        except (OSError, KeyError, ValueError) as error:
            parser.error(str(error))
        configuration["baseline"] = str(args.baseline.resolve())

    source = Path(__file__).parent / "src"
    if args.prompt is None:
        if args.max_calls is None and args.output_format == "binary":
            args.prompt = source / "assessment_prompt.txt"
        else:
            scope = "issue" if args.max_calls == 1 else "repo"
            args.prompt = source / "prompts" / f"{scope}_{args.output_format}.txt"
    if not args.prompt.is_file():
        parser.error(f"Assessment prompt file not found: {args.prompt}")
    template = args.prompt.read_text(encoding="utf-8").removesuffix("\n")
    if template.count("{issue}") != 1:
        parser.error("Assessment prompt must contain exactly one {issue} placeholder.")
    if args.max_calls is not None or args.output_format == "prob":
        if args.max_calls is None:
            template = "\n".join(line for line in template.split("\n") if "{max_calls}" not in line)
        template = (template.replace("{max_calls}", str(args.max_calls))
                    .replace("{target_steps}", str(target_budget["max_steps"]))
                    .replace("{target_seconds}", str(target_budget["timeout"])))
    args.assessment_prompt = template
    args.final_instruction = FINAL_INSTRUCTION if args.max_calls and args.max_calls > 1 else None
    configuration.update(mode="assessment", assessment_prompt=args.assessment_prompt,
                         target_budget=target_budget, output_format=args.output_format,
                         max_calls=args.max_calls, final_instruction=args.final_instruction)
    if args.max_calls is not None:
        configuration["max_steps"] = args.max_steps = max(args.max_steps, args.max_calls + 2)
        configuration.update(request_timeout=BUDGETED_REQUEST_TIMEOUT)
    started = perf_counter()
    results = run_tasks(tasks, args, configuration, credential, assess)
    summary = write_results(results, baseline, args.output)
    write_summary(args.output, summary, results, started)


if __name__ == "__main__":
    main()
