"""Evaluate a candidate by replaying one archived system, one task at a time."""

import argparse
import csv
import json
from pathlib import Path

from read2score import CallbackAgent, CallbackBenchmark, Read2ScoreEvaluator, from_builtin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("static", "adaptive"), default="adaptive")
    parser.add_argument("--results", type=Path, help="Write selected outcomes for CLI scoring")
    args = parser.parse_args()

    profile = from_builtin("gaia_validation")
    matrix = Path(__file__).resolve().parents[1] / "reproduction/data/gaia_validation.csv"
    with matrix.open(encoding="utf-8") as stream:
        recorded = dict(zip(profile.task_ids, map(int, next(csv.reader(stream))), strict=True))

    # This replay has already been graded. For live runs replace both callbacks
    # with the sandbox launcher and verifier. The scheduler only receives a bit.
    agent = CallbackAgent(recorded.__getitem__)
    benchmark = CallbackBenchmark(lambda: (), lambda uid, result: result)
    evaluator = Read2ScoreEvaluator(profile, k=20, mode=args.mode)
    result = evaluator.evaluate(agent, benchmark)
    if args.results:
        with args.results.open("x", encoding="utf-8") as stream:
            json.dump({key: recorded[key] for key in result.task_ids}, stream, indent=2)

    lo, hi = result.interval
    print(f"GAIA Validation, {args.mode}, {len(result.task_ids)} tasks")
    print(f"Estimate {result.score:.2%}  |  approximate interval [{lo:.2%}, {hi:.2%}]")
    print(f"Full archived score {sum(recorded.values()) / len(recorded):.2%}")


if __name__ == "__main__":
    main()
