"""Use --mock for an offline run. Otherwise the configured provider may charge you."""

import argparse
from pathlib import Path

from read2score import Profiler, Read2ScoreEvaluator, TaskSpec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--provider", default="compatible")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).parent / "data/sample_new_benchmark.jsonl"
    tasks = [TaskSpec.model_validate_json(row) for row in source.read_text(encoding="utf-8").splitlines()]
    if args.output and args.output.exists():
        parser.error("Choose an unused output file")
    reader = Profiler(mock=args.mock, provider=args.provider)
    profile = reader.profile(tasks, name="support")
    if args.output:
        profile.save(args.output)
    print("Synthetic readings" if args.mock else "Model readings")
    print("Static selection", Read2ScoreEvaluator(profile, k=3).shared)


if __name__ == "__main__":
    main()
