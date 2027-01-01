"""Portable JSON interface to the profiling and evaluation stages."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import httpx
from pydantic import ValidationError

from . import BenchmarkProfile, Profiler, Read2ScoreEvaluator, TaskSpec, from_builtin, list_profiles
from .profiler import PROVIDERS


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate keys in JSON input")
    return obj


def _read_tasks(path):
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield TaskSpec.model_validate(json.loads(line, object_pairs_hook=_unique_pairs))
            except (ValidationError, ValueError) as exc:
                raise ValueError(f"Invalid public snapshot at line {n}. Check the field whitelist") from exc


def _run(args):
    if args.command == "list-profiles":
        return {name: len(from_builtin(name)) for name in list_profiles()}
    if args.command == "profile":
        if args.output.exists():
            raise ValueError("Choose an unused profile output path")
        reader = Profiler(base_url=args.base_url, model=args.model, api_key=args.api_key,
                          provider=args.provider, mock=args.mock, workers=args.workers)
        profile = reader.profile(_read_tasks(args.input), name=args.name)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(profile.model_dump_json(exclude_defaults=True) + "\n")
        return {"profile": str(args.output), "tasks": len(profile),
                "valid": int(profile.valid.sum()), "mock": args.mock}
    profile = (from_builtin(args.profile) if args.profile in list_profiles()
               else BenchmarkProfile.load(args.profile))
    evaluator = Read2ScoreEvaluator(profile, args.k, mode=args.mode)
    observations = {}
    if args.command == "score":
        observations = json.loads(args.results.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)
        if not isinstance(observations, dict) or not observations:
            raise ValueError("Provide a JSON object mapping selected IDs to 0 or 1")
    wave = evaluator.next_wave(observations)
    if wave:
        return {"wave": 2 if observations else 1, "task_ids": wave}
    return asdict(evaluator.score(observations))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="read2score", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-profiles", help="List built-in profiles and task counts")
    p = commands.add_parser("profile", help="Read public snapshots once")
    p.add_argument("--input", type=Path, required=True, help="Public JSONL snapshots")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--name", default="custom")
    p.add_argument("--mock", action="store_true", help="Offline synthetic readings")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--provider", choices=PROVIDERS, default="compatible")
    p.add_argument("--api-key", help="Prefer READ2SCORE_API_KEY to avoid shell history")
    p.add_argument("--base-url")
    p.add_argument("--model")
    for command, help_text in (("select", "Print the Shared Core"), ("score", "Route or estimate")):
        p = commands.add_parser(command, help=help_text)
        p.add_argument("--profile", required=True, help="Built-in name or JSON file")
        p.add_argument("-k", "--k", type=int, required=True, help="Total execution budget")
        p.add_argument("--mode", choices=("static", "adaptive"), default="static")
        if command == "score":
            p.add_argument("--results", type=Path, required=True)
    try:
        print(json.dumps(_run(parser.parse_args(argv)), ensure_ascii=False, indent=2))
    except httpx.HTTPStatusError as exc:
        parser.error(f"Profiling endpoint returned HTTP {exc.response.status_code}")
    except (httpx.RequestError, KeyError, IndexError, TypeError) as exc:
        parser.error(f"Profiling transport or response error ({type(exc).__name__})")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
