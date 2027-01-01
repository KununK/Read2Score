"""Inspect both schedules with a deterministic synthetic candidate."""

from hashlib import sha256

from read2score import Read2ScoreEvaluator, from_builtin


def synthetic_grade(task_id: str) -> int:
    return int(sha256(task_id.encode()).digest()[0] < 160)


def main():
    profile = from_builtin("tau_bench_airline")
    print("Offline demonstration with synthetic outcomes")
    for mode in ("static", "adaptive"):
        evaluator = Read2ScoreEvaluator(profile, k=10, mode=mode)
        results = {}
        while wave := evaluator.next_wave(results):
            print(mode, "dispatch", list(wave))
            results.update({key: synthetic_grade(key) for key in wave})
        prediction = evaluator.score(results)
        lo, hi = prediction.interval
        print(f"{len(results)} executions, estimate {prediction.score:.1%}, "
              f"approximate 95% interval [{lo:.1%}, {hi:.1%}]")


if __name__ == "__main__":
    main()
