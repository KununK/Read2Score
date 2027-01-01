"""Reproduce the main table and SWE-bench transfer and trajectory comparisons."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reproduction.replay import BUDGETS, MAIN, MODES, REFERENCES, metrics, replay


def main():
    print("Recomputed scores and verified selection order. MAE (pp) / Kendall tau-b.")
    print("Random and learned baselines are frozen comparison values.")
    for cohort, budgets in BUDGETS.items():
        methods = ["Uniform Random", "gp-IRT", "EssenceBench"]
        if cohort == "trajectory_cohort":
            methods += ["PTA-IRT", "PTA-IRT full-readout"]
        print(f"\n{cohort:20}  K", *(f"{m:>16}" for m in ["Static", "Adaptive"] + methods))
        for k in budgets:
            cell = [metrics(*replay(cohort, k, m)[:2]) for m in MODES]
            cell += [REFERENCES[cohort, k, method] for method in methods]
            print(f"{'':20} {k:3}", *(f"{mae:7.2f} / {tau:.3f}" for mae, tau in cell))

    # Average by budget, giving each of the 23 primary settings equal weight.
    print("\nSix benchmarks, mean over 23 settings")
    for method in sorted({m for c, _, m in REFERENCES if c in MAIN}):
        values = [v for (c, _, m), v in REFERENCES.items() if c in MAIN and m == method]
        if len(values) == 23:
            mae, tau = np.mean(values, axis=0)
            print(f"{method:24} {mae:5.2f} / {tau:.3f}")


if __name__ == "__main__":
    main()
