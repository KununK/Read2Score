"""Independent checks against task-level exports, including ranks, matches, and report bindings."""
import csv
import json
from collections import Counter
from hashlib import sha256
from math import isclose, floor
from pathlib import Path
from statistics import fmean, correlation
import re

from scipy.stats import hypergeom
from scipy.stats import kendalltau
from matrix import ROOT, IDS
from swe_results import FAMILIES, DS

DEST = ROOT.parent / "report/Read2Score/12_11_phase2"


def close(a,b):
    if a is None or b is None:
        assert a is b, (a,b)
    else:
        assert isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9), (a,b)


def check_metrics(summary, pairs):
    y = [int(r["label"]) for r in pairs]
    p = [float(r["p"]) for r in pairs]
    assert len(y) == summary["n"]
    close(sum(y), summary["passed"])
    close(fmean(y),summary["real"])
    close(fmean(p),summary["estimate"])
    close(fmean((a-b)**2 for a,b in zip(p,y)),summary["brier"])
    close(100*fmean(a-b for a,b in zip(p,y)),summary["bias_pp"])
    close(abs(summary["bias_pp"]),summary["ae_pp"])
    close(sum(r["valid"]=="True" for r in pairs), summary["valid"])
    a = [v for v,z in zip(p,y) if z]
    b = [v for v,z in zip(p,y) if not z]
    close(fmean((x>w)+.5*(x==w) for x in a for w in b) if a and b else None,summary["auroc"])


def main():
    d = json.loads((DEST/"summary.json").read_text())
    tables = {}
    for name,meta in d["meta"]["files"].items():
        path = DEST/(name+".csv")
        assert sha256(path.read_bytes()).hexdigest()==meta["sha256"]
        with path.open(encoding="utf-8-sig") as f:
            tables[name] = list(csv.DictReader(f))
        assert len(tables[name]) == meta["rows"]
    assert len(tables["math_pairs"])==2500 and len(tables["swe_pairs"])==2300
    main = {(r["agent"],r["method"]):r for r in d["swe_main"]}
    assert len(main)==23 and len(d["cross_agent"])==9
    for (agent,method),s in main.items():
        pairs = [r for r in tables["swe_pairs"] if (r["agent"],r["method"])==(agent,method)]
        assert Counter(r["instance_id"] for r in pairs)==Counter(IDS)
        check_metrics(s,pairs)
        for side in ("read","solve"):
            cost = sum((100*int(r[side+"_prompt"])-98*int(r[side+"_cached"])+400*int(r[side+"_output"]))
                       for r in pairs)/1e8
            close(cost,s[side+"_cost"])
    for k,v in {"a2":.8641, "b1":.83, "b2":.7672}.items():
        close(main[DS,k]["estimate"],v)
        close(main[DS,k]["solve_cost"],14.2264959)
    for s in d["cross_agent"]:
        rows = [main[t,s["method"]] for t in FAMILIES[s["family"]]]
        y = [r["real"] for r in rows]
        p = [round(r["estimate"],13) for r in rows]
        close(fmean(r["ae_pp"] for r in rows), s["mae_pp"])
        close(fmean(r["bias_pp"]**2 for r in rows)**.5, s["rmse_pp"])
        if len(set(p))>1 and len(set(y))>1:
            close(correlation(y,p),s["pearson"])
            close(correlation(y,p,method="ranked"),s["spearman"])
            close(kendalltau(y,p).statistic,s["kendall_tau_b"])
    for s in d["random_matches"]:
        if s["k"]<1:
            assert s["random_mae_pp"] is None
            continue
        n = main[s["agent"],s["method"]]["passed"]
        def mae(k):
            return sum(hypergeom.pmf(j,100,n,k)*abs(100*j/k-n) for j in range(k+1))
        k = floor(s["k"])
        close(mae(k)+(s["k"]-k)*(mae(min(100,k+1))-mae(k)),s["random_mae_pp"])
    assert len(d["math_levels"]) == 30 and len(d["math_resources"])==48
    for s in d["math_levels"]:
        selected = [r for r in tables["math_pairs"] if r["assessment"]==s["assessment"]
                    and (not s["level"] or int(r["level"])==s["level"])]
        assert len({r["unique_id"] for r in selected})==s["n"]
        check_metrics(s,selected)
    for s in d["math_reasoning"]:
        pairs = [r for r in tables["math_pairs"] if r["assessment"]=="Assess-Think-Full" and
                 (not s["level"] or int(r["level"])==s["level"])]
        close(sum(int(r["read_reasoning_tokens"]) for r in pairs)/sum(int(r["solve_reasoning_tokens"]) for r in pairs),s["ratio"])
    if (DEST/"report.md").exists():
        text=(DEST/"report.md").read_text()
        for link in re.findall(r"\]\(([^)]+)\)",text):
            if not link.startswith(("https://","#")):
                assert (DEST/link).exists(),link
        for name in ("calibration","pareto","math_levels"):
            assert f"]({name}.png)" in text
    print("Verified row sets, hashes, costs, AUROC, rank correlations, hypergeometric matches, math ratios and local links.")


if __name__ == "__main__":
    main()
