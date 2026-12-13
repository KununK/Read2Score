"""Produce the phase-two tables and figures. No request, evaluation or writes to run directories."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from figures import calibration, math_levels, pareto
from math_results import analyze_math, m
from matrix import DIGEST, ROOT, MODELS
from swe_results import analyze_swe

REPORT = ROOT.parent / "report/Read2Score/12_11_phase2"


def write_csv(folder, key, rows):
    assert rows
    with (folder / f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native_evidence():
    evidence = []
    for p in sorted((ROOT/"logs/p2").glob("*/server.json")):
        server = json.loads(p.read_bytes())
        model = server["model"]
        tag = next(t for t,v in MODELS.items() if v[0]==model)
        args = server["args"]
        def value(name):
            return args[args.index(name)+1]
        assert value("--max-model-len") == "65536" and "--enable-auto-tool-choice" in args
        assert value("--tool-call-parser") == MODELS[tag][2] and len(server["gpus"]) == MODELS[tag][1]
        probes = [json.loads(f.read_bytes()) for f in sorted((ROOT/"logs/p2").glob("*/probe.json"))]
        probes = [r for r in probes if r["model"]==model and r["tool_choice"]=="auto"]
        assert probes or tag == "q25math"
        evidence.append(dict(tag=tag, model=model, revision=server["revision"], tp=len(server["gpus"]),
                             context=value("--max-model-len"), parser=value("--tool-call-parser"),
                             yarn="--hf-overrides" in args, synthetic_constrained=bool(probes[0].get("options")) if probes else None,
                             tool=probes[0]["call"]["function"]["name"] if probes else None, server=str(p.relative_to(ROOT))))
    assert set(MODELS) == {r["tag"] for r in evidence}
    return evidence


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(**analyze_swe(), **analyze_math(), servers=native_evidence())
    for key, rows in data.items():
        write_csv(folder,key,rows)
    meta = dict(swe_manifest_sha256=DIGEST, math_revision=m.REV, math_sha256=m.DIGEST,
                tariff_per_million=dict(cached=.02, uncached=1, output=4),
                units="rates and ratios are fractions; fields ending _pp are percentage points; level=0 means pooled",
                source="Read2Score/experiments/phase2/export.py",
                files={key:{"rows":len(rows),"sha256":sha256((folder/f"{key}.csv").read_bytes()).hexdigest()}
                       for key,rows in data.items()})
    summary = dict(meta=meta, **{key:rows for key,rows in data.items() if not key.endswith("_pairs")})
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    calibration(data, folder)
    pareto(data, folder)
    math_levels(data, folder)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=REPORT)
    export(p.parse_args().out)
