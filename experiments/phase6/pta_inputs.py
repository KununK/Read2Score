"""Load the official packaged SWE Verified rows and audit cell identity with Read2Score."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external/PTA-IRT"
REPORT = ROOT.parent / "report/Read2Score/12_15_phase6"
DATA = ROOT / "data/phase6/pta"
OUT = ROOT / "outputs/p6-pta-irt"
SEED = 20261211
BUDGETS = (20, 40, 60)
sys.path.insert(0, str(ROOT / "experiments/phase3"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def extract():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    source = {"commit": subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()}
    for name in ("data.zip", "traj_summaries.zip"):
        obj = subprocess.check_output(
            ["git", "-C", str(REPO), "show", "HEAD:" + name], text=True)
        source[name] = sha(REPO / name)
        assert "oid sha256:" + source[name] in obj
    with ZipFile(REPO / "data.zip") as z:
        for name in ("metadata.json", "matrix.csv", "summary_mask.npy", "quality_weight.npy", "summary_embeddings.pt"):
            entry, = [f for f in z.namelist() if f.endswith("swe_verified_summary/" + name)]
            (DATA / name).write_bytes(z.read(entry))
            source[entry] = sha(DATA / name)
    return source


def prepare():
    source = extract()
    meta = json.loads((DATA / "metadata.json").read_bytes())
    original = [a["folder"] for a in meta["agents"]]
    item_ids = meta["instance_ids"]
    ids = json.loads((ROOT / "data/phase4/item-order.json").read_text())["Public500"]
    perm = [item_ids.index(t) for t in ids]
    assert len(item_ids) == len(set(perm)) == len(ids) == 500
    assert len(set(original)) == len(original)
    labels = np.loadtxt(DATA / "matrix.csv", delimiter=",")
    mask = np.load(DATA / "summary_mask.npy", allow_pickle=False)
    qw = np.load(DATA / "quality_weight.npy", allow_pickle=False)
    assert labels.shape == mask.shape == qw.shape == (len(original), 500)
    public = {r["agent"]: r for r in read_csv(ROOT / "data/phase3/public.csv")}
    entries = []
    for a, name in enumerate(original):
        same = name in public
        mismatches = sum(int(public[name][q]) != labels[a,j] for j,q in enumerate(item_ids)) if same else None
        entries.append(dict(agent=name, original_row=a, n_labels=int(np.isin(labels[a], [0, 1]).sum()),
                            summaries=int(mask[a].sum()), full_quality=int((qw[a] == 1).sum()),
                            degraded=int(((qw[a] > 0) & (qw[a] < 1)).sum()), public500_name_match=same,
                            label_disagreements=mismatches, eligible=bool(np.isin(labels[a],[0,1]).all() and mask[a].sum()==500)))
    keep = [i for i,r in enumerate(entries) if r["eligible"]]
    assert len(keep)>=5
    with ZipFile(REPO / 'traj_summaries.zip') as z:
        archived = {p for p in z.namelist() if p.startswith("verified/") and p.endswith("_summary.json")}
        required = {f"verified/{original[i]}/{item}_summary.json" for i in keep for item in ids}
        assert archived == required
        source["matched_summary_paths"] = len(archived)
    folds = np.empty(len(keep), dtype=int)
    folds[np.random.default_rng(SEED).permutation(len(keep))] = np.arange(len(keep)) % 5
    for j,i in enumerate(keep):
        entries[i]["test_fold"] = int(folds[j])
    for r in entries:
        r.setdefault("test_fold","")
    save_rows(REPORT / "pta_coverage.csv", entries)
    np.savez_compressed(DATA / "aligned.npz", y=labels[keep][:,perm], item_permutation=perm, original_rows=keep,
                        agents=np.array(original)[keep], items=np.array(ids), folds=folds)
    source["n_agents_archive"] = len(original)
    source["n_eligible"] = len(keep)
    source["summary_cells"] = int(mask[keep].sum())
    source["full_quality_cells"] = int((qw[keep]==1).sum())
    source["public_matches"] = sum(bool(r["public500_name_match"] and r["eligible"]) for r in entries)
    source["public_disagreements"] = sum(int(r["label_disagreements"] or 0) for r in entries if r["eligible"])
    source["aligned_sha256"] = sha(DATA / "aligned.npz")
    controlled = read_csv(ROOT / "data/phase3/controlled_sources.csv")
    check = []
    for row in controlled:
        p = ROOT / "outputs" / row["folder"] / "results.jsonl"
        assert sha(p)==row["sha256"]
        records = [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
        detail_paths = [
            ROOT / "outputs" / r.get("source_run", row["folder"]) / "tasks" / r["instance_id"] / "result.json"
            for r in records]
        details = [json.loads(q.read_bytes()) for q in detail_paths if q.is_file()]
        check.append(dict(agent=row["agent"], tasks=len(records), detail_files=len(details), logged_actions=row["logged_tasks"],
                          native_pta_record=sum(bool(r.get("quadruples") or r.get("steps_blob") or r.get("action_steps")) for r in records+details),
                          result_source=str(p.relative_to(ROOT)), sha256=sha(p)))
    assert len(check)==7 and sum(r['tasks'] for r in check)==700 and not any(r['native_pta_record'] for r in check)
    save_rows(REPORT / "pta_controlled_compatibility.csv", check)
    (DATA / "provenance.json").write_text(json.dumps(source,indent=2))
    print(json.dumps(source,indent=2))


if __name__ == "__main__":
    prepare()
