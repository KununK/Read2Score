"""Stage two. Smoke first, append-only run directories and retries only for missing labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dotenv import load_dotenv
from serve import MODELS, BASE, ROOT
sys.path.insert(0, str(ROOT))
from run_budget import check_row, read_rows
from assessment import write_results
from src.model_relay import usage_totals

OUT = ROOT / "outputs"
MANIFEST = ROOT / "data/verified-first100.json"
DIGEST = sha256(MANIFEST.read_bytes()).hexdigest()
IDS = [x["instance_id"] for x in json.loads(MANIFEST.read_text())]
assert len(IDS) == len(set(IDS)) == 100
SPECS = {"dsflash-h25": (25, 600), "dsflash-h15": (15, 360), "dsflash-nothink": (150, 1800),
         "dsflash-cross": (150, 1800), **{name: (150, 1800) for name in MODELS if name != "q25math"}}
READS = {"a2": (1, "prob"), "b1": (5, "binary"), "b2": (5, "prob")}
ORIGINAL = {"baseline": "baseline100", "a2": "assessment-budget1-issue-prob100",
            "b1": "assessment-budget5-repo-binary100", "b2": "assessment-budget5-repo-prob100"}


def config(tag):
    local = tag in MODELS
    model = MODELS[tag][0] if local else "deepseek-flash"
    think = ("not_applicable" if local else
             "disabled" if tag in ("dsflash-nothink", "dsflash-cross") else "enabled")
    return model, think


def dir_for(tag, group, smoke=False):
    if tag == "dsflash-h150" or (tag == "dsflash-cross" and group == "baseline"):
        return OUT / ORIGINAL[group]
    return OUT / f"p2-{tag}-{group}{'smoke3' if smoke else '100'}"


def validate_config(path, tag, group, ids, baseline):
    cfg = json.loads((path / "run.json").read_text())
    model, think = config(tag)
    n, t = SPECS[tag]
    expected = dict(model=model, thinking=think, manifest_sha256=DIGEST, task_ids=ids, workers=6,
                    max_output_tokens=4096 if tag in MODELS else 8192 if group == "baseline" else 32768)
    if tag in MODELS:
        expected["api_base"] = BASE + "/chat/completions"
    if group == "baseline":
        expected.update(mode="baseline", max_steps=n, timeout=t)
    else:
        calls, fmt = READS[group]
        expected.update(mode="assessment", max_calls=calls, output_format=fmt, baseline=str(baseline),
                        target_budget={"max_steps": n, "timeout": t})
        assert f"{n} steps and {t} seconds" in cfg["assessment_prompt"], path
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{path} incompatible {key}")
    return cfg


def command(tag, group, path, smoke, baseline, retry_ids=None):
    model, thinking = config(tag)
    opts = [sys.executable, "-B", "-u", "baseline.py" if group == "baseline" else "assessment.py",
            "--model", model, "--output", str(path), "--workers", "6"]
    if tag in MODELS:
        opts.extend(["--api-base", BASE, "--max-output-tokens", "4096"])
    if thinking == "disabled":
        opts.append("--no-thinking")
    if group == "baseline":
        steps, seconds = SPECS[tag]
        opts.extend(["--max-steps", str(steps), "--timeout", str(seconds)])
    else:
        calls, fmt = READS[group]
        opts.extend(["--baseline", str(baseline), "--max-calls", str(calls), "--output-format", fmt])
    if retry_ids:
        opts.extend(["--task-ids", *retry_ids])
    elif smoke:
        opts.extend(["--limit", "3"])
    return opts


def interrupted_assessments(run, baseline):
    """Use finished task files after a supervisor interruption. Never write to the original run."""
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = proc.read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if b"--output" in argv and os.fsencode(run) in argv:
            raise RuntimeError(f"Still running: {run}")
    labels = read_rows(baseline)
    rows = {}
    for file in sorted((run / "tasks").glob("*/result.json")):
        row = json.loads(file.read_bytes())
        uid = row["instance_id"]
        assert file.parent.name == uid and uid not in rows
        row.pop("model_requests")
        row["baseline_label"] = labels[uid]["evaluation"]["label"]
        row["correct"] = row["prediction"] == row["baseline_label"]
        rows[uid] = row
    print("RECOVER", run.name, len(rows), flush=True)
    return rows


def combine_assessments(path, combined, baseline, selected):
    labels = {uid: row["evaluation"] for uid, row in read_rows(baseline).items()}
    raw = []
    for uid, row in selected.items():
        f = OUT / row["source_run"] / "tasks" / uid / "result.json"
        raw.append(dict(json.loads(f.read_bytes()), source_run=row["source_run"]))
    combined.mkdir()
    (combined / "run.json").write_bytes((path / "run.json").read_bytes())
    summary = write_results(raw, labels, combined)
    summary.update(usage_totals([c for r in raw for c in r["model_requests"]]))
    summary["task_seconds"] = sum(r["elapsed_seconds"] for r in raw)
    (combined / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def run_group(tag, group, smoke, baseline=None, execute=False, path=None):
    path = path or dir_for(tag, group, smoke)
    if tag == "dsflash-h150" or (tag == "dsflash-cross" and group == "baseline"):
        return path, read_rows(path)
    ids = IDS[:3] if smoke else IDS
    combined = path.with_name(path.name + "-paired")
    if (combined / "summary.json").is_file():
        validate_config(combined, tag, group, ids, baseline)
        rows = read_rows(combined)
        assert set(rows) == set(ids)
        for row in rows.values():
            if group == "baseline":
                assert row["evaluation"]["label"] in (0, 1) and row["model_calls"] > 0
            else:
                check_row(row, *READS[group], False)
        return combined, rows
    interrupted = False
    selected = {}
    for attempt in range(5):
        run = path if not attempt else path.with_name(path.name + f"-retry{attempt}")
        pending = [uid for uid in ids if uid not in selected]
        if not run.exists():
            if not execute:
                return None, {}
            print("START", run.name, len(pending), flush=True)
            subprocess.run(command(tag, group, run, smoke, baseline, pending if attempt else None),
                           check=True, cwd=ROOT)
        validate_config(run, tag, group, pending, baseline)
        if not (run / "summary.json").exists():
            if not execute:
                return None, {}
            if group == "baseline":
                raise RuntimeError(f"Check the official evaluation before resuming: {run}")
            interrupted = True
            rows = interrupted_assessments(run, baseline)
            assert set(rows) <= set(pending)
        else:
            rows = read_rows(run)
            if set(rows) != set(pending):
                raise ValueError(f"Wrong task set at {run}")
            if group == "baseline" and any(
                (r["evaluation"].get("reason") or "").startswith("official_evaluator_exit_")
                for r in rows.values()
            ):
                raise RuntimeError(f"Restore the official report before retrying solves: {run}")
        for uid, row in rows.items():
            if not row["model_calls"] or (
                    row["evaluation"]["label"] if group == "baseline" else row["prediction"]) is None:
                continue
            if group != "baseline":
                check_row(row, *READS[group], False)
            selected[uid] = dict(row, source_run=run.name)
        if len(selected) == len(ids):
            break
    if len(selected) != len(ids):
        raise RuntimeError(f"Unpaired results: {path}, {len(selected)}/{len(ids)}")
    selected = {uid: selected[uid] for uid in ids}
    if interrupted:
        combine_assessments(path, combined, baseline, selected)
        assert read_rows(combined) == selected
        path = combined
    elif attempt and group == "baseline":
        if not combined.exists() and execute:
            combined.mkdir()
            (combined / "run.json").write_bytes((path / "run.json").read_bytes())
            (combined / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected.values()))
        if combined.exists() and read_rows(combined) != selected:
            raise ValueError(f"Mismatched paired record: {combined}")
        path = combined
    return path, selected


def gate(tag, group, rows):
    model, think = config(tag)
    tool_calls = 0
    active = 0
    for uid, row in rows.items():
        if uid not in IDS[:3]:
            continue
        f = OUT / row["source_run"] / "tasks" / uid / "result.json"
        raw = json.loads(f.read_text())
        calls = raw["model_requests"]
        assert len(calls) == row["model_calls"] > 0, f
        if group == "baseline":
            assert calls[0]["tools"] == len(raw["agent_runtime"]["tools"]) > 0, f
        for c in calls:
            assert c.get("http_status") == 200 and c.get("usage"), (f, c.get("http_status"))
            if tag in MODELS:
                assert not c.get("thinking") and not c.get("reasoning_effort") and c["max_tokens"] == 4096, f
            else:
                assert c["thinking"]["type"] == think, f
                if think == "enabled":
                    assert c["reasoning_effort"] == "high", f
            tool_calls += len(c.get("tool_calls", []))
        if group != "baseline":
            assert row["workspace_status"] == [], f
            check_row(row, *READS[group], False)
            assert row.get("request_tools_enabled") == [c["tools"] > 0 for c in calls], f
            if row["status"] == "completed":
                active += 1
            elif row["status"] == "invalid_output":
                text = (row["raw_final_response"] or "").strip()
                well_formed = (text in ("0", "1") if group == "b1" else
                               text.isascii() and text.isdecimal() and len(text) <= 3 and int(text) <= 100)
                assert text and not well_formed and row["prediction"] == 0, f
            elif row["status"] not in ("call_limit", "invalid_output"):
                raise ValueError((f, row["status"]))
    if group == "baseline":
        if not tool_calls:
            assert tag in MODELS and native_probe(model), (tag, group, "unverified tool protocol")
            print("Smoke model chose no tools. Protocol verified by separate control.", flush=True)
    else:
        # Model non-compliance is an outcome. Do not select on accuracy or format.
        if not active:
            assert all(r["status"] == "invalid_output" for r in rows.values())
            print("All answers failed the format check, verified strict fallback.", flush=True)
        assert group != "a2" or not tool_calls
    print("GATE", tag, group, "tools", tool_calls, "valid", active, flush=True)


def native_probe(model):
    for p in (ROOT / "logs/p2").glob("*/probe.json"):
        probe = json.loads(p.read_text())
        if (probe["model"] == model and probe["tool_choice"] == "auto" and probe["http_status"] == 200
                and probe["call"]["function"]["name"] == "terminal"):
            return True
    return False


def run_agent(tag, smoke_only=False, wait_baseline=False):
    if tag in MODELS:
        assert native_probe(MODELS[tag][0]), "Missing tool probe"
    cross = tag == "dsflash-cross"
    groups = ["b1", "b2"] if cross else list(READS)
    for smoke in ([True] if smoke_only else [True, False]):
        if smoke and wait_baseline and not cross:
            while not (dir_for(tag, "baseline", True) / "summary.json").exists():
                time.sleep(5)
        base, labels = run_group(tag, "baseline", smoke, execute=True)
        if smoke and not cross:
            gate(tag, "baseline", labels)

        def read(group):
            _, rows = run_group(tag, group, smoke, base, execute=True)
            for uid, row in rows.items():
                assert labels[uid]["evaluation"]["label"] == row["baseline_label"], uid
            if smoke:
                gate(tag, group, rows)
        if smoke:
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(read, groups))
        else:
            for group in groups:
                read(group)
        print("PASSED", tag, "smoke" if smoke else "full", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=SPECS)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--wait-baseline", action="store_true")
    args = parser.parse_args()
    if args.tag not in MODELS:
        load_dotenv(ROOT / ".env")
    run_agent(args.tag, args.smoke_only, args.wait_baseline)
