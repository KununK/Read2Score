"""Validate four smoke runs before the six budget runs. Never write into an existing run."""

from hashlib import sha256
import json
import os
import subprocess
import sys

from dotenv import dotenv_values

from src.task_run import BUDGETED_OUTPUT_TOKENS, BUDGETED_REQUEST_TIMEOUT, ROOT


OUTPUTS = ROOT / "outputs"
MANIFEST = ROOT / "data/verified-first100.json"
GROUPS = {"A1": (1, "binary"), "A2": (1, "prob"), "B1": (5, "binary"),
          "B2": (5, "prob"), "C1": (10, "binary"), "C2": (10, "prob")}


def directory(group, smoke=False):
    calls, fmt = GROUPS[group]
    scope = "issue" if calls == 1 else "repo"
    suffix = "smoke3-32k" if smoke else "100"
    return OUTPUTS / f"assessment-budget{calls}-{scope}-{fmt}{suffix}"


def read_rows(path):
    rows = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    by_id = {row["instance_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return by_id


def check_row(row, calls, fmt, smoke):
    uid = row["instance_id"]
    count = row["model_calls"]
    forced = count == calls and calls > 1
    flags = row.get("request_tools_enabled")
    if not 1 <= count <= calls or row["forced_final_call"] != forced:
        raise ValueError(f"Incorrect call budget or final flag for {uid}")
    if flags is not None and flags != [i < calls for i in range(1, count + 1)]:
        raise ValueError(f"Unexpected request tools for {uid}")
    if calls == 1 and row.get("agent_runtime", {}).get("tool_calls"):
        raise ValueError(f"Unexpected Issue-only tool calls for {uid}")
    if smoke and (row["status"] != "completed" or row.get("workspace_status") != [] or not flags):
        raise ValueError(f"Failed smoke check for {uid}")
    if row["status"] == "completed":
        text = row["raw_final_response"].strip()
        if fmt == "prob":
            if not (text.isascii() and text.isdecimal() and len(text) <= 3 and int(text) <= 100
                    and row["prediction_prob"] == int(text) / 100 and row["prediction"] == int(int(text) >= 50)):
                raise ValueError(f"Invalid probability for {uid}")
        elif text not in ("0", "1") or row["prediction"] != int(text):
            raise ValueError(f"Invalid binary prediction for {uid}")
    elif row["prediction"] != 0 or (fmt == "prob" and row["prediction_prob"] != 0):
        raise ValueError(f"Unexpected fallback for {uid}")


def collect(group, smoke=False, execute=False):
    """Select the first scored attempt per ID. Only retry interrupted or external failures."""
    path = directory(group, smoke)
    calls, fmt = GROUPS[group]
    manifest = MANIFEST.read_bytes()
    ids = [r["instance_id"] for r in json.loads(manifest)][:3 if smoke else 100]
    selected = {}
    prompt = None
    for attempt in range(3):
        folder = path if not attempt else path.with_name(f"{path.name}-retry{attempt}")
        pending = [uid for uid in ids if uid not in selected]
        if not folder.exists() and execute:
            command = [sys.executable, "-B", "-u", str(ROOT / "assessment.py"),
                       "--baseline", str(OUTPUTS / "baseline100"), "--workers", "6",
                       "--max-calls", str(calls), "--output-format", fmt, "--output", str(folder)]
            if attempt:
                command.extend(["--task-ids", *pending])
            elif smoke:
                command.extend(["--limit", "3"])
            subprocess.run(command, check=True, cwd=ROOT)
        if not folder.exists():
            break
        config = json.loads((folder / "run.json").read_text())
        expected = dict(task_ids=pending, max_calls=calls, output_format=fmt, workers=6,
                        max_output_tokens=BUDGETED_OUTPUT_TOKENS, request_timeout=BUDGETED_REQUEST_TIMEOUT,
                        manifest_sha256=sha256(manifest).hexdigest(), thinking="enabled",
                        model="deepseek-flash", target_budget={"max_steps": 150, "timeout": 1800})
        if any(config.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Run configuration mismatch in {folder}")
        if prompt is not None and config["assessment_prompt"] != prompt:
            raise ValueError(f"Prompt changed in {folder}")
        prompt = config["assessment_prompt"]
        if (folder / "results.jsonl").exists():
            rows = read_rows(folder)
            if set(rows) != set(pending):
                raise ValueError(f"Run IDs differ in {folder}")
        else:
            rows = {f.parent.name: json.loads(f.read_text()) for f in folder.glob("tasks/*/result.json")}
        for uid, row in rows.items():
            if uid not in pending or uid != row["instance_id"]:
                raise ValueError(f"Unexpected task {uid} in {folder}")
            if row["prediction"] is not None:
                check_row(row, calls, fmt, smoke)
                selected[uid] = dict(row, source_run=folder.name)
        if len(selected) == len(ids):
            return {uid: selected[uid] for uid in ids}
    if execute:
        raise RuntimeError(f"{path.name} has only {len(selected)} of {len(ids)} tasks")
    return None


def main():
    if subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"]).returncode:
        raise SystemExit("Docker is unavailable. Stopped before starting any assessment.")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        key = dotenv_values(ROOT / ".env").get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("Missing DEEPSEEK_API_KEY")
        os.environ["DEEPSEEK_API_KEY"] = key
    for name, (calls, _) in GROUPS.items():
        if calls <= 5:
            rows = collect(name, smoke=True, execute=True)
            print(f"{name} smoke passed, forced answers: {sum(r['forced_final_call'] for r in rows.values())}")
    for name in GROUPS:
        collect(name, execute=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "analyze_budget.py")], check=True)


if __name__ == "__main__":
    main()
