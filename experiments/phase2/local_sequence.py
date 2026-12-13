"""Finish one local configuration before binding any GPUs for the next one."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
from matrix import READS, run_group
from serve import BASE, HF, MODELS, ROOT

FOLDER = Path(__file__).resolve().parent
ORDER = {"q25c7": "serve7", "q25c14": "serve14", "q3c30": "serve30", "q25math": "servemath"}


def ready(tag):
    try:
        response = httpx.get(BASE + "/models", timeout=2, trust_env=False)
        if not response.is_success:
            return False
        model = response.json()["data"][0]
        if model["id"] != MODELS[tag][0] or model["max_model_len"] != 65536:
            raise ValueError("Incorrect model or context length")
        return True
    except httpx.TransportError:
        return False


def complete(tag):
    base, labels = run_group(tag, "baseline", False)
    if not base:
        return False
    for group in READS:
        path, rows = run_group(tag, group, False, base)
        if not path:
            return False
        assert len(rows) == len(labels) == 100
        assert all(labels[k]["evaluation"]["label"] == row["baseline_label"] for k, row in rows.items())
    return True


def release(tag, folder, proc):
    if not (folder / "STOP").exists():
        (folder / "STOP").touch(exist_ok=False)
    if proc:
        proc.wait(timeout=300)
    expected = set(json.loads((folder / "server.json").read_text())["gpus"])
    for _ in range(120):
        if not ready(tag):
            raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free",
                                           "--format=csv,noheader,nounits"], text=True)
            free = {uid for uid, mem in (s.split(", ") for s in raw.splitlines()) if int(mem) > 39000}
            if expected <= free:
                print("RELEASED", tag, time.strftime("%F %T"), flush=True)
                return
        time.sleep(3)
    raise RuntimeError(f"Inspect GPU release for {tag} before proceeding.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", choices=ORDER, default="q25c7")
    p.add_argument("--follow", action="store_true", help="Wait for an existing first SWE job to finish")
    args = p.parse_args()
    os.environ.update(HF_HOME=str(HF), HF_HUB_OFFLINE="1")
    os.environ.pop("DEEPSEEK_API_KEY", None)
    py = [sys.executable, "-B", "-u"]
    for tag in list(ORDER)[list(ORDER).index(args.start):]:
        folder = ROOT / "logs/p2" / ORDER[tag]
        print("MODEL", tag, time.strftime("%F %T"), flush=True)
        proc = None
        if tag == args.start and args.follow:
            if not ready(tag):
                raise RuntimeError("Expected an existing server")
            while not complete(tag):
                time.sleep(30)
                if not ready(tag):
                    raise RuntimeError("Server unavailable during run")
        else:
            if folder.exists():
                raise RuntimeError(f"Existing run, check before resuming: {folder}")
            proc = subprocess.Popen([*py, FOLDER / "serve.py", tag, folder], cwd=ROOT)
            while not ready(tag):
                if proc.poll() is not None:
                    raise RuntimeError(f"Service stopped: {folder}")
                time.sleep(5)
            if tag == "q25math":
                home = FOLDER.parent / "math500_control"
                subprocess.run([home / ".venv/bin/python", "-B", "-u", home / "run_math500.py",
                                "--model", MODELS[tag][0], "--workers", "12"], cwd=ROOT, check=True)
            else:
                subprocess.run([*py, FOLDER / "probe.py", tag, folder], cwd=ROOT, check=True)
                subprocess.run([*py, FOLDER / "matrix.py", tag], cwd=ROOT, check=True)
                assert complete(tag)
        release(tag, folder, proc)


if __name__ == "__main__":
    main()
