"""One offline server per invocation. Recheck free GPUs before binding, stop via SIGTERM."""
from pathlib import Path
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HF = Path('/data/vlm/.cache/huggingface')
BIN = '/data/vlm/jlk/vllm/.venv/bin/vllm'
MODELS = {
    "q25c7": ("Qwen/Qwen2.5-Coder-7B-Instruct", 2, "hermes"),
    "q25c14": ("Qwen/Qwen2.5-Coder-14B-Instruct", 2, "hermes"),
    "q3c30": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", 4, "qwen3_coder"),
    "q25math": ("Qwen/Qwen2.5-7B-Instruct", 2, "hermes"),
}
PORT = 18181
BASE = f"http://127.0.0.1:{PORT}/v1"


def idle(tp):
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    print(raw, flush=True)
    free = {}
    for line in raw.splitlines():
        i, gpu, uid, mem, util = map(str.strip, line.split(","))
        if "A100" in gpu and int(mem) > 39000 and int(util) < 5:
            free[int(i)] = uid
    for ids in ([[2, 3], [6, 7], [4, 5], [0, 1]] if tp == 2 else [[4, 5, 6, 7], [0, 1, 2, 3]]):
        if set(ids) <= free.keys():
            return [free[i] for i in ids]
    return list(free.values())[:tp]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("logdir", type=Path)
    parser.add_argument("--chat-template", type=Path)
    args = parser.parse_args()
    folder = args.logdir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    model, tp, tool = MODELS[args.model]
    cache = HF / "hub" / ("models--" + model.replace("/", "--"))
    revision = (cache / "refs/main").read_text().strip()
    path = cache / "snapshots" / revision
    config = json.loads((path / "config.json").read_text())
    flags = [BIN, "serve", str(path), "--served-model-name", model, "--host", "127.0.0.1",
             "--port", str(PORT), "--tensor-parallel-size", str(tp), "--max-model-len", "65536",
             "--max-num-seqs", "16", "--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.88",
             "--enable-auto-tool-choice", "--tool-call-parser", tool]
    if args.chat_template:
        flags.extend(["--chat-template", str(args.chat_template.resolve(strict=True))])
    if config["max_position_embeddings"] < 65536:
        flags += ["--hf-overrides", json.dumps({"max_position_embeddings": 65536, "rope_parameters": {
            "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768,
            "rope_theta": config["rope_theta"]}})]
    while len(gpus := idle(tp)) != tp:
        if (folder / "STOP").exists():
            return
        time.sleep(60)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", PORT)) == 0:
            raise RuntimeError("Selected local port already occupied.")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus),
               HF_HOME=str(HF), HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               OMP_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="2", MAX_JOBS="4",
               XDG_CACHE_HOME="/data/vlm/jlk/vllm/.cache", PYTHONDONTWRITEBYTECODE="1")
    env.pop("DEEPSEEK_API_KEY", None)
    (folder / "server.json").write_text(json.dumps(dict(model=model, revision=revision, gpus=gpus,
                                     args=flags, started=time.time()), indent=2))
    with (folder / "server.log").open("x") as log:
        proc = subprocess.Popen(flags, env=env, stdout=log, stderr=subprocess.STDOUT)
        print("server", proc.pid, model, gpus, flush=True)
        try:
            while proc.poll() is None and not (folder / "STOP").exists():
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=240)
        if not (folder / "STOP").exists():
            print((folder / "server.log").read_text()[-2000:])
            sys.exit(proc.returncode or 1)


if __name__ == "__main__":
    main()
