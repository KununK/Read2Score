"""Finish transport-only retries after the original BF16 ON service releases its allocation."""
import argparse
import fcntl
import json
import time

from local_service import run
from protocol import DATA, LOCAL, OUT
from receipts5 import accepted, missing
from swe import arm

MODEL_TAG = 'qwen38-27b-think-clean150'
PRIMARY = OUT / ('p5-reader-' + MODEL_TAG)

def pending_ids():
    paths = sorted(PRIMARY.glob('tasks/*/result.json'))
    assert len(paths) == len(json.loads((PRIMARY / 'run.json').read_bytes())['ids']) == 150
    return [row['instance_id'] for src, row in map(accepted, paths) if missing(row, src.parent)]

def collect():
    for _ in range(3):
        ids = pending_ids()
        if not ids:
            return
        folders = list(OUT.glob('p5-repair-' + MODEL_TAG + '-a[0-9][0-9]'))
        arm(LOCAL, True, False, ids, len(folders) + 1)
    if ids := pending_ids():
        raise RuntimeError(f'Unresolved local transport for {len(ids)} items')

def monitor():
    release = OUT / 'p5-vllm-qwen38-27b-on' / 'released.json'
    while not release.exists():
        time.sleep(30)
    assert json.loads(release.read_bytes())['released']
    # The original one-worker repair may still be writing a failed transport receipt.
    with (DATA / 'local-on-repair.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ids = pending_ids()
        if ids:
            print('Dedicated recovery for', len(ids), 'missing transports', flush=True)
            run(True, recovery=True)
        else:
            print('All local responses accounted for; GPU service already released', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('requests', 'monitor'))
    (collect if parser.parse_args().action == 'requests' else monitor)()

