"""Fetch pinned official result summaries and submission documentation only."""
import concurrent.futures as cf
from hashlib import sha256
import json
from pathlib import Path
import threading
import time
import requests

ROOT = Path(__file__).resolve().parents[2] / 'external/swebench-experiments'
THREAD = threading.local()
FILES = ['results/results.json', 'metadata.yaml', 'README.md']


def fetch(entry):
    name, path = entry
    dest = ROOT / 'evaluation/verified' / name / path
    if not dest.exists():
        if not hasattr(THREAD, 'client'):
            THREAD.client = requests.Session()
        url = f'https://raw.githubusercontent.com/SWE-bench/experiments/{commit}/evaluation/verified/{name}/{path}'
        for i in range(5):
            try:
                r = THREAD.client.get(url, timeout=(15,30))
                if r.status_code == 404:
                    return name, path, 'absent'
                r.raise_for_status()
                if path.endswith('.json'):
                    assert isinstance(r.json(), dict)
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open('xb') as f:
                    f.write(r.content)
                break
            except (ValueError, requests.RequestException, AssertionError):
                time.sleep(1 + i * 2)
        else:
            return name, path, 'retry'
    return name, path, sha256(dest.read_bytes()).hexdigest()


if __name__ == '__main__':
    commit = (ROOT / 'commit').read_text().strip()
    entries = json.loads((ROOT / 'verified-index.json').read_text())
    jobs = [(e['name'], p) for p in FILES for e in entries if e['type']=='dir']
    result = {}
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for future in cf.as_completed([pool.submit(fetch, job) for job in jobs]):
            name, path, digest = future.result()
            result[name + '/' + path] = digest
            if len(result) % 25 == 0 or len(digest) != 64:
                print(len(result), name, path, digest[:8])
    if 'retry' in result.values():
        raise SystemExit('Network gaps. Repeat to fetch missing files.')
    with (ROOT / 'download.json').open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
