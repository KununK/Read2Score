"""Verify all owned allocations and distinguish free-at-release from later shared-host activity."""
import json
import os
from pathlib import Path
import time

from local_service import snapshot
from protocol import DATA, OUT, ROOT, atomic, sha

def idle(status):
    return len(status['cards']) == 8 and not status['apps'] and all(
        int(card.split(',')[3]) < 100 for card in status['cards'])

def process_start(pid, boot):
    proc = Path('/proc') / str(pid) / 'stat'
    try:
        fields = proc.read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return None
    return boot + int(fields[19]) / os.sysconf('SC_CLK_TCK')

def check():
    allocated = [d for d in OUT.glob('p5-vllm-qwen38-27b-*') if (d / 'service.json').is_file()]
    for _ in range(120):
        if all((d / 'released.json').is_file() for d in allocated):
            break
        time.sleep(5)
    releases = [(d / 'released.json', json.loads((d / 'released.json').read_bytes()))
                for d in allocated if (d / 'released.json').is_file()]
    assert len(releases) == len(allocated) >= 2
    source, last = max(releases, key=lambda item: item[1]['stopped'])
    current = snapshot()
    boot = next(int(s.split()[1]) for s in Path('/proc/stat').read_text().splitlines() if s.startswith('btime '))
    current_jobs = []
    for row in current['apps']:
        pid = int(row.split(',')[1].strip())
        start = process_start(pid, boot)
        current_jobs.append(dict(pid=pid, started=start, seconds_after_last_release=
                                 start - last['stopped'] if start is not None else None))
    # A process born after a verified host-wide idle snapshot cannot be left over from that allocation.
    provenance = all(j['started'] is None or j['started'] > last['stopped'] for j in current_jobs)
    owned_released = all(r['released'] for p, r in releases) and idle(last['after']) and provenance
    current.update(epoch=time.time(), services=len(releases), released=owned_released, host_idle_now=idle(current),
                   last_phase5_release_epoch=last['stopped'], last_phase5_release_snapshot=last['after'],
                   last_release_path=str(source.relative_to(ROOT)), last_release_sha256=sha(source.read_bytes()),
                   current_processes=current_jobs)
    atomic(DATA / 'gpu-final.json', current)
    print('owned allocations', len(releases), 'idle at last release', idle(last['after']),
          'current jobs', len(current_jobs), 'all owned released', owned_released, flush=True)
    if not owned_released:
        raise SystemExit(1)

if __name__ == '__main__':
    check()

