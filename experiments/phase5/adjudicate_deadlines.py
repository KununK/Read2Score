"""Seal a performed, clean read whose reserved final request repeatedly hit the specified deadline."""
import json
from pathlib import Path
from protocol import DATA, OUT, ROOT, atomic, sha

def exhausted(path):
    row = json.loads(path.read_bytes())
    calls = row['model_requests']
    if row.get('workspace_status') != [] or not row.get('repo_views') or len(calls) != 5:
        return False
    if any(call.get('http_status') != 200 for call in calls[:4]):
        return False
    final = calls[-1]
    attempts = final.get('attempts', [])
    return (final['index'] == 5 and not final['tools'] and len(attempts) == 7 and
            all(e.get('error') == 'ReadTimeout' and 'usage' not in e and
                e.get('max_tokens') == 32768 and e.get('seconds', 0) >= 359 for e in attempts))

def seal():
    for run in sorted(OUT.glob('p5-reader-*-clean150')):
        for original in run.glob('tasks/*/result.json'):
            if not exhausted(original):
                continue
            attempts = [d / 'tasks' / original.parent.name / 'result.json'
                        for d in sorted(OUT.glob(run.name.replace('p5-reader-', 'p5-repair-') + '-a[0-9][0-9]'))]
            saved = [original, *(p for p in attempts if p.exists())]
            if len(saved) < 4 or not all(exhausted(p) for p in saved):
                continue
            dest = DATA / 'reserved-final-timeouts' / run.name / (original.parent.name + '.json')
            dest.parent.mkdir(parents=True, exist_ok=True)
            certificate = dict(instance_id=original.parent.name, run=run.name, observed_final_integer=None,
                               effective_difficulty=0.0, request_timeout=360, full_trajectories=len(saved),
                               reserved_final_timeouts=7 * len(saved), evidence=[
                                   {'source': str(p.relative_to(ROOT)), 'sha256': sha(p.read_bytes())} for p in saved])
            if dest.exists():
                assert json.loads(dest.read_bytes()) == certificate
            else:
                atomic(dest, certificate)
            print(run.name, original.parent.name, certificate['reserved_final_timeouts'])
if __name__ == '__main__':
    seal()

