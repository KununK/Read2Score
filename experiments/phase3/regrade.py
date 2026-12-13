"""Recover first-attempt labels after the official CLI failed to serialize non-UTF-8 diffs."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.swebench_grade import grade


def regrade(tag):
    src = ROOT/'outputs'/f'p3-{tag}-hermes-baseline100'
    replay = src.with_name(src.name+'-original')
    dest = src.with_name(src.name+'-verified')
    cfg = json.loads((src/'run.json').read_text())
    rows = [json.loads(s) for s in (src/'results.jsonl').read_text().splitlines()]
    assert len(rows)==100
    pending = [r['instance_id'] for r in rows if r['evaluation']['label'] is None]
    tasks = [t for t in json.loads((ROOT/'data/verified-first100.json').read_text()) if t['instance_id'] in pending]
    results = {uid:json.loads((src/'tasks'/uid/'result.json').read_text()) for uid in pending}
    assert tasks and len(tasks)==len(pending)
    for uid in pending:
        log = next((src/'evaluation').glob(f'*/logs/run_evaluation/*/*/{uid}/run_instance.log'))
        assert 'UnicodeEncodeError' in log.read_text(errors='replace')
    if not replay.exists():
        replay.mkdir()
        grade(tasks, results, replay, 4, model=cfg['model'])
    report_path, = replay.glob('evaluation/*/openhands-*.json')
    report = json.loads(report_path.read_text())
    assert set(pending) == set(report['completed_ids'])
    labels = {}
    hashes = {}
    for uid in pending:
        file, = (replay/'evaluation').glob(f'*/logs/run_evaluation/*/*/{uid}/patch.diff')
        raw = results[uid]['generated_patch'].encode('utf-8','surrogateescape')
        assert file.read_bytes() == raw
        hashes[uid] = sha256(raw).hexdigest()
        if uid in report['infra_failure_ids']:
            # Confirm that the advisory match came only from a removed comment.
            output = file.with_name('test_output.txt').read_bytes()
            hits = [line for line in output.splitlines()
                    if re.search(rb'Cannot allocate memory|OutOfMemoryError|^Killed$',line)]
            assert report['failure_reasons'][uid]=='out_of_memory'
            assert len(hits)==1 and hits[0].startswith(b'-') and b'#' in hits[0] and hits[0] in raw
            assert b"ModuleNotFoundError: No module named 'astropy'" in output
        passed = uid in report['resolved_ids']
        assert passed != (uid in report['unresolved_ids'])
        labels[uid] = dict(status='scored',label=int(passed),reason='resolved' if passed else 'unresolved',
                           advisory=report.get('failure_reasons',{}).get(uid))
    for r in rows:
        uid = r['instance_id']
        r['source_run'] = src.name
        if uid in labels:
            r['evaluation'] = labels[uid]
    print(labels,flush=True)
    assert all(r['evaluation']['label'] in (0,1) for r in rows)
    dest.mkdir()
    (dest/'run.json').write_bytes((src/'run.json').read_bytes())
    (dest/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary = dict(scored=len(rows),passed=sum(r['evaluation']['label'] for r in rows),
                   source_run=src.name, verified_patch_bytes_sha256=hashes)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary['passed'],flush=True)


if __name__ == '__main__':
    regrade(sys.argv[1])
