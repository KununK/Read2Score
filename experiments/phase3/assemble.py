"""Prefer byte-verified grading of the original solve over automatic reruns."""
from hashlib import sha256
import json

from pools import CONTROL, ROOT, controlled


if __name__ == '__main__':
    for agent, run in list(CONTROL.items()):
        if not run.startswith('p3-'):
            continue
        source = ROOT/'outputs'/run
        replay = source.with_name(run+'-original')
        verified = source.with_name(run+'-verified')
        if replay.is_dir():
            metadata = json.loads((verified/'summary.json').read_text())
            assert metadata['source_run']==run and metadata['scored']==100
            CONTROL[agent] = verified.name
        for folder in [source,replay]:
            for script in folder.glob('evaluation/*/run_evaluation_bytes.py'):
                diffs = list(script.parent.rglob('patch.diff'))
                assert diffs
                for diff in diffs:
                    result = json.loads((source/'tasks'/diff.parent.name/'result.json').read_text())
                    patch = result['generated_patch'].encode('utf-8','surrogateescape')
                    assert sha256(patch).digest()==sha256(diff.read_bytes()).digest()
                print(folder.name, len(diffs), 'matches')
    controlled()
