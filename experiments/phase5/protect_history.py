"""Inventory the exact historical roots before any runs, including directories and links."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
REPORT = BASE / 'report/Read2Score'
MANIFEST = ROOT / 'data/phase5/history-before.json'

def inventory(roots):
    rows = {}
    for key in roots:
        root = BASE / key
        for p in [root, *root.rglob('*')] if root.is_dir() else [root]:
            key = str(p.relative_to(BASE))
            if p.is_symlink():
                rows[key] = 'link:' + os.readlink(p)
            elif p.is_dir():
                rows[key] = 'directory'
            elif p.is_file():
                with p.open('rb') as stream:
                    rows[key] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return rows

if __name__ == '__main__':
    if sys.argv[1] == 'before':
        roots = sorted(str(p.relative_to(BASE)) for p in [*(ROOT/'outputs').iterdir(), *REPORT.iterdir(), ROOT/'data/verified-clean-heldout150.json'])
        rows = inventory(roots)
        with MANIFEST.open('x') as f:
            json.dump(dict(roots=roots, files=rows), f, sort_keys=True)
        print('snapshot entries', len(rows))
    else:
        prior = json.loads(MANIFEST.read_text())
        after = inventory(prior['roots'])
        before = prior['files']
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        roots=set(prior['roots'])
        unexpected=[str(p.relative_to(BASE)) for p in (ROOT/'outputs').iterdir()
                    if str(p.relative_to(BASE)) not in roots and not p.name.startswith('p5-')]
        unexpected += [str(p.relative_to(BASE)) for p in REPORT.iterdir()
                       if str(p.relative_to(BASE)) not in roots and p.name!='12_12_phase5']
        changed=sorted(set(changed+unexpected))
        result = dict(checked=len(after), files=sum(len(v)==64 for v in after.values()), differences=changed)
        (ROOT/'data/phase5/history-check.json').write_text(json.dumps(result,indent=2))
        print('checked',len(after),'differences',len(changed))
        sys.exit(bool(changed))
