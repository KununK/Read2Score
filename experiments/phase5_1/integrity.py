import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/phase5'))
from protect_history import BASE, inventory
from protocol import atomic

OUT = ROOT / 'outputs'
REPORTS = BASE / 'report/Read2Score'
REPORT = REPORTS / '12_13_phase5_1'
AUDIT = OUT / 'p51-integrity'
SNAP = AUDIT / 'history-before.json'
NAMES = {'p51-integrity', 'p51-smoke3-minibash', 'p51-smoke3-treefile2call',
         'p51-audit-firstpass-minibash-smoke3', 'p51-audit-firstpass-minibash-clean150',
         'p51-reader-minibash-dsflash-clean150', 'p51-reader-treefile2call-dsflash-clean150'}

def roots():
    return sorted(str(p.relative_to(BASE)) for p in [*OUT.iterdir(), *REPORTS.iterdir(), ROOT / 'data/verified-clean-heldout150.json'])

def before():
    keys = roots()
    assert not any((OUT / n).exists() for n in NAMES) and not REPORT.exists()
    AUDIT.mkdir()
    atomic(SNAP, dict(roots=keys, files=inventory(keys)))

def after():
    prior = json.loads(SNAP.read_bytes())
    now = inventory(prior['roots'])
    orig = prior['files']
    changed = sorted(k for k in orig.keys() | now.keys() if orig.get(k) != now.get(k))
    allowed = {str((OUT/n).relative_to(BASE)) for n in NAMES} | {str(REPORT.relative_to(BASE))}
    changed += sorted(set(roots()) - set(prior['roots']) - allowed)
    out = dict(entries=len(orig), sha256_files=sum(len(v)==64 for v in orig.values()), differences=changed)
    atomic(REPORT / 'history-check.json', out)
    print('historical file check', {k:v for k,v in out.items() if k!='differences'},len(changed))
    assert not changed

if __name__=='__main__':
    {'before':before,'after':after}[sys.argv[1]]()

