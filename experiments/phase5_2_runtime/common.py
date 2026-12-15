from pathlib import Path
import csv, json, hashlib, sys, os
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT.parent; REPORTS=BASE/'report/Read2Score'; R=REPORTS/'12_14_runtime_audit'; D=ROOT/'data'; O=ROOT/'outputs'; ARCH=R/'archive'
def js(p):return json.loads(Path(p).read_bytes())
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def write(p,x):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in x for k in r)));w.writeheader();w.writerows(x)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def date(x):return datetime.fromisoformat(x.replace('Z','+00:00')) if x else None
def duration(a,b):
    if not a or not b:return None
    d=(date(b)-date(a)).total_seconds();return d if d>=0 else None
def inventory():
    result={}
    for p in [O,D,ROOT/'external',ROOT/'logs',ROOT/'experiments/math500_control/outputs',*[x for x in REPORTS.iterdir() if x!=R]]:
        for q in [p,*p.rglob('*')]:
            result[str(q.relative_to(BASE))]='link:'+os.readlink(q) if q.is_symlink() else 'dir' if q.is_dir() else digest(q)
    return result
if __name__=='__main__':
    manifest=R/'history-before.json';s=inventory()
    if sys.argv[1]=='before':
        with manifest.open('x') as f:json.dump(s,f,sort_keys=True)
    else:
        old=js(manifest);changes=[k for k in set(old)|set(s) if old.get(k)!=s.get(k)]
        p=R/'checks.json';audit=js(p) if p.exists() else {};audit.update(protected_entries=len(s),sha256_files=sum(len(v)==64 for v in s.values()),differences=sorted(changes),manifest_sha256=digest(manifest));dump(p,audit);assert not changes
    print('history',len(s))
