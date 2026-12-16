"""Immutable history and dashboard checksum verification for Phase 6.1."""
import json,hashlib,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
report=root.parent/'report/Read2Score/12_16_phase6_1'
manifest=report/'history_before.json'
def digest(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def snapshot():
    items={}
    for group in (root/'outputs',root/'data',report.parent):
        for sub in group.iterdir():
            if sub==report or sub==root/'data/phase6_1' or (group==root/'outputs' and sub.name.startswith('p61-')):continue
            for x in [sub,*sub.rglob('*')]:
                items[str(x.relative_to(root.parent))]='symlink:'+os.readlink(x) if x.is_symlink() else 'directory' if x.is_dir() else digest(x)
    return items
if __name__=='__main__':
    now=snapshot()
    if sys.argv[1]=='before':
        with manifest.open('x') as f:json.dump(now,f,sort_keys=True)
        print('baseline',len(now),sum(len(x)==64 for x in now.values()))
    else:
        old=json.loads(manifest.read_text())
        delta=[k for k in set(old)|set(now) if old.get(k)!=now.get(k)]
        check=report/'checks.json';d=json.loads(check.read_text()) if check.exists() else {}
        d.update(historical_files=sum(len(x)==64 for x in old.values()),protected_entries=len(old),view_files=sum('/view/' in k and len(v)==64 for k,v in old.items()),historical_diff=sorted(delta),view_diff=[k for k in delta if '/view/' in k],before_sha256=digest(manifest))
        check.write_text(json.dumps(d,indent=2,ensure_ascii=False))
        print('changes:',len(delta));assert not delta
