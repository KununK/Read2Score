from pathlib import Path
import sys, hashlib, json, os
root=Path(__file__).resolve().parents[2]
report=root.parent/'report/Read2Score'
dest=root/'data/phase4_5/protected.json'
def hashpath(p):
    if p.is_symlink(): return 'link:'+os.readlink(p)
    if p.is_dir(): return 'dir'
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def scan(roots):
    vals={}
    for r in roots:
        path=root.parent/r
        for p in [path,*(path.rglob('*') if path.is_dir() else [])]:
            vals[str(p.relative_to(root.parent))]=hashpath(p)
    return vals
if sys.argv[1]=='before':
    roots=[*sorted((root/'outputs').iterdir()),root/'data/verified-clean-heldout150.json',root/'data/phase4',root/'experiments/phase4',*[report/k for k in ['11_24','11_25','12_10','12_11_phase2','12_11_phase3','12_12_phase4','view/v1','view/v2']]]
    roots=[str(p.relative_to(root.parent)) for p in roots]
    hashes=scan(roots)
    with dest.open('x') as f: json.dump(dict(roots=roots,hashes=hashes),f,sort_keys=True)
    print(len(hashes))
else:
    if len(sys.argv)>2:
        dest=Path(sys.argv[2])
    d=json.loads(dest.read_text()); current=scan(d['roots'])
    bad=[k for k in current.keys()|d['hashes'].keys() if current.get(k)!=d['hashes'].get(k)]
    print(len(current),len(bad),bad[:10])
    if bad: sys.exit(1)
