"""Shared paths, stable encodings and receipt writers."""
from pathlib import Path
import csv,hashlib,json,os,time
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'data/phase6'
A=D/'profile'
O=ROOT/'outputs'
SRC=O/'p6-sources'
R=ROOT.parent/'report/Read2Score/12_15_phase6'
EXT=ROOT/'external'
def js(p):return json.loads(p.read_bytes())
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def encode(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def save(path,x):
    t=path.with_suffix(path.suffix+'.tmp')
    t.write_text(encode(x));t.replace(path)
def readcsv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rs,fields=None):
    rs=list(rs)
    with p.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in rs for k in r)));wr.writeheader();wr.writerows(rs)
def rev(name):
    import subprocess
    return subprocess.check_output(['git','-C',str(EXT/name),'rev-parse','HEAD'],text=True).strip()
