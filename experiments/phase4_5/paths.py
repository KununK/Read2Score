from pathlib import Path
import json,csv,hashlib
ROOT=Path(__file__).resolve().parents[2]
CODE=ROOT/'experiments/phase4_5'
DATA=ROOT/'data/phase4_5'
P4=ROOT/'data/phase4'
REPORT=ROOT.parent/'report/Read2Score/12_12_phase4_5'
OLD=REPORT.parent/'12_12_phase4'
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def records(path):
    with path.open() as f:return list(csv.DictReader(f))
def csvout(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)
def digest(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def lines(path):return [json.loads(s) for s in path.read_text().splitlines() if s]
