"""Archive source versions and digests without duplicating benchmark content or model credentials."""
import json
from paths import ROOT,CODE,DATA,P4,REPORT,OLD,csvout,dump,digest
def main():
    inputs=[P4/'item-order.json',OLD/'folds.csv',ROOT/'data/phase3/public.csv',ROOT/'data/read2profile-verified500.jsonl',
            ROOT/'data/verified-clean-heldout150.json',ROOT/'src/prompts/repo_prob.txt',P4/'bfcl-matrix.csv',P4/'terminal-matrix.csv',
            P4/'terminal-input.json',P4/'bfcl-input.json',DATA/'terminal-env.json',DATA/'bfcl-init.json',DATA/'bfcl-full.json',DATA/'protected.json']
    code=sorted(CODE.glob('*.py'))+sorted(CODE.glob('*.txt'))
    for path in [ROOT/'experiments/phase4/analysis.py',ROOT/'experiments/phase4/universal_profile.py',*[ROOT/'experiments/phase3'/(n+'.py') for n in ('evaluate','methods','history','profiles','metrics')]]:code.append(path)
    rows=[dict(role=role,path=str(p.relative_to(ROOT.parent)),bytes=p.stat().st_size,sha256=digest(p.read_bytes())) for role,allp in [('input',inputs),('code',code)] for p in allp]
    csvout(REPORT/'source_inventory.csv',rows)
    dump(REPORT/'upstream_versions.json',{p.stem:p.read_text().strip() for p in P4.glob('*.rev')})
if __name__=='__main__':main()
