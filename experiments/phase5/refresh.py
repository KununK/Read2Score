"""Publish a labeled interim snapshot only when additional complete reader arms become available."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from protocol import ROOT,DATA,OUT
from receipts5 import accepted,missing
from evaluate_phase5 import NEW
CODE=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/mpl-read2score-p5')
def run(script,*args):
    subprocess.run([sys.executable,'-B',str(CODE/script),*args],cwd=ROOT,env=env,check=True)
def markers():
    complete=[]
    for a,v in NEW.items():
        d=OUT/('p5-reader-'+v+'-clean150')
        if not (d/'gates.json').exists():continue
        rs=list(d.glob('tasks/*/result.json'))
        if len(rs)==150 and all(not missing(r,p.parent) for p,r in map(accepted,rs)):complete.append(a)
    return sorted(complete)
def main():
    before=None;last_bf=None
    while not (DATA/'stop-refresh').exists():
        swe=markers()
        newbf=(DATA/'p5-read-bfcl-l2-cleanprompt-merged.json').is_file()
        if swe!=before or newbf!=last_bf:
            if swe!=before:run('evaluate_phase5.py','Clean150','--partial')
            if newbf!=last_bf:run('evaluate_phase5.py','BFCL800','--partial')
            run('report.py','--partial')
            before,last_bf=swe,newbf
            print('report refresh',swe,newbf,flush=True)
        if len(swe)==len(NEW) and newbf:return
        time.sleep(30)
if __name__=='__main__':main()
