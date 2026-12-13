"""Publish the final report after all owned runs finish and both services release their GPUs."""
from pathlib import Path
import os
import subprocess
import sys
import json
import time
from protocol import DATA,OUT,ROOT,REPORT,atomic
from receipts5 import accepted,missing
from evaluate_phase5 import NEW,KS
CODE=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/mpl-read2score-p5')
def command(script,*args):
    subprocess.run([sys.executable,'-B',str(CODE/script),*args],cwd=ROOT,env=env,check=True)
def quota_exit():
    # Only the fourth subscription model has the explicitly allowed credit exception.
    p=DATA/'deepseek-v4-pro-quota.json'
    return p.is_file() and json.loads(p.read_bytes()).get('confirmed_monthly_quota') is True
def ready():
    for name,tag in NEW.items():
        d=OUT/('p5-reader-'+tag+'-clean150')
        if name=='deepseek-v4-pro' and quota_exit():continue
        if not (d/'gates.json').exists():return False
        rows=list(d.glob('tasks/*/result.json'))
        if len(rows)!=150 or not all(not missing(r,p.parent) for p,r in map(accepted,rows)):return False
    for f in ('p5-recover-terminal-l1','p5-recover-terminal-l2','p5-recover-bfcl-l2','p5-read-bfcl-l2-cleanprompt'):
        path=OUT/f/'coverage.json'
        if not path.exists():return False
        c=json.loads(path.read_bytes())
        if c['expected']!=c['received']:return False
    return all((OUT/('p5-vllm-qwen38-27b-'+m)/'released.json').exists() for m in ('on','off'))
def main():
    while not ready():time.sleep(30)
    (DATA/'stop-refresh').touch()
    # Refresh only generates CPU tables. Avoid racing its last report write.
    for _ in range(100):
        live=subprocess.run(['pgrep','-f',r'python.*[/]phase5/refresh\.py'],capture_output=True)
        if live.returncode==1:break
        time.sleep(3)
    else:raise RuntimeError('Interim refresh did not exit')
    for pool in KS:command('evaluate_phase5.py',pool)
    command('grounding.py'); command('gpu_final.py'); command('protect_history.py','after')
    command('report.py');command('verify.py','--full')
    command('protect_history.py','after')
    for name in ('history-check','gpu-final','deliverable-check'):
        atomic(REPORT/(name+'.json'),json.loads((DATA/(name+'.json')).read_bytes()))
    print('Phase 5 delivery verified',flush=True)
if __name__=='__main__':main()
