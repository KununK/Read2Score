"""Evaluate each pool as its final meter receipts arrive; independent processes use one BLAS thread."""
import os,sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor
from paths import ROOT,REPORT,CODE
from receipts import base_and_retries
OUT=ROOT/'outputs'
LAST={'BFCL800':['p45-read-bfcl-l1-initstate-think/finished.json','p45-read-bfcl-l0-think/finished.json'],
      'Terminal89':['p45-read-terminal-l2-env-think/finished.json','p45-read-terminal-l1-think/finished.json'],
      'Clean150':['p45-reader-qwen3-14b-nothink-clean150/p45-audit.json']}
def one(pool):
    while not all((OUT/p).is_file() for p in LAST[pool]):time.sleep(10)
    if pool=='BFCL800':
        l2=OUT/'p45-read-bfcl-l2-fullspec-think'
        while not (l2/'run.json').is_file():time.sleep(10)
        base_and_retries(l2,wait=True)
    subprocess.run([sys.executable,'-B',CODE/'study.py',pool],cwd=ROOT,check=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as ex:list(ex.map(one,LAST))
