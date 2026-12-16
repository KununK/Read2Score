"""Produce Phase 6 HAL artifacts from verified receipts.

Offline: python3 -B experiments/phase6/hal_pipeline.py --available
Resume directly or via optional environment proxy:
HAL_USE_ENV_PROXY=1 python3 -B experiments/phase6/hal_pipeline.py --resume

A newly completed cohort requires fresh folds, predictions and runtime replay.
No scoring, evaluation model or paid service calls are made here.
"""
from hal_download import ROOT,SRC,BASE,REPO,REVISION,direct,metadata,quote
import argparse,subprocess,sys

def execute(name,*args):
    subprocess.run([sys.executable,'-B','-u',str(ROOT/'experiments/phase6'/('hal_'+name+'.py')),*args],cwd=ROOT,check=True)

def resume():
    _,_,tree=metadata()
    first=next((k for k in tree if k.startswith(('gaia_','taubench_','corebench_hard_')) and not (SRC/k).exists()),None)
    if first:
        try:
            with direct(BASE+'/datasets/'+REPO+'/resolve/'+REVISION+'/'+quote(first),headers={'Range':'bytes=0-15'},timeout=(5,12),stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206:raise ValueError('unavailable ranges')
        except Exception as err:
            raise SystemExit('Selected HF transport unavailable: '+type(err).__name__)
    # Preserve official published notices once downloaded. Do not replace a
    # historical snapshot with newer content in the middle of an audit.
    for name,slug in [('airline','taubench_airline'),('gaia','gaia'),('corebench_hard','corebench_hard')]:
        page=SRC/(name+'-official.html')
        if not page.exists():
            r=direct('https://hal.cs.princeton.edu/'+slug,timeout=30);r.raise_for_status()
            assert b'UPLOAD.zip' in r.content
            page.write_bytes(r.content)
    execute('resume','--skip-huge')
    execute('large')
    execute('collect')
    execute('prices')
    execute('rates_extra')
    execute('meter')

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--available',action='store_true')
    group.add_argument('--resume',action='store_true')
    opts=parser.parse_args()
    if opts.resume:resume()
    else:
        execute('collect')
        execute('meter')
    execute('task_metrics')
    execute('build',*(['--available'] if opts.available else []))
    execute('verify')
if __name__=='__main__':main()
