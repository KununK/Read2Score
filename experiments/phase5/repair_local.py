"""Reissue only lost local responses using the running ON service, with immutable attempt folders."""
import os
from pathlib import Path
import time
import json
import fcntl
from protocol import OUT,DATA,LOCAL
from receipts5 import accepted,missing
from swe import arm
def run():
    lock=(DATA/'local-on-repair.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hf=Path('/data/vlm/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B')
    rev=(hf/'refs/main').read_text().strip()
    os.environ['P5_TOKENIZER']=str(hf/'snapshots'/rev/'tokenizer.json')
    base=OUT/'p5-reader-qwen38-27b-think-clean150'
    while not (OUT/'p5-vllm-qwen38-27b-on/released.json').exists():
        prior=sorted(OUT.glob('p5-repair-qwen38-27b-think-clean150-a[0-9][0-9]'))
        candidates=[]
        for p in sorted(base.glob('tasks/*/result.json')):
            src,r=accepted(p);uid=p.parent.name
            tried=sum((d/'tasks'/uid/'result.json').exists() for d in prior)
            if missing(r,src.parent) and tried<3:candidates.append(uid)
        if candidates:
            # One extra worker on the already running local server. No new GPUs or paid API requests.
            arm(LOCAL,True,False,candidates,len(prior)+1)
        elif (base/'gates.json').exists():return
        else:time.sleep(30)
if __name__=='__main__':run()
