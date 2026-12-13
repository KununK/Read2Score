"""Own one four-GPU vLLM process for exactly one reader, with before/after GPU receipts."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from protocol import DATA,ROOT,LOCAL,OUT,atomic

HF=Path('/data/vlm/.cache/huggingface')
VLLM=Path('/data/vlm/jlk/vllm/.venv/bin/vllm')
def smi(query):
    return subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True).strip().splitlines()
def snapshot():
    return {'cards':smi('--query-gpu=index,uuid,name,memory.used,utilization.gpu'),
            'apps':smi('--query-compute-apps=gpu_uuid,pid,process_name,used_memory')}
def run(on, *, recovery=False):
    mode='on' if on else 'off'
    gpus=range(4) if on else range(4,8);port=18251 if on else 18252
    cache=HF/'hub/models--Qwen--Qwen3.8-27B'
    rev=(cache/'refs/main').read_text().strip();model=cache/'snapshots'/rev
    assert (model/'tokenizer.json').is_file()
    folder=OUT/('p5-vllm-qwen38-27b-'+mode)
    if recovery:
        assert on
        index=1+len(list(OUT.glob(folder.name+'-recovery-*')))
        folder=OUT/(folder.name+'-recovery-'+str(index).zfill(2))
    folder.mkdir(exist_ok=False)
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    before=snapshot(); selected=[]
    for row in before['cards']:
        idx,uuid,name,mem,util=map(str.strip,row.split(','))
        if int(idx) in gpus:
            assert 'A100' in name and int(mem)<100 and int(util)==0 and not any(r.startswith(uuid) for r in before['apps']),row
            selected.append(uuid)
    assert len(selected)==4
    args=[str(VLLM),'serve',str(model),'--served-model-name',LOCAL,'--host','127.0.0.1','--port',str(port),
          '--tensor-parallel-size','4','--max-model-len','65536','--gpu-memory-utilization','0.88',
          '--dtype','bfloat16','--enable-auto-tool-choice','--tool-call-parser','qwen3_coder','--reasoning-parser','qwen3']
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=','.join(selected),HF_HOME=str(HF),HF_HUB_OFFLINE='1',
             PYTHONDONTWRITEBYTECODE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',OMP_NUM_THREADS='1',
             TORCHINDUCTOR_COMPILE_THREADS='2',XDG_CACHE_HOME='/data/vlm/jlk/vllm/.cache',P5_TOKENIZER=str(model/'tokenizer.json'))
    for k in ('BAILIAN_TOKENPLAN_KEY','DASHSCOPE_WS_KEY','DEEPSEEK_API_KEY'):env.pop(k,None)
    atomic(folder/'service.json',dict(before=before,uuids=selected,revision=rev,command=args,started=time.time()))
    with (folder/'service.log').open('x') as logs:
        proc=subprocess.Popen(args,stdout=logs,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        def interrupted(*args):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,interrupted)
        try:
            client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(500):
                if proc.poll() is not None:raise RuntimeError(f'vLLM exit {proc.returncode}')
                try:
                    with client.open(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:
                        if json.load(f)['data'][0]['id']==LOCAL:break
                except OSError:pass
                time.sleep(3)
            else:raise TimeoutError('vLLM startup')
            script,operation=('local_followup.py','requests') if recovery else ('swe.py','local-'+mode)
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name(script)),operation],env=env,check=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM);proc.wait(120)
            for _ in range(60):
                after=snapshot()
                active=any(r.split(',')[0].strip() in selected for r in after['apps'])
                occupied=any(int(r.split(',')[3])>=100 for r in after['cards'] if r.split(',')[1].strip() in selected)
                if not active and not occupied:break
                time.sleep(2)
            atomic(folder/'released.json',dict(stopped=time.time(),released=not(active or occupied),after=after))
            assert not(active or occupied)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['on','off']);run(p.parse_args().mode=='on')
