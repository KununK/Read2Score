import argparse,sys,os,subprocess,time,signal,urllib.request,json,re,socket
from paths import ROOT,CODE,dump,lines
sys.path.insert(1,str(ROOT/'experiments/phase2'))
from serve import idle,HF,BIN
MODEL='Qwen/Qwen3-14B'
BASE='http://127.0.0.1:18185/v1'
GPU_QUERY=['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits']
def audit(folder):
    out=[]
    for row in lines(folder/'results.jsonl'):
        task=json.loads((folder/'tasks'/row['instance_id']/'result.json').read_text())
        token_counts=[]; thought=[]
        for call in task['model_requests']:
            detail=call.get('usage',{}).get('completion_tokens_details') or {}
            token_counts.append(detail.get('reasoning_tokens') or detail.get('p45_reasoning_retokenized',0));thought.append(detail.get('p45_nonempty',False))
        visible=re.sub(r'<think>.*?</think>','',row.get('raw_final_response') or '',flags=re.S).strip()
        values=[int(s.strip()) for s in visible.splitlines() if re.fullmatch(r'(?:100|[1-9]?[0-9])',s.strip())]
        valid=row['status'] in ('completed','invalid_output') and row['workspace_status']==[] and bool(values)
        out.append(dict(id=row['instance_id'],p=values[-1]/100 if valid else 0,valid=valid,strict=bool(re.fullmatch(r'(?:100|[1-9]?[0-9])',visible)),reasoning_tokens=sum(token_counts),nonempty_thinking=any(thought),output_tokens=row['output_tokens'],calls=row['model_calls'],mask=row['request_tools_enabled'],forced=row['forced_final_call'],clean=row['workspace_status']==[]))
    dump(folder/'p45-audit.json',out);return out
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['on'],default='on');parser.add_argument('--attempt',default='');a=parser.parse_args()
    tag='think' if a.mode=='on' else 'nothink'
    prefix='p45-reader-qwen3-14b-'+tag
    dest=ROOT/'outputs'
    service=dest/(prefix+'-service'+a.attempt);smoke=dest/(prefix+'-smoke3'+a.attempt);full=dest/(prefix+'-clean150')
    if any(p.exists() for p in (service,smoke,full,dest/'p45-reader-qwen3-14b-nothink-clean150',dest/'p45-reader-qwen3-14b-think-repogrounded-clean150')):raise FileExistsError('Existing run')
    cache=HF/'hub/models--Qwen--Qwen3-14B'; revision=(cache/'refs/main').read_text().strip();model=cache/'snapshots'/revision
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',18185))==0:raise RuntimeError('Port occupied')
    gpus=idle(4)
    if len(gpus)!=4:raise RuntimeError('Four idle A100s required for this configuration')
    service.mkdir();env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(gpus),HF_HOME=str(HF),HF_HUB_OFFLINE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME='/data/vlm/jlk/vllm/.cache',OMP_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2',P45_TOKENIZER=str(model/'tokenizer.json'),P45_ENDPOINT=BASE+'/chat/completions',P45_MODE=a.mode)
    env.pop('DEEPSEEK_API_KEY',None)
    flags=[BIN,'serve',str(model),'--served-model-name',MODEL,'--host','127.0.0.1','--port','18185','--tensor-parallel-size','4','--max-model-len','65536','--hf-overrides',json.dumps({'max_position_embeddings':65536,'rope_parameters':{'rope_type':'yarn','factor':2.,'original_max_position_embeddings':32768,'rope_theta':1000000}}),'--enable-auto-tool-choice','--tool-call-parser','hermes','--reasoning-parser','qwen3','--max-num-seqs','12','--gpu-memory-utilization','.88']
    dump(service/'service.json',dict(revision=revision,gpus=gpus,flags=flags,mode=a.mode,started=time.time()))
    with (service/'service.log').open('x') as log:
        proc=subprocess.Popen(flags,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(400):
                if proc.poll() is not None:raise RuntimeError('vLLM exited, inspect service.log')
                try:
                    with client.open(BASE+'/models',timeout=2) as r:
                        if json.load(r)['data'][0]['id']==MODEL:break
                except OSError:pass
                time.sleep(3)
            else:raise RuntimeError('vLLM startup timeout')
            def run_arm(folder, manifest, mode, prompt=None, limit=None):
                cmd=[ROOT/'.venv/bin/python','-B','-u',CODE/'qwen_assess.py','--model',MODEL,'--api-base',BASE,'--tasks',ROOT/'data'/manifest,'--output',folder,'--max-calls','5','--max-output-tokens','16384','--output-format','prob','--workers','6']
                if limit: cmd+=['--limit',str(limit)]
                if prompt: cmd+=['--prompt',CODE/prompt]
                subprocess.run(cmd,cwd=ROOT,env=env|{'P45_MODE':mode},stdout=log,stderr=subprocess.STDOUT,check=True)
                rows=audit(folder)
                if len(rows)!=(limit or 150): raise RuntimeError('Incomplete run')
                return rows
            rows=run_arm(smoke,'verified-first100.json','on','qwen_acceptance.txt',3)
            gates=dict(thought=all(r['nonempty_thinking'] for r in rows) and sum(r['output_tokens'] for r in rows)>=3000,
                       reserve=any(r['forced'] for r in rows) and all(r['calls']<=5 and (not r['forced'] or r['mask']==[True]*4+[False]) for r in rows),
                       parse=all(r['valid'] for r in rows),clean=all(r['clean'] for r in rows))
            dump(smoke/'gates.json',gates)
            if not all(gates.values()): raise RuntimeError(str(gates))
            on=run_arm(full,'verified-clean-heldout150.json','on')
            single=sum(r['calls']==1 for r in on)
            triggered=single>len(on)/2
            dump(service/'trigger.json',dict(single_call=single,total=len(on),triggered=triggered))
            if triggered:
                run_arm(dest/'p45-reader-qwen3-14b-think-repogrounded-clean150','verified-clean-heldout150.json','on','qwen_repogrounded.txt')
            run_arm(dest/'p45-reader-qwen3-14b-nothink-clean150','verified-clean-heldout150.json','off')
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM);proc.wait(timeout=240)
            for _ in range(50):
                snapshot=subprocess.check_output(GPU_QUERY,text=True)
                if all(int(s.split(',')[1])<100 for s in snapshot.splitlines() if s.split(',')[0] in gpus):break
                time.sleep(2)
            else:raise RuntimeError('Release unverified')
            dump(service/'released.json',dict(stopped=time.time(),snapshot=snapshot))
if __name__=='__main__':main()
