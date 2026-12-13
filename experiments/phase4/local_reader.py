"""Natural Qwen B2 with an independent final-line parser; close only our server in finally."""
import json,os,re,subprocess,sys,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PORT='http://127.0.0.1:18181/v1'
MODEL='Qwen/Qwen3-Coder-30B-A3B-Instruct'
def parse(s):
    s=(s or '').strip()
    number=r'(?:100|[1-9]?[0-9])'
    last=s.splitlines()[-1].strip() if s else ''
    return (int(s) if re.fullmatch(number,s) else None,int(last) if re.fullmatch(number,last) else None)
def main():
    os.chdir(ROOT)
    server=ROOT/'outputs/p4-qwen-server-direct'
    if any((ROOT/'outputs'/i).exists() for i in ['p4-qwen-server-direct','p4-reader-qwen30b-smoke3','p4-reader-qwen30b-clean150']): raise FileExistsError('Existing phase 4 run')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'); env.pop('DEEPSEEK_API_KEY',None)
    py=[sys.executable,'-B','-u']
    proc=subprocess.Popen([*py,'experiments/phase2/serve.py','q3c30',server],env=env)
    try:
        for _ in range(420):
            if proc.poll() is not None: raise RuntimeError('server stopped')
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(PORT+'/models',timeout=2) as f:
                    model=json.load(f)['data'][0]
                if model['id']==MODEL and model['max_model_len']==65536: break
            except OSError: pass
            time.sleep(3)
        else: raise TimeoutError('startup')
        for smoke in (True,False):
            out=ROOT/'outputs'/('p4-reader-qwen30b-smoke3' if smoke else 'p4-reader-qwen30b-clean150')
            cmd=[*py,'assessment.py','--tasks','data/'+('verified-first100.json' if smoke else 'verified-clean-heldout150.json'),'--output',out,'--model',MODEL,'--api-base',PORT,'--max-output-tokens','4096','--workers','6','--max-calls','5','--output-format','prob','--prompt','src/prompts/repo_prob.txt']
            subprocess.run(cmd+(['--limit','3'] if smoke else []),env=env,check=True)
            rows=[json.loads(s) for s in (out/'results.jsonl').read_text().splitlines()]
            audit=[]
            for r in rows:
                strict,norm=parse(r['raw_final_response'])
                valid=r['status'] in ('completed','invalid_output') and r['workspace_status']==[] and norm is not None
                audit.append(dict(instance_id=r['instance_id'],strict=strict,normalized=norm,valid=valid,forced=r['forced_final_call'],tool_mask=r['request_tools_enabled'],clean=r['workspace_status']==[],output_tokens=r['output_tokens']))
            with (out/'parse_audit.json').open('x') as f: json.dump(audit,f,indent=2)
            if smoke and not (len(rows)==3 and all(r['valid'] and r['clean'] for r in audit) and any(r['forced'] for r in audit) and all(r['tool_mask']==[True]*4+[False] for r in audit if r['forced'])): raise RuntimeError('Three-task gate failed')
            if not smoke and len(rows)!=150: raise RuntimeError('incomplete')
    finally:
        if server.exists(): (server/'STOP').touch()
        proc.wait(timeout=300)
        for i in range(40):
            snap=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            info=server/'server.json'
            if not info.exists() or all(int(l.split(',')[1])<100 for l in snap.splitlines() if l.split(',')[0] in json.loads(info.read_text())['gpus']): break
            time.sleep(3)
        else: raise RuntimeError('GPU release unconfirmed')
        print('GPU after shutdown',snap,flush=True)
        if server.exists(): (server/'released.txt').write_text(snap)
if __name__=='__main__': main()
