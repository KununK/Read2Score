from analysis import *
from collections import Counter
from hashlib import sha256
from datetime import datetime
import shlex, tomllib, shutil
def run():
    costs=[]
    for name in ['p4-read-bfcl','p4-read-bfcl-official','p4-read-terminal']:
        folder=ROOT/'outputs'/name;rows=jsonl(folder/'results.jsonl');config=json.loads((folder/'run.json').read_text())
        for scope,rs in [('effective',rows),('new',[r for r in rows if not r.get('reused')])]:
            usages=[u for r in rs for u in [*[o['usage'] for o in r['attempts'] if o.get('usage')],r.get('usage',{})]];hit=sum(u.get('prompt_cache_hit_tokens',0) for u in usages);inp=sum(u.get('prompt_tokens',0) for u in usages);out=sum(u.get('completion_tokens',0) for u in usages)
            costs.append(dict(run=name,scope=scope,tasks=len(rs),calls=sum('http' in v for r in rs for v in r['attempts']),input=inp,cached=hit,output=out,cost_yuan=(.02*hit+inp-hit+4*out)/1e6,task_seconds=sum(r['seconds'] for r in rs),wall_seconds=float((folder/'finished').read_text())-config['started'],valid=sum(r['valid'] for r in rs)))
    for name in ['p4-reader-qwen30b-smoke3','p4-reader-qwen30b-clean150']:
        p=ROOT/'outputs'/name
        if not (p/'summary.json').exists():continue
        rs=jsonl(p/'results.jsonl');summary=json.loads((p/'summary.json').read_text());audit=json.loads((p/'parse_audit.json').read_text())
        costs.append(dict(run=name,scope='local',tasks=len(rs),calls=sum(r['model_calls'] for r in rs),input=sum(r['input_tokens'] for r in rs),cached='',output=sum(r['output_tokens'] for r in rs),cost_yuan='',task_seconds=sum(r['elapsed_seconds'] for r in rs),wall_seconds=summary['elapsed_seconds'],valid=sum(r['valid'] for r in audit)))
    dump('costs.csv',costs)
    bf=json.loads((D/'bfcl-input.json').read_text());same=Counter(json.dumps([r['text'],r['schemas']],sort_keys=True) for r in bf)
    out=dict(bf_unique_initial=len(same),bf_max_identical=max(same.values()),bf_duplicate_items=sum(n for n in same.values() if n>1))
    env=[tomllib.loads(f.read_text()) for f in (D/'sources/terminal-bench-2').glob('*/task.toml')];times=[r['agent']['timeout_sec'] for r in env];out.update(terminal_hours_cap=sum(times)/3600,terminal_seconds=[min(times),float(np.median(times)),max(times)],terminal_task_env_keys=sorted(set().union(*(r['environment'].keys() for r in env))),bfcl_cli=shutil.which('bfcl'),harbor_cli=shutil.which('harbor'))
    # Preserve raw trials, exclusions and timing for independent inspection.
    sol=[];base=D/'sources/terminal-results'
    for f in base.glob('submissions/terminal-bench/2.0/*/*/result.json'):
        j=json.loads(f.read_text())
        if not j.get('started_at') or not j.get('finished_at'):continue
        try:s=(datetime.fromisoformat(j['finished_at'])-datetime.fromisoformat(j['started_at'])).total_seconds()
        except (ValueError,TypeError):continue
        if s>0:sol.append(s/3600)
    out['terminal_archived_job_hours']=dict(n=len(sol),median=float(np.median(sol)),q25=float(np.quantile(sol,.25)),q75=float(np.quantile(sol,.75)))
    for name in ['bfcl','terminal']:
        rows=jsonl(ROOT/'outputs'/('p4-read-bfcl-official' if name=='bfcl' else 'p4-read-terminal')/'results.jsonl'); counts=Counter(r['p'] for r in rows);mode,n=counts.most_common(1)[0];out[name+'_reader']=dict(n=len(rows),unique_p=len(counts),modal_p=mode,modal_n=n)
    path=ROOT/'outputs/p4-reader-qwen30b-clean150'
    if (path/'parse_audit.json').exists():
        eventrows=[];weird=[];cmds=Counter()
        from shlex import shlex
        for f in sorted((path/'tasks').glob('*/container.log')):
            for line in f.open(errors='replace'):
                if not line.startswith('READ2SCORE_ACTION '):continue
                a=json.loads(line.split(' ',1)[1]);op=a['tool'];cmd=a.get('command','');why=[]
                if op=='file_editor' and cmd!='view':why.append('edit')
                if op=='file_editor' and a.get('path','')!='/testbed' and not a.get('path','').startswith('/testbed/'):why.append('outside path')
                if op=='terminal':
                    scanner=shlex(cmd,posix=True,punctuation_chars=';&|<>');scanner.whitespace_split=True
                    try:tokens=list(scanner)
                    except ValueError:tokens=[];why.append('unparsed')
                    start=True
                    for token in tokens:
                        if token in ('&&','||',';','|','&'):start=True;continue
                        if start:
                            cmds[token]+=1
                            if token not in ('cd','ls','grep','rg','find','head','tail','cat','sed','pwd','sort','nl','wc','tree','awk','git'):why.append('inspect '+token)
                        start=False
                    if re.search(r'\b(?:curl|wget|pytest|python3?)\s+-|/root/\.cache|git\s+(?:fsck|cat-file)|-exec\s|(^|\s)>(?![&])|\$\(',cmd):why.append('inspect arguments')
                review=';'.join(why)
                # Manual audit found xargs grep, find -exec grep and echo diagnostics. Keep flags and dispositions.
                wrappers=re.findall(r'(?:xargs|-exec)\s+(\S+)',cmd)
                if not why: disposition='unflagged'
                elif op=='terminal' and wrappers and all(t=='grep' for t in wrappers) and not re.search(r'(?<!2)>|(?:^|[;&|])\s*(?:sh|bash|python|pytest|curl|wget)\b',cmd): disposition='reviewed read-only search'
                else:disposition='needs review'
                eventrows.append(dict(instance_id=f.parent.name,tool=op,command=cmd,path=a.get('path',''),review=review,disposition=disposition))
        dump('qwen_action_audit.csv',eventrows);out['qwen_ops']=dict(cmds);out['action_checks']=dict(actions=len(eventrows),flagged=sum(bool(r['review']) for r in eventrows),unresolved=sum(r['disposition']=='needs review' for r in eventrows))
        rr=jsonl(path/'results.jsonl');out['qwen_status']=dict(Counter(r['status'] for r in rr));out['qwen_clean']=sum(r['workspace_status']==[] for r in rr);out['qwen_forced']=sum(r['forced_final_call'] for r in rr)
        out['qwen_budget_ok']=all(len(r['request_tools_enabled'])==r['model_calls']<=5 and (not r['forced_final_call'] or r['request_tools_enabled']==[True]*4+[False]) for r in rr)
    (R/'evidence.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
