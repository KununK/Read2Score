"""Metered usage, protocol and environment audits, with no access to raw deliberations."""
import csv,json,re,shutil
from collections import Counter
from datetime import datetime
from paths import ROOT,DATA,P4,REPORT,OLD,records,lines,csvout,dump,digest
from study import OUT,ARMS,ORDER
from receipts import base_and_retries,available_rows
def usage_totals(us):
    inc=sum(u.get('prompt_tokens',0) for u in us)
    hit=sum(u.get('prompt_cache_hit_tokens',(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)) for u in us)
    out=sum(u.get('completion_tokens',0) for u in us)
    reasoning=sum((u.get('completion_tokens_details') or {}).get('reasoning_tokens',0) for u in us)
    return dict(input_tokens=inc,cached_tokens=hit,output_tokens=out,reported_reasoning_tokens=reasoning,fee_yuan=(inc-hit+.02*hit+4*out)/1e6)
def accounting():
    costs=[];timing=[];finals=[];windows=[]
    for d in sorted(OUT.glob('p45-*')):
        if (d/'service.json').is_file():
            spec=json.loads((d/'service.json').read_text())
            if (d/'released.json').is_file():
                end=json.loads((d/'released.json').read_text());secs=end['stopped']-spec['started']
                windows.append((spec['started'],end['stopped']))
                timing.append(dict(service=d.name,gpus=len(spec['gpus']),seconds=secs,gpu_hours=len(spec['gpus'])*secs/3600,
                                   revision=spec['revision'],released=end['snapshot']))
            continue
        if not (d/'results.jsonl').is_file():continue
        rows=lines(d/'results.jsonl');run=json.loads((d/'run.json').read_text())
        if (d/'items').exists():
            rows=[json.loads(f.read_text()) for f in (d/'items').glob('*.json')]
            us=[a['usage'] for r in rows for a in r['attempts'] if 'usage' in a];m=usage_totals(us)
            receipt=[a for r in rows for a in r['attempts'] if 'http' in a]
            missing_response=sum(not r.get('finish') for r in rows)
            finishfile=d/'finished.json'
            end=json.loads(finishfile.read_text())['time'] if finishfile.is_file() else max(f.stat().st_mtime for f in (d/'items').glob('*.json'))
            windows.append((run['started'],end))
            costs.append(dict(run=d.name,scope='new',backend='API',n=len(rows),http_requests=len(receipt),
                              success_http=sum(a['http']==200 for a in receipt),attempt_coverage='persisted only; run aborted' if not finishfile.is_file() else 'all persisted rows',valid=sum(r['valid'] for r in rows),
                              truncated=sum(r.get('finish')=='length' for r in rows),missing_response=missing_response,**m,
                              wall_seconds=end-run['started'],item_seconds=sum(r['seconds'] for r in rows)))
        else:
            totals=json.loads((d/'summary.json').read_text());engine='GPU' if 'qwen' in d.name else 'API'
            rs=[json.loads((d/'tasks'/r['instance_id']/'result.json').read_text()) for r in rows]
            requests=[c for r in rs for c in r['model_requests']];us=[v['usage'] for v in requests if v.get('usage')]
            m=usage_totals(us)
            if engine=='GPU':m['fee_yuan']=None
            a=d/'p45-audit.json';valid=sum(x['valid'] for x in json.loads(a.read_text())) if a.exists() else sum(r['reason']=='prediction' or (r['status']=='completed' and r['workspace_status']==[]) for r in rows)
            costs.append(dict(run=d.name,scope='pilot' if 'smoke' in d.name else 'new',backend=engine,n=len(rows),
                              http_requests=len(requests),success_http=sum(c.get('http_status')==200 for c in requests),
                              valid=valid,truncated=sum(c.get('finish_reason')=='length' for c in requests),**m,
                              wall_seconds=totals['elapsed_seconds'],item_seconds=sum(r['elapsed_seconds'] for r in rows)))
            if (d/'gates.json').exists():
                for r in json.loads(a.read_text()):
                    finals.append(dict(run=d.name,**{k:r[k] for k in ('id','p','valid','calls','reasoning_tokens','output_tokens','strict','forced','clean')},mask=json.dumps(r['mask'])))
    for r in records(OLD/'costs.csv'):
        if (r['scope']=='effective' and r['run'] in ('p4-read-bfcl-official','p4-read-terminal')) or r['run']=='p4-reader-qwen30b-clean150':
            costs.append(dict(run=r['run'],scope='reused',backend='API' if r['cost_yuan'] else 'GPU',n=r['tasks'],http_requests=r['calls'],input_tokens=r['input'],
                              cached_tokens=r['cached'],output_tokens=r['output'],fee_yuan=r['cost_yuan'],wall_seconds=r['wall_seconds'],item_seconds=r['task_seconds'],valid=r['valid']))
    rows={r['instance_id']:r for r in lines(ROOT/'data/read2profile-verified500.jsonl')};clean=[rows[i] for i in ORDER['CleanReader']]
    costs.append(dict(run='DeepSeek ON historical Clean150 fraction',scope='reused',backend='API',n=150,http_requests=sum(r['model_calls'] for r in clean),
                      input_tokens=sum(r['input_tokens'] for r in clean),cached_tokens=sum(r['cached_tokens'] for r in clean),output_tokens=sum(r['output_tokens'] for r in clean),
                      reported_reasoning_tokens=sum(r['reasoning_tokens'] for r in clean),fee_yuan=sum(r['cost_yuan'] for r in clean),item_seconds=sum(r['seconds'] for r in clean),
                      valid=sum(r['valid'] for r in clean)))
    dump(REPORT/'run_window.json',dict(first_start=min(w[0] for w in windows),last_end=max(w[1] for w in windows),elapsed_seconds=max(w[1] for w in windows)-min(w[0] for w in windows),coverage='instrumented public readers and local GPU service including smoke'))
    csvout(REPORT/'costs.csv',costs);csvout(REPORT/'gpu_services.csv',timing);csvout(REPORT/'smoke.csv',finals)

def integrity():
    result={}; hashes=[]
    for bench,pool in [('bfcl','BFCL800'),('terminal','Terminal89')]:
        manifest=P4/(bench+'-input.json')
        old=json.loads((OUT/ARMS[pool]['L0']/'run.json').read_text())
        assert digest(manifest.read_bytes())==old['input_sha256']
        base_map={r['id']:r for r in json.loads(manifest.read_text())}
        srcpaths={'L2':DATA/('terminal-env.json' if bench=='terminal' else 'bfcl-full.json')}
        if bench=='bfcl':srcpaths['L1']=DATA/'bfcl-init.json'
        sources={arm:{r['id']:r['packet'] for r in json.loads(file.read_text())} for arm,file in srcpaths.items()}
        for arm,run in ARMS[pool].items():
            path=OUT/run;settings=json.loads((path/'run.json').read_text())
            assert settings['system']==old['system']
            rows=lines(path/'results.jsonl') if arm=='L0' else list(available_rows(path).values());assert len(rows)==len({r['id'] for r in rows})
            if (bench,arm)!=('bfcl','L2'):assert len(rows)==len(base_map)
            for r in rows:
                uid=r['id'];raw=base_map[uid];base={'initial_user_request':raw['text']}
                if bench=='bfcl':base['initial_tool_schemas']=raw['schemas']
                packet=sources[arm][uid] if arm in sources else base
                assert all(packet[k]==v for k,v in base.items())
                if bench=='bfcl' and arm=='L2':assert all(packet[k]==v for k,v in sources['L1'][uid].items())
                h=digest(json.dumps(packet,ensure_ascii=False))
                assert r.get('input_sha256',h)==h
                hashes.append(dict(pool=pool,arm=arm,id=uid,message_sha256=h,system_sha256=digest(old['system']),
                                   fields=','.join(packet),receipt='historical reconstruction' if arm=='L0' else 'run receipt'))
            result[pool+' '+arm]=len(rows)
    env=records(REPORT/'terminal_env_audit.csv');result['terminal_file_decisions']=dict(Counter(r['decision'] for r in env))
    assert all('/environment/' in r['path'] for r in env)
    assert not any(r['decision']=='copied text' and r['path'].split('/')[-1] in ('test.sh','test_outputs.py') for r in env)
    for name in ('bfcl_fields_audit.csv','family_metadata.json','bfcl_l2_coverage.json'):
        shutil.copyfile(DATA/name,REPORT/name)
    csvout(REPORT/'packet_hashes.csv',hashes);dump(REPORT/'input_checks.json',result)

if __name__=='__main__':accounting();integrity()
