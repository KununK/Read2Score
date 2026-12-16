"""Phase 6.1 reader coordinates, built only from label-free receipts.

Use --partial while independent official batches complete. The production
pass deliberately refuses incomplete reader arms. No model calls here.
"""
import argparse
import csv
import hashlib
import json
import os
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'data/phase6_1'
O = ROOT / 'outputs'
REPORTS = ROOT.parent / 'report/Read2Score'
REPORT = REPORTS / '12_16_phase6_1'
P5, P51, P6 = (REPORTS / s for s in ('12_12_phase5','12_13_phase5_1','12_15_phase6'))
CLEAN, TERM, GAIA, TAU, CORE = POOLS = ('Clean150','Terminal89','GAIA165','TAU-Airline50','CORE45')
U = dict(zip(POOLS,[150,89,165,50,45]))
DS, AST, LUN, ENS = CORE_READERS = ('DS','Astra','Luna','Ensemble')
MODELS = {AST:'gpt-6.3-astra', LUN:'gpt-6-luna'}
PLAN = {AST: POOLS, LUN: (CLEAN,GAIA)}
PHASE5 = ('DS-ON','DS-OFF','deepseek-v4-pro','Q14-OFF','Q14-ON','Q14-grounded',
          'Q30-OFF','Q38-27B-OFF','Q38-27B-ON','qwen3.8-flash','qwen4-35b-a3b','qwen4-max','glm-5.4',
          '3-family','3-flagship')
SEED = 20261211


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def js(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, recs, fields=()):
    recs = list(recs)
    temp = p.with_suffix(p.suffix+f'.{os.getpid()}.tmp')
    with temp.open('w',newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=fields or list(dict.fromkeys(k for r in recs for k in r)))
        w.writeheader()
        w.writerows(recs)
    temp.replace(p)


def joined(records, ids, field='id'):
    by_id = {str(r[field]):r for r in records}
    assert len(records)==len(by_id)==len(ids)==len(set(ids)) and set(ids)==set(by_id)
    return [by_id[i] for i in ids]


def truth(v):
    assert v in (True,False,'1','0','True','False')
    return v in (True,'1','True')


def rank(records):
    valid = sorted([r for r in records if r['valid']], key=lambda r: (-r['p'],r['output_tokens']))
    i = 0
    while i < len(valid):
        j = i+1
        while j<len(valid) and all(valid[j][f]==valid[i][f] for f in ('p','output_tokens')):
            j += 1
        h = (i+j)/(2*len(valid))
        for r in valid[i:j]:
            r.update(h=h,b=math.log(h/(1-h)))
        i = j
    for r in records:
        if not r['valid']:
            r.update(h=.5,b=0.)
    assert math.isclose(sum(r['h'] for r in records), len(records)*.5, abs_tol=1e-8)


def profile(pool, reader, ids, source, path):
    profiles = []
    for i,r in zip(ids,joined(source,ids)):
        valid = truth(r['valid'])
        historical_mix = reader in ('3-family','3-flagship')
        p = float(r['p']) if valid and not historical_mix else None
        if valid and not historical_mix:
            assert 0<=p<=1 and round(100*p)==round(100*p,8)
        tok = int(r['output_tokens']) if not historical_mix else None
        reason = int(r['reasoning_tokens']) if r.get('reasoning_tokens') not in ('',None) else None
        assert reason is None or 0<=reason<=tok
        profiles.append(dict(pool=pool,reader=reader,item_id=i,valid=int(valid),p=p,output_tokens=tok,
            module=r.get('own_module') or '',reasoning_tokens=reason,strict=int(truth(r.get('strict',False))),
            model=r.get('model') or ('deepseek-flash' if reader==DS else reader),
            input_sha256=r.get('input_sha256',''),sha256=r.get('file_sha',r.get('sha256','')),
            source=r.get('file_path') or (str(r['source']) if r.get('sha256') and r.get('source') else path),
            clean=r.get('clean',''),reasoning_final=r.get('reasoning_final',''),
            reasoning_locator=r.get('reasoning_locator',''),n_calls=r.get('n_calls',''),
            historical_input_verified=r.get('historical_input_verified',''),
            rejected=r.get('rejected_count',''),rejection_stage=r.get('rejection_stage',''),
            rejection_code=r.get('rejection_code','')))
    if reader in ('3-family','3-flagship'):
        for r,s in zip(profiles,joined(source,ids)):
            r.update(b=float(s['b']),h=float(expit(float(s['b']))))
    else:
        rank(profiles)
        if 'b' in source[0]:
            expected=[float(x['b']) for x in joined(source,ids)]
            assert np.allclose([r['b'] for r in profiles],expected,rtol=0,atol=1e-12), reader
    return profiles


def old_profiles():
    prior = rows(P5/'items.csv')
    harness = rows(P51/'items.csv')
    ans = {}
    for pool in POOLS:
        source = {}
        if pool==CLEAN:
            for tag, arm in [(DS,'Tree-File-2Call'),('DS-Bash','Minimal-Bash')]:
                source[tag] = ([r for r in harness if r['reader']==arm], P51/'items.csv')
            for tag in PHASE5:
                source[tag] = ([r for r in prior if r['pool']==pool and r['reader']==tag], P5/'items.csv')
        elif pool==TERM:
            path = ROOT/'data/phase5/p5-recover-terminal-l2-merged.json'
            raw = js(path)
            check = [r for r in prior if r['pool']==pool and r['reader']=='L2']
            source[DS]=([dict(s,b=t['b'],strict=t['strict'],file_path=s['source_path'],file_sha=s['source_sha256'])
                         for s,t in zip(joined(raw,[a['id'] for a in check]),check)],path)
        else:
            path = ROOT/'data/phase6/profile'/(pool+'-ratings.json')
            raw = js(path)
            check = rows(path.parent/(pool+'-frozen.csv'))
            source[DS]=([dict(s,b=t['b']) for s,t in zip(joined(raw,[a['item'] for a in check]),check)],path)
            assert all(s['input_sha256']==t['inputs_sha256'] for s,t in zip(source[DS][0],check))
        ids = [str(r['id']) for r in source[DS][0]]
        assert len(ids)==len(set(ids))==U[pool]
        ans[pool]={tag:profile(pool,tag,ids,raw,str(p.relative_to(ROOT.parent))) for tag,(raw,p) in source.items()}
    return ans


def openai_profiles(arms, partial):
    missing=[]
    for reader,pools in PLAN.items():
        for pool in pools:
            folder=O/f'p61-read-{reader.lower()}-{pool}'
            ids=[r['item_id'] for r in arms[pool][DS]]
            if not (folder/'complete.json').is_file():
                missing.append((pool,reader))
                continue
            assert js(folder/'complete.json')['total']==len(ids)
            assert js(O/f'p61-smoke3-{reader.lower()}-{pool}/complete.json')['gates']
            paths=[folder/'items'/(i+'.json') for i in ids]
            old=arms[pool][DS]
            raw=[]
            for i,path,hist in zip(ids,paths,old):
                r=js(path)
                assert str(r['id'])==i and r['model']==MODELS[reader]
                assert int(r['output_tokens'])>=0 and int(r['reasoning_tokens'])>=0
                assert sum(c['usage']['output_tokens'] for c in r['calls'])==r['output_tokens']
                assert sum(c['usage']['output_tokens_details']['reasoning_tokens'] for c in r['calls'])==r['reasoning_tokens']
                assert all(c['model'].startswith(MODELS[reader]) for c in r['calls'])
                rejected=r.get('rejected',[])
                if rejected:
                    assert not r['valid'] and r['p'] is None
                    assert all(e['status']==400 and e['code']=='invalid_prompt' for e in rejected)
                events=sorted(r['calls']+rejected,key=lambda e:e['start'])
                r['rejected_count']=len(rejected)
                r['rejection_stage']='|'.join(e['stage'] for e in rejected)
                r['rejection_code']='|'.join(e['code'] for e in rejected)
                if pool==CLEAN:
                    old_path=ROOT/hist['source']
                    assert sha(old_path)==hist['sha256']
                    baseline=js(old_path)
                    assert r['tree_sha256']==baseline['tree_sha256'] and r['clean']
                    assert events[0]['stage']=='locator' and events[0]['messages_sha256']==baseline['calls'][0]['messages_sha256']
                    assert 0<=len(r['files'])<=5
                    assert sum(f['chars'] for f in r['files'])<=48000 and all(f['chars']<=12000 for f in r['files'])
                    assert not r['valid'] or r['observed']>0
                else:
                    assert r['input_sha256']==hist['input_sha256']
                for stage in ('final','locator'):
                    costs=[c['reasoning_tokens'] for c in r['calls'] if c['stage']==stage]
                    if costs:r['reasoning_'+stage]=sum(costs)
                r.update(file_path=str(path.relative_to(ROOT)),file_sha=sha(path),historical_input_verified=True)
                raw.append(r)
            arms[pool][reader]=profile(pool,reader,ids,raw,'')
    if not partial:
        assert not missing, missing
    return missing


def mix(arms):
    for pool, profiles in arms.items():
        if AST not in profiles:
            continue
        members = (DS,'qwen4-max',AST) if pool==CLEAN else (DS,AST)
        merged=[]
        for parts in zip(*(profiles[k] for k in members)):
            assert len({r['item_id'] for r in parts})==1
            h=float(np.mean([r['h'] for r in parts]))
            ok=sum(r['valid'] for r in parts)
            merged.append(dict(pool=pool,reader=ENS,item_id=parts[0]['item_id'],valid=int(ok>0),
                               h=h,b=float(logit(h)),module=parts[0]['module'],model='Ensemble-3Continent',
                               source=' + '.join(members),contributors=ok))
        profiles[ENS]=merged


def main(partial=False):
    arms=old_profiles()
    missing=openai_profiles(arms,partial)
    mix(arms)
    flat=[r for profiles in arms.values() for name in CORE_READERS if name in profiles for r in profiles[name]]
    write(D/'family_profiles.csv',flat)
    expanded=[r for profiles in arms.values() for group in profiles.values() for r in group]
    write(D/'family_all.csv',expanded)
    direct=[r for r in flat if r['reader'] in MODELS]
    write(REPORT/'openai_reader_profiles.csv',direct,fields=list(flat[0]))
    if not partial:
        assert len(direct)==814 and len(flat)==1812 and len(arms[CLEAN])==20
    print('Reader items',len(flat),'OpenAI',len(direct),'pending',missing)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--partial', action='store_true')
    main(cli.parse_args().partial)
