"""Recompute published point estimates, check sample budgets and original-file metadata."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.stats import kendalltau, spearmanr
from scipy.special import expit

from evaluate import DATA, FROZEN, REPORT, ROOT, PROFILE, digest, hashes, load, matrix, features, write_json


def verify_history(path):
    original = json.loads(path.read_text())
    for name, expected in original.items():
        st = (ROOT/name).lstat()
        if expected != [st.st_size,st.st_mtime_ns]:
            raise RuntimeError(name)
    return len(original)


def verify():
    data = json.loads((REPORT/'study.json').read_text())
    assert data['lock']==json.loads(FROZEN.read_text()) and data['lock']['sha256']==hashes()
    for file,checksum in data['matrices'].items():
        assert digest(DATA/file)==checksum
    root = ROOT/'external/swebench-experiments'
    manifest = json.loads((root/'download.json').read_text())
    for name,checksum in manifest.items():
        if checksum!='absent':
            assert digest(root/'evaluation/verified'/name)==checksum
    profile = [json.loads(s) for s in PROFILE.read_text().splitlines()]
    ids = [r['instance_id'] for r in profile]
    assert len(set(ids))==500 and len({r['repo'] for r in profile})==12
    assert len(load('public'))==67 and len(load('strict'))==30 and len(load('controlled'))==7
    assert len(set(r['agent'] for r in load('public')) & set(data['lock']['agents']))==0
    assert not (set(data['drift_training'])&set(r['agent'] for r in load('controlled')))
    assert all(r['clean']==1 for r in profile)
    assert all(len(list(k for k in r if k!='agent'))==500 for r in load('public'))
    assert all(r['method'] not in ('Uniform','Repo','Mid-raw','Mid-linear','Read-stratified')
               or r['mae_n']==1000 for r in data['metrics'])
    by_key = {}
    for row in data['predictions']:
        key = (row['pool'],row['k'],row['method'])
        by_key.setdefault(key,{})[row['agent']]=row
    for r in data['metrics']:
        pool = 'Controlled100' if r['pool']=='Drift6' else r['pool']
        q = by_key[pool,r['k'],r['method']]
        if r['pool']=='Drift6':
            q = {a:x for a,x in q.items() if a!='DS-Flash-H150'}
        assert len(q)==r['n_agents']
        assert abs(np.mean([x['expected_ae_pp'] for x in q.values()])-r['mae'])<1e-8
        if r['type']=='exact':
            p = np.array([x['estimate_mean'] for x in q.values()]).round(12)
            t = np.array([x['actual'] for x in q.values()]).round(12)
            assert abs(np.sqrt(np.mean((100*(p-t))**2))-r['rmse'])<1e-8
            for key,fun in [('tau',kendalltau),('rho',spearmanr)]:
                if r[key] is not None:
                    assert abs(fun(t,p).statistic-r[key])<1e-8
    valid = {r['instance_id'] for r in profile if r['valid']}
    maps = {}
    shared = {}
    for r in data['routes']:
        tag,k = r['pool'],r['k']
        chosen = r['shared']+r['routed']
        assert len(chosen)==len(set(chosen))==k and set(chosen)<=valid
        assert len(r['shared'])==int(np.ceil(.75*k))
        assert len(set(r['issue']))==len(set(r['static']))==k
        assert shared.setdefault((tag,k),r['shared'])==r['shared']
        if tag.endswith('150'):
            # Membership was locked at evaluation. Do not reopen that manifest.
            continue
        if tag not in maps:
            pool_ids = ids[:100] if tag=='Controlled100' else ids[100:] if tag.endswith('400') else ids
            name = 'controlled' if tag=='Controlled100' else 'strict' if tag.startswith('Strict') else 'public'
            agents,y=matrix(name,pool_ids)
            maps[tag]=(pool_ids,dict(zip(agents,y)),np.array([v['b'] for v in features(pool_ids)]))
        pool_ids,outcomes,b=maps[tag]
        cols = [pool_ids.index(x) for x in chosen]
        t = outcomes[r['agent']]
        assert t[cols].sum()==r['hits']
        pred = expit(r['theta']-.5*b)
        assert abs(np.sum(t[cols]-pred[cols])-.25*r['theta'])<1e-8
        stored = by_key[tag,k,'Read-MoE-CAT'][r['agent']]
        assert abs(pred.mean()-stored['estimate_mean'])<1e-10 and abs(t.mean()-stored['actual'])<1e-10
    for p in (REPORT/'report.md',REPORT/'tables.md'):
        for dest in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not dest.startswith('https://'):
                assert (p.parent/dest).exists(),dest
    result = dict(historical_entries=verify_history(Path(sys.argv[1])), metrics=len(data['metrics']),
                  routes=len(data['routes']), submissions=67, sha256_study=digest(REPORT/'study.json'),
                  profile_status=Counter(r['status'] for r in profile), date_locked=data['lock']['timestamp'],
                  report_sha256=digest(REPORT/'report.md'))
    write_json(REPORT/'checks.json',result)
    print(result)


if __name__=='__main__':
    verify()
