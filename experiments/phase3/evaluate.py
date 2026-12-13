"""First freeze on separate development agents and questions. Then evaluate the locked pools."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
from pyarrow.parquet import read_table

from history import Historical
from methods import Map, cells, draw_stratified, issue_distance, medoids
from metrics import MEASURES, REPEATS, SEED, auc, measure, summarize
from profiles import rank_difficulty

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/'data/phase3'
PROFILE = ROOT/'data/read2profile-verified500.jsonl'
REPORT = ROOT.parent/'report/Read2Score/12_11_phase3'
SMALL = (10,15,20,30)
LARGE = (20,40,60)
FROZEN = DATA/'freeze.json'
SOURCES = [HERE/f'{s}.py' for s in ('methods','history','metrics','evaluate','profiles','pools')]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())


def load(name):
    with (DATA/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def matrix(name, ids, keep=None):
    records = [r for r in load(name) if keep is None or r['agent'] in keep]
    agents = [r['agent'] for r in records]
    y = np.array([[int(r[i]) for i in ids] for r in records],float)
    assert len(set(agents)) == len(agents) and np.isin(y,[0,1]).all()
    return agents,y


def features(ids):
    lookup = set(ids)
    collection = {}
    with PROFILE.open() as f:
        for line in f:
            row = json.loads(line)
            if row['instance_id'] in lookup:
                collection[row['instance_id']] = row
                if len(collection) == len(ids):
                    break
    rows = [collection[i] for i in ids]
    rank_difficulty(rows)
    return rows


def hashes():
    return {p.name:digest(p) for p in [*SOURCES,DATA/'development.csv',PROFILE]}


def freeze():
    """Fix parameters before accessing any evaluation agent matrix or lock IDs."""
    dev = load('development')
    ids = [key for key in dev[0] if key!='agent']
    assert len(ids)==100 and ids==json.loads((ROOT/'outputs/assessment-budget5-repo-prob100/run.json').read_text())['task_ids']
    agents,y = matrix('development',ids)
    space = Map(features(ids))
    scores = []
    for shared,alpha in product((.50,.75,1.),(.25,.5,1.)):
        for diversity in ((0.,.5,1.) if shared<1 else (0.,)):
            params = dict(shared=shared,alpha=alpha,diversity=diversity)
            per_budget = [measure(y.mean(axis=1),space.estimate(y,k,**params)['rasch'])[0] for k in SMALL]
            scores.append(dict(**params,**dict(zip(MEASURES,np.mean(per_budget,axis=0)))))
    def best(dynamic):
        winner = min([r for r in scores if (r['shared']<1)==dynamic],
                     key=lambda r:(r['mae'],-r['tau'],r['rmse']))
        return {k:winner[k] for k in ('alpha','shared','diversity')}
    lock = dict(timestamp=datetime.now(timezone.utc).isoformat(), agents=agents, seed=SEED, repeats=REPEATS,
                development='first100', rule='min average MAE, break ties by max tau-b then min RMSE',
                params=best(True), static_tuned=best(False), grid=scores, sha256=hashes())
    write_json(FROZEN,lock)
    print(lock['params'],lock['static_tuned'])


def locked_ids(ids):
    path = ROOT/'data/verified-clean-heldout150.json'
    before = path.stat()
    digest_expected = json.loads((REPORT.parent/'12_10/heldout.json').read_text())['manifest_sha256']
    result = []
    hasher = sha256()
    with path.open('rb') as file:
        for line in file:
            hasher.update(line)
            match = re.match(rb'^\s*"instance_id":\s*"([\w-]+)"',line)
            if match:
                result.append(match[1].decode())
    assert len(result)==len(set(result))==150 and set(result)<=set(ids[100:])
    assert path.stat().st_mtime_ns == before.st_mtime_ns and hasher.hexdigest()==digest_expected
    return [uid for uid in ids if uid in set(result)], digest_expected


def oof(n):
    split = np.empty(n,int)
    split[np.random.default_rng(SEED).permutation(n)] = np.arange(n)%5
    return split


def as_list(ids,index):
    return [ids[i] for i in index]


def history_sets(y, splits, train, maxk):
    if train is not None:
        return [(0,np.arange(len(y)),Historical(train,maxk))]
    return [(fold,np.flatnonzero(splits==fold),Historical(y[splits!=fold],maxk)) for fold in range(5)]


def benchmark(pool, source, ids, text, lock, out, training=None):
    agents,y = matrix(source,ids)
    assert not set(agents)&set(lock['agents'])
    splits = oof(len(y)) if training is None else np.zeros(len(y),int)
    train = None
    if training:
        names,train = matrix('public', ids, training)
        assert not set(names)&(set(agents)|set(lock['agents']))
    target = y.mean(axis=1)
    n = len(ids)
    budgets = SMALL if training else LARGE
    rows = features(ids)
    difficulty = np.array([r['b'] for r in rows])
    raw = np.array([r['p'] for r in rows])
    valid = np.array([r['valid'] for r in rows],bool)
    for j,(ad,ap,av) in enumerate(zip(auc(y,-difficulty),auc(y,raw),auc(y[:,valid],-difficulty[valid]))):
        out['transfer'].append(dict(pool=pool,agent=agents[j],fold=int(splits[j]),score=target[j],
                                    auc_b=ad,auc_p=ap,auc_valid=av))
    views = {key:Map(rows,key) for key in ('','domain','interaction','difficulty')}
    space = views['']
    distances = issue_distance([text[i] for i in ids])
    fits = history_sets(y,splits,train,max(budgets))
    bootstrap = np.random.default_rng(SEED).integers(len(y),size=(REPEATS,len(y)))
    params = lock['params']
    for k in budgets:
        print(pool,k,flush=True)
        def record(name,pred,family='cold'):
            main = dict(pool=pool,k=k,family=family,method=name)
            out['metrics'].append(dict(**main, **summarize(target,pred,bootstrap)))
            error = (np.atleast_2d(pred)-target)*100
            for j,agent in enumerate(agents):
                out['predictions'].append(dict(**main,agent=agent,actual=target[j],
                    estimate_mean=np.mean(np.atleast_2d(pred)[:,j]),bias_pp=error[:,j].mean(),
                    expected_ae_pp=abs(error[:,j]).mean(),sd_pp=error[:,j].std()))
            if pool == 'Controlled100':
                small = pred[...,1:]
                out['metrics'].append(dict(**{**main,'pool':'Drift6'},**summarize(target[1:],small,
                    np.random.default_rng(SEED).integers(len(y)-1,size=(REPEATS,len(y)-1)))))

        def draw(name,groups,family='cold'):
            weights = draw_stratified(groups,k,n,REPEATS,np.random.default_rng(SEED+n+k))
            record(name,weights@y.T,family)

        draw('Uniform', [np.arange(n)])
        draw('Repo',cells(space.repo))
        centers, assigned = medoids(distances,k)
        record('Issue-Medoids',y[:,centers]@(np.bincount(assigned)/n))
        static = space.estimate(y,k,**{**params,'shared':1.})
        record('Read-Static',static['rasch'])
        cat = space.estimate(y,k,**params)
        record('Read-MoE-CAT',cat['rasch'])
        for j,agent in enumerate(agents):
            prefix = cat['core']
            chosen = cat['selected'][j]
            suffix = chosen[len(prefix):]
            assert np.array_equal(chosen[:len(prefix)],prefix)
            out['routes'].append(dict(pool=pool,k=k,agent=agent,theta1=cat['levels'][j],
                theta=cat['theta'][j],shared=as_list(ids,prefix),routed=as_list(ids,suffix),
                static=as_list(ids,static['core']),issue=as_list(ids,centers),
                shared_mean_b=difficulty[prefix].mean(),routed_mean_b=difficulty[suffix].mean(),
                domains=len(set(space.repo[chosen])),shared_hits=int(y[j,prefix].sum()),hits=int(y[j,chosen].sum())))
        for key in ('domain','interaction','difficulty'):
            record('No-'+key,views[key].estimate(y,k,**params)['rasch'],'ablation')
        for key in ('mean','weighted','greg'):
            record('CAT-'+key,cat[key],'ablation')
        record('Static-GREG',static['greg'],'ablation')
        record('Static-tuned',space.estimate(y,k,**lock['static_tuned'])['rasch'],'ablation')
        _, strata = medoids(space.dist,k,space.valid)
        draw('Read-stratified',cells(strata),'ablation')
        for ref,estimate in [('Read-Static',static['rasch']),('Issue-Medoids',y[:,centers]@(np.bincount(assigned)/n))]:
            def delta(ix):
                return measure(target[ix],cat['rasch'][ix])-measure(target[ix],estimate[ix])
            diff = delta(bootstrap)
            point = delta(np.arange(len(y)))[0]
            for j,key in enumerate(MEASURES):
                lo,hi = np.nanquantile(diff[:,j],[.025,.975])
                out['paired'].append(dict(pool=pool,k=k,reference=ref,metric=key,delta=point[j],lo=lo,hi=hi))
        warm = {}
        for fold,index,hist in fits:
            exact,irt,krr,mix = hist.deterministic(y[index],k)
            mc = hist.midrange(y[index],k,REPEATS,np.random.default_rng(SEED+n+100*k+fold))
            for name,p in (exact|mc).items():
                if name not in warm:
                    warm[name] = np.full((*p.shape[:-1],len(y)),np.nan)
                warm[name][...,index] = p
            out['training'].append(dict(pool=pool,k=k,fold=fold,train_agents=len(hist.train),test_agents=len(index),
                                        mid_pool=len(hist.mid),extra=max(0,k-len(hist.mid)),gp_weight=mix,
                                        irt_ids=as_list(ids,irt),krr_ids=as_list(ids,krr)))
        for name,pred in warm.items():
            record(name,pred,'warm')


def test_public():
    lock = json.loads(FROZEN.read_text())
    assert lock['sha256'] == hashes()
    REPORT.mkdir(parents=True,exist_ok=True)
    dest = DATA/'public_evaluation.json'
    assert not dest.exists()
    ids = [json.loads(s)['instance_id'] for s in PROFILE.read_text().splitlines()]
    text = {r['instance_id']:r['problem_statement'] for r in
            read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()}
    assert ids==list(text)
    heldout, fingerprint = locked_ids(ids)
    out = {name:[] for name in ['metrics','predictions','transfer','routes','training','paired']}
    for regular, strict, subset in [('Public500','Strict500',ids),('Rest400','Strict400',ids[100:]),
                                     ('Clean150','Strict150',heldout)]:
        benchmark(regular,'public',subset,text,lock,out)
        benchmark(strict,'strict',subset,text,lock,out)
    clean_transfer(out)
    write_json(dest,dict(results=out,locked_manifest=fingerprint,lock_sha=digest(FROZEN),
                         matrices={name:digest(DATA/(name+'.csv')) for name in ('public','strict','submissions')}))


def clean_transfer(out):
    for row in out['transfer']:
        for key,value in row.items():
            if isinstance(value,float) and not np.isfinite(value):
                row[key] = None


def test_controlled():
    lock = json.loads(FROZEN.read_text())
    assert lock['sha256'] == hashes()
    public = json.loads((DATA/'public_evaluation.json').read_text())
    assert public['lock_sha'] == digest(FROZEN)
    for name,sha in public['matrices'].items():
        assert sha == digest(DATA/(name+'.csv'))
    out = public['results']
    ids = list(load('controlled')[0])[1:]
    assert len(ids)==100
    text = {r['instance_id']:r['problem_statement'] for r in
            read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).slice(0,100).to_pylist()}
    assert ids==list(text)
    keep = {r['agent'] for r in load('submissions') if r['drift_train']=='True'}
    benchmark('Controlled100','controlled',ids,text,lock,out,keep)
    clean_transfer(out)
    for name,rows in out.items():
        write_csv(REPORT/(name+'.csv'),[{k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()} for r in rows])
    write_csv(REPORT/'grid.csv',lock['grid'])
    write_json(REPORT/'study.json',dict(**out,lock=lock,locked_manifest=public['locked_manifest'],drift_training=sorted(keep),
               matrices={p.name:digest(p) for p in DATA.glob('*.csv')}))


if __name__ == '__main__':
    {'freeze':freeze,'public':test_public,'controlled':test_controlled}[sys.argv[1]]()
