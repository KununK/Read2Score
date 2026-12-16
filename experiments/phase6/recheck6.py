"""Read-only verifier, apart from independent_checks.json.

Run after stats6.py assemble:
    python -B experiments/phase6/recheck6.py
Use --ready while final folds are being built. This omits merged-file verification
and explicitly lists unavailable pools. No model service, GPU or disk-backed cache.
"""
import sys
sys.dont_write_bytecode = True
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from math import ceil
import numpy as np
from scipy.stats import rankdata, kendalltau, spearmanr

from base import A,D,R,ROOT,js,readcsv,sha
from panels import STATIC,CAT,FLUID,PTA,CACHE,KS,NEW,SEED,get,new_space
from evaluate6 import online,Historical,cells,draw_stratified,corr_distance

POOLS = [*KS, 'TAU-Airline50-listed', 'TAU-Airline50-strict']
STATS = D/'statistics'
DRAWS = 1000
METRICS = ('mae','rmse','tau','rho')
RANDOM = ('Uniform Random','Stratified Random')
MID = ('Mid-linear','Mid-raw')
MC = RANDOM+MID
WARM = ('Anchor Points','gp-IRT','Outcome-KRR',FLUID,'Fluid-pIRT',
        'SparseEval','EssenceBench','TailoredBench',*MID)
TRAJ = ('PTA-IRT','PTA-IRT full-readout')


def pool_source(pool):
    return pool.removesuffix('-strict').removesuffix('-listed')


def ready(pool):
    folder = CACHE/pool
    if not all((folder/f).is_file() for f in ('design.json','labels.npz')):
        return False
    for k in KS[pool_source(pool)]:
        if not all((folder/f'{arm}-k{k}.npz').is_file() for arm in ['cold',*(f'fold{j}' for j in range(5))]):
            return False
    return all((STATS/f'{pool}-{tag}.csv').is_file() for tag in ('pred','metrics','paired'))


def close(actual, expected, label='value', tolerance=1e-9):
    x,y = np.asarray(actual, float),np.asarray(expected, float)
    if x.shape != y.shape or not np.allclose(x,y,atol=tolerance,rtol=0,equal_nan=True):
        raise AssertionError((label,x.shape,y.shape,x.ravel()[:6].tolist(),y.ravel()[:6].tolist()))


def indexed(rows, keys):
    result = {tuple(row[k] for k in keys):row for row in rows}
    assert len(result)==len(rows), ('Duplicate rows',keys)
    return result


def valid_indices(ids, n, rows, k):
    assert ids.shape==(rows,k) and ids.dtype.kind in 'iu'
    assert ids.min()>=0 and ids.max()<n
    assert (np.diff(np.sort(ids.astype(int),axis=1),axis=1)>0).all()


def flip_missing(y,ids):
    """Intervene simultaneously on every unobserved outcome of each test row."""
    changed = 1-y
    np.put_along_axis(changed,ids,np.take_along_axis(y,ids,axis=1),axis=1)
    assert np.all((changed != y).sum(axis=1)==y.shape[1]-ids.shape[1])
    return changed


def check_medoids(distance, selected, test, prediction):
    """Independent cluster-weight readout and exhaustive one-swap optimality check."""
    medoids = selected[0]
    assert np.all(selected==medoids)
    near = distance[medoids]
    assigned = np.argmin(near,axis=0)
    assigned[medoids] = np.arange(len(medoids))
    close(test[:,medoids[assigned]].mean(axis=1),prediction,'weighted medoids')
    best,runner_up = np.partition(near,1,axis=0)[:2]
    base = np.maximum(0,best-distance).sum(axis=1)
    # Verify all replacements by decomposing the insertion savings across the old cells.
    for j in range(len(medoids)):
        ii = np.flatnonzero(assigned==j)
        if ii.size:
            penalty = np.minimum(runner_up[ii],distance[:,ii])-best[ii]
            loss = np.maximum(0,penalty).sum(axis=1)
        else:
            loss = 0.
        assert (base-loss).max() < 1.1e-9, 'Available improving PAM swap'


def cold(folder,k,y,spaces,dist,counts):
    m,n = y.shape
    result = {}
    with np.load(folder/f'cold-k{k}.npz') as rec:
        for suffix,space in spaces.items():
            for reader,share in ((STATIC,1.),(CAT,.75)):
                name = reader+suffix
                ids = rec[name+'_ids']
                valid_indices(ids,n,m,k)
                assert space.valid[ids].all()
                core = ids[:,:ceil(k*share)]
                assert (core==core[0]).all()
                fit = space.estimate(flip_missing(y,ids),k,alpha=.5,diversity=.5,shared=share)
                assert np.array_equal(ids,fit['selected'])
                close(fit['rasch'],rec[name],name)
                result[name] = rec[name]
                counts[name] += m
        for name,groups in zip(RANDOM,([np.arange(n)],cells(spaces[''].repo))):
            ids = rec[name+'_ids']
            valid_indices(ids,n,DRAWS,k)
            w = draw_stratified(groups,k,n,DRAWS,np.random.default_rng(SEED+n+k))
            assert np.array_equal(np.nonzero(w)[1].reshape(DRAWS,k),ids)
            close(w@y.T,rec[name],name)
            result[name] = rec[name]
        name = 'Text-Medoids'
        ids = rec[name+'_ids']
        valid_indices(ids,n,m,k)
        check_medoids(dist,ids,y,rec[name])
        result[name] = rec[name]
    return result


def warm(folder,k,y,folds,training,counts):
    m,n = y.shape
    result = {method:np.full((DRAWS,m) if method in MID else m,np.nan) for method in WARM}
    for fold,(h,dist) in enumerate(training):
        with np.load(folder/f'fold{fold}-k{k}.npz') as rec:
            train = np.flatnonzero(folds!=fold)
            ii = np.flatnonzero(folds==fold)
            test = y[ii]
            assert np.array_equal(train,rec['train']) and np.array_equal(ii,rec['ii'])
            for name in WARM:
                ids = rec['mid_sel' if name in MID else name+'_ids']
                valid_indices(ids,n,DRAWS if name in MID else len(ii),k)
                result[name][...,ii] = rec[name]
                if name=='TailoredBench':
                    assert np.all(ids[:,:(k+1)//2]==ids[0,:(k+1)//2])
                if name in ('SparseEval','EssenceBench'):
                    assert np.all(ids==ids[0])
            for j,name in enumerate(('gp-IRT','Outcome-KRR')):
                ids = rec[name+'_ids']
                check = h.deterministic(flip_missing(test,ids),k)
                close(rec[name],check[0][name],name)
                assert (ids==check[j+1]).all()
                counts[name] += len(test)
            ids = rec[FLUID+'_ids']
            primary,alt,chosen,_ = online(h,flip_missing(test,ids),k)
            assert np.array_equal(chosen,ids) and np.array_equal(rec['Fluid-pIRT_ids'],ids)
            close(rec[FLUID],primary,FLUID)
            close(rec['Fluid-pIRT'],alt,'Fluid-pIRT')
            counts[FLUID] += len(test)
            mid = h.midrange(test,k,DRAWS,np.random.default_rng(SEED+n+100*k+fold))
            for name in MID:
                close(rec[name],mid[name],name)
            assert int(rec['mid_count'])==len(h.mid)
            close(test[:,rec['mid_sel']].mean(axis=2).T,rec['Mid-raw'],'Mid-raw observed')
            check_medoids(dist,rec['Anchor Points_ids'],test,rec['Anchor Points'])
    return result


def ratio(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)


def metrics(actual, scores):
    """Separately compute all four metrics, with pair counting for ties in Kendall tau-b."""
    a,p = np.broadcast_arrays(np.atleast_2d(actual),np.atleast_2d(scores))
    a,p = np.round(a,12),np.round(p,12)
    error = 100*(a-p)
    mae = np.abs(error).mean(axis=1)
    rmse = np.sqrt((error**2).mean(axis=1))
    r,s = [rankdata(x,axis=1)-(x.shape[1]+1)/2 for x in (a,p)]
    rho = ratio((r*s).sum(axis=1),np.linalg.norm(r,axis=1)*np.linalg.norm(s,axis=1))
    i,j = np.triu_indices(a.shape[1],1)
    tau = np.empty(len(a))
    for start in range(0,len(a),256):
        z = slice(start,start+256)
        u,v = [np.sign(x[z,i]-x[z,j]).astype('int8') for x in (a,p)]
        concordant = (u*v).sum(axis=1)
        non_ties = np.count_nonzero(u,axis=1)*np.count_nonzero(v,axis=1)
        tau[z] = ratio(concordant,np.sqrt(non_ties))
    return np.column_stack([mae,rmse,tau,rho])


def bootstrap_indices(y):
    m,n = y.shape
    rng = np.random.default_rng(SEED)
    ix = rng.integers(m,size=(DRAWS,m))
    weights = rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    boot = (weights@y.T/n)[np.arange(DRAWS)[:,None],ix]
    return ix,boot,rng.integers(DRAWS,size=(DRAWS,32))


def verify_stats(pool,k,actual,methods,agents,folds,points,systems,draw):
    ix,boot_truth,mc = draw
    expected = {}
    bounds_miss = 0
    for name, estimates in methods.items():
        # Weighted sums of all-one responses can differ from 1 by one ULP.
        assert np.isfinite(estimates).all() and estimates.min()>=-1e-12 and estimates.max()<=1+1e-12
        data = points[str(k),name]
        score = metrics(actual,estimates)
        close([int(data['agents']),int(data['repeats']),int(data['bootstrap'])],
              [len(actual),len(score),DRAWS],name)
        # Validate both rank implementations against SciPy for a nonconstant design.
        use = np.flatnonzero(np.isfinite(score[:,2]))
        if use.size:
            order = np.atleast_2d(estimates)[use[0]].round(12)
            close(score[use[0],2:],[kendalltau(actual.round(12),order).statistic,
                                   spearmanr(actual.round(12),order).statistic],name)
        z = np.nanmean(score,axis=0)
        close(z,[data[col] for col in METRICS],(pool,k,name))
        if name in MC:
            # Match each of 32 independently drawn designs to the same resampled reference.
            acc = np.zeros((len(ix),4))
            valid = np.zeros_like(acc)
            for j in range(mc.shape[1]):
                val = metrics(boot_truth,estimates[mc[:,j,None],ix])
                acc += np.nan_to_num(val)
                valid += np.isfinite(val)
            boot = ratio(acc,valid)
        else:
            boot = metrics(boot_truth,estimates[ix])
        bounds = np.nanquantile(boot,[.025,.975],axis=0)
        for j,col in enumerate(METRICS):
            bounds_miss += int(not (bounds[0,j] <= z[j]+1e-12 and z[j] <= bounds[1,j]+1e-12))
            close(bounds[:,j],[data[col+'_lo'],data[col+'_hi']],(pool,k,name,col))
            assert np.isfinite(score[:,j]).sum()==int(data[col+'_valid_point'])
            assert np.isfinite(boot[:,j]).sum()==int(data[col+'_valid_boot'])
        expected[name] = (z,boot)
        pred = np.atleast_2d(estimates).mean(axis=0)
        rows = [systems[str(k),name,a] for a in agents]
        for col,values in [('actual',actual),('estimate',pred),('true_rank',rankdata(-actual.round(12))),
                           ('pred_rank',rankdata(-pred.round(12))),('test_fold',folds)]:
            close([x[col] for x in rows],values,(pool,k,name,col))
    return expected,bounds_miss


def verify_pairs(pairs,table,*,trajectory=False):
    seen = {frozenset((r['left'],r['right'])) for r in pairs}
    wanted = {frozenset((a,b)) for a,b in combinations(table,2)
              if trajectory or a in (STATIC,CAT) or b in (STATIC,CAT)}
    assert seen==wanted and len(seen)==len(pairs)
    ordered = sorted(pairs,key=lambda x:float(x['p']))
    last = 0.
    for i,row in enumerate(ordered):
        j = METRICS.index(row['metric'])
        (a,x),(b,y) = table[row['left']],table[row['right']]
        diff = a[j]-b[j]
        diffs = (x[:,j]-y[:,j])
        diffs = diffs[np.isfinite(diffs)]
        assert len(diffs)==int(row['valid_bootstrap'])
        lo,hi = np.quantile(diffs,[.025,.975])
        p = (np.count_nonzero(np.abs(diffs-diff)>=abs(diff)-1e-12)+1)/(len(diffs)+1)
        last = min(1,max(last,(len(ordered)-i)*p))
        close([diff,lo,hi,p,last],[row[c] for c in ('delta','lo','hi','p','p_holm')],
              (row['k'],row['metric'],row['left'],row['right']))
        assert int(row['tests'])==len(ordered)


def scan(pool):
    source = pool_source(pool)
    folder = CACHE/pool
    lock = js(folder/'design.json')
    names = lock['names']
    assert lock['seed']==SEED==20261211 and tuple(lock['k'])==KS[source]
    assert lock['params']==dict(alpha=.5,diversity=.5,shared=.75,ridge=.25)
    if source in NEW:
        assert (A/(source+'-frozen.csv')).exists()
    ids,agents,y,space,dist = get(source,'listed' if pool.endswith('-listed') else pool.endswith('-strict'))
    m,n = y.shape
    assert names==agents and lock['ids']==ids and len(set(names))==m and len(set(ids))==n
    assert sha(y.tobytes())==lock['y_sha'] and sha(space.dist.tobytes())==lock['map_sha']
    with np.load(folder/'labels.npz') as z:
        assert np.array_equal(y,z['y']) and np.array_equal(space.valid,z['valid'])
        assert np.array_equal(space.b,z['b']) and (z['b'][~z['valid']]==0).all()
        assert np.array_equal(z['category'],space.repo.astype(str))
    spaces = {'':space}
    if source=='TAU-Airline50':
        assert (A/(source+'-L1-frozen.csv')).exists()
        spaces[' L1'] = new_space(source,source+'-L1',ids)
        close(space.domain_distance,spaces[' L1'].domain_distance)
    folds = np.empty(m,dtype=int)
    folds[np.random.default_rng(SEED).permutation(m)] = np.arange(m)%5
    assert np.array_equal(folds,lock['folds'])
    stats = indexed(readcsv(STATS/f'{pool}-metrics.csv'),('k','method'))
    systems = indexed(readcsv(STATS/f'{pool}-pred.csv'),('k','method','agent'))
    pairs = defaultdict(list)
    for row in readcsv(STATS/f'{pool}-paired.csv'):
        pairs[int(row['k']),row['metric']].append(row)
    training = [(Historical(y[folds!=j],max(lock['k'])),corr_distance(y[folds!=j])) for j in range(5)]
    counts = Counter()
    draw = bootstrap_indices(y)
    outside = 0
    for k in lock['k']:
        estimates = cold(folder,k,y,spaces,dist,counts)
        estimates.update(warm(folder,k,y,folds,training,counts))
        table,miss = verify_stats(pool,k,y.mean(1),estimates,names,folds,stats,systems,draw)
        outside += miss
        for metric in METRICS:
            verify_pairs(pairs[k,metric],table)
    assert len(stats)==len(lock['k'])*len(estimates) and len(systems)==len(stats)*m
    result = dict(agents=m,items=n,budgets=lock['k'],invalid_neutral=int((~space.valid).sum()),
                  fold_sizes=np.bincount(folds).tolist(),metric_rows=len(stats),prediction_rows=len(systems),
                  paired_rows=sum(map(len,pairs.values())),intervals_excluding_point=outside,
                  flip_checks=dict(counts),design_sha256=sha((folder/'design.json').read_bytes()),
                  metrics_sha256=sha((STATS/f'{pool}-metrics.csv').read_bytes()))
    if pool==PTA:
        tstats = indexed(readcsv(R/'pta_irt_head2head.csv'),('k','method'))
        tsys = indexed(readcsv(R/'pta_irt_predictions.csv'),('k','method','agent'))
        tpairs = readcsv(R/'pta_irt_paired.csv')
        for row in tsys.values():
            row['test_fold']=row['fold']
            picked = json.loads(row['selected'])
            assert len(picked)==len(set(picked))==int(row['k']) and set(picked)<=set(ids)
        for k in lock['k']:
            methods = {arm:np.asarray([float(tsys[str(k),arm,a]['estimate']) for a in names])
                       for arm in (STATIC,CAT,*TRAJ)}
            for arm in (STATIC,CAT):
                close(methods[arm],[systems[str(k),arm,a]['estimate'] for a in names])
            table,_ = verify_stats(pool,k,y.mean(1),methods,names,folds,tstats,tsys,draw)
            for metric in METRICS:
                verify_pairs([r for r in tpairs if int(r['k'])==k and r['metric']==metric],
                             table,trajectory=True)
        result.update(pta_rows=len(tstats),pta_predictions=len(tsys),pta_pairs=len(tpairs))
    print(pool,'verified',len(stats),'metric rows,',sum(counts.values()),'interventions',flush=True)
    return result


def merged():
    """Check that all reported summaries were actually assembled from the audited pools."""
    keys = {'metrics':('pool','k','method'),'pred':('pool','k','method','agent'),
            'paired':('pool','k','metric','left','right')}
    filenames = {'metrics':'all_benchmarks_metrics.csv','pred':'all_benchmarks_predictions.csv',
                 'paired':'paired.csv'}
    sourcefiles = {'metrics':'pta_irt_head2head.csv','pred':'pta_irt_predictions.csv',
                   'paired':'pta_irt_paired.csv'}
    result = {}
    for kind,fields in keys.items():
        original = []
        for pool in POOLS:
            original.extend(readcsv(STATS/f'{pool}-{kind}.csv'))
        for r in readcsv(R/sourcefiles[kind]):
            if kind=='paired':
                if r['left'] not in TRAJ and r['right'] not in TRAJ:
                    continue
                r['pool'] = PTA
            else:
                if r['method'] not in TRAJ:
                    continue
                if kind=='pred':
                    r['test_fold'] = r.pop('fold')
                    r.pop('selected')
            original.append(r)
        displayed = indexed(readcsv(R/filenames[kind]),fields)
        expected = indexed(original,fields)
        assert displayed.keys()==expected.keys(),kind
        for key,row in expected.items():
            assert all(displayed[key][col]==v for col,v in row.items()),(kind,key)
        result[filenames[kind]] = dict(rows=len(displayed),sha256=sha((R/filenames[kind]).read_bytes()))
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions are required for this verification')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready',action='store_true',help='Check only pools with completed statistics')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    missing = [p for p in POOLS if not ready(p)]
    if missing and not args.ready:
        raise RuntimeError(f'Wait for complete folds and per-pool statistics: {missing}')
    pools = [p for p in POOLS if p not in missing]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = dict(zip(pools,ex.map(scan,pools)))
    merged_files = merged() if not args.ready else {}
    totals = Counter()
    for r in results.values():
        totals.update(r['flip_checks'])
    result = dict(passed=True,full_verification=not args.ready,seed=SEED,
                  checked_pools=len(results),pending_pools=missing,
                  metric_rows=sum(p['metric_rows'] for p in results.values()),
                  bootstrap_draws=DRAWS,random_designs_per_bootstrap=32,
                  flip_checks_by_method=dict(totals),flip_checks_total=sum(totals.values()),
                  flip_checks_static_cat_fluid=sum(totals[x] for x in (STATIC,CAT,FLUID)),
                  intervals_excluding_point=sum(p['intervals_excluding_point'] for p in results.values()),
                  checked='All K, item and agent IDs, frozen map, OOF membership, exact selections, four metrics, paired bootstrap, Holm, per-agent ranks.',
                  scope='Flip all unmeasured responses per held-out system and replay the listed methods. Fluid primary and p-IRT share the same schedule. Other methods are checked from cached selections and predictions, without claiming an independent full retraining.',
                  bootstrap='Reference items and systems resampled jointly, predictions fixed, with design resampling for randomized methods.',
                  merged=merged_files,pools=results)
    (R/'independent_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Verified',len(pools),'pools and',result['flip_checks_total'],'interventions',flush=True)


if __name__=='__main__':
    main()
