"""Offline unit tests and replay certificate for the Phase 6.1 CAT arms."""
import sys
sys.dont_write_bytecode=True
from cat_run import (ability_estimate,expit,ability,MATCH,exact,np,schedule,greedy,BATCH,
                     DATA,OUT,BUDGETS,STATIC,MOE,FREE,UNLOCK25,UNLOCK75,GP,ZERO,ONLINE,
                     INTERCEPT,MATCHED,COLD,WARM,SEED,sha,js,save,run_fluid_benchmarking)
from cat_io import panel,records,factorial
from cat_run import TARGETS, FAMILY, bool_value
from base import readcsv
from types import SimpleNamespace
from collections import Counter,defaultdict
import unittest


class Invariance(unittest.TestCase):
    def test_scale(self):
        # Test both the user's formulations after pushing the N(0,4) prior through
        # the change theta_alt=2*theta. sigma=2 for unit discrimination, 4 for a=.5.
        rng=np.random.default_rng(SEED);n=150
        b=rng.logistic(size=n)
        h=np.column_stack([np.ones(n),.5*b])
        alt=np.column_stack([np.full(n,.5),b])
        for k in [1,4,11,35,120]:
            for labels in [np.zeros(n),np.ones(n),rng.integers(0,2,n)]:
                ix=rng.choice(n,k,replace=False)
                responses=np.full(n,np.nan)
                responses[ix]=labels[ix]
                old=ability(labels[None,ix],.5*b[ix])[0,0]
                z=ability_estimate(responses,h,method='map',**MATCH)
                z2=ability_estimate(responses,alt,method='map',sigma0=4.,
                                     theta_range=(-60.,60.),tol=1e-11)
                exact(expit(old-.5*b),expit(z-.5*b))
                exact(expit(.5*(z2-b)),expit(z-.5*b))

    def test_sequential(self):
        # Independent maximization + frozen bisection after each of 21 choices.
        rng=np.random.default_rng(SEED)
        b=rng.logistic(size=41)
        params=np.column_stack([np.ones_like(b),b*.5])
        y=rng.integers(0,2,len(b)).astype(float)
        z=run_fluid_benchmarking(lm_responses=y,irt_model=params,n_max=21,**MATCH)
        theta=0.
        used=[]
        for item,th in zip(z['items_fb'],z['abilities_fb'],strict=True):
            p=expit(theta-.5*b)
            info=p*(1-p)
            info[used]=-np.inf
            self.assertEqual(item,int(info.argmax()))
            used.append(item)
            theta=ability(y[None,used],.5*b[used])[0,0]
            exact(theta,th)

    def test_wave_sizes(self):
        for k in range(1,121):
            sizes=schedule(BATCH,k)
            self.assertEqual(sum(sizes),k)
            self.assertEqual(len(sizes),min(k,4))
            self.assertTrue(min(sizes)>0)
            self.assertLessEqual(max(sizes[1:] or [1])-min(sizes[1:] or [1]),1)
        self.assertEqual(schedule(BATCH,10),[2,3,3,2])
        self.assertEqual(schedule(BATCH,5),[1,2,1,1])
        self.assertEqual(schedule(BATCH,4),[1,1,1,1])

    def test_unlocked(self):
        # The nearest-distance term is recomputed after item 1, otherwise 2 wins.
        d=np.array([[0,1,.99,.8,1],[1,0,.05,.6,1],[.99,.05,0,.6,1],
                    [.8,.6,.6,0,1],[1,1,1,1,0]])
        s=SimpleNamespace(b=np.zeros(5),valid=np.arange(5)<4,dist=d)
        self.assertEqual(greedy(s,np.array([0]),0.,2).tolist(),[0,1,3])


def audit_complete(partial=False):
    profiles={(r["pool"],r["reader"],r["item_id"]):r for r in readcsv(FAMILY)}
    expected={(pool,arm) for arm,pools in TARGETS.items() for pool in pools}
    present={(file.parent.name,file.stem) for file in OUT.glob('*/*.jsonl')}
    assert not (present-expected),present-expected
    if not partial:assert expected==present,expected-present
    checks=Counter()
    for pool in BUDGETS:
        ids,agents,y,folds=panel(pool)
        assert set(folds)==set(range(5))
        bounds=js(DATA/pool/'factorial-checks.json')
        assert sha((DATA/pool/'factorial.jsonl').read_bytes())==bounds['sha256']
        assert sum(1 for _ in factorial(pool))==bounds['records']==3*len(y)*len(BUDGETS[pool])
        checks['factorial_rows']+=bounds['records']
        checks['factorial_flipped']+=bounds['flipped_unchanged']
        # Rebuild MAP from only the selected labels, including all K-wave variants.
        for arm in TARGETS:
            if arm=='History' or (pool,arm) not in present: continue
            with np.load(DATA/pool/(arm+'.npz'),allow_pickle=False) as data:
                b=data['b'];valid=data['valid']
            assert np.all(b[~valid]==0.)
            if pool in TARGETS['Astra']:
                source=[profiles[pool,arm,t] for t in ids]
                exact([float(x['b']) for x in source],b)
                assert np.array_equal([bool_value(x['valid']) for x in source],valid)
                checks['item_matches']+=len(ids)
            by=defaultdict(list)
            for rec in records(pool,arm,extra=True):
                by[rec['k'],rec['method']].append(rec)
            for (k,method),rows in by.items():
                assert [r['index'] for r in rows]==list(range(len(y)))
                sel=np.array([sum(r['waves'],[]) for r in rows])
                if method!=ZERO:assert valid[sel].all()
                obs=np.take_along_axis(y,sel,axis=1)
                theta=ability(obs,.5*b[sel])
                full=expit(theta-.5*b)
                exact(full.mean(1),[r['estimate'] for r in rows])
                np.put_along_axis(full,sel,obs,axis=1)
                exact(full.mean(1),[r['observed'] for r in rows])
                checks['cold_readouts']+=2*len(rows)
    if not partial:assert checks['item_matches']==1812
    checks['pending_arms']=len(expected-present)
    return dict(checks)


def audit():
    agg=Counter()
    pools=[]
    for file in sorted(OUT.glob('*/*.jsonl')):
        pool=file.parent.name;reader=file.stem
        counts=Counter(js(DATA/pool/(reader+'-checks.json')))
        assert sha(file.read_bytes())==counts.pop('sha256')
        ids,agents,y,folds=panel(pool)
        assert js(DATA/pool/'design.json')['y_sha']==sha(y.tobytes())
        rows=list(records(pool,reader,extra=True))
        kset=BUDGETS[pool]
        methods=WARM if reader=='History' else COLD
        assert len(rows)==len(methods)*len(agents)*len(kset)==counts['n']==counts['flipped_unchanged']
        common={}
        for r in rows:
            n=r['index'];m=r['method'];k=r['k'];w=r['waves']
            sel=sum(w,[])
            assert len(set(sel))==len(sel)==k and min(sel)>=0 and max(sel)<len(ids)
            assert r['cpu_s']>=0 and (r['cpu_s']>0)==(len(w)>1)
            if m in (ONLINE,ZERO,INTERCEPT,MATCHED):
                assert len(w)==k
            elif reader=='History':
                assert len(w)==1
            else:
                assert list(map(len,w))==schedule(m,k)
                assert w[0]==common.setdefault((k,len(w[0])),w[0])
            if m!=GP:
                assert abs(r['observed']-r['estimate']) <= k/len(ids)+1e-12
        agg.update(counts)
        pools.append(dict(pool=pool,reader=reader,**counts))
    assert pools
    final=audit_complete('--partial' in sys.argv) if '--final' in sys.argv or '--partial' in sys.argv else {}
    save(DATA/'test_results.json',dict(totals=dict(agg),tests_passed=4,panels=pools,final=final))
    print(final)
    print(dict(agg))


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Invariance)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
    audit()
