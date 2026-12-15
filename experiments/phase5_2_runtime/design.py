"""Replay the frozen scoring code, retaining exact item indices. Never invoke a runner."""
from common import *
import numpy as np
import time
sys.path.insert(0,str(ROOT/'experiments/phase5'))
import evaluate_phase5 as p
from methods import ability
f=p.frozen
KS={'Controlled100':[10,15,20,30],'Terminal89':[4,9,13,18],'BFCL800':[10,20,40,80,120]}
def design(pool):
    ids=p.ORDER[pool]; n=len(ids); ks=KS[pool];train=None
    if pool=='Controlled100':
        names,y=f.ev.matrix('controlled',ids)
        keep={r['agent'] for r in f.ev.load('submissions') if r['drift_train']=='True'}
        _,train=f.ev.matrix('public',ids,keep);space=f.Map(f.ev.features(ids),'interaction')
        raw=f.read_table(D/'verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()
        dist=f.issue_distance([r['problem_statement'] for r in p.pick(raw,ids,'instance_id')])
        old=[r for r in rows(REPORTS/'12_12_phase4/Controlled100-metrics.csv') if r['pool']==pool]
        tags={'CAT':f.MAIN,'Static':f.STATIC,'Medoids':'Issue-Medoids'}
    else:
        b='bfcl' if pool=='BFCL800' else 'terminal'; arm='L2-cleanprompt' if b=='bfcl' else 'L2'
        tasks=p.pick(js(D/'phase4'/(b+'-input.json')),ids,'id')
        mat=rows(D/'phase4'/(b+'-matrix.csv'));names=[r['agent'] for r in mat]
        y=np.array([[int(r[i]) for i in ids] for r in mat])
        template=f.UniversalMap(tasks,{i:dict(p=.5,valid=True,output_tokens=0) for i in ids})
        dist=template.text_distance;space=p.cooked_space(template,p.packets(pool,ids)[arm],False)
        if b=='bfcl':
            space=p.domain_scales(space,tasks,ids)['L2+Domain'];arm+='+Domain'
        fold={r['agent']:int(r['test_fold']) for r in rows(REPORTS/'12_12_phase4/folds.csv') if r['pool']==pool}
        assert np.array_equal([fold[a] for a in names],f.ev.oof(len(y)))
        old=[r for r in rows(REPORTS/'12_12_phase5/metrics.csv') if r['pool']==pool]
        tags={'CAT':'CAT/'+arm,'Static':'Static/'+arm,'Medoids':'Prompt-Medoids'}
    ref={(int(r['k']),r['method']):r for r in old};truth=y.mean(1)
    fits=f.ev.history_sets(y,f.ev.oof(len(y)),train,max(ks))
    d=R/'selections';d.mkdir(exist_ok=True)
    dump(d/(pool+'.json'),dict(agents=names,items=ids,train_rows=[len(h.train) for _,_,h in fits],seed=p.SEED))
    for k in ks:
        arrays={'truth':truth}; metrics=[];g=len(y)
        for key,share in [('Static',1.),('CAT',.75)]:
            value=space.estimate(y,k,**(f.PARAM|{'shared':share}))
            arrays[key+'_sel']=value['selected'];arrays[key+'_pred']=value['rasch']
            if key=='CAT':
                core=value['core'];assert len(core)==int(np.ceil(.75*k))
                arrays['core']=core;cost=[];cpu=[]
                for idx in range(g):
                    ts=[];cs=[]
                    for rep in range(5):
                        t=time.perf_counter_ns();c=time.thread_time_ns()
                        level=ability(y[idx:idx+1,core],.5*space.b[core])[0,0]
                        selected=space.route(core,level,k,.5,.5)
                        cs.append((time.thread_time_ns()-c)/1e9);ts.append((time.perf_counter_ns()-t)/1e9)
                        assert np.array_equal(selected,value['selected'][idx])
                    cost.append(np.median(ts));cpu.append(np.median(cs))
                arrays['route_s']=np.array(cost);arrays['route_thread_s']=np.array(cpu)
        weights=f.draw_stratified([np.arange(n)],k,n,1000,np.random.default_rng(p.SEED+n+k))
        arrays['Uniform_sel']=np.stack([np.flatnonzero(x) for x in weights])
        arrays['Uniform_pred']=weights@y.T
        sel,cluster=f.medoids(dist,k)
        arrays['Medoids_sel']=np.tile(sel,(g,1));arrays['Medoids_pred']=y[:,sel]@(np.bincount(cluster)/n)
        arrays['gp-IRT_sel']=np.empty((g,k),int);arrays['gp-IRT_pred']=np.empty(g)
        for _,ii,h in fits:
            predictions,selected,_,_=h.deterministic(y[ii],k)
            arrays['gp-IRT_sel'][ii]=selected;arrays['gp-IRT_pred'][ii]=predictions['gp-IRT']
        for m in ('Uniform','Medoids','gp-IRT','CAT','Static'):
            actual=f.avg(f.measure(truth,arrays[m+'_pred']))
            row=ref[k,tags.get(m,m)]
            err=max(abs(actual[j]-float(row[key])) for j,key in enumerate(f.MEASURES))
            assert err<1e-8,(pool,k,m,actual,row)
            metrics.append(dict(method=m,reference=row['method'],max_abs_difference=err))
        np.savez_compressed(d/f'{pool}-{k}.npz',**arrays)
        dump(d/f'{pool}-{k}-checks.json',metrics)
        print(pool,k,flush=True)
if __name__=='__main__':design(sys.argv[1])
