"""Queue simulations on complete frozen timing panels. All duration arrays are measured."""
from common import *
import collections, argparse, warnings
import numpy as np
sys.path.insert(0,str(ROOT/'experiments/phase3'))
from metrics import measure
KLIST={'Terminal89':(4,9,13,18),'Controlled100':(10,15,20,30),'BFCL800':(10,20,40,80,120)}
SOURCES={'Terminal89':('terminal_items.csv','total_s'),'Controlled100':('controlled_items.csv','total_s'),'BFCL800':('bfcl_items.csv','model_latency_s')}
WLIST=(1,4,8,16)
def sched(t,w):
    count,k=t.shape
    if w==1:return t.sum(1)
    if k<=w:return t.max(1)
    loads=t[:,:w].copy();indices=np.arange(count)
    for j in range(w,k):
        worker=loads.argmin(axis=1);loads[indices,worker]+=t[:,j]
    return loads.max(1)
def permute(t,rng):
    if len(t)==1:t=np.broadcast_to(t,(128,t.shape[1]))
    return np.take_along_axis(t,rng.random(t.shape).argsort(1),axis=1)
def queue(t,ids,routed,route_s,rng):
    parts=[t[np.sort(z,axis=1)] for z in ids]
    orders=[parts,[permute(x,rng) for x in parts]]
    result={}
    for order,qs in zip(('fifo','random_queue_mean'),orders):
        for w in WLIST:
            waves=[sched(v,w) for v in qs];second=waves[1] if routed else np.zeros_like(waves[0])
            wall=waves[0]+second+route_s
            result[w,order]=(wall,waves[0].mean(),second.mean(),len(wall))
    return result
def emit(pool,col=None):
    src,primary=SOURCES[pool];col=col or primary;prefix=pool if col==primary else pool+'-'+col
    items=rows(R/src);d=R/'selections';meta=js(d/(pool+'.json'));names=meta['agents'];ids=meta['items'];n=len(ids)
    lookup={(x['agent'],x['item']):float(x[col]) for x in items if x.get(col) and float(x[col])>0}
    complete=np.array([all((a,i) in lookup for i in ids) for a in names]);ix=np.flatnonzero(complete)
    if not len(ix):return
    first=np.load(d/f'{pool}-{KLIST[pool][0]}.npz');truth=first['truth']
    q1,q2=np.quantile(truth,[1/3,2/3]);tiers=np.where(truth<=q1,'entry',np.where(truth<=q2,'mid','strong'))
    # Common pseudo-random permutations across readers for each agent and budget.
    byagent=[];performance=[];full={};agentwall=[]
    for a in ix:
        t=np.array([lookup[names[a],i] for i in ids])
        full[a]=queue(t,[np.arange(n)[None,:]],False,0,np.random.default_rng(92000+a))
    for k in KLIST[pool]:
        z=np.load(d/f'{pool}-{k}.npz')
        for m in ('Full','Uniform','Medoids','gp-IRT','Static','CAT'):
            pred=truth if m=='Full' else z[m+'_pred'];subsel=None if m=='Full' else z[m+'_sel']
            for group in ('all','entry','mid','strong'):
                jj=ix if group=='all' else ix[tiers[ix]==group]
                if not len(jj):continue
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    score=measure(truth[jj],pred[...,jj]);metric=[float(a) if np.isfinite(a) else None for a in np.nanmean(score,axis=0)]
                performance.append(dict(pool=pool,k=k,method=m,tier=group,agents=len(jj),mae_pp=metric[0],rmse_pp=metric[1],tau_b=metric[2]))
            for a in ix:
                t=np.array([lookup[names[a],i] for i in ids]);sel=np.arange(n)[None,:] if m=='Full' else subsel if m=='Uniform' else subsel[a][None,:]
                routed=m=='CAT';rtime=float(z['route_s'][a]) if routed else 0.
                core=len(z['core']);parts=[sel[:,:core],sel[:,core:]] if routed else [sel]
                sims=full[a] if m=='Full' else queue(t,parts,routed,rtime,np.random.default_rng(20261214+1000*k+a))
                sums=t[sel].sum(axis=1);base=dict(pool=pool,basis=col,k=k,method=m,agent=names[a],tier=tiers[a],actual_score=truth[a])
                byagent.append(base|dict(n=n,selected=sel.shape[1],designs=len(sel),full_h=t.sum()/3600,selected_h=sums.mean()/3600,
                    cumulative_speedup=(t.sum()/sums).mean(),mean_item_ratio=t[sel].mean()/t.mean(),routed_only_ratio=t[parts[-1]].mean()/t.mean() if routed else None,
                    routing_wall_s=rtime,routing_thread_s=float(z['route_thread_s'][a]) if routed else 0))
                for (w,order),(wall,one,two,ndraw) in sims.items():
                    fullwall=full[a][w,order][0].mean()
                    agentwall.append(base|dict(workers=w,queue=order,queue_draws=ndraw,wall_h=wall.mean()/3600,full_wall_h=fullwall/3600,
                        wave1_h=one/3600,wave2_h=two/3600,route_s=rtime,speedup=(fullwall/wall).mean() if m!='Full' else 1.))
    write(R/f'{prefix}-agent-speed.csv',byagent);write(R/f'{prefix}-agent-wall.csv',agentwall);write(R/f'{prefix}-performance.csv',performance)
    print(pool,'complete',len(ix),'/',len(names),flush=True)
def aggregate():
    speed=[];wc=[]
    def avg(g,key):return np.mean([float(r[key]) for r in g]) if all(r.get(key) not in ('',None) for r in g) else None
    for pool in KLIST:
        rs=rows(R/f'{pool}-agent-speed.csv');ww=rows(R/f'{pool}-agent-wall.csv')
        a=collections.defaultdict(list);b=collections.defaultdict(list)
        for r in rs:
            for tier in (r['tier'],'all'):a[r['k'],r['method'],tier].append(r)
        for r in ww:b[r['k'],r['method'],r['workers'],r['queue']].append(r)
        stat={(r['k'],r['method'],r['tier']):r for r in rows(R/f'{pool}-performance.csv')}
        for key,g in a.items():
            r=g[0];row=stat[key].copy()
            for t in ('full_h','selected_h','mean_item_ratio','cumulative_speedup','routed_only_ratio'):row[t]=avg(g,t)
            row.update(n=r['n'],selected=r['selected'],basis=r['basis'],nominal=float(r['n'])/int(r['selected']),ratio_of_mean_hours=row['full_h']/row['selected_h'])
            row['actual_to_nominal']=row['cumulative_speedup']/row['nominal'];speed.append(row)
        for (k,m,w,q),g in b.items():
            row=dict(stat[k,m,'all'],workers=w,queue=q,basis=g[0]['basis'],waves=2 if m=='CAT' else 1)
            for t in ('wall_h','wave1_h','wave2_h','route_s','full_wall_h','speedup'):row[t]=avg(g,t)
            row['ratio_of_mean_hours']=row['full_wall_h']/row['wall_h'];wc.append(row)
    missing='no_public_timestamps'
    for k in (20,40,60):
        for m in ('Full','Uniform','Medoids','gp-IRT','Static','CAT'):
            kp=500 if m=='Full' else k
            for tier in ('all','entry','mid','strong'):
                speed.append(dict(pool='Public500',k=k,n=500,selected=kp,method=m,tier=tier,agents=0,nominal=500/kp,basis=missing))
            for w in WLIST:
                for q in ('fifo','random_queue_mean'):wc.append(dict(pool='Public500',k=k,method=m,workers=w,queue=q,agents=0,basis=missing))
    write(R/'per_benchmark_speedup.csv',speed);write(R/'parallel_wallclock_sim.csv',wc)
if __name__=='__main__':
    aggregate() if sys.argv[1]=='aggregate' else emit(*sys.argv[1:])
