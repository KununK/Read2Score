from analysis import *
from collections import Counter
import hashlib,re
RNG=np.random.default_rng(20261212)
def bounds(a):return list(map(float,np.nanquantile(a,[.025,.975])))
def mean_ci(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    z=a[RNG.integers(len(a),size=(2000,len(a)))].mean(1)
    return dict(n=len(a),mean=float(a.mean()),lo=bounds(z)[0],hi=bounds(z)[1])
def per_auc_ci(y,b):
    pos=-b[y==1];neg=-b[y==0];order=(pos[:,None]>neg)+.5*(pos[:,None]==neg)
    # Independent resampling of positive and negative tasks preserves label counts.
    w=RNG.multinomial(len(pos),np.ones(len(pos))/len(pos),size=1000)
    v=RNG.multinomial(len(neg),np.ones(len(neg))/len(neg),size=1000)
    return bounds(((w@order)*v).sum(1)/(len(pos)*len(neg)))
def tables():
    ids=[r['instance_id'] for r in jsonl(ev.PROFILE)]
    _,dy=ev.matrix('development',ids[:100]);dev=[]
    label=pdist(dy.T,'hamming')
    for scope,rr in [('first100',ev.features(ids[:100])),('global500',jsonl(ev.PROFILE)[:100])]:
        full=Map(rr).dist
        vec={k:squareform(3*full-2*Map(rr,k).dist,checks=False) for k in ['domain','interaction','difficulty']}
        for count in (1,2,3):
            for ks in combinations(vec,count):
                v=np.mean([vec[k] for k in ks],axis=0);dev.append(dict(rank_scope=scope,views='+'.join(ks),pearson=pearsonr(v,label).statistic,spearman=spearmanr(v,label).statistic))
    dump('development_views.csv',dev)
    agents,y=ev.matrix('public',ids);tr=y.mean(1);order=np.lexsort((np.array(agents),-tr));b=np.array([r['b'] for r in ev.features(ids)])
    tiers=np.array_split(order,3); panorama=[]
    for name,subset in [('Public500',np.arange(500)),('Rest400',np.arange(100,500))]:
        bsub=np.array([r['b'] for r in ev.features([ids[i] for i in subset])])
        for tier,group in zip(['Top','Mid','Entry'],tiers):
            for q,chunk in enumerate(np.array_split(np.lexsort((subset,bsub)),5),1):
                obs=y[np.ix_(group,subset[chunk])]
                wi=RNG.multinomial(len(group),np.full(len(group),1/len(group)),size=2000)
                wj=RNG.multinomial(len(chunk),np.full(len(chunk),1/len(chunk)),size=2000)
                lo,hi=bounds(((wi@obs)*wj).sum(1)/(len(group)*len(chunk)))
                panorama.append(dict(pool=name,tier=tier,q=q,agents=len(group),tasks=len(chunk),rate=obs.mean(),lo=lo,hi=hi))
    dump('staircase.csv',panorama)
    pred=readcsv(R/'Public500-predictions.csv'); routes=readcsv(R/'Public500-routes.csv'); fields={r['agent']:r for r in ev.load('submissions')}
    flags=[];flag=set(order[:15])|set(np.flatnonzero(tr>=.7))
    for rank,j in enumerate(order,1):
        if j not in flag:continue
        a=agents[j];au=auc(y[j:j+1],-b)[0];lo,hi=per_auc_ci(y[j],b)
        for p in (r for r in pred if r['agent']==a and r['method']==MAIN):
            route=next(x for x in routes if x['agent']==a and x['k']==p['k']);flags.append(dict(rank=rank,agent=a,name=fields[a]['name'],actual=tr[j],top15=rank<=15,above70=tr[j]>.7,k=p['k'],auc=au,auc_lo=lo,auc_hi=hi,estimate=p['estimate'],bias_pp=p['bias_pp'],mae_pp=p['expected_ae_pp'],residual_unseen_pp=route['unseen_residual_pp'],ece_unseen_pp=route['binned_ece_unseen_pp']))
    dump('flagships.csv',flags)
    transfer=[];flag70={agents[i] for i in range(len(agents)) if tr[i]>.70}
    for pool in ['Public500','Rest400','Clean150','Strict500','Controlled100','BFCL800','Terminal89','CleanReader']:
        f=R/(pool+'-transfer.csv')
        if not f.exists():continue
        raw=readcsv(f)
        for rd in sorted({r['reader'] for r in raw}):
            rs=[r for r in raw if r['reader']==rd]
            for group,subset in [('all',rs)]+([('public_gt70',[r for r in rs if r['agent'] in flag70])] if pool in ('CleanReader','Clean150','Public500') else []):
                transfer.append(dict(pool=pool,reader=rd,group=group,agents=len(subset),**mean_ci([float(r['auc']) for r in subset])))
    dump('auc_summary.csv',transfer)
def sensitivity():
    pref=readcsv(R/'terminal-profile.csv');b=np.array([float(r['b']) for r in pref]);ids=[r['id'] for r in pref]; sens=[]
    means=readcsv(D/'terminal-mean.csv');truth={r['agent']:np.mean([float(r[i]) for i in ids]) for r in means}
    for name in ('matrix','repeat2'):
        rs=readcsv(D/f'terminal-{name}.csv');y=np.array([[int(r[i]) for i in ids] for r in rs]);avgscore=np.array([truth[r['agent']] for r in rs]); read=auc(y,-b)
        sens.append(dict(design=name,agents=len(rs),true_avg=y.mean(),mean_trials_avg=avgscore.mean(),trial_versus_pooled_mae=abs(y.mean(1)-avgscore).mean()*100,tau_trial_versus_pooled=measure(avgscore,y.mean(1))[0,2],auc=np.nanmean(read)))
    dump('terminal_trial_sensitivity.csv',sens)
def reader_info():
    path=ROOT/'outputs/p4-reader-qwen30b-clean150'
    if not (path/'parse_audit.json').exists():return
    rr=readcsv(R/'reader_pairs.csv');a=np.array([float(r['b_ds']) for r in rr]);b=np.array([float(r['b_qwen']) for r in rr]); ix=RNG.integers(len(a),size=(2000,len(a)))
    def corr(x,y):
        xc=x-x.mean(axis=1,keepdims=True);yc=y-y.mean(axis=1,keepdims=True);return (xc*yc).sum(1)/np.sqrt((xc*xc).sum(1)*(yc*yc).sum(1))
    from scipy.stats import rankdata
    cor=[]
    for label,sel in [('all',np.ones(len(a),bool)),('valid_qwen',np.array([int(r['valid'])==1 for r in rr]))]:
        x=a[sel];y=b[sel];ix=RNG.integers(len(x),size=(2000,len(x)))
        for name,xx,yy in [('pearson',x[ix],y[ix]),('spearman',rankdata(x[ix],axis=1),rankdata(y[ix],axis=1))]:
            lo,hi=bounds(corr(xx,yy));cor.append(dict(subset=label,metric=name,r=pearsonr(x,y).statistic if name=='pearson' else spearmanr(x,y).statistic,lo=lo,hi=hi,n=len(x)))
    dump('reader_correlation.csv',cor)
    raw=readcsv(R/'CleanReader-transfer.csv');lookup={(r['reader'],r['agent']):float(r['auc']) for r in raw}
    flags={r['agent'] for r in readcsv(R/'flagships.csv') if r['above70']=='True'}
    forgroup=[]
    for group in ['all','public_gt70']:
        names=[r['agent'] for r in raw if r['reader']=='DeepSeek' and (group=='all' or r['agent'] in flags)]
        delta=[lookup['Qwen30B',a]-lookup['DeepSeek',a] for a in names];forgroup.append(dict(group=group,**mean_ci(delta)))
    dump('reader_auc_difference.csv',forgroup)
if __name__=='__main__':tables();sensitivity();reader_info()
