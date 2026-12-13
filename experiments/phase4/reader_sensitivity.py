from analysis import *
from collections import Counter
from scipy.stats import rankdata
rows=readcsv(R/'reader_pairs.csv');ids=[r['instance_id'] for r in rows];agents,y=ev.matrix('public',ids);ds=ev.features(ids)
q=[json.loads(s) for s in (D/'qwen-clean150-profile.jsonl').read_text().splitlines()];assert [r['instance_id'] for r in q]==ids
valid=np.array([r['valid'] and d['valid'] for r,d in zip(q,ds)],bool);rs=[]
for name,v in [('Qwen',q),('DeepSeek',ds)]:
 for subset,mask in [('all',np.ones(len(ds),bool)),('both_valid',valid)]:
    for metric,s in [('difficulty',[-r['b'] for r in v]),('probability',[r['p'] for r in v]),('minus_output_tokens',[-r['output_tokens'] for r in v])]:
        a=auc(y[:,mask],np.array(s)[mask]);finite=a[np.isfinite(a)];rng=np.random.default_rng(SEED);draw=finite[rng.integers(len(finite),size=(2000,len(finite)))].mean(1)
        rs.append(dict(reader=name,items=mask.sum(),subset=subset,feature=metric,mean_auc=np.mean(finite),lo=np.quantile(draw,.025),hi=np.quantile(draw,.975),agents=len(finite)))
dump('reader_validity_sensitivity.csv',rs)
flag={r['agent'] for r in readcsv(R/'flagships.csv') if r['above70']=='True'}
pred=readcsv(R/'CleanReader-predictions.csv')
rs=[]
for k in [15,20,30,45]:
    for name in [MAIN,'Qwen30B 2-View','Qwen difficulty / DS domain']:
        sub=[r for r in pred if int(r['k'])==k and r['method']==name and r['agent'] in flag]
        t=np.array([float(r['actual']) for r in sub]);z=np.array([float(r['estimate']) for r in sub]);ix=np.random.default_rng(SEED).integers(len(t),size=(1000,len(t)))
        vals=measure(t,z)[0];bootv=measure(t[ix],z[ix]);res=dict(k=k,method=name,n=len(t),group='Public500 > 70%',bias_pp=100*(z-t).mean())
        for j,m in enumerate(MEASURES):res.update({m:vals[j],m+'_lo':np.nanquantile(bootv[:,j],.025),m+'_hi':np.nanquantile(bootv[:,j],.975)})
        rs.append(res)
dump('reader_flagship_scores.csv',rs)
