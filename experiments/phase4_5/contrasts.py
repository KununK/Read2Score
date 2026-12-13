"""Matched submission contrasts and threshold/censoring diagnostics."""
from collections import Counter,defaultdict
import csv,json
import numpy as np
from paths import ROOT,DATA,OLD,REPORT,records,lines,csvout,dump
from study import frozen,profile,FLAGSHIPS,SEED,ORDER,pick
from scipy.stats import rankdata

def history():
    with (REPORT.parent/'12_11_phase2/swe_pairs.csv').open(encoding='utf-8-sig') as f:
        rs=[r for r in csv.DictReader(f) if r['method']=='b2']
    ids=[r['instance_id'] for r in rs if r['agent']=='dsflash-h150']
    agents,y=frozen.ev.matrix('public',ids)
    ref=next(np.array([int(r[i]) for i in ids],float) for r in frozen.ev.load('controlled') if r['agent']=='DS-Flash-H150')
    out=defaultdict(list);h150=[]
    base=frozen.ev.features(ids)
    for grp,label in [('dsflash-h150','DS-ON'),('dsflash-cross','DS-OFF cross'),('dsflash-nothink','DS-OFF self')]:
        sample=pick([r for r in rs if r['agent']==grp],ids,'instance_id')
        rows=[]
        for r in sample:
            source=ROOT/'outputs'/r['read_source']/'tasks'/r['instance_id']
            raw=json.loads((source/'result.json').read_text())
            rr=sum(((c.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens',0) for c in raw['model_requests'])
            rows.append(dict(id=r['instance_id'],p=float(r['p']),valid=r['valid']=='True',reasoning_tokens=rr,
                             output_tokens=int(r['read_output']),calls=int(r['read_calls']),repo_actions=frozen.behavior(source)['actions'],
                             forced=r['forced']=='True',strict=r['valid']=='True',clean=raw['workspace_status']==[]))
        profile('First100',label,rows,agents,y,out,[r['b'] for r in base])
        for truth_name,z in [('H150 truth',ref),('original paired truth',np.array([int(r['label']) for r in sample]))]:
            for col,score in [('p',[r['p'] for r in rows]),('-b',[-r['b'] for r in rows])]:
                res=frozen.auc(z[None,:],np.asarray(score))[0]
                h150.append(dict(arm=label,truth=truth_name,n=len(z),actual=z.mean(),score=col,auc=res))
    for k,v in out.items():csvout(REPORT/('First100-'+k+'.csv'),v)
    csvout(REPORT/'first100_h150.csv',h150)

def effects(pool,rows,agents,y):
    # Same item set and same nonconstant submissions in each paired comparison.
    arms={r['arm'] for r in rows}
    contrasts={'Clean150':[('DS-ON','DS-OFF'),('Q14-ON','Q14-OFF'),('Q14-ON','DS-ON'),('Q14-OFF','DS-OFF'),('Q14-grounded','Q14-ON'),('Q14-ON','Q30-OFF')],
               'First100':[('DS-ON','DS-OFF cross'),('DS-ON','DS-OFF self')],
               'Terminal89':[('L0-cap','L0'),('L1','L0-cap'),('L1','L0'),('L2','L1')],
               'BFCL800':[('L0-cap','L0'),('L0-Think','L0-cap'),('L0-Think','L0'),('L1','L0-Think'),('L2','L1')]}[pool]
    by={a:[r for r in rows if r['arm']==a] for a in arms}
    n=y.shape[1];groups={'all':np.ones(len(y),bool)}
    if pool in ('Clean150','First100'):groups['flagship']=np.array([a in FLAGSHIPS for a in agents])
    results=[]
    def record(a,b,mask,z,scope,score):
        for g,gm in groups.items():
            vals=z[gm & np.isfinite(z)]
            if not len(vals):continue
            d=vals.mean()
            bs=np.random.default_rng(SEED).choice(vals,(2000,len(vals))).mean(1)
            lo,hi=np.quantile(bs,[.025,.975]);pv=(1+np.count_nonzero(abs(bs-d)>=abs(d)-1e-12))/(len(bs)+1)
            results.append(dict(pool=pool,left=a,right=b,group=g,sample=scope,score=score,items=int(mask.sum()),agents=len(vals),
                                delta=d,lo=lo,hi=hi,p=pv))
    def values(arm,mask,key):
        sign=-1 if key=='b' else 1
        return frozen.auc(y[:,mask],sign*np.array([float(r[key]) for r in by[arm]])[mask])
    def valid(a):return np.array([r['valid'] in ('True','1') for r in by[a]])
    for a,b in contrasts:
        if a not in arms or b not in arms:continue
        assert [r['id'] for r in by[a]]==[r['id'] for r in by[b]]
        for scope,mask in [('all',np.ones(n,bool)),('both valid',valid(a)&valid(b))]:
            for key in ('b','p'):
                record(a,b,mask,values(a,mask,key)-values(b,mask,key),scope,key)
    if {'Q14-ON','Q14-OFF','DS-ON','DS-OFF'}<=arms:
        for mask,scope in [(np.ones(n,bool),'all'),(valid('Q14-ON')&valid('Q14-OFF')&valid('DS-ON')&valid('DS-OFF'),'all four valid')]:
            for key in ('b','p'):
                delta=values('DS-ON',mask,key)-values('DS-OFF',mask,key)-values('Q14-ON',mask,key)+values('Q14-OFF',mask,key)
                record('DS ON−OFF','Q14 ON−OFF',mask,delta,scope,key)
    for g in groups:
        for scope in {r['sample'] for r in results}:
            for key in ('p','b'):
                sel=sorted((r for r in results if (r['group'],r['sample'],r['score'])==(g,scope,key)),key=lambda r:r['p'])
                prev=0.
                for j,r in enumerate(sel):
                    prev=max(prev,min(1.,r['p']*(len(sel)-j)));r['p_holm']=prev
    return results

def run():
    history()
    result=[]
    for pool in ('Clean150','First100','BFCL800','Terminal89'):
        if not (REPORT/(pool+'-items.csv')).exists():continue
        rows=records(REPORT/(pool+'-items.csv'));ids=[r['id'] for r in rows if r['arm']==rows[0]['arm']]
        if pool in ('Clean150','First100'):agents,y=frozen.ev.matrix('public',ids)
        else:
            mat=records(ROOT/'data/phase4'/('bfcl-matrix.csv' if pool=='BFCL800' else 'terminal-matrix.csv'))
            agents=[r['agent'] for r in mat];y=np.array([[int(r[i]) for i in ids] for r in mat],float)
        result+=effects(pool,rows,agents,y)
    csvout(REPORT/'auc_paired.csv',result)

if __name__=='__main__':run()
