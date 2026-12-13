"""Evaluate paired L2 evidence on precisely the items with a final model receipt."""
from collections import Counter,defaultdict
import json
import numpy as np
from paths import ROOT,DATA,P4,REPORT,dump,csvout,records,lines
from study import ORDER,ARMS,OUT,pick,profile,frozen,aggregate,SEED,domain_scales
from receipts import available_rows
def main():
    base=OUT/'p45-read-bfcl-l2-fullspec-think'
    full=available_rows(base)
    ids=[i for i in ORDER['BFCL800'] if i in full]; missing=[i for i in ORDER['BFCL800'] if i not in full]
    assert set(ids)==set(full)
    original=json.loads((base/'run.json').read_text())
    batches=[]
    for folder in [base,*sorted(OUT.glob(base.name+'-recovery-*')),*sorted(OUT.glob(base.name+'-transport-retry*'))]:
        cfg=json.loads((folder/'run.json').read_text())
        assert all(cfg.get(k)==original.get(k) for k in ('system','model','endpoint','temperature','max_tokens','thinking'))
        saved=[json.loads(p.read_text()) for p in (folder/'items').glob('*.json')]
        received=[r for r in saved if r.get('finish')]
        batches.append(dict(run=folder.name,received=len(received),valid=sum(r['valid'] for r in received),
                            finish_reasons=dict(Counter(r['finish'] for r in received)),
                            groups=dict(Counter(r['id'].rsplit('_',1)[0] for r in received))))
    assert sum(b['received'] for b in batches)==len(ids)
    d=dict(expected=800,received=len(ids),missing=len(missing),groups=dict(Counter(i.rsplit('_',1)[0] for i in ids)),missing_ids=missing,
           original_reason='HTTP 402 insufficient_balance_error',original_receipts=batches[0]['received'],
           original_missing=800-batches[0]['received'],resumed_receipts=len(ids)-batches[0]['received'],batches=batches)
    dump(DATA/'bfcl_l2_coverage.json',d);dump(REPORT/'bfcl_l2_coverage.json',d)
    audit=pick(records(DATA/'bfcl_fields_audit.csv'),ids,'id');cats=np.array([r['category'] for r in audit])
    mat=records(P4/'bfcl-matrix.csv');agents=[r['agent'] for r in mat];y=np.array([[int(r[i]) for i in ids] for r in mat],float)
    tables=defaultdict(list);armrows={}
    for arm,run in ARMS['BFCL800'].items():
        raw=list(full.values()) if arm=='L2' else lines(OUT/run/'results.jsonl')
        rows=pick(raw,ids,'id');hashkey='l1' if arm=='L1' else 'l2' if arm=='L2' else 'l0'
        for r,a in zip(rows,audit):r['input_sha256']=a[hashkey]
        profile('BFCL available L2',arm,rows,agents,y,tables,slices={c:cats==c for c in set(cats) if (cats==c).sum()>=15});armrows[arm]=rows
    for name in ('auc','profiles','items'):csvout(REPORT/('bfcl_l2_matched_'+name+'.csv'),tables[name])
    results=[]
    for name,ix in [('all',np.ones(len(ids),bool))]+[(c,cats==c) for c in sorted(set(cats)) if (cats==c).sum()>=15]:
        vals=[]
        for arm in ('L1','L2'):
            b=-np.array([r['b'] for r in armrows[arm]]);vals.append(frozen.auc(y[:,ix],b[ix]))
        delta=vals[1]-vals[0];delta=delta[np.isfinite(delta)]
        lo,hi=np.quantile(np.random.default_rng(frozen.SEED).choice(delta,(2000,len(delta))).mean(1),[.025,.975])
        results.append(dict(slice=name,n=int(ix.sum()),defined=len(delta),difference='L2 minus L1',delta=delta.mean(),lo=lo,hi=hi))
    csvout(REPORT/'bfcl_l2_matched_effect.csv',results)
    if not missing:
        # The matched pool now equals the full pool. Replace the earlier 408-item exports.
        metrics=records(REPORT/'BFCL800-metrics.csv')
        assert any(r['method']=='CAT/L2+Domain' for r in metrics) and all(int(r['items'])==len(ids) for r in metrics)
        for name in ('metrics','predictions','paired'):
            rows=metrics if name=='metrics' else records(REPORT/('BFCL800-'+name+'.csv'))
            csvout(REPORT/('bfcl_l2_matched_'+name+'.csv'),[dict(r,pool='BFCL available L2') for r in rows])
        return
    tasks=pick(json.loads((P4/'bfcl-input.json').read_text()),ids,'id')
    spaces={arm:frozen.UniversalMap(tasks,{r['id']:r for r in rr}) for arm,rr in armrows.items()}
    spaces.update(domain_scales(spaces['L2'],tasks,ids))
    fits=frozen.ev.history_sets(y,frozen.ev.oof(len(y)),None,120);n=len(ids);out=defaultdict(list)
    for k in (40,80,120):
        pred={}
        for arm,space in spaces.items():
            for method,shared in [('CAT',.75),('Static',1.)]:
                pred[method+'/'+arm]=space.estimate(y,k,**(frozen.PARAM|{'shared':shared}))['rasch']
        for mode,groups in [('Uniform',[np.arange(n)]),('Category-Stratified',frozen.cells(spaces['L0'].repo))]:
            pred[mode]=frozen.draw_stratified(groups,k,n,1000,np.random.default_rng(SEED+n+k))@y.T
        sel,ass=frozen.medoids(spaces['L0'].text_distance,k);pred['Prompt-Medoids']=y[:,sel]@(np.bincount(ass)/n)
        for _,index,h in fits:
            fit=h.deterministic(y[index],k)[0]
            for name in ('gp-IRT','Outcome-KRR'):pred.setdefault(name,np.empty(len(y)))[index]=fit[name]
        aggregate('BFCL available L2',k,agents,y,pred,out)
    for name in ('metrics','predictions','paired'):csvout(REPORT/('bfcl_l2_matched_'+name+'.csv'),out[name])
if __name__=='__main__':main()
