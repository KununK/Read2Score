"""Check the report package against raw receipts and supported comparison budgets."""
import csv,json,re,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.stats import kendalltau, spearmanr
from paths import ROOT,DATA,REPORT,CODE,records,dump,digest
from study import KS
from receipts import available_rows

def verify_bfcl_l2():
    raw=available_rows(ROOT/'outputs/p45-read-bfcl-l2-fullspec-think')
    ids=sorted(raw)
    # Recompute AUROC as concordant positive/negative pairs, including half credit for ties.
    keys=[(round(100*raw[i]['p']),-raw[i]['output_tokens']) for i in ids]
    order={key:n for n,key in enumerate(sorted(set(keys)))}
    scores=np.array([order[key] for key in keys])
    truth=records(ROOT/'data/phase4/bfcl-matrix.csv')
    au=[]
    for row in truth:
        passed=np.array([row[i]=='1' for i in ids])
        if passed.all() or not passed.any():continue
        neg=np.sort(scores[~passed]); pos=scores[passed]
        au.append((neg.searchsorted(pos,'left')+neg.searchsorted(pos,'right')).mean()/(2*len(neg)))
    reference=next(r for r in records(REPORT/'BFCL800-auc.csv') if (r['pool'],r['arm'],r['group'],r['score'])==('BFCL800','L2','all','difficulty'))
    assert len(au)==int(reference['defined']) and abs(np.mean(au)-float(reference['mean']))<1e-12
    estimates=records(REPORT/'BFCL800-predictions.csv'); errors=[]
    for row in records(REPORT/'BFCL800-metrics.csv'):
        if row['method'] not in {'CAT/L2','Static/L2','CAT/L2+Domain','Static/L2+Domain'}:continue
        subset=[e for e in estimates if (e['method'],e['k'])==(row['method'],row['k'])]
        assert len(subset)==len(truth)
        t,p=[np.round([float(e[k]) for e in subset],12) for k in ('actual','estimate')]
        diff=(p-t)*100
        values=[np.mean(abs(diff)),np.sqrt(np.mean(diff**2)),kendalltau(t,p).statistic,spearmanr(t,p).statistic]
        errors.extend(abs(v-float(row[k])) for v,k in zip(values,('mae','rmse','tau','rho')))
    assert len(errors)==48 and max(errors)<1e-9
    return dict(pairwise_auc=float(np.mean(au)),nonconstant_configurations=len(au),
                score_statistics=len(errors),max_score_metric_difference=float(max(errors)))
def validate():
    summary=json.loads((REPORT/'summary.json').read_text())
    coverage=summary['bfcl_l2_coverage']
    if coverage['missing']==0:
        assert coverage['received']==800 and sorted(coverage['groups'].values())==[200]*4
        assert coverage['original_receipts']+coverage['resumed_receipts']==800
        r=[v for v in records(REPORT/'packet_hashes.csv') if v['pool']=='BFCL800' and v['arm']=='L2']
        audit={v['id']:v['l2'] for v in records(REPORT/'bfcl_fields_audit.csv')}
        assert len(r)==800 and {v['id']:v['message_sha256'] for v in r}==audit
        for name in ('metrics','paired','predictions'):
            main=records(REPORT/('BFCL800-'+name+'.csv'))
            matched=records(REPORT/('bfcl_l2_matched_'+name+'.csv'))
            assert [dict(v,pool='BFCL available L2') for v in main]==matched
        l2=[v for v in records(REPORT/'BFCL800-profiles.csv') if v['arm']=='L2']
        assert sorted(int(v['items']) for v in l2)==[200]*4+[800]
        assert sum(int(v['valid']) for v in l2 if v['slice']=='all')==sum(b['valid'] for b in coverage['batches'])
    for pool,n,agents in [('Clean150',150,67),('Terminal89',89,62),('BFCL800',800,109)]:
        met=records(REPORT/(pool+'-metrics.csv'))
        for k in KS[pool]:
            arms={'Clean150':['DS-ON','DS-OFF','Q14-ON','Q14-OFF','Q30-OFF'], 'Terminal89':['L0','L0-cap','L1','L2'],'BFCL800':['L0','L0-cap','L0-Think','L1','L2','L2+Domain']}[pool][:]
            if pool=='BFCL800' and summary['bfcl_l2_coverage']['missing']:
                arms=[a for a in arms if a not in ('L2','L2+Domain')]
                assert all((REPORT/('bfcl_l2_matched_'+s+'.csv')).exists() for s in ('metrics','auc','effect'))
            if pool=='Clean150' and summary['qwen_trigger']['triggered']:arms.append('Q14-grounded')
            methods={'Uniform','Category-Stratified','Prompt-Medoids','gp-IRT','Outcome-KRR'}|{s+'/'+a for s in ['CAT','Static'] for a in arms}
            if pool=='BFCL800':methods.add('gp-IRT grouped')
            at=[r for r in met if int(r['k'])==k];assert methods<={r['method'] for r in at}
            assert all(int(r['items'])==n and int(r['agents'])==agents for r in at)
        pp=records(REPORT/(pool+'-profiles.csv'));assert all(0<=int(r['valid'])<=int(r['items']) for r in pp)
        if pool=='BFCL800':assert len({r['slice'] for r in pp})==5
    paths=[]
    for doc in ['report.md','tables.md']:
        links=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',(REPORT/doc).read_text())
        for link in links:
            if link.startswith(('https://','http://','#')):continue
            p=REPORT/link.split('#')[0];assert p.exists(),(doc,link);paths.append(link)
    sizes={}
    for name in ('fig7_thinking_mechanism_2x2','fig8_multibench_ablation'):
        p=REPORT/(name+'.png')
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:sizes[name]=im.size;assert min(im.size)>1600
        assert (REPORT/(name+'.pdf')).read_bytes()[:4]==b'%PDF'
    checks=json.loads((REPORT/'checks.json').read_text())
    if not coverage['missing']:checks['independent_bfcl_l2_reproduction']=verify_bfcl_l2()
    checks.update(report_links_checked=len(paths),broken_report_links=0,figure_pixels=sizes)
    dump(REPORT/'checks.json',checks)
    summary['checks']=checks;dump(REPORT/'summary.json',summary)
    files={p.name:digest(p.read_bytes()) for p in sorted(REPORT.iterdir()) if p.is_file() and p.name!='sha256.json'}
    dump(REPORT/'sha256.json',files)
    print('Verified',len(files),'files,',len(paths),'relative links, image dimensions',sizes)
if __name__=='__main__':validate()
