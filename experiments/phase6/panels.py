"""Phase 6 cohorts; preserve historical order and never expose target outcomes to Stage A."""
from base import *
import sys,copy
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import rankdata
sys.path.insert(0,str(ROOT/'experiments/phase5'))
import evaluate_phase5 as p5
f=p5.frozen
SEED=20261211
assert f.SEED==SEED and f.PARAM==dict(alpha=.5,shared=.75,diversity=.5)
STATIC='Read2Score-Static'
CAT='Read2Score-MoE-CAT'
FLUID='Fluid-IRT-CAT'
OLD={'Public500':(20,40,60),'Rest400':(20,40,60),'Controlled100':(10,15,20,30),'Terminal89':(4,9,13,18),'BFCL800':(10,20,40,80,120)}
NEW={'GAIA165':(8,16,20,33),'TAU-Airline50':(5,10,15,20),'CORE45':(5,9,14)}
PTA='PTA-Verified70'
KS=OLD|NEW|{PTA:(20,40,60)}
CACHE=O/'p6-final'
def new_space(pool,arm,ids):
    tasks=p5.pick(js(A/(arm+'.json')),ids,'id')
    scores=p5.pick(js(A/(arm+'-ratings.json')),ids,'id')
    assert len({r['model'] for r in scores})==1
    for r,t in zip(scores,tasks):
        assert r['input_sha256']==t['sha256']==sha(encode(t['packet']))
    p5.ranks(scores)
    template=f.UniversalMap(tasks,{i:dict(p=.5,valid=True,output_tokens=0) for i in ids})
    def struct(u):
        pct=rankdata(np.asarray(u),axis=0)/len(tasks)
        return cdist(pct,pct,metric='cityblock')/pct.shape[1]
    original=[[len(t['text']),t.get('turns',1),int(chr(96)*3 in t['text'])] for t in tasks]
    template.domain_distance+=.2*(struct([t['structure'] for t in tasks])-struct(original))
    space=p5.cooked_space(template,scores,False)
    assert np.allclose(space.b[~space.valid],0) and np.allclose(space.dist,space.dist.T)
    evidence=[dict(item=uid,category=space.repo[j],valid=int(space.valid[j]),p=scores[j]['p'],output_tokens=scores[j]['output_tokens'],b=space.b[j],structure=encode(tasks[j]['structure']),inputs_sha256=scores[j]['input_sha256']) for j,uid in enumerate(ids)]
    frozen=A/(arm+'-frozen.csv')
    if frozen.exists():
        old=readcsv(frozen)
        assert [r['item'] for r in old]==ids and np.array_equal([float(r['b']) for r in old],space.b)
    else:writecsv(frozen,evidence)
    return space
def get(pool,strict=False):
    if pool==PTA:
        with np.load(D/'pta/aligned.npz') as pts:
            ids=pts['items'].tolist();names=pts['agents'].tolist();y=pts['y'].astype(float)
            assert np.array_equal(pts['folds'],f.ev.oof(len(names)))
        ref,_,_,space,dist=get('Public500')
        assert ids==list(ref) and len(names)==70 and y.shape==(70,500)
        return ids,names,y,space,dist
    if pool in OLD:
        ids=p5.ORDER[pool]
        if pool in ('Terminal89','BFCL800'):
            key='terminal' if pool=='Terminal89' else 'bfcl'
            tasks=p5.pick(js(p5.P4/(key+'-input.json')),ids,'id')
            template=f.UniversalMap(tasks,{i:dict(p=.5,valid=True,output_tokens=0) for i in ids})
            arm='L2' if key=='terminal' else 'L2-cleanprompt'
            space=p5.cooked_space(template,p5.packets(pool,ids)[arm],False)
            if pool=='BFCL800':space=p5.domain_scales(space,tasks,ids)['L2+Domain']
            matrix=readcsv(p5.P4/(key+'-matrix.csv'));dist=template.text_distance
        else:
            from swe6 import swe_space
            space=swe_space(ids)
            raw=f.read_table(ROOT/'data/verified-78f471b.parquet',columns=['instance_id','problem_statement']).to_pylist()
            dist=f.issue_distance([r['problem_statement'] for r in p5.pick(raw,ids,'instance_id')])
            names,y=f.ev.matrix('controlled' if pool=='Controlled100' else 'public',ids)
            return ids,names,y,space,dist
    else:
        d=D/'hal'/pool;ids=js(d/'item_ids.json');space=new_space(pool,pool,ids);dist=space.text_distance
        prefix='listed_' if strict=='listed' else 'strict_' if strict else ''
        matrix=readcsv(d/(prefix+'matrix.csv'))
    agents=[r['agent'] for r in matrix]
    y=np.array([[int(r[i]) for i in ids] for r in matrix],float)
    assert len(agents)==len(set(agents)) and np.isin(y,[0,1]).all()
    return ids,agents,y,space,dist
if __name__=='__main__':
    for arm in sys.argv[1:]:
        pool=arm.removesuffix('-L1');s=new_space(pool,arm,js(D/'hal'/pool/'item_ids.json'))
        print(arm,len(s.b),s.valid.sum(),len(s.strata))
