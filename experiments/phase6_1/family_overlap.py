"""Separate identical input trees from agreement about which evidence to read."""
from itertools import combinations
import numpy as np
from family_profiles import D,O,REPORT,SEED,DS,AST,LUN,CLEAN,rows,write,js
from family_analysis import B


def read(r):
    uid=r['item_id']
    if r['reader']==DS:
        rec=js(O/'p51-reader-treefile2call-dsflash-clean150/tasks'/uid/'result.json')
        assert rec['workspace_status']==''
    else:
        rec=js(O/('p61-read-'+r['reader'].lower()+'-Clean150/items')/(uid+'.json'))
        assert rec['clean']
    assert rec['base_commit'] and len(rec['files'])<=5
    paths={a['path']:a['sha256'] for a in rec['files']}
    assert len(paths)==len(rec['files'])
    events=sorted(rec['calls']+rec.get('rejected',[]),key=lambda c:c.get('start',0))
    stage2=next(c['messages_sha256'] for c in events if c.get('final') or c.get('stage')=='final')
    return (rec['base_commit'],rec['tree_sha256'],events[0]['messages_sha256']),paths,stage2


def main():
    scores={}
    for r in rows(D/'family_profiles.csv'):
        if r['pool']==CLEAN and r['reader'] in (DS,AST,LUN):
            scores.setdefault(r['item_id'],{})[r['reader']]=read(r)
    assert len(scores)==150
    cols=[]
    for uid,rec in scores.items():
        assert len(rec)==3 and len({v[0] for v in rec.values()})==1
        for left,right in combinations((DS,AST,LUN),2):
            x,y=rec[left][1],rec[right][1]
            common=x.keys()&y.keys()
            allpaths=x.keys()|y.keys()
            same=sum(x[p]==y[p] for p in common)
            assert (rec[left][2]==rec[right][2])==(list(x.items())==list(y.items()))
            cols.append(dict(item_id=uid,left=left,right=right,left_files=len(x),right_files=len(y),
                 shared_paths=len(common),shared_digest=same,union=len(allpaths),
                 jaccard=len(common)/len(allpaths) if allpaths else None,
                 first_same=int(bool(x and y) and next(iter(x))==next(iter(y))),
                 same_set=int(bool(allpaths) and x.keys()==y.keys()),
                 same_sequence_and_digest=int(bool(allpaths) and list(x.items())==list(y.items()))))
    write(REPORT/'family_files_by_task.csv',cols)
    summary=[]
    idx=np.random.default_rng(SEED).integers(150,size=(B,150))
    for a,b in combinations((DS,AST,LUN),2):
        data=[r for r in cols if r['left']==a and r['right']==b]
        def total(k):return sum(r[k] for r in data)
        jac=np.array([r['jaccard'] if r['jaccard'] is not None else np.nan for r in data])
        lo,hi=np.percentile(np.nanmean(jac[idx],axis=1),[2.5,97.5])
        summary.append(dict(left=a,right=b,identical_locator_messages=len(data),jaccard=np.nanmean(jac),
                       lo95=lo,hi95=hi,n_jaccard=np.isfinite(jac).sum(),shared_any=sum(r['shared_paths']>0 for r in data),
                       first_same=total('first_same'),same_set=total('same_set'),
                       same_sequence_and_digest=total('same_sequence_and_digest'),left_files=total('left_files'),
                       right_files=total('right_files'),shared_paths=total('shared_paths'),shared_digest=total('shared_digest')))
    write(REPORT/'family_files.csv',summary)


if __name__=='__main__':main()
