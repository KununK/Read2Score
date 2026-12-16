"""Separate estimated item difficulty used for routing from the Rasch readout, with no further model calls."""
from contrast61 import *
from scipy.special import expit
from scipy.stats import rankdata
def predict(y,sel,b):
    labels=np.take_along_axis(y,sel,axis=1)
    lo=np.full(len(y),-30.);hi=-lo
    for _ in range(60):
        t=(lo+hi)/2
        score=(labels-expit(t[:,None]-.5*b[sel])).sum(1)-.25*t
        lo=np.where(score>0,t,lo);hi=np.where(score>0,hi,t)
    P=expit(t[:,None]-.5*b)
    predicted=P.mean(1);actual=y.mean(1)
    shift=labels.mean(1)-actual
    assumed=np.take_along_axis(P,sel,axis=1).mean(1)-predicted
    prior=.25*t/sel.shape[1]
    assert abs(predicted-actual-shift+assumed+prior).max()<1.e-9
    return predicted,shift,assumed,prior
def run():
    out=[];attribution=[]
    for pool in ['Clean150','Terminal89','GAIA165','TAU-Airline50','CORE45']:
        items,people,y,folds=panel(pool)
        ix,ref=draw(y)
        arms=defaultdict(list);b={}
        for r in records(pool):
            if r['reader'] in ('DS','Astra'):arms[r['k'],r['method'],r['reader']].append(r)
        if not any(a[2]=='Astra' for a in arms):continue
        for arm in ('DS','Astra'):b[arm]=np.load(DATA/pool/(arm+'.npz'))['b']
        for k,md in sorted(set(x[:2] for x in arms)):
            a={};s={};truth=y.mean(axis=1)
            for sel in ('DS','Astra'):
                group=sorted(arms[k,md,sel],key=lambda r:r['index'])
                chosen=np.array([sum(r['waves'],[]) for r in group])
                s[sel]=chosen
                for readout in ('DS','Astra'):
                    pred,shift,assumed,prior=predict(y,chosen,b[readout])
                    if sel==readout:assert abs(pred-[r['estimate'] for r in group]).max()<1e-9
                    absolute=100*abs(pred-truth)
                    a[sel,readout]=np.r_[absolute.mean(),100*abs(pred[ix]-ref).mean(1)]
                    out.append(dict(dataset=pool,k=k,method=md,selector=sel,readout=readout,
                        mae=absolute.mean(),bias=100*(pred-truth).mean(),empirical_selected_shift_pp=100*shift.mean(),
                        modeled_shift_pp=100*assumed.mean(),ridge_correction_pp=100*prior.mean()))
            d=a['DS','DS'];z=a['Astra','Astra'];p=a['Astra','DS'];q=a['DS','Astra']
            jacc=np.mean([len(set(i)&set(j))/len(set(i)|set(j)) for i,j in zip(s['DS'],s['Astra'])])
            parts={'total':z-d,'selection_effect':.5*(p-d+z-q),'readout_effect':.5*(q-d+z-p)}
            assert np.allclose(parts['total'],parts['selection_effect']+parts['readout_effect'])
            tests=[dict(dataset=pool,k=k,method=md,jaccard=jacc,term=key,**desc(x[1:],x[0])) for key,x in parts.items()]
            holm(tests);attribution+=tests
    write(R/'reader_swaps.csv',out);write(R/'reader_swap_effects.csv',attribution)
    for pool in sorted(set(x['dataset'] for x in attribution)):
        g=[x for x in attribution if x['dataset']==pool and x['method']==STATIC]
        print(pool,'Static',[(key,round(np.mean([x['delta'] for x in g if x['term']==key]),3)) for key in parts],
              'mean Jaccard',round(np.mean([x['jaccard'] for x in g]),3))
if __name__=='__main__':run()
