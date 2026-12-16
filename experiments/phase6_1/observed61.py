"""Check the identity between the 1PL MAP score equation and observed replacement."""
from contrast61 import *
from scipy.special import expit
from scipy.stats import kendalltau
def main():
    details=[];agg=[]
    for pool in ALL:
        ids,names,y,folds=panel(pool)
        groups=defaultdict(list)
        for r in records(pool):
            if r['method'] not in COLD:continue
            groups[r['reader'],r['k'],r['method']].append(r)
        for (reader,k,md),g in sorted(groups.items()):
            g.sort(key=lambda r:r['index'])
            x=np.array([sum(r['waves'],[]) for r in g]);n=len(ids)
            assert np.array_equal([r['index'] for r in g],np.arange(len(names)))
            est=np.array([r['estimate'] for r in g]);obs=np.array([r['observed'] for r in g])
            with np.load(DATA/pool/(reader+'.npz')) as a:b=a['b']
            right=np.full(len(names),30.);left=-right
            # Invert the aggregate estimate without access to the estimator's fitted thetas.
            for _ in range(58):
                mid=(left+right)/2
                pred=expit(mid[:,None]-.5*b)
                leq=pred.mean(1)<est
                left[leq]=mid[leq];right[~leq]=mid[~leq]
            residual=np.take_along_axis(y-pred,x,axis=1).sum(1)
            discrepancy=abs((obs-est)-.25*mid/n)
            assert max(abs(residual-.25*mid))<1e-8 and discrepancy.max()<1e-10
            assert np.allclose(obs,est+residual/n,rtol=0,atol=1e-11)
            i,j=np.triu_indices(len(g),1)
            unequal=(np.sign(est.round(12)[i]-est.round(12)[j])!=np.sign(obs.round(12)[i]-obs.round(12)[j])).sum()
            raw=np.sign(est[i]-est[j])*np.sign(obs[i]-obs[j])
            assert not np.any((raw<0)&(abs(est[i]-est[j])>1e-10)&(abs(obs[i]-obs[j])>1e-10))
            agg.append(dict(dataset=pool,reader=reader,k=k,method=md,systems=len(g),
               shift_abs_mean_pp=100*np.mean(abs(obs-est)),shift_max_pp=100*max(abs(obs-est)),
               err_sd_delta_pp=100*(np.std(obs-y.mean(1))-np.std(est-y.mean(1))),
               bias_delta_pp=100*(obs-est).mean(),mae_delta_pp=100*(abs(obs-y.mean(1))-abs(est-y.mean(1))).mean(),
               max_identity_residual=discrepancy.max(),rank_pairs_differ_after_rounding=unequal))
    write(R/'observed_identity.csv',agg)
    print('checked',sum(r['systems'] for r in agg),'max residual',max(r['max_identity_residual'] for r in agg),'rounded rank differences',sum(r['rank_pairs_differ_after_rounding'] for r in agg))
if __name__=='__main__':main()
