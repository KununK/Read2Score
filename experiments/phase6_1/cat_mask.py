"""Side analysis: exclude invalid readings from MFI selection, not the full population."""
from cat_run import BUDGETS,run_fluid_benchmarking,expit,MATCH,np,readout
from cat_io import records,panel,ZERO,DATA
from metrics import measure
from base import writecsv


def analyze(pool):
    ids,agents,y,_=panel(pool)
    with np.load(DATA/pool/'DS.npz',allow_pickle=False) as a:
        b=a['b']
        valid=a['valid']
    if valid.all():
        return [],[]
    old={(r['index'],r['k']):r for r in records(pool,'DS') if r['method']==ZERO}
    eligible=np.flatnonzero(valid)
    irt=np.column_stack([np.ones(len(eligible)),.5*b[eligible]])
    rows=[];audit=[]
    for j,agent in enumerate(agents):
        z=run_fluid_benchmarking(lm_responses=y[j,eligible],irt_model=irt,
                                 n_max=max(BUDGETS[pool]),method='map',start_ability=0.,**MATCH)
        for k in BUDGETS[pool]:
            orig=old[j,k]
            selected=eligible[z['items_fb'][:k]]
            unmasked=sum(orig['waves'],[])
            assert valid[selected].all()
            new,obs=readout(y[j],selected,expit(z['abilities_fb'][k-1]-.5*b))
            rows.append(dict(pool=pool,k=k,agent=agent,primary=orig['estimate'],masked=new,
                             first_invalid=int(not valid[unmasked[0]]),
                             invalid_selected=int((~valid[unmasked]).sum()),
                             masked_observed=obs,masked_ids='|'.join(map(str,selected))))
    for k in BUDGETS[pool]:
        rr=[r for r in rows if r['k']==k]
        assert [r['agent'] for r in rr]==agents
        base=measure(y.mean(1),np.array([r['primary'] for r in rr]))[0]
        sub=measure(y.mean(1),np.array([r['masked'] for r in rr]))[0]
        audit.append(dict(pool=pool,k=k,systems=len(agents),invalid=int((~valid).sum()),
                          first_invalid=sum(r['first_invalid'] for r in rr),
                          invalid_per_system=np.mean([r['invalid_selected'] for r in rr]),
                          mae=base[0],masked_mae=sub[0],masked_minus_primary=sub[0]-base[0],
                          tau=base[2],masked_tau=sub[2]))
    return rows,audit


if __name__=='__main__':
    detail=[];scores=[]
    for pool in BUDGETS:
        a,b=analyze(pool)
        detail+=a;scores+=b
    writecsv(DATA/'invalid_sensitivity.csv',scores)
    writecsv(DATA/'invalid_choices.csv',detail)
