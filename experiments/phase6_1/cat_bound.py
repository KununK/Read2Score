"""Separate MAP bounds, prior and online selection at fixed train-fold 2PL."""
from cat_run import (np,expit,run_fluid_benchmarking,BUDGETS,ability,exact)
from cat_io import panel,DATA,records,STATIC_HIST,ONLINE,MATCHED
from history import fit_2pl
from metrics import measure
from base import writecsv
from concurrent.futures import ProcessPoolExecutor


def inspect(pool):
    ids,agents,y,folds=panel(pool)
    rows={(r['index'],r['k'],r['method']):r for r in records(pool,'History',extra=True)
          if r['method'] in (STATIC_HIST,ONLINE,MATCHED)}
    details=[]
    for fold in range(5):
        _,a,d=fit_2pl(y[folds!=fold])
        params=np.column_stack([a,d/a])
        for j in np.flatnonzero(folds==fold):
            # The 2PL, MAP prior, initial state, tolerance and solver match the old
            # Fluid configuration. Only change bounds on every online step.
            wide=run_fluid_benchmarking(lm_responses=y[j],irt_model=params,start_ability=0.,
                method='map',theta_range=(-30.,30.),n_max=max(BUDGETS[pool]))
            accurate=run_fluid_benchmarking(lm_responses=y[j],irt_model=params,start_ability=0.,
                method='map',theta_range=(-30.,30.),tol=1e-11,n_max=max(BUDGETS[pool]))
            for k in BUDGETS[pool]:
                r=rows[j,k,STATIC_HIST]
                fixed=r['waves'][0]
                th=ability(y[j][None,fixed],d[fixed],a[fixed],ridge=1.)[0,0]
                raw=float(expit(a*th-d).mean())
                exact(raw,r['estimate'])
                clipped=float(expit(a*np.clip(th,-4,4)-d).mean())
                trajectory=wide['items_fb'][:k]
                original=sum(rows[j,k,ONLINE]['waves'],[])
                t0=ability(y[j][None,original],d[original],a[original],ridge=1.)[0,0]
                bound_pred=rows[j,k,ONLINE]['estimate']
                assert abs(bound_pred-expit(a*np.clip(t0,-4.,4.)-d).mean())<1e-6
                online_est=float(expit(a*wide['abilities_fb'][k-1]-d).mean())
                strict_est=float(expit(a*accurate['abilities_fb'][k-1]-d).mean())
                details.append(dict(pool=pool,k=k,index=j,agent=agents[j],test_fold=fold,truth=y[j].mean(),
                    static_theta=th,static_wide=raw,static_bounded=clipped,
                    online_unclipped_theta_at_bounded_ids=t0,online_bounded=bound_pred,
                    online_wide=online_est,online_wide_tight_tolerance=strict_est,
                    online_prior_quarter=rows[j,k,MATCHED]['estimate'],
                    bound_changes_selection=int(trajectory!=original),
                    solver_changes_selection=int(trajectory!=accurate['items_fb'][:k]),
                    wide_max_abs_theta=max(abs(x) for x in wide['abilities_fb'][:k])))
    summary=[]
    for k in BUDGETS[pool]:
        raw=sorted((r for r in details if r['k']==k),key=lambda r:r['index'])
        assert [r['agent'] for r in raw]==agents
        col=lambda s:np.array([r[s] for r in raw])
        mae=lambda s:measure(col('truth'),col(s))[0,0]
        aa=mae('static_wide');bb=mae('static_bounded')
        cc=mae('online_wide');dd=mae('online_bounded')
        tight=mae('online_wide_tight_tolerance')
        est=mae('online_prior_quarter')
        summary.append(dict(pool=pool,k=k,systems=len(y),
           static_max_abs_theta=abs(col('static_theta')).max(),
           static_hits=int(np.sum(abs(col('static_theta'))>4)),
           online_hits_final=int(np.sum(abs(col('online_unclipped_theta_at_bounded_ids'))>4)),
           online_changes_path=int(sum(col('bound_changes_selection'))),
           tolerance_changes_path=int(sum(col('solver_changes_selection'))),
           static_mae_wide=aa,static_mae_bounded=bb,online_mae_wide=cc,online_mae_bounded=dd,
           online_mae_wide_tight=tight,online_mae_quarter_prior=est,
           static_boundary_gain=aa-bb,online_boundary_gain=cc-dd,
           route_gain_at_4=bb-dd,route_gain_at_30=aa-cc,
           route_gain_at_30_tight=aa-tight,solver_gain=tight-cc,prior_gain=est-tight))
        exact(aa-dd,(aa-tight)+(tight-cc)+(cc-dd))
        exact(est-dd,(est-tight)+(tight-cc)+(cc-dd))
    return summary,details


if __name__=='__main__':
    summary=[];rows=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s,d in ex.map(inspect,BUDGETS):
            summary+=s;rows+=d
    writecsv(DATA/'boundary_sensitivity.csv',summary)
    writecsv(DATA/'boundary_systems.csv',rows)
    print('systems x K',len(rows),'static bound hits',sum(r['static_hits'] for r in summary),
          'online bound hits',sum(r['online_hits_final'] for r in summary))
