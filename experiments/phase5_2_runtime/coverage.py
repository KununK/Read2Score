from common import *
from collections import defaultdict,Counter
import numpy as np
def stats(g,key):
    v=[float(x[key]) for x in g if x.get(key) not in (None,'')]
    return dict(timed_cells=len(v),p50_s=np.median(v) if v else None,p95_s=np.quantile(v,.95) if v else None,max_s=max(v,default=None))
def main():
    cov=[]
    def add(pool,measure,g,items,source,reason='',subgroup='all'):
        by=defaultdict(list)
        for r in g:by[r['agent']].append(r)
        def line(name,group,n,complete):
            s=stats(group,measure)
            why=Counter(r.get('reason') or r.get('grade_status') or 'field absent' for r in group if r.get(measure) in ('',None))
            return dict(pool=pool,scope='pool' if name=='ALL' else 'submission',submission=name,subset=subgroup,measure=measure,
                total_submissions=n,timed_submissions=complete,total_cells=len(group),**s,
                source=source,reason=reason if not why else '; '.join(f'{k} ({c})' for k,c in why.items()))
        flags=[]
        for a,ag in by.items():
            assert len(ag)==items and len({r['item'] for r in ag})==items
            valid=int(stats(ag,measure)['timed_cells']==items);flags.append(valid)
            cov.append(line(a,ag,1,valid))
        cov.append(line('ALL',g,len(by),sum(flags)))
    t=rows(R/'terminal_items.csv');c=rows(R/'controlled_items.csv');b=rows(R/'bfcl_items.csv')
    for key in ('agent_s','verifier_s','total_s'):add('Terminal89',key,t,89,'terminal_items.csv; fixed trial result.json')
    for key in ('solve_s','grade_s','test_s','total_s','gpu_card_hours','fee_tariff_rmb'):add('Controlled100',key,c,100,'controlled_items.csv; task result / run_instance.log')
    add('BFCL800','model_latency_s',b,800,'bfcl_items.csv; dated official result JSONL')
    cov.append(dict(pool='BFCL800',scope='pool',submission='ALL',subset='all',measure='end_to_end_s',total_submissions=109,timed_submissions=0,total_cells=len(b),timed_cells=0,source='BFCL result JSONL and official model_handler/base_handler.py',reason='query latency only; no task-through-verification wall-time field'))
    for sub in ('base','miss_func','miss_param','long_context'):
        g=[r for r in b if r['item'].startswith('multi_turn_'+sub+'_')];add('BFCL800','model_latency_s',g,200,'bfcl_items.csv',subgroup=sub)
    for field in ('tool_steps','tool_responses','turns','inference_steps','input_tokens','output_tokens'):
        # Workload coverage; percentile columns in coverage.csv are deliberately blank (not seconds).
        ct=Counter(r['agent'] for r in b if r[field]!='')
        cov.append(dict(pool='BFCL800',scope='pool',submission='ALL',subset='all',measure=field,total_submissions=109,timed_submissions=None,complete_workload_submissions=sum(x==800 for x in ct.values()),total_cells=len(b),timed_cells=None,observed_workload_cells=sum(ct.values()),source='bfcl_items.csv',reason='structural count, not seconds'))
    for x in rows(R/'swe_public_archive.csv'):
        cov.append(dict(pool='Public500',scope='submission',submission=x['agent'],subset='all',measure='total_s',total_submissions=1,timed_submissions=0,total_cells=500,timed_cells=0,source=x['tree_path'],reason='no_public_timestamps'))
    cov.append(dict(pool='Public500',scope='pool',submission='ALL',subset='all',measure='total_s',total_submissions=67,timed_submissions=0,total_cells=33500,timed_cells=0,source='swe_public_archive.csv',reason='no_public_timestamps'))
    for r in cov:
        if r['measure'] in ('gpu_card_hours','fee_tariff_rmb'):
            for k in ('p50_s','p95_s','max_s'):r[k]=None
            r['observed_cost_cells']=r.pop('timed_cells');r['complete_cost_submissions']=r.pop('timed_submissions')
            r['reason']='shared service; no per-task attributable GPU meter or invoice' if r['measure']=='gpu_card_hours' else '400 API tariff estimates; 300 local tasks; no per-task invoice'
    write(R/'coverage.csv',cov)
    # Summaries of official job windows count each job once; not comparable to 89 locked trial sums.
    jobs=rows(R/'terminal_jobs.csv')
    def q(values):
        return dict(min=min(values),median=float(np.median(values)),max=max(values)) if values else {}
    diag=dict(harbor=dict(selected_trials=len(t),known_jobs=len(jobs),jobs_with_wall=sum(bool(x['wall_s']) for x in jobs),jobs_with_workers=sum(bool(x['workers']) for x in jobs),
         workers=q([int(x['workers']) for x in jobs if x['workers']]),job_hours=q([float(x['wall_s'])/3600 for x in jobs if x['wall_s']]),
         crosses_date=sum(x.get('cross_date')=='True' for x in t),over24=sum(x.get('over_24h')=='True' for x in t),
         negative=sum('negative' in (x.get('reason') or '') for x in t),reasons=dict(Counter(x.get('reason') or 'OK' for x in t))),
         bfcl=dict(raw_files=len({x['sha256'] for x in b}),raw_cells=len(b),missing_reasons=dict(Counter(x['reason'] for x in b if not x['model_latency_s'])),
                   reported_zero=sum(bool(x['zero_entries'] and int(x['zero_entries'])) for x in b),no_sum=sum(not x['reported_latency_sum_s'] for x in b)),
         controlled=dict(grading=dict(Counter(x['grade_status'] for x in c))))
    dump(R/'coverage_diagnostics.json',diag)
if __name__=='__main__':main()
