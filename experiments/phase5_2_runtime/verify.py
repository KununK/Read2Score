from common import *
import collections,re,math
import numpy as np
from simulate import KLIST
def hashes():
    refs={}
    def add(source,rev,path,sha):
        if not sha:return
        assert len(sha)==64
        key=source,rev,path
        assert key not in refs or refs[key]==sha
        refs[key]=sha
    hf=(D/'phase4/hf.rev').read_text().strip();bf=(D/'phase4/BFCL-Result.rev').read_text().strip()
    for x in rows(R/'terminal_items.csv'):
        add('Harbor trial',hf,x['path'],x['sha256'])
    for p in (ARCH/'terminal').glob('*.json'):
        for x in js(p).get('rejected',[]):add('Harbor candidate (ID/reward mismatch)',hf,x['path'],x['sha256'])
    for x in rows(R/'terminal_jobs.csv'):
        for f,k in [('config','config_sha256'),('result','result_sha256')]:add('Harbor job',hf,x['job']+'/'+f+'.json',x[k])
    for x in rows(R/'bfcl_items.csv'):add('BFCL result',bf,x['path'],x['sha256'])
    for p in (ARCH/'terminal-index').glob('*.json'):
        if p.name.endswith('-metadata.json'):
            x=js(p);add('Harbor trial config',hf,x['path'],x['sha256'])
        else:
            v=js(p);assert v
            path=v[0]['path'].rsplit('/',1)[0]
            add('Harbor directory listing',hf,path,digest(p))
    for row in rows(R/'swe_public_archive.csv'):
        a=row['agent'];rev=row['revision'];base=row['tree_path']
        add('SWE Git tree listing',rev,base,row['tree_listing_sha256'])
        add('SWE official date summary',rev,base+'/results/resolved_by_time.json',row['resolved_by_time_sha256'])
        p=ROOT/'external/swebench-experiments'/base/'results/results.json'
        add('SWE leaderboard labels',rev,base+'/results/results.json',digest(p))
    for x in rows(R/'controlled_items.csv'):
        add('SWE local solve','',x['source'],x['sha256'])
        add('SWE local grading','',x.get('grade_source'),x.get('grade_sha256'))
    for fn in ('terminal-trials.csv','hf.rev','BFCL-Result.rev','bf_archive.json','item-order.json','terminal-matrix.csv','bfcl-matrix.csv'):
        p=D/'phase4'/fn;add('frozen local input','',str(p.relative_to(ROOT)),digest(p))
    write(R/'source_hashes.csv',[dict(source=k[0],revision=k[1],path=k[2],sha256=v) for k,v in sorted(refs.items())])
def main():
    hashes();sel=R/'selections';deviations={};checked=0;scope=[]
    pinned=rows(D/'phase4/terminal-trials.csv')
    key=lambda r:(r['agent'],r['item'],r['trial'],r['label'])
    assert list(map(key,pinned))==list(map(key,rows(R/'terminal_items.csv')))
    for pool,source in [('BFCL800','bfcl_items.csv'),('Controlled100','controlled_items.csv')]:
        meta=js(sel/(pool+'.json'));rr=rows(R/source)
        assert len(rr)==len(meta['agents'])*len(meta['items'])
        assert {(r['agent'],r['item']) for r in rr}=={(a,i) for a in meta['agents'] for i in meta['items']}
    for p,ks in KLIST.items():
        meta=js(sel/(p+'.json'));a=meta['agents'];i=meta['items']
        assert len(set(a))==len(a) and len(set(i))==len(i)
        for k in ks:
            z=np.load(sel/f'{p}-{k}.npz');assert len(z['core'])==math.ceil(.75*k) and np.all(z['CAT_sel'][:,:len(z['core'])]==z['core'])
            for method in ('Uniform','Medoids','gp-IRT','Static','CAT'):
                s=z[method+'_sel'];assert s.shape==(1000 if method=='Uniform' else len(a),k);assert s.max()<len(i) and s.min()>=0 and (np.diff(np.sort(s,axis=1),axis=1)>0).all()
                checked+=1
            deviations[p,k]=max(x['max_abs_difference'] for x in js(sel/f'{p}-{k}-checks.json'))
    wrows=rows(R/'parallel_wallclock_sim.csv');cum=rows(R/'per_benchmark_speedup.csv')
    ag={(x['pool'],x['k'],x['method']):x for x in cum if x['tier']=='all' and x['pool'] in KLIST}
    for x in wrows:
        if x['pool']=='Public500':assert not x['wall_h'];continue
        v=float(x['wall_h']);w=int(x['workers']);a=ag[x['pool'],x['k'],x['method']]
        assert abs(v-float(x['wave1_h'])-float(x['wave2_h'])-float(x['route_s'])/3600)<1e-9
        assert v*w+1e-9>=float(a['selected_h'])
        if w==1:assert abs(v-float(x['route_s'])/3600-float(a['selected_h']))<1e-9
    for prefix in ('Controlled100-solve_s','Terminal89-agent_s','Terminal89-verifier_s'):
        seq=rows(R/(prefix+'-agent-wall.csv'));groups=collections.defaultdict(list)
        for rec in seq:groups[rec['pool'],rec['basis'],rec['k'],rec['method'],rec['workers'],rec['queue']].append(rec)
        for (p,b,k,m,w,q),g in groups.items():
            full=np.mean([float(r['full_wall_h']) for r in g]);wall=np.mean([float(r['wall_h']) for r in g])
            scope.append(dict(pool=p,basis=b,k=k,method=m,workers=w,queue=q,complete_agents=len(g),full_h=full,wall_h=wall,speedup_ratio_of_means=full/wall))
    write(R/'component_sensitivity.csv',scope)
    lc=rows(R/'lifecycle_breakeven.csv')
    for x in lc:
        if x['pool']=='Public500':assert not x['total_h'];continue
        assert abs(float(x['total_h'])-float(x['upfront_h'])-int(x['M'])*float(x['per_agent_h']))<1e-8
    for p in R.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' not in link:assert (R/link).exists(),link
    audit=dict(frozen_combinations=checked,maximum_historical_metric_difference=max(deviations.values()),selected_ids_unique=True,
        terminal_original_trial_ids_and_rewards_match=True,complete_item_identity_panels=True,
        wall_rows=len(wrows),cumulative_rows=len(cum),lifecycle_rows=len(lc),simulation_conservation=True,source_digest_rows=len(rows(R/'source_hashes.csv')),
        model_requests=0,gpu_processes_started=0,workload='local CPU replay and pinned archive retrieval only',
        protected_roots=['Read2Score/outputs','Read2Score/data','Read2Score/external','Read2Score/logs','Read2Score/experiments/math500_control/outputs','report/Read2Score/* except current audit'])
    old=js(R/'checks.json') if (R/'checks.json').exists() else {}
    dump(R/'checks.json',old|audit)
if __name__=='__main__':main()
