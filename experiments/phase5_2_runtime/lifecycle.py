"""Amortization on matched candidate populations; observed profile costs vs scenario assumptions."""
from common import *
import math
def profile():
    out=[]
    def entry(pool,stage,seconds,grade,paths):
        out.append(dict(pool=pool,stage=stage,seconds=seconds,source_type=grade,source='|'.join(str(p.relative_to(BASE)) for p in paths),sha256='|'.join(digest(p) for p in paths)))
        return seconds
    ds=[]
    for tag in ('assessment-budget5-repo-prob100','p3-read2profile-rest400','p3-read2profile-rest400-retry1'):
        p=O/tag/'summary.json';ds.append(entry('SWE',tag,js(p)['elapsed_seconds'],'process duration',[p]))
    p=O/'p51-reader-minibash-dsflash-clean150';files=[p/'run.json',p/'finished.json']
    bash=entry('Clean150','Minimal-Bash',js(files[1])['ended']-js(files[0])['started'],'start to last task end',files)
    p=O/'p45-read-terminal-l2-env-think';files=[p/'run.json',p/'finished.json']
    original=entry('Terminal89','L2 original 89',js(files[1])['time']-js(files[0])['started'],'process timestamps',files)
    costs=REPORTS/'12_12_phase5/costs.csv';data={r['run']:r for r in rows(costs)}
    def archived(pool,tag):return entry(pool,tag,float(data[tag]['wall_seconds']),'archived receipt-write wall_seconds; no process end timestamp',[costs,ROOT/'experiments/phase5/account.py'])
    terminal=original+archived('Terminal89','p5-recover-terminal-l2')
    bfcl=archived('BFCL800','p5-read-bfcl-l2-cleanprompt')
    write(R/'profile_windows.csv',out)
    dump(R/'profile_totals.json',dict(Controlled100=ds[0],Public500=sum(ds),Terminal89=terminal,BFCL800=bfcl,
        bash150_s= bash,bash500_rate_scenario_s=bash*500/150,terminal_initial_s=original))
    return js(R/'profile_totals.json')
def cross(a,b,c,d):
    # First positive integer M where a+bM <= c+dM; record whether the advantage persists.
    if b>=d:
        if a+b<=c+d:return 1,('always' if b==d else 'initial only; reverses after '+str(math.floor((c-a)/(b-d))))
        return None,'never'
    return max(1,math.ceil((a-c)/(d-b))),'from threshold onward'
def main():
    profile_s=profile()
    wall=rows(R/'parallel_wallclock_sim.csv')
    lookup={(r['pool'],int(r['k']),int(r['workers']),r['method']):float(r['wall_h']) for r in wall if r['queue']=='fifo' and r['basis']!='no_public_timestamps'}
    out=[]
    for pool,k,w in sorted({q[:3] for q in lookup if q[2] in (4,8)}):
        full=lookup[pool,k,w,'Full'];pre=profile_s[pool]/3600
        grade='process' if pool=='Controlled100' else 'archived receipt-window accounting'
        cats={m:lookup[pool,k,w,m] for m in ('Static','CAT')}
        for method,hist in [('Full',0),('Static',0),('CAT',0),('gp-IRT',20),('gp-IRT',50)]:
            front=hist*full if hist else pre if method in cats else 0.
            per=lookup[pool,k,w,method]
            bc={}
            for label,(a,b) in {'full':(0,full),'static':(pre,cats['Static']),'cat':(pre,cats['CAT'])}.items():
                idx,status=cross(front,per,a,b);bc['first_le_'+label]=idx;bc['cross_'+label]=status
            for m in range(1,68):
                total=front+m*per
                out.append(dict(pool=pool,k=k,workers=w,method=method,m_hist=hist,M=m,profile_clock=grade,historical_agent_assumption='same matched mean full service time' if hist else '',upfront_h=front,per_agent_h=per,total_h=total,
                    strict_process_profile_total_h=None if method in cats and grade!='process' else total,
                    saved_vs_full_fraction=1-total/(m*full),**bc))
    for k in (20,40,60):
        for w in (4,8):
            for method,hist in [('Full',0),('Static',0),('CAT',0),('gp-IRT',20),('gp-IRT',50)]:
                for m in range(1,68):out.append(dict(pool='Public500',k=k,workers=w,method=method,m_hist=hist,M=m,upfront_h=profile_s['Public500']/3600 if method in ('Static','CAT') else None,profile_clock='SWE500 measured; solver times unavailable'))
    write(R/'lifecycle_breakeven.csv',out)
if __name__=='__main__':main()
