"""Paper figures backed by the exported numerical tables."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paths import REPORT,records
import json

COL={'DS-ON':'#075B77','DS-OFF':'#79A6B4','Q14-ON':'#AB4F0B','Q14-OFF':'#DBAC75',
     'Q14-grounded':'#844800','Q30-OFF':'#695989','L0':'#59636F','L0-cap':'#9AA0A6',
     'L0-Think':'#236898','L1':'#0A7771','L2':'#BD561E','L2+Domain':'#805394',
     'Uniform':'#777777','gp-IRT':'#404759','Outcome-KRR':'#7F8290'}
LABEL={'DS-ON':'DeepSeek ON','DS-OFF':'DeepSeek OFF','Q14-ON':'Qwen14 ON','Q14-OFF':'Qwen14 OFF',
       'Q14-grounded':'Qwen14 ON · inspect first','Q30-OFF':'Coder30 reference','L0':'L0 · OFF 24',
       'L0-cap':'L0 · OFF 16k','L0-Think':'L0 · ON','L1':'L1 · ON','L2':'L2 · ON','L2+Domain':'L2 + scale'}
def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.titleweight':'bold',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#B0BAC3',
                         'xtick.color':'#3B4853','ytick.color':'#3B4853','savefig.facecolor':'white','pdf.fonttype':42})
def shade(ax):
    ax.grid(axis='y',color='#DCE2E6',lw=.65);ax.set_axisbelow(True)
def key(arm,**kw):return Line2D([],[],color=COL[arm],label=LABEL.get(arm,arm),**kw)
def save(fig,name):
    fig.savefig(REPORT/(name+'.png'),dpi=320,bbox_inches='tight');fig.savefig(REPORT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def read(pool,name):return records(REPORT/(pool+'-'+name+'.csv'))
def interval(ax,x,r,color,fmt='o',size=5,hollow=False):
    mu,lo,hi=map(float,(r['mean'],r['lo'],r['hi']))
    ax.errorbar(x,mu,yerr=[[mu-lo],[hi-mu]],color=color,fmt=fmt,ms=size,capsize=2.5,lw=1.4,
                mfc='white' if hollow else color,mec=color,zorder=4)
def curve(ax,table,method,metric,color,linestyle='-',marker='o',hollow=False):
    rows=sorted((r for r in table if r['method']==method),key=lambda r:int(r['k']))
    ax.plot([int(r['k']) for r in rows],[float(r[metric]) for r in rows],ls=linestyle,marker=marker,
            markersize=4,lw=1.8,color=color,mfc='white' if hollow else color)
def fig7():
    pool='Clean150';au=read(pool,'auc');metrics=read(pool,'metrics');profiles=read(pool,'profiles')
    present={r['arm'] for r in au};arms=[a for a in ('DS-OFF','DS-ON','Q14-OFF','Q14-ON','Q30-OFF','Q14-grounded') if a in present]
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.6));a,b,c,d=axes.flat
    for i,arm in enumerate(arms):
        for off,g in [(-.1,'all'),(.1,'flagship')]:
            r=next(v for v in au if (v['arm'],v['group'],v['score'])==(arm,g,'difficulty'))
            interval(a,i+off,r,COL[arm],fmt='o' if g=='all' else 's',hollow=g=='flagship')
    a.axhline(.5,color='#777777',ls=':',lw=1);a.set_xticks(range(len(arms)),['DS\nOFF','DS\nON','Q14\nOFF','Q14\nON','Coder30\nref.','Q14\ninspect'][:len(arms)])
    a.set_ylabel('Per-submission AUROC');a.set_title('A    Task difficulty transfer',loc='left')
    a.legend(handles=[Line2D([],[],ls='',marker='o',color='k',label='All 67'),Line2D([],[],ls='',marker='s',mfc='white',color='k',label='Top 25')],frameon=False,ncol=2,fontsize=8)
    for i,arm in enumerate(arms):
        r=next(v for v in profiles if v['arm']==arm and v['slice']=='all')
        pct=float(r['no_repo_actions'])/150*100
        b.barh(i,pct,color=COL[arm],height=.53);b.text(min(pct+1.5,98),i,f'{pct:.0f}%',va='center',fontsize=8,ha='right' if pct>94 else 'left')
    b.set_yticks(range(len(arms)),[LABEL[a] for a in arms]);b.invert_yaxis();b.set_xlim(0,105);b.set_xlabel('Tasks with zero logged repository actions (%)');b.set_title('B    Repository inspection under a five-call cap',loc='left')
    for arm in arms:
        for ax,metric in [(c,'mae'),(d,'tau')]:curve(ax,metrics,'CAT/'+arm,metric,COL[arm],'--' if arm in ('Q30-OFF','Q14-grounded') else '-')
    for ax,metric,title in [(c,'mae','C    Whole-benchmark score error'),(d,'tau','D    Submission ranking')]:
        ax.set_title(title,loc='left');ax.set_xlabel('Executed tasks (K / 150)');ax.set_ylabel('MAE (percentage points)' if metric=='mae' else "Kendall’s τ-b");ax.set_xticks([15,20,30,45])
    for ax in axes.flat:shade(ax)
    fig.legend(handles=[key(a,marker='o',ls='--' if a in ('Q30-OFF','Q14-grounded') else '-') for a in arms],loc='lower center',ncol=3,frameon=False)
    fig.suptitle('SWE-bench Verified  |  Paired reader ablation on Clean150',fontsize=16,fontweight='bold',y=.99)
    fig.tight_layout(rect=[0,.08,1,.96],h_pad=2.5,w_pad=2);save(fig,'fig7_thinking_mechanism_2x2')
def fig8():
    fig,axes=plt.subplots(2,3,figsize=(16,8.2))
    for i,(pool,title) in enumerate([('Terminal89','Terminal-Bench 2.0  ·  89 tasks'),('BFCL800','BFCL V4 Multi-Turn  ·  800 tasks')]):
        a,b,c=axes[i];au=read(pool,'auc');table=read(pool,'metrics')
        arms=['L0','L0-cap']+(['L0-Think'] if pool=='BFCL800' else [])+['L1','L2']
        for j,arm in enumerate(arms):
            r=next((v for v in au if v['arm']==arm and v['pool']==pool and v['score']=='difficulty'),None)
            if r is None:
                n=json.loads((REPORT/'bfcl_l2_coverage.json').read_text())['received'];a.text(j,.46,f'{n}/800\nreceived',ha='center',va='center',fontsize=8,color='#7f3840');continue
            interval(a,j,r,COL[arm]);a.annotate(f"{float(r['mean']):.3f}",(j,float(r['hi'])+.008),ha='center',fontsize=8)
        a.axhline(.5,color='#777',ls=':',lw=1);a.set_ylim(.4,max(.64,max(float(v['hi']) for v in au if v['pool']==pool)+.047))
        a.set_xticks(range(len(arms)),[{'L0':'L0\nOFF','L0-cap':'L0\nOFF 16k','L0-Think':'L0\nON','L1':'L1\nON','L2':'L2\nON'}[v] for v in arms],fontsize=8)
        a.set_xlim(-.35,len(arms)-.65);a.set_ylabel('Mean task AUROC');a.set_title(title,loc='left')
        for ax,metric in [(b,'mae'),(c,'tau')]:
            for arm in arms:
                if arm!='L0-cap':curve(ax,table,'CAT/'+arm,metric,COL[arm])
            curve(ax,table,'Static/L2' if any(r['method']=='Static/L2' for r in table) else 'Static/L1',metric,COL['L2'] if any(r['method']=='Static/L2' for r in table) else COL['L1'],':','s',True)
            curve(ax,table,'Uniform',metric,COL['Uniform'],'--','.')
            curve(ax,table,'gp-IRT',metric,COL['gp-IRT'],'-.','x')
            if pool=='BFCL800':curve(ax,table,'CAT/L2+Domain',metric,COL['L2+Domain'],'--','D',True)
            ax.set_xlabel('Executed tasks (K)');ax.set_xticks([4,9,13] if i==0 else [40,80,120])
        b.set_title('Whole-benchmark MAE (pp)',loc='left');c.set_title('Ranking agreement (Kendall’s τ-b)',loc='left')
    for ax in axes.flat:shade(ax)
    handles=[key(a,marker='o') for a in ['L0','L0-Think','L1','L2']]+[key('L2+Domain',marker='D',ls='--'),Line2D([],[],color=COL['L2'],ls=':',marker='s',label='Latest complete Static'),key('Uniform',ls='--'),key('gp-IRT',ls='-.')]
    if not any(r['method']=='CAT/L2+Domain' for r in read('BFCL800','metrics')):
        handles=[h for h in handles if h.get_label()!=LABEL['L2+Domain']]
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Thinking and evaluator-visible inputs across two interactive benchmarks',fontweight='bold',fontsize=16,y=.99)
    fig.tight_layout(rect=[0,.10,1,.96],w_pad=2,h_pad=2.5);save(fig,'fig8_multibench_ablation')
if __name__=='__main__':setup();fig7();fig8()
