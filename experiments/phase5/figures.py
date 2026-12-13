"""Paper figures, exported from the same metric tables used in the report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from protocol import REPORT
from evaluate_phase5 import records
PAL={'DeepSeek':'#20558b','Qwen':'#17796c','GLM':'#ce661f','Ensemble':'#684487'}
def family(a):
    if a.startswith('3-'):return 'Ensemble'
    if a.startswith('DS') or a.startswith('deepseek'):return 'DeepSeek'
    return 'GLM' if a.startswith('glm') else 'Qwen'
def short(a):
    return {'Q14-grounded':'Qwen3-14B ON grounded','DS-ON':'DS-Flash ON','DS-OFF':'DS-Flash OFF',
            'Q30-OFF':'Qwen3-Coder-30B OFF','Q14-ON':'Qwen3-14B ON','Q14-OFF':'Qwen3-14B OFF',
            'Q38-27B-ON':'Qwen3.8-27B ON','Q38-27B-OFF':'Qwen3.8-27B OFF'}.get(a,a)
def save(fig,name):
    for ext in ('png','pdf'):fig.savefig(REPORT/(name+'.'+ext),dpi=320,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def run():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    profiles=records(REPORT/'profiles.csv');met=records(REPORT/'metrics.csv')
    a=[r for r in profiles if r['pool']=='Clean150' and r['group']=='all']
    labels=[r['reader'] for r in a]
    fg={r['reader']:r for r in profiles if r['pool']=='Clean150' and r['group']=='flagship'}
    fig=plt.figure(figsize=(15,12),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1,1])
    ax=fig.add_subplot(gs[0,0]);ax2=fig.add_subplot(gs[0,1],sharey=ax)
    yt=np.arange(len(a));ax.axvline(.5,c='#888',lw=.9,ls='--')
    for i,r in enumerate(a):
        name=r['reader'];c=PAL[family(name)]
        for off,t,m in [(-.15,r,'o'),(.15,fg[name],'s')]:
            val=float(t['auc']);ax.errorbar(val,i+off,xerr=[[max(0,val-float(t['lo']))],[max(0,float(t['hi'])-val)]],color=c,marker=m,mfc=c if m=='o' else 'white',ms=4,lw=1,capsize=2)
        for suffix,m in [('shared','o'),('own','x')]:
            rr=[t for t in met if t['pool']=='Clean150' and t['method']=='CAT/'+name+'/'+suffix and int(t['k'])==20]
            if rr:ax2.scatter(float(rr[0]['mae']),i,c=c,marker=m,s=32)
    ax.set(yticks=yt,yticklabels=list(map(short,labels)),xlabel='Item AUROC with two-way 95% CI',title='A   Predicting task success');ax.invert_yaxis()
    ax.legend([Line2D([],[],marker='o',color='gray',ls=''),Line2D([],[],marker='s',mfc='white',color='gray',ls='')],['All 67','Flagship 25'],loc='best',fontsize=8)
    ax2.set(xlabel='Mean absolute error (percentage points)',title='B   End-to-end score error at K = 20');ax2.tick_params(labelleft=False)
    ax2.legend([Line2D([],[],marker=m,color='gray',ls='') for m in ['o','x']],['Shared domain','Own domain'],fontsize=8)
    cor=records(REPORT/'correlations.csv')
    for j,key in enumerate(('spearman','pearson')):
        axis=fig.add_subplot(gs[1,j]);look={(r['left'],r['right']):float(r[key]) for r in cor}
        matrix=np.array([[look[(x,y)] for y in labels] for x in labels])
        v=axis.imshow(matrix,cmap='RdBu_r',vmin=-1,vmax=1)
        axis.set(xticks=yt,xticklabels=list(map(short,labels)),yticks=yt,yticklabels=list(map(short,labels)),
                 title=('C   Spearman rank correlation' if j==0 else 'D   Pearson correlation of difficulty'))
        axis.tick_params(axis='x',labelrotation=65,labelsize=7);axis.tick_params(axis='y',labelsize=7)
        fig.colorbar(v,ax=axis,shrink=.75)
    fig.suptitle('SWE-bench Verified  |  Clean150 reader comparison',fontsize=16)
    save(fig,'fig_p5_reader_scaling_and_families')
    fig=plt.figure(figsize=(18,14),layout='constrained')
    gs=fig.add_gridspec(6,4,height_ratios=[1,.18]*3)
    base=['Uniform','Category-Stratified','Prompt-Medoids','gp-IRT','gp-IRT grouped','Outcome-KRR']
    colors={'Uniform':'#454545','Category-Stratified':'#999999','Prompt-Medoids':'#887054','gp-IRT':'#92459e','gp-IRT grouped':'#b47ebb','Outcome-KRR':'#59699f',
            'L0':'#9b9285','L0-Think':'#ba8d39','L1':'#318b90','L2':'#214e78','L2-recovered':'#6997b8','L2-recovered+Domain':'#214e78','L2-cleanprompt':'#e89369','L2-cleanprompt+Domain':'#cc5528',
            'DS-ON':'#20558b','Q38-27B-ON':'#69a778','qwen4-max':'#17796c','glm-5.4':'#ce661f','3-flagship':'#684487'}
    pools={
        'Clean150':['DS-ON','Q38-27B-ON','qwen4-max','glm-5.4','3-flagship'],
        'Terminal89':['L0','L1','L2'],
        'BFCL800':['L0','L0-Think','L1','L2-recovered','L2-recovered+Domain','L2-cleanprompt','L2-cleanprompt+Domain']}
    for i,(pool,arms) in enumerate(pools.items()):
        ks=sorted({int(r['k']) for r in met if r['pool']==pool})
        for j,(mode,meas) in enumerate([('CAT','mae'),('Static','mae'),('CAT','tau'),('Static','tau')]):
            axis=fig.add_subplot(gs[2*i,j])
            suffix='/shared' if pool=='Clean150' else ''
            series=[(mode+'/'+a+suffix,a) for a in arms]+[(b,b) for b in base]
            for key,lab in series:
                rows=sorted((r for r in met if r['pool']==pool and r['method']==key),key=lambda r:int(r['k']))
                if not rows:continue
                historical_or_baseline=lab in base
                axis.plot([int(r['k']) for r in rows],[float(r[meas]) for r in rows],
                          marker='.' if historical_or_baseline else 'o',ms=4,
                          lw=1.1 if historical_or_baseline else 1.7,linestyle='--' if historical_or_baseline else '-',
                          c=colors[lab],label=short(lab))
            ylabel='MAE (pp)' if meas=='mae' else "Kendall τ-b"
            axis.set(title=pool+'  ·  '+mode,xlabel='Executed tasks K',ylabel=ylabel,xticks=ks)
            axis.grid(axis='y',alpha=.18)
            if j==0:handles,names=axis.get_legend_handles_labels()
        legend=fig.add_subplot(gs[2*i+1,:]);legend.set_axis_off()
        legend.legend(handles,names,loc='center',ncol=min(7,len(handles)),frameon=False,fontsize=8)
    fig.suptitle('Score error and agent ranking across three benchmarks',fontsize=16)
    save(fig,'fig_p5_multibench_full_curves')
