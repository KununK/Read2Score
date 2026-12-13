from analysis import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from collections import Counter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'figure.dpi':115,'savefig.dpi':300,'axes.titleweight':'bold','axes.labelcolor':'#253a50','axes.edgecolor':'#b5c1cd','text.color':'#172d42','axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'pdf.fonttype':42})
C={MAIN:'#007f77','Uniform':'#455a70','Issue-Medoids':'#d29322',STATIC:'#37a0d0','gp-IRT':'#8957a5','Outcome-KRR':'#bd594e','Qwen30B 2-View':'#274db3','Category-Stratified':'#96a844'}
L={MAIN:'2-View CAT · DeepSeek',STATIC:'Read-Static','Qwen30B 2-View':'2-View CAT · Qwen','Issue-Medoids':'Prompt medoids'}
markers={MAIN:'o',STATIC:'P','Uniform':'s','gp-IRT':'^','Outcome-KRR':'D','Issue-Medoids':'x','Qwen30B 2-View':'*','Category-Stratified':'v'}
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(R/(name+'.'+ext),bbox_inches='tight',facecolor='white')
    plt.close(fig)
def get(pool,which):
    r=readcsv(R/(('Controlled100' if pool=='Drift6' else pool)+'-'+which+'.csv'))
    return [x for x in r if x['pool']==pool]
def grid(fig,axes):
    for ax in np.ravel(axes):ax.grid(axis='y',alpha=.36,lw=.65)
def methods_plot(name,pools,methods,heading,subtitle,small=False):
    fig,axs=plt.subplots(2,len(pools),figsize=(5.8*len(pools),7.0),squeeze=False,layout='constrained')
    for col,pool in enumerate(pools):
        rows=get(pool,'metrics')
        for ax,key,label in zip(axs[:,col],['mae','tau'],['MAE (percentage points) ↓','Kendall τ-b ↑']):
            for m in methods:
                rr=sorted([r for r in rows if r['method']==m and (not small or int(r['k'])<=20)],key=lambda r:int(r['k']))
                if not rr:continue
                ks=[int(r['k']) for r in rr]; val=[float(r[key]) for r in rr];main=m in (MAIN,'Qwen30B 2-View')
                ax.plot(ks,val,color=C[m],marker=markers[m],lw=2.7 if main else 1.35,ls='--' if m in ('Uniform','gp-IRT','Outcome-KRR') else '-',ms=7 if main else 5,alpha=1 if main else .95,label=L.get(m,m))
                if m==MAIN:
                    ax.fill_between(ks,[float(r[key+'_lo']) for r in rr],[float(r[key+'_hi']) for r in rr],color=C[m],alpha=.09,lw=0)
            ax.set_xticks(ks);ax.set_ylabel(label)
            if key=='mae':ax.set_title(f'{pool}   ·   {rows[0]["n"]} systems, {rows[0]["items"]} tasks',loc='left',fontsize=11.5)
            else:ax.set_xlabel('Executed tasks per agent (K)')
    grid(fig,axs);fig.suptitle(heading+'\n'+subtitle,fontsize=14,ha='center',weight='bold')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=min(len(methods),4),frameon=False,fontsize=9.5);save(fig,name)
def one():
    fig,(left,right)=plt.subplots(1,2,figsize=(13,5.3),gridspec_kw={'width_ratios':[1.04,1]},layout='constrained')
    data=readcsv(R/'staircase.csv'); colors=['#007a76','#2867ad','#b55c32']
    for tier,c in zip(['Top','Mid','Entry'],colors):
        for p in ['Public500','Rest400']:
            rows=[r for r in data if r['tier']==tier and r['pool']==p];v=[100*float(r['rate']) for r in rows];x=np.arange(1,6)
            left.plot(x,v,'o-' if p=='Public500' else '--',color=c,lw=2.5 if p=='Public500' else 1.3,label=f'{tier} tier (n={rows[0]["agents"]})' if p=='Public500' else None)
            if p=='Public500':left.fill_between(x,[100*float(r['lo']) for r in rows],[100*float(r['hi']) for r in rows],color=c,alpha=.10)
    left.set(xticks=range(1,6),xticklabels=['Q1\nEasiest','Q2','Q3','Q4','Q5\nHardest'],ylabel='Observed pass rate (%)',ylim=(0,102))
    left.set_title('A   Success by difficulty quintile',loc='left');left.legend(frameon=False,fontsize=9,loc='lower left')
    vals=sorted(get('Public500','transfer'),key=lambda r:float(r['auc']));flag={r['agent'] for r in readcsv(R/'flagships.csv') if r['top15']=='True'}; meta={r['agent']:r for r in ev.load('submissions')}
    def family(a):
        s=(meta[a]['framework']+' '+a).lower()
        return next((name for term,name in [('openhands','OpenHands'),('sweagent','SWE-agent'),('swe-agent','SWE-agent'),('agentless','Agentless'),('moatless','Moatless')] if term in s),'Other')
    groups=['OpenHands','SWE-agent','Agentless','Moatless','Other'];palette=dict(zip(groups,['#168f88','#3263a8','#c57825','#975b9a','#95a2ac']))
    for n,r in enumerate(vals):
        a=r['agent'];right.scatter(float(r['auc']),n,c=palette[family(a)],s=47 if a in flag else 21,marker='D' if a in flag else 'o',edgecolors='#152a44' if a in flag else 'none',lw=.7)
    labels={'20251205_sonar-foundation-agent_claude-opus-4-5':'Opus 4.5','20250928_trae_doubao_seed_code':'Doubao','20251015_Prometheus_v1.2.1_gpt5':'GPT-5'}
    for n,r in enumerate(vals):
        if r['agent'] in labels:
            right.annotate(labels[r['agent']],(float(r['auc']),n),xytext=(7,2),textcoords='offset points',fontsize=7.3,color='#37495a',bbox=dict(facecolor='white',alpha=.8,pad=.5,edgecolor='none'))
    for p,c,style,dy in [('Public500','#153957','--',.96),('Clean150','#a66725',':',.84)]:
        mean=np.nanmean([float(r['auc']) for r in get(p,'transfer')]);right.axvline(mean,color=c,ls=style,lw=1.7);right.text(mean+.0007,dy,f'{p} {mean:.3f}',transform=right.get_xaxis_transform(),color=c,fontsize=8.5,bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=.4))
    handles=[Line2D([],[],marker='o',linestyle='',color=palette[g],label=g) for g in groups]+[Line2D([],[],marker='D',ls='',mfc='white',mec='#152a44',label='Top 15 by score')]
    right.legend(handles=handles,fontsize=8,loc='upper left',ncol=1,frameon=False);right.set(xlabel='AUROC for individual tasks',ylabel='Submissions ordered by AUROC',ylim=(-2,69));right.set_title('B   Transfer across 67 submissions',loc='left');grid(fig,[left,right])
    fig.suptitle('One SWE-bench difficulty map, three ability tiers\nSolid: 500 tasks with 95% bands   ·   Dashed: 400 unseen tasks',fontsize=14,weight='bold')
    save(fig,'fig1_difficulty_staircase')
def four():
    rows=sorted(get('Public500','routes'),key=lambda x:x['agent']);pred={r['agent']:r for r in get('Public500','predictions') if r['method']==MAIN and r['k']=='40'};rows=sorted([r for r in rows if r['k']=='40'],key=lambda r:float(pred[r['agent']]['actual']))
    task=jsonl(ev.PROFILE);order=np.argsort([r['b'] for r in task],kind='stable')
    im=np.zeros((len(rows),len(order)))
    for j,r in enumerate(rows):
        ix=json.loads(r['chosen']);core=json.loads(r['core']);im[j,ix]=2;im[j,core]=1
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5.4),layout='constrained',gridspec_kw={'width_ratios':[1.65,1]})
    a.imshow(im[:,order],aspect='auto',origin='lower',interpolation='nearest',cmap=ListedColormap(['#f1f3f5','#285bb2','#00885a']));a.set(xlabel='500 task ranks, easy → hard',ylabel='67 systems, low → high true score');a.set_title('A   The same 30 core tasks; 10 routed per system',loc='left',fontsize=11)
    a.legend(handles=[Line2D([],[],lw=5,c=c,label=l) for c,l in [('#285bb2','Shared core'),('#00885a','Agent-specific boundary tasks')]],loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
    t=np.array([float(pred[r['agent']]['actual'])*100 for r in rows]);v=np.array([float(pred[r['agent']]['estimate'])*100 for r in rows]);flag={r['agent'] for r in readcsv(R/'flagships.csv') if r['top15']=='True'}
    mask=np.array([r['agent'] in flag for r in rows]);b.scatter(t[~mask],v[~mask],s=27,c='#528fa3',alpha=.8);b.scatter(t[mask],v[mask],s=31,marker='D',c='#c57727',label='Top 15');b.plot([0,100],[0,100],'--',lw=1,c='#556775')
    b.set(xlim=(0,100),ylim=(0,100),xlabel='True pass rate (%)',ylabel='Estimated pass rate (%)',aspect='equal');b.set_title('B   Full-score calibration at K=40',loc='left',fontsize=11);b.legend(frameon=False);grid(fig,[b]);save(fig,'fig4_routing_calibration_2view')
def five():
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    raw=readcsv(R/'reader_pairs.csv');x=np.array([float(r['b_ds']) for r in raw]);y=np.array([float(r['b_qwen']) for r in raw]);valid=np.array([int(r['valid']) for r in raw],bool)
    ax=axs[0,0];ax.plot([-6,6],[-6,6],'--',c='#a0aab3',lw=1);ax.scatter(x[valid],y[valid],s=18,color='#2878a3',alpha=.65);ax.scatter(x[~valid],y[~valid],marker='x',s=28,color='#b85b2b',label='No Qwen probability');ax.set(xlabel='DeepSeek difficulty coordinate',ylabel='Qwen difficulty coordinate');ax.set_title('A   Same 150 tasks, two readers',loc='left');ax.legend(frameon=False,fontsize=8)
    raw=get('CleanReader','transfer');m={k:{r['agent']:float(r['auc']) for r in raw if r['reader']==k} for k in ('DeepSeek','Qwen30B')}; flags={r['agent'] for r in readcsv(R/'flagships.csv') if r['above70']=='True'};ax=axs[0,1]
    for flag,label,color in [(False,'Other submissions','#688ea5'),(True,'Public500 score > 70%','#b9712b')]:
        ids=[n for n in m['DeepSeek'] if (n in flags)==flag]
        ax.scatter([m['DeepSeek'][n] for n in ids],[m['Qwen30B'][n] for n in ids],s=25,alpha=.81,c=color,label=label)
    lo=min(min(v.values()) for v in m.values())-.02;hi=max(max(v.values()) for v in m.values())+.02
    ax.plot([lo,hi],[lo,hi],'--',color='#8999a4',lw=1.1);ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='DeepSeek AUROC',ylabel='Qwen AUROC');ax.legend(frameon=False,fontsize=8);ax.set_title('B   Transfer to external submissions',loc='left')
    metrics=get('CleanReader','metrics');ms=['Qwen30B 2-View',MAIN,'Uniform','Issue-Medoids','gp-IRT']
    for ax,key,lab in zip(axs[1],['mae','tau'],['MAE (pp) ↓','Kendall τ-b ↑']):
        for method in ms:
            rr=[r for r in metrics if r['method']==method];ks=[int(r['k']) for r in rr];ax.plot(ks,[float(r[key]) for r in rr],color=C[method],marker=markers[method],ls='--' if method in ('Uniform','gp-IRT') else '-',label=L.get(method,method),lw=2.3 if method in ms[:2] else 1.4)
        ax.set(xticks=ks,xlabel='Executed tasks (K)',ylabel=lab);ax.set_title(('C   Full-score error' if key=='mae' else 'D   Submission ranking'),loc='left')
    grid(fig,axs);handles,labels=axs[1,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False,fontsize=8.8);fig.suptitle('Clean150   |   Replacing the repository reader',fontsize=16,weight='bold');save(fig,'fig5_reader_agnosticism')
def main():
    one();methods_plot('fig2_public_rest400_2view',['Public500','Rest400'],[MAIN,'Uniform','Issue-Medoids',STATIC,'gp-IRT','Outcome-KRR'],'Full-score estimation and ranking','Two-view SWE-bench map · shading = pointwise 95% agent bootstrap')
    methods_plot('fig3_controlled_drift_2view',['Controlled100','Drift6'],[MAIN,'Uniform','gp-IRT','Outcome-KRR'],'Transfer from public submissions to controlled harnesses','Seven configurations and the six variants left after removing H150',True)
    four()
    methods_plot('fig6_second_benchmark',['BFCL800','Terminal89'],[MAIN,'Uniform','Category-Stratified','Issue-Medoids',STATIC,'gp-IRT','Outcome-KRR'],'Transfer beyond software repair','One read of the initial task · no interactive execution in the reader')
    if (R/'CleanReader-metrics.csv').exists():
        five()
if __name__=='__main__':main()
