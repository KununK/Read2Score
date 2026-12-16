"""English publication figures from the numeric report tables only."""
from base import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np
import sys
STATIC,CAT,FLUID='Read2Score-Static','Read2Score-MoE-CAT','Fluid-IRT-CAT'
DISPLAY={'Public500':'SWE-bench Verified','Terminal89':'Terminal-Bench 2.0','BFCL800':'BFCL V4 Multi-Turn',
         'GAIA165':'GAIA validation','TAU-Airline50':'τ-bench Airline','CORE45':'CORE-Bench Hard'}
BUDGET={'GAIA165':20,'TAU-Airline50':10,'CORE45':9}
INK='#142d43';SLATE='#526578';GRAY='#95a6b1'
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#b2c3cd',
 'text.color':INK,'axes.labelcolor':INK,'xtick.color':SLATE,'ytick.color':SLATE,'axes.titlecolor':INK,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True,
 'xtick.major.size':3,'ytick.major.size':0,'axes.titleweight':700,'axes.titlelocation':'left',
 'savefig.facecolor':'white','lines.solid_capstyle':'round','legend.frameon':False})
style={STATIC:('#0065ac','o','-',2.2), CAT:('#d84e31','D','-',2.2), FLUID:('#653aa2','^','-',1.85),
       'Full':('#273f53','s','--',1.6),'Uniform Random':('#465766','x','--',1.25),
       'gp-IRT':('#008176','v','-.',1.45),'Stratified Random':('#97a9ba','',':',1),
       'Text-Medoids':('#6b8294','',':',1.35),
       'Mid-linear':('#c8a354','',':',1.2),'TailoredBench':('#98627a','','--',1.1),
       'SparseEval':('#63853f','s','--',1.05),'EssenceBench':('#bc7a09','P','--',1.15),
       'Anchor Points':('#a2a1bb','',':',1.2),'Outcome-KRR':('#5f7493','','--',1.1)}
def fmt(key):
    color,m,ls,lw=style[key]
    return dict(color=color,marker=m,ls=ls,lw=lw,markersize=4.2,markeredgewidth=.8,markeredgecolor='white' if m!='x' else color)
def legend(fig,keys,ncol,y):
    handles=[Line2D([0],[0],**fmt(key)) for key in keys]
    fig.legend(handles,keys,loc='upper center',bbox_to_anchor=(.51,y),ncol=ncol,
        fontsize=8.3,handlelength=2.3,columnspacing=1.4,handletextpad=.55)
def grid(ax):
    ax.grid(axis='y',color='#dde6eb',linewidth=.75);ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
def finish(fig,name):
    for ext in ['pdf','png']:fig.savefig(R/(name+'.'+ext),dpi=300,metadata={'Creator':'Read2Score | Phase 6'})
    plt.close(fig)
def overview():
    rows=readcsv(R/'all_benchmarks_metrics.csv')
    fig=plt.figure(figsize=(13.5,12.1))
    groups=fig.add_gridspec(2,3,left=.063,right=.978,top=.846,bottom=.088,hspace=.37,wspace=.237)
    fig.text(.04,.96,'Benchmark compression across six domains',fontsize=19,weight=700)
    fig.text(.04,.935,'Error and ranking on the same held-out systems at each budget.  Blue and orange use no historical outcomes.',fontsize=10.5,color=SLATE)
    keys=[x for x in style if x!='Full']
    legend(fig,keys,7,.927)
    for j,(pool,title) in enumerate(DISPLAY.items()):
        group=groups[j//3,j%3].subgridspec(2,1,hspace=.14,height_ratios=[1.15,1])
        dat=[r for r in rows if r['pool']==pool and r['scope']=='common']
        ks=sorted({int(t['k']) for t in dat})
        assert len(dat)==len(keys)*len(ks)
        for a,metric in enumerate(['mae','tau']):
            ax=fig.add_subplot(group[a,0]);grid(ax)
            for meth in keys[::-1]:
                pp=sorted([t for t in dat if t['method']==meth],key=lambda r:int(r['k']))
                assert list(map(lambda r:int(r['k']),pp))==ks
                y=np.array([float(t[metric]) if t[metric] else np.nan for t in pp])
                ax.plot(ks,y,**fmt(meth),alpha=.77 if meth not in keys[:5] else 1)
            ax.set_xticks(ks);ax.set_xlim(ks[0]-.064*np.ptp(ks),ks[-1]+.064*np.ptp(ks))
            if not a:
                ax.set_title(chr(65+j)+'   '+title,fontsize=11.8,pad=21)
                ax.text(0,1.048,f"{dat[0]['agents']} systems    /    {dat[0]['items']} tasks",transform=ax.transAxes,fontsize=8.4,color=SLATE)
                ax.set_ylabel('MAE (pp)  ↓')
                ax.set_ylim(bottom=0);ax.tick_params(axis='x',labelbottom=False)
            else:
                ax.set_ylabel('Kendall τ-b  ↑');ax.set_xlabel('Tasks evaluated, K')
                lo,hi=ax.get_ylim();ax.set_ylim(lo,min(1.02,hi+.013))
    fig.text(.04,.026,'Each dot or line vertex is a separate budget. Randomized methods average 1,000 draws. The separate trajectory cohort is reported in the tables.',color=SLATE,fontsize=9)
    finish(fig,'fig_p6_six_benchmarks_grid')
def waves():
    timing=readcsv(R/'hal_runtime_cost_audit.csv');life=readcsv(R/'hal_lifecycle_breakeven.csv')
    fig,axes=plt.subplots(3,3,figsize=(13.45,10.8))
    fig.subplots_adjust(left=.073,right=.976,bottom=.098,top=.826,wspace=.265,hspace=.505)
    fig.text(.042,.957,'Adaptive accuracy and the cost of sequential evaluation',fontsize=18.5,weight=700)
    fig.text(.042,.923,'Eight workers per candidate   /   measured task spans and billed usage   /   matched systems with complete records only',fontsize=10.4,color=SLATE)
    methods=['Full',STATIC,CAT,FLUID]
    legend(fig,methods,4,.906)
    for c,(p,k) in enumerate(BUDGET.items()):
        summary=[r for r in timing if r['pool']==p]
        data=[r for r in life if r['pool']==p and int(r['k'])==k]
        ax=axes[0,c];grid(ax)
        ax.set_title(f"{chr(65+c)}   {DISPLAY[p]}",pad=21,fontsize=11.7)
        ax.text(0,1.05,f"{summary[0]['agents']} of {summary[0]['total_agents']} systems   /   all K",transform=ax.transAxes,fontsize=8.6,color=SLATE)
        if not data:
            for a in axes[:,c]:a.text(.5,.5,'No complete timings',transform=a.transAxes,ha='center')
            continue
        points=[]
        for method in methods:
            rec=[r for r in summary if r['method']==method]
            if method=='Full':rec=rec[:1]
            x=np.array([float(r['our_8w_min']) for r in rec])
            y=np.array([float(r['mae_pp']) for r in rec])
            size=np.array([5+1.5*i for i in range(len(rec))]) if method!='Full' else np.array([8])
            ax.scatter(x,y,s=size**2,c=style[method][0],marker=style[method][1],edgecolor='white',lw=.6,zorder=4)
            points+=list(zip(x,y))
        front=[];best=np.inf
        for x,y in sorted(points):
            if y<best:best=y;front.append((x,y))
        ax.plot(*zip(*front),ls=':',lw=1.65,color=GRAY)
        ax.set_xscale('log')
        loc=[x for x in [1,2,5,10,20,50,100,200,500,1000] if ax.get_xlim()[0]<x<ax.get_xlim()[1]]
        ax.set_xticks(loc,labels=list(map(str,loc)));ax.minorticks_off()
        ax.set_xlabel('Per-system minutes (log scale)');ax.set_ylabel('MAE (pp)  ↓')
        lo,hi=ax.get_ylim();ax.set_ylim(-.08*hi,hi*1.07);ax.margins(x=.11)
        for row,(unit,label) in enumerate([('min','Worker-pool hours'),('usd','Cost (USD)')],start=1):
            ax=axes[row,c];grid(ax)
            for method in methods:
                records=sorted([r for r in data if r['method']==method],key=lambda r:int(r['M']))
                x=[int(t['M']) for t in records]
                y=[float(t['total_'+unit])/(60 if unit=='min' else 1) for t in records]
                assert x==list(range(1,51))
                opts=fmt(method);opts.update(marker=None)
                ax.plot(x,y,**opts)
                if method==FLUID:
                    cross=records[0]['first_le_full_'+unit]
                    if cross and int(cross)<=50:
                        j=int(cross)-1;ax.scatter(x[j],y[j],c=INK,s=22,zorder=5,edgecolor='white',lw=.45)
            text=f'Fluid vs Full: M* = {cross}' if cross else 'Fluid never breaks even'
            ax.set_title(f'K = {k}     {text}',fontsize=9.8,pad=7)
            ax.set_xlim(1,50);ax.set_ylim(bottom=0);ax.set_xticks([1,10,20,30,40,50])
            ax.set_xlabel('New systems, M');ax.set_ylabel(label)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda a,i:f'{a:,.0f}' if a>=10 else f'{a:g}'))
    fig.text(.042,.038,'Top: larger symbols denote higher K. Dotted segments join non-dominated points. The top row excludes setup.',fontsize=9,color=SLATE)
    fig.text(.042,.019,'Below: Read2Score includes one map. Fluid includes 20 historical runs. Each candidate needs 1 wave (Static), 2 waves (MoE-CAT), or K waves (Fluid).',fontsize=9,color=SLATE)
    finish(fig,'fig_p6_cat_waves_and_breakeven')
if __name__=='__main__':
    overview();waves()
