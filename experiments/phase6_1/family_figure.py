"""Publication figure, using the directly observed reader and frozen estimator exports."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/r2s-p61-family-mpl')
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from family_profiles import REPORT,DS,AST,LUN,ENS,CLEAN,TERM,GAIA,TAU,CORE,POOLS,CORE_READERS,rows,write
from cat_io import STATIC,MOE,records

INK='#172E41'
MUTED='#445B70'
LINE='#D9E2E6'
TINT='#F2F6F8'
BG='white'
C={DS:'#167968',AST:'#245BB9',LUN:'#8A47A6',ENS:'#BA571D'}
M={DS:'o',AST:'s',LUN:'^',ENS:'D'}
LAB={DS:'DeepSeek Flash',AST:'GPT-6.3 Astra',LUN:'GPT-6 Luna',ENS:'Ensemble'}
DATASET={CLEAN:'SWE Clean150',TERM:'Terminal89',GAIA:'GAIA165',TAU:'Airline50',CORE:'CORE45'}
NAMES={AST:'GPT-6.3 Astra',LUN:'GPT-6 Luna',DS:'DS Flash · tree','DS-ON':'DS Flash · OH','DS-OFF':'DS Flash · OH off',
       'DS-Bash':'DS Flash · bash','deepseek-v4-pro':'DS V4 Pro',
       'qwen4-max':'Qwen4 Max','qwen4-35b-a3b':'Qwen4 35B','qwen3.8-flash':'Qwen3.8 Flash',
       'Q38-27B-ON':'Qwen3.8 27B','Q38-27B-OFF':'Qwen3.8 27B off','Q30-OFF':'Qwen3 Coder 30B off',
       'Q14-ON':'Qwen3 14B','Q14-grounded':'Qwen3 14B grounded','Q14-OFF':'Qwen3 14B off',
       'glm-5.4':'GLM 5.4',ENS:'Ensemble'}
FAMILY_LINES=[2,7,16,17]
FOLDER='fig_p61_five_families_and_ceiling'

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'pdf.fonttype':42,'ps.fonttype':42,
  'text.color':INK,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
  'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
  'axes.edgecolor':LINE,'xtick.major.size':0,'ytick.major.size':0,'grid.color':LINE,
  'axes.axisbelow':True,'figure.facecolor':BG})


def title(fig,x,y,key,text,sub):
    fig.text(x,y,key,weight='bold',color='#087567',fontsize=13,va='top')
    fig.text(x+.024,y,text,weight='bold',fontsize=13,va='top')
    fig.text(x+.024,y-.022,sub,fontsize=9.25,color=MUTED,va='top')


def corr(fig):
    lookup={(r['left'],r['right']):float(r['spearman']) for r in rows(REPORT/'cross_family_correlations.csv')
            if r['pool']==CLEAN}
    vals=np.array([[lookup[x,y] for y in NAMES] for x in NAMES])
    assert np.allclose(vals,vals.T) and np.allclose(vals.diagonal(),1)
    ax=fig.add_axes([.151,.406,.373,.475])
    palette=colors.LinearSegmentedColormap.from_list('divergence',
              [(0,'#ECCAAA'),(.090909,'#FAF8F3'),(.38,'#BDDCD7'),(.66,'#4DA39B'),(.82,'#157671'),(1,'#084F4D')])
    norm=colors.Normalize(-.10,1.)
    edges=np.arange(len(NAMES)+1)-.5
    arr=ax.pcolormesh(edges,edges,vals,cmap=palette,norm=norm,shading='flat',rasterized=False,edgecolors='face',linewidth=.12)
    ax.set_ylim(edges[-1],edges[0])
    ax.set_yticks(np.arange(len(NAMES)),labels=[f'{i+1:02d}   {s}' for i,s in enumerate(NAMES.values())],
                  fontsize=9)
    ax.set_xticks(np.arange(len(NAMES)),labels=[f'{i+1:02d}' for i in range(len(NAMES))],fontsize=8.4)
    ax.tick_params(axis='both',pad=5)
    for x in FAMILY_LINES:
        ax.axvline(x-.5,color='white',lw=2)
        ax.axhline(x-.5,color='white',lw=2)
    for i,k in enumerate(NAMES):
        if k in C:
            ax.get_yticklabels()[i].set_color(C[k])
            ax.get_yticklabels()[i].set_weight('bold')
        for j in range(i+1):
            v=vals[i,j]
            t='1' if i==j else f'{v:.2f}'.replace('0.','.').replace('-.00','.00')
            ax.text(j,i,t,ha='center',va='center',fontsize=7.7,
                    color='white' if v>.66 or v<-.37 else '#123540')
    cb=fig.colorbar(arr,cax=fig.add_axes([.535,.413,.008,.461]),ticks=[-.1,0,.2,.4,.6,.8,1])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.4,pad=4)
    cb.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))


def forest(fig):
    designs={'Matched 1:1':'Matched 1:1','No RAG':'Exclude RAG','Verified model only':'Explicit labels'}
    lookup={(r['reader'],r['design']):r for r in rows(REPORT/'family_bias_audit.csv') if r['reference']==DS}
    series=[(tag,name,lookup[tag,name]) for name in designs for tag in (AST,LUN)]
    lim=max(abs(float(v[f])) for _,_,v in series for f in ('lo95','hi95'))
    lim=np.ceil(lim*20)*.05+.006
    ax=fig.add_axes([.712,.690,.149,.181])
    ax.set_xlim(-lim,lim)
    ax.set_ylim(-.65,5.8)
    ax.axvline(0,color='#597483',lw=1,ls=(0,(3,2)))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4,symmetric=True))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%+.2f'))
    ax.tick_params(axis='x',pad=4,labelsize=8.2)
    for j in (1.5,3.5):
        ax.plot([-.69,1.79],[j]*2,transform=ax.get_yaxis_transform(),clip_on=False,color=LINE,lw=.8,zorder=-1)
    ax.set_yticks([])
    for i,(tag,name,row) in enumerate(series):
        v,l,h=[float(row[f]) for f in ('estimate','lo95','hi95')]
        y=5-i
        if not i%2:
            ax.text(-.69,y-.5,designs[name]+f"\n{row['n_gpt']} pairs",va='center',
                    transform=ax.get_yaxis_transform(),fontsize=8.9,linespacing=1.45)
        ax.text(-.075,y,tag,va='center',ha='right',transform=ax.get_yaxis_transform(),color=C[tag],
                weight='bold',fontsize=9.1)
        ax.plot([l,h],[y,y],color=C[tag],lw=1.8)
        ax.plot(v,y,color=C[tag],marker=M[tag],ms=7.6,mec='white',mew=.8)
        ax.text(1.065,y,f'{v:+.3f}  [{l:+.3f}, {h:+.3f}]',va='center',fontsize=8.9,
                transform=ax.get_yaxis_transform())
    ax.text(.50,-.19,'AUROC difference in differences',transform=ax.transAxes,color=MUTED,
            ha='center',fontsize=9.1)
    fig.text(.607,.629,'Positive estimates favor GPT solvers. Intervals resample tasks and matched pairs.',
             fontsize=9,color=MUTED)


def human(fig):
    table={(r['reader'],r['metric']):r for r in rows(REPORT/'family_gaia_human.csv') if not r['reference']}
    x0=.607
    cols=[.746,.837,.932]
    for x,s in zip(cols,['Level ρ','Step count ρ','L3 vs L1 AUROC']):
        fig.text(x,.535,s,ha='center',va='center',weight='bold',fontsize=9.3)
    fig.text(x0,.535,'Reader',va='center',weight='bold',fontsize=9.3)
    for i,tag in enumerate(CORE_READERS):
        y=.512-.0317*i
        if not i%2:
            fig.add_artist(Rectangle((x0-.004,y-.0157),.377,.0314,facecolor=TINT,transform=fig.transFigure,zorder=-1))
        fig.text(x0,y,LAB[tag],va='center',color=C[tag],weight='bold',fontsize=9.1)
        for x,k in zip(cols,['rho_level','rho_steps','auc_L3_vs_L1']):
            r=table[tag,k]
            value,lo,hi=[float(r[t]) for t in ('estimate','lo95','hi95')]
            fig.text(x,y+.0055,f'{value:.3f}',ha='center',va='center',fontsize=9.7,weight='bold')
            fig.text(x,y-.0067,f'[{lo:.3f}, {hi:.3f}]',ha='center',va='center',fontsize=8.0,color=MUTED)


def bottom(fig,table,score=False):
    ax=fig.add_axes([.609 if score else .104,.106,.365 if score else .362,.205])
    pool_y=np.arange(4,-1,-1)
    ax.set_ylim(-.50,4.50)
    ax.set_yticks(pool_y,labels=DATASET.values(),fontsize=9.2)
    ax.tick_params(axis='y',pad=9)
    ax.tick_params(axis='x',pad=5)
    ax.grid(axis='x',lw=.65)
    for y,pool in zip(pool_y,POOLS):
        if y%2==0:ax.axhspan(y-.46,y+.46,color='#F4F7F9',zorder=-1)
        tags=[k for k in CORE_READERS if (pool,k) in table]
        for tag,offset in zip(tags,.215*((len(tags)-1)/2-np.arange(len(tags)))):
            r=table[pool,tag]
            if score:
                v=r['mae_pp']
                ax.annotate(f'{v:.2f}',(v,y+offset),xytext=(6,0),textcoords='offset points',
                        va='center',ha='left',color=C[tag],fontsize=7.85)
            else:
                v,l,h=[float(r[k]) for k in ('estimate','lo95','hi95')]
                ax.plot([l,h],[y+offset]*2,lw=1.45,color=C[tag],solid_capstyle='round')
            ax.plot(v,y+offset,color=C[tag],marker=M[tag],mec='white',mew=.7,ms=7.0)
    if score:
        v=[r['mae_pp'] for r in table.values()]
        ax.set_xlim(np.floor(min(v))-.1,np.ceil(max(v))+.8)
        ax.set_xlabel('Mean absolute error (percentage points)   ·   lower is better',labelpad=5)
    else:
        ax.axvline(.50,ls=(0,(3,2)),lw=1,color=MUTED)
        low=min(float(r['lo95']) for r in table.values())
        high=max(float(r['hi95']) for r in table.values())
        ax.set_xlim(min(.488,low-.01),max(.85,high+.013))
        ax.xaxis.set_major_locator(ticker.MultipleLocator(.05))
        ax.set_xlabel('Mean task AUROC   ·   higher is better',labelpad=5)


def score_data():
    profiles=defaultdict(list)
    for pool in POOLS:
        for r in records(pool):
            if r['reader'] in CORE_READERS and r['method']==STATIC:
                profiles[pool,r['reader'],r['k']].append(100*abs(r['actual']-r['estimate']))
    aggregated=[]
    for (pool,tag,k),v in profiles.items():
        aggregated.append(dict(pool=pool,reader=tag,n=len(v),k=k,mae=float(np.mean(v))))
    table={}
    for pool in POOLS:
        for tag in CORE_READERS:
            if tag==LUN and pool not in (CLEAN,GAIA):continue
            cells=[r for r in aggregated if r['pool']==pool and r['reader']==tag]
            assert len(cells)=={CLEAN:5,TERM:4,GAIA:4,TAU:4,CORE:3}[pool],(pool,tag,len(cells))
            table[pool,tag]=dict(pool=pool,reader=tag,mean_over_k=len(cells),mae_pp=np.mean([r['mae'] for r in cells]))
    assert len(table)==17
    p=REPORT/'cat_mechanism_ablation.csv'
    if p.exists():
        ref={(r['dataset'],r['reader'],int(r['k'])):float(r['mae']) for r in rows(p)
             if r['method']==STATIC and r['readout']=='mean'}
        for r in aggregated:
            k=r['pool'],r['reader'],r['k']
            if k in ref:assert abs(r['mae']-ref[k])<1e-8,k
    write(REPORT/'family_static_budget_mean.csv',table.values())
    return table


def main():
    scores=score_data()
    ranks={(r['pool'],r['reader']):r for r in rows(REPORT/'family_auc.csv')
           if r['group']=='all' and r['reader'] in CORE_READERS}
    assert set(ranks)==set(scores)
    fig=plt.figure(figsize=(15.2,11.8))
    fig.text(.027,.978,'Reader agreement and transfer across five benchmarks',weight='bold',fontsize=17.1,va='top')
    handles=[Line2D([],[],ls='',marker=M[r],color=C[r],label=LAB[r],ms=7.7) for r in CORE_READERS]
    fig.legend(handles=handles,ncol=4,loc='upper right',bbox_to_anchor=(.987,.985),frameon=False,
               handletextpad=.35,columnspacing=1.35,fontsize=9.6)
    title(fig,.027,.925,'A','Difficulty agreement on SWE-bench','Spearman ρ across the same 150 tasks. Row numbers identify columns.')
    title(fig,.585,.925,'B','GPT vs. Claude solvers at matched scores',
          'Reader gain over DeepSeek Flash for GPT solvers minus the gain for Claude solvers.')
    title(fig,.585,.599,'C','Alignment with GAIA human annotations',
          '165 level labels, 164 numeric step counts and 79 tasks at levels 1 or 3.')
    title(fig,.027,.359,'D','Task discrimination','Each point averages AUROC across eligible solvers. Lines show 95% intervals.')
    title(fig,.523,.359,'E','Benchmark score estimation with Read2Score-Static',
          'One equal-weight mean across the tested budgets per benchmark and reader.')
    corr(fig);forest(fig);human(fig);bottom(fig,ranks);bottom(fig,scores,True)
    fig.text(.028,.028,'DS = DeepSeek. OH = OpenHands. Off = reasoning disabled. Tree = two-stage file reader. '
             'Ensemble averages difficulty percentiles across two readers, plus Qwen4 Max on SWE.',color=MUTED,fontsize=9.1)
    for extension in ('pdf','png'):
        fig.savefig(REPORT/(FOLDER+'.'+extension),dpi=300,facecolor='white')
    plt.close(fig)


if __name__=='__main__':main()
