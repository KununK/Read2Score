"""Publication plot with point-level source tables in the same report directory."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from integrity import REPORT

ARMS=('OpenHands','Minimal-Bash','Tree-File-2Call')
NICK=('OpenHands','Bash','Tree-File')
COLORS=('#11698b','#c56528','#327a52')
BASES=('Uniform','gp-IRT','Outcome-KRR')
GREYS=('#686a73','#706296','#8c6848')
STEM='fig_p51_reader_harness_orthogonality'
def render(s):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'xtick.color':'#3a444c','ytick.color':'#3a444c',
                         'axes.titleweight':'bold','pdf.fonttype':42,'axes.axisbelow':True})
    fig,axs=plt.subplots(2,3,figsize=(16,8.8))
    fig.subplots_adjust(left=.068,right=.974,top=.865,bottom=.145,wspace=.42,hspace=.47)
    fig.suptitle('How much does the reader harness change the evaluation?',x=.068,y=.97,ha='left',size=22,weight='bold')
    fig.text(.068,.916,'SWE-bench Verified  |  Clean150  |  DeepSeek-Flash with high thinking  |  identical 67 solver submissions',size=12)
    a,b,c,d,e,f=axs.ravel()
    g=np.eye(3)
    for r in s['geometry']:
        i,j=ARMS.index(r['left']),ARMS.index(r['right'])
        g[i,j]=r['spearman'];g[j,i]=r['pearson']
    im=a.imshow(g,vmin=0,vmax=1,cmap='Blues')
    for i in range(3):
        for j in range(3):
            a.text(j,i,f'{g[i,j]:.2f}',ha='center',va='center',color='white' if g[i,j]>.55 else '#152932',fontsize=14)
    a.set_xticks(range(3),NICK);a.set_yticks(range(3),NICK);a.tick_params(length=0)
    a.set_title('A   Difficulty-map agreement',loc='left',pad=10)
    a.set_xlabel('Above diagonal: Spearman  ·  Below: Pearson',size=9)
    labels=[]
    for j,group in enumerate(('All 67','Flagships')):
        for i,arm in enumerate(ARMS):
            r=next(r for r in s['auc'] if r['reader']==arm and r['group']==group)
            pos=3*j+i+.5*j
            b.plot([r['lo'],r['hi']],[pos,pos],lw=2.1,color=COLORS[i])
            b.scatter(r['auc'],pos,s=46,color=COLORS[i],marker='o' if j==0 else 'D',zorder=4)
            labels.append((pos,('All  ·  ' if j==0 else 'Top  ·  ')+NICK[i]))
    b.set_yticks([v for v,_ in labels],[n for _,n in labels],size=9)
    b.invert_yaxis();b.grid(axis='x',alpha=.25)
    b.set_title('B   Per-task discrimination',loc='left',pad=10);b.set_xlabel('Mean solver AUROC  ·  95% two-way CI')
    for j,ctrl in enumerate(('Non-OpenHands','Non-OH excl. shared prompt','Score-matched non-OH')):
        for i,arm in enumerate(ARMS[1:]):
            r=next(r for r in s['bias'] if r['control']==ctrl and r['reader']==arm)
            pos=j+(.12 if i else -.12)
            c.plot([r['lo'],r['hi']],[pos,pos],color=COLORS[i+1],lw=2.1)
            c.scatter(r['estimate'],pos,color=COLORS[i+1],s=40,zorder=4)
    c.axvline(0,color='#47515a',ls='--',lw=1);c.invert_yaxis();c.grid(axis='x',alpha=.25)
    c.set_yticks([0,1,2],['All non-OH (65)','Excl. TRAE* (64)','Score-matched (10)'],size=9)
    c.set_title('C   Reader–solver interaction',loc='left',pad=10)
    c.set_xlabel('AUROC difference in differences  ·  95% CI',size=9)
    c.text(.02,-.19,'*One TRAE submission used an OpenHands prompt.',transform=c.transAxes,size=8,color='#45515c')
    for ax,mode,key,title in [(d,'CAT','mae','D   Adaptive score estimation'),
                              (e,'Static','mae','E   Fixed-anchor score estimation'),
                              (f,'CAT','tau','F   Adaptive solver ranking')]:
        for i,name in enumerate((*ARMS,*BASES)):
            sel=[r for r in s['metrics'] if (r['method']==name and r['reader']=='Baseline') or
                 (r['reader']==name and r['method']==mode and r['domain']=='shared')]
            sel.sort(key=lambda r:r['k'])
            ax.plot([r['k'] for r in sel],[r[key] for r in sel],color=(*COLORS,*GREYS)[i],
                    lw=2 if i<3 else 1.45,marker=('o','s','D',None,None,None)[i],
                    ms=4,ls=('-','-','-','--',':','-.')[i])
        ax.set_xticks(s['budgets']);ax.set_xlabel('Executed tasks K out of 150')
        ax.set_ylabel('MAE (percentage points)' if key=='mae' else 'Kendall’s τ-b')
        ax.grid(alpha=.2);ax.set_title(title,loc='left',pad=9)
    handles=[Line2D([0],[0],color=col,lw=2,marker=m,ls=ls,label=label)
             for col,m,ls,label in zip((*COLORS,*GREYS),('o','s','D',None,None,None),
                                        ('-','-','-','--',':','-.'),(*ARMS,*BASES))]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.038),ncol=6,frameon=False,fontsize=10)
    fig.text(.068,.018,'D–F use the same shared domain features. Table files also include reader-specific domains and fixed-anchor rankings.',size=9,color='#46505b')
    fig.savefig(REPORT/(STEM+'.png'),dpi=320,facecolor='white')
    fig.savefig(REPORT/(STEM+'.pdf'),facecolor='white')
    plt.close(fig)
if __name__=='__main__':render(json.loads((REPORT/'summary.json').read_bytes()))

