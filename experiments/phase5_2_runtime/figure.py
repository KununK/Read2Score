from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
def main():
    wc=rows(R/'parallel_wallclock_sim.csv');life=rows(R/'lifecycle_breakeven.csv')
    groups=[('Controlled100',10,'SWE-bench Verified','7 systems · solve + Docker grading'),
            ('Terminal89',9,'Terminal-Bench 2.0','59 submissions · end-to-end trial'),
            ('BFCL800',80,'BFCL V4 Multi-Turn','43 configurations · model latency only')]
    plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True})
    fig,ax=plt.subplots(3,2,figsize=(10.3,8.3),gridspec_kw={'width_ratios':[1,1.28]})
    fig.subplots_adjust(left=.13,right=.97,bottom=.12,top=.88,hspace=.75,wspace=.36)
    colors={'Full':'#424b55','Static':'#007a76','CAT':'#ad510f','gp-IRT':'#5863a5'}
    labels={'Full':'Full','gp-IRT':'gp-IRT','Static':'Static · 1 wave','CAT':'CAT · 2 waves'}
    for i,(pool,k,title,subtitle) in enumerate(groups):
        left,right=ax[i];select={r['method']:r for r in wc if r['pool']==pool and r['k']==str(k) and r['workers']=='8' and r['queue']=='fifo'}
        methods=['Full','gp-IRT','Static','CAT']
        full=float(select['Full']['wall_h'])*60
        for j,m in enumerate(methods):
            v=float(select[m]['wall_h'])*60
            left.barh(j,v,height=.56,color=colors[m])
            left.text(v+full*.025,j,f'{v:.1f} min'+(f'  ({full/v:.1f}×)' if m!='Full' else ''),va='center',fontsize=8)
        left.set_yticks(range(4),[labels[m] for m in methods]);left.invert_yaxis();left.set_xlim(0,full*1.31);left.grid(axis='x',alpha=.18)
        left.set_title(title+f'   |   K = {k}',loc='left',fontsize=10,weight='bold',pad=17)
        left.text(0,1.025,subtitle,transform=left.transAxes,color='#505860',fontsize=7.8)
        filt=[r for r in life if r['pool']==pool and r['k']==str(k) and r['workers']=='8' and int(r['M'])<=60]
        crosses=[]
        for m,h in [('Full',0),('gp-IRT',20),('gp-IRT',50),('Static',0),('CAT',0)]:
            g=[r for r in filt if r['method']==m and int(r['m_hist'])==h];xs=np.array([int(r['M']) for r in g]);ys=[float(r['total_h']) for r in g]
            right.plot(xs,ys,color=colors[m],ls='--' if h==20 else ':' if h==50 else '-',lw=1.8)
            if h:
                v=int(g[0]['first_le_full']);crosses.append(str(v))
                if v<=60:right.scatter([v],[float(g[v-1]['total_h'])],s=23,facecolors='white',edgecolors=colors[m],zorder=4)
        right.grid(alpha=.2);right.set_xlim(1,60);right.set_ylim(bottom=0);right.yaxis.set_major_locator(MaxNLocator(5))
        right.set_title('Warm vs full break-even: M = '+' / '.join(crosses)+' (20 / 50 prior)',loc='left',fontsize=8.8,pad=7)
        right.set_ylabel('Cumulative hours')
    ax[-1,0].set_xlabel('Mean FIFO wall time per system (minutes)');ax[-1,1].set_xlabel('Candidate systems evaluated in sequence')
    fig.text(.035,.97,'A',fontsize=14,weight='bold');fig.text(.067,.97,'Subset execution at eight workers',fontsize=12,weight='bold')
    fig.text(.525,.97,'B',fontsize=14,weight='bold');fig.text(.557,.97,'Day-zero lifecycle at eight workers',fontsize=12,weight='bold')
    fig.text(.035,.93,'Bars exclude map construction. Speedups use the ratio of mean wall times. Lines include measured or archived map construction windows.',fontsize=8)
    fig.legend(handles=[Line2D([],[],color=colors[m],ls=ls,lw=2,label=lab) for m,ls,lab in [('Full','-','Full benchmark'),('Static','-','Read2Score-Static'),('CAT','-','Read2Score-MoE-CAT'),('gp-IRT','--','gp-IRT · 20 prior'),('gp-IRT',':','gp-IRT · 50 prior')]],loc='lower center',bbox_to_anchor=(.5,.02),ncol=5,frameon=False)
    for ext in ('png','pdf'):fig.savefig(R/('fig_runtime_speedup_and_breakeven.'+ext),dpi=320,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
