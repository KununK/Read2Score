"""Vector plots of frozen estimates and 8-worker, within-cohort FIFO replays."""
from contrast61 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator,MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
INK='#172E41';MUTED='#445B70';LINE='#D9E2E6';ACC='#0a7668'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'pdf.fonttype':42,'ps.fonttype':42,'text.color':INK,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'axes.edgecolor':LINE,'xtick.major.size':0,'ytick.major.size':0,'grid.color':LINE,'axes.axisbelow':True,'figure.facecolor':'white'})
PANEL=['Controlled100','Terminal89','BFCL800','GAIA165','TAU-Airline50','CORE45']
TITLES=['SWE Controlled','Terminal-Bench','BFCL','GAIA','Airline','CORE-Bench']
P={GP:('#77639A','P','gp-IRT'),ZERO:('#717E8B','X','Zero-history Fluid'),BATCH:('#CD5A08','D','BatchCAT'),ONLINE:('#933359','*','Fluid-IRT-CAT'),
   STATIC:('#167968','s','Static'),MOE:('#245BB9','o','MoE-CAT'),FREE:('#149BB3','^','Unlocked'), 'Full':('#142F3C','v','Full')}
def heading(fig,x,y,tag,title,cap):
    fig.text(x,y,tag,va='top',color=ACC,fontsize=14,weight='bold')
    fig.text(x+.024,y,title,va='top',fontsize=13,weight='bold')
    fig.text(x+.024,y-.032,cap,va='top',fontsize=9.6,color=MUTED)
def plot():
    fig=plt.figure(figsize=(16,9))
    heading(fig,.027,.965,'A','Error across eight evaluation pools','30 pool–budget settings, equally weighted  ·  lower is better')
    heading(fig,.027,.497,'B','Where does the gain come from?','Matched changes in MAE  ·  positive values favor the change')
    heading(fig,.429,.965,'C','Accuracy versus time on eight workers','One point per budget  ·  lines trace nondominated choices  ·  lower left is better')
    fig.add_artist(Line2D([.41,.41],[.08,.96],transform=fig.transFigure,color=LINE,lw=1))
    ax=fig.add_axes([.158,.616,.221,.259])
    methods=[GP,ZERO,BATCH,ONLINE,STATIC,MOE,FREE]
    mean={r['method']:r for r in rows(R/'macro_means.csv') if r['grid']=='eight' and r['weight']=='cell' and r['reader'] in [DS,HI] and r['readout']==K0}
    dots=rows(R/'cat_mechanism_ablation.csv')
    records_draw=[]
    for j,md in enumerate(methods):
        col,mark,label=P[md];y=6-j
        ax.text(-.045,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),size=10.1,color=INK,weight='bold' if md in (ONLINE,MOE) else 'normal')
        a=float(mean[md]['mae'])
        x=np.array([float(r['mae']) for r in dots if r['dataset'] in ALL[:-1] and r['reader'] in (DS,HI) and r['method']==md and r['readout']==K0])
        assert len(x)==30 and abs(x.mean()-a)<1e-8
        lo,hi=np.percentile(x,[25,75])
        ax.plot([lo,hi],[y,y],lw=7,color=col,alpha=.22,solid_capstyle='round')
        ax.scatter(a,y,s=145 if md==ONLINE else 75,color=col,marker=mark,zorder=5,edgecolor='white',lw=.7)
        ax.text(1.008,y,f'{a:.2f}',ha='left',va='center',transform=ax.get_yaxis_transform(),size=10.3,color=col,weight='bold')
        records_draw.append(dict(panel='A',series=md,x=a,y=y,left=lo,right=hi))
    ax.set_yticks([]);ax.set(xlim=(1.9,10),ylim=(-.55,6.55));ax.set_xticks([2,4,6,8,10]);ax.grid(axis='x',lw=.7)
    ax.set_xlabel('MAE (pp)   •   dot = mean, bar = middle 50% of settings',labelpad=6,fontsize=9.1)
    ax.axhline(2.5,color=LINE,lw=.8)
    ax=fig.add_axes([.174,.17,.2,.236])
    cont={r['term']:r for r in rows(R/'macro_contributions.csv') if r['grid']=='eight' and r['weight']=='cell'}
    series=[('gp_total','gp-IRT to Fluid'),('gp_to_online_fixed2pl','Online, fixed 2PL'),('pure_online','Online, fixed reader'),('hist_parameters_same_ridge','2PL, fixed online rule'),('unlock_total','Unlocked vs MoE'),('batch_total','BatchCAT vs MoE')]
    ax.axvline(0,c=INK,lw=1,ls=(0,(3,2)))
    for j,(key,name) in enumerate(series):
        y=5-j
        a,l,h=[float(cont[key][col]) for col in ['delta','lo','hi']]
        col=[INK,P[ONLINE][0],P[ZERO][0],P[GP][0],P[FREE][0],P[BATCH][0]][j]
        ax.plot([l,h],[y,y],color=col,lw=1.9)
        ax.scatter(a,y,s=51,c=col,edgecolor='white',lw=.7,zorder=4)
        ax.text(-.05,y,name,ha='right',va='center',transform=ax.get_yaxis_transform(),size=9.8)
        ax.text(1.024,y,f'{a:+.2f}',transform=ax.get_yaxis_transform(),ha='left',va='center',weight='bold',size=9.9,color=col)
        records_draw.append(dict(panel='B',series=key,x=a,y=y,left=l,right=h))
    ax.set_yticks([]);ax.set(ylim=(-.5,5.5),xlim=(-1.6,3.1),xticks=[-1,0,1,2,3])
    ax.grid(axis='x',lw=.7);ax.set_xlabel('MAE reduction (pp) with paired 95% intervals',labelpad=6)
    fig.text(.028,.049,'B shows separate comparisons. The effects overlap and do not sum.',color=MUTED,fontsize=9.1)
    timing=rows(R/'cat_waves_wallclock_pareto.csv')
    marks=[STATIC,MOE,FREE,BATCH,ZERO,GP,ONLINE,'Full']
    for i,pool in enumerate(PANEL):
        group=[r for r in timing if r['pool']==pool and r['reader'] in ('DS','History','Full') and r['readout']=='integral']
        seen=set();points=[]
        for r in group:
            md=r['method']
            if md=='Full' and md in seen:continue
            seen.add(md)
            x=float(r['our_8w_min']);y=float(r['mae_pp'])
            points.append((x,y,md,r['k']))
            records_draw.append(dict(panel='C',pool=pool,series=md,k=r['k'] if md!='Full' else '',x=x,y=y))
        assert set(marks)==seen
        ax=fig.add_axes([.466+(i%2)*.269,.641-(i//2)*.241,.229,.176])
        ax.set_title(f"{TITLES[i]}    {group[0]['agents']}/{group[0]['total_agents']} systems",loc='left',fontsize=10.5,weight='bold',pad=5.5)
        ax.set_xscale('log');ax.set_xlim(3.5,365)
        ax.set_ylim(-1.2,21)
        ax.set_xticks([5,10,20,50,100,200],labels=['5','10','20','50','100','200'])
        ax.set_yticks([0,5,10,15,20]);ax.xaxis.set_minor_locator(NullLocator());ax.grid(True,lw=.55)
        if i%2==0:ax.set_ylabel('MAE (pp)',labelpad=3)
        if i>=4:ax.set_xlabel('Wall time (min, log scale)',labelpad=3)
        frontier=[]
        for x,y,md,k in sorted(points):
            if not frontier or y<frontier[-1][1]:frontier.append((x,y))
        ax.plot(*zip(*frontier),color='#2B4659',lw=1.,alpha=.9,ls='-',zorder=1)
        for x,y,md,k in sorted(points,reverse=True):
            color,m,_=P[md]
            ax.scatter(x,y,c=color,s=102 if md==ONLINE else 46,marker=m,edgecolor='white',lw=.6,zorder=2)
    handles=[Line2D([],[],color=P[md][0],marker=P[md][1],ls='none',ms=9 if md==ONLINE else 7,label=P[md][2]) for md in marks]
    fig.legend(handles=handles,ncol=4,frameon=False,loc='upper center',bbox_to_anchor=(.714,.896),
               columnspacing=1.6,handletextpad=.32,fontsize=9.4)
    fig.text(.443,.049,'C uses systems with complete timing. Replay excludes upfront profiling and historical training.',color=MUTED,fontsize=9.1)
    write(R/'cat_figure_data.csv',records_draw)
    for ext in ('png','pdf'):fig.savefig(R/('fig_p61_cat_anatomy_and_waves.'+ext),dpi=300)
    plt.close(fig)
if __name__=='__main__':plot()
