"""Publication figures backed by the unrounded study and profile data."""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from evaluate import REPORT, PROFILE, features

BLUE, GREEN, RUST, PURPLE, GRAY, DARK = '#2866ab','#008266','#c2492b','#8362af','#657788','#163044'
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':10.5,
                     'axes.unicode_minus':False,'pdf.fonttype':42,'axes.titleweight':'bold',
                     'axes.titlepad':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#c3d0d9','text.color':DARK,'axes.labelcolor':DARK,
                     'xtick.color':'#496177','ytick.color':'#496177','legend.frameon':False})


def save(fig,name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
    for ext in ('png','pdf'):
        fig.savefig(REPORT/f'{name}.{ext}',dpi=205,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def panorama(data,rows):
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.8),layout='constrained')
    repo = sorted(set(r['repo'] for r in rows),key=lambda key:np.median([r['b'] for r in rows if r['repo']==key]))
    grouped = [[r['b'] for r in rows if r['repo']==key] for key in repo]
    a.boxplot(grouped,orientation='horizontal',patch_artist=True,
              tick_labels=[f"{k.split('/')[-1]}  ({len(g)})" for k,g in zip(repo,grouped)],
              medianprops=dict(color=RUST,lw=1.6),boxprops=dict(facecolor='#d8e9fa',edgecolor=BLUE),
              whiskerprops=dict(color=GRAY),capprops=dict(color=GRAY),
              flierprops=dict(marker='.',markeredgecolor=GRAY))
    a.axvline(0,color=GRAY,lw=.9,ls='--')
    a.set(xlabel='500 题池内的难度 b    → 更难',title='仓库难度分布与题数')
    a.grid(axis='x',alpha=.15)
    full = [r for r in data['transfer'] if r['pool']=='Public500']
    strict = {r['agent'] for r in data['transfer'] if r['pool']=='Strict500'}
    scores = [r['auc_b'] for r in full]
    others = [[r['auc_b'] for r in full if (r['agent'] in strict)==v] for v in (True,False)]
    start,stop = np.floor(min(scores)*50)/50, np.ceil(max(scores)*50)/50
    b.hist(others,bins=np.linspace(start,stop,12),stacked=True,label=['零空生成','1–5 道空生成'],
           color=[BLUE,'#98bddc'],edgecolor='white')
    b.axvline(np.mean(scores),color=RUST,ls='--',lw=1.5,label=f'均值 {np.mean(scores):.3f}')
    b.set(xlabel='每个提交的 AUROC（用 −b 预测成功）',ylabel='公开提交数',title='同一张难度图在公开提交上的区分度')
    b.yaxis.set_major_locator(MaxNLocator(integer=True))
    b.margins(y=.31)
    b.legend(ncols=2,loc='upper center',fontsize=9)
    b.grid(axis='y',alpha=.15)
    save(fig,'panorama')


def comparisons(data,pool,filename,title):
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    rows=[r for r in data['metrics'] if r['pool']==pool]
    methods=[['Read-MoE-CAT','Read-Static','Issue-Medoids','Repo','Uniform'],
             ['Read-MoE-CAT','Outcome-KRR','gp-IRT','p-IRT','Mid-linear','Mid-raw']]
    for i,(metric,label) in enumerate([('mae','MAE（百分点，越低越好）'),('tau','Kendall τ-b（越高越好）')]):
        for j,group in enumerate(methods):
            ax=axes[i,j]
            for method,color,marker in zip(group,[GREEN,BLUE,RUST,PURPLE,GRAY,'#b79021'],'os^DXv'):
                q=sorted((r for r in rows if r['method']==method),key=lambda r:r['k'])
                ax.plot([r['k'] for r in q],[r[metric] for r in q], label=method,
                        color=color,ls='--' if q[0]['type']=='MC' else '-',marker=marker,
                        ms=6 if method==group[0] else 5,lw=2.6 if method==group[0] else 1.6)
            ax.set(xticks=sorted(set(r['k'] for r in rows)),ylabel=label)
            ax.grid(axis='y',alpha=.22)
            ax.margins(x=.07,y=.11)
            if i==0:
                ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncols=3,columnspacing=1.1,fontsize=9)
            else:
                ax.set_xlabel('实做题数 K')
        low=min(ax.get_ylim()[0] for ax in axes[i])
        high=max(ax.get_ylim()[1] for ax in axes[i])
        for ax in axes[i]:
            ax.set_ylim(low,high)
    fig.suptitle(title+'    /    左侧为冷启动，右侧为历史方法与 Read-MoE-CAT',size=14,weight='bold')
    save(fig,filename)


def route_plot(data,rows):
    k = 40
    route = {r['agent']:r for r in data['routes'] if r['pool']=='Public500' and r['k']==k}
    ids={r['instance_id']:r['b'] for r in rows}
    fig,(a,b) = plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    t = sorted([r for r in data['transfer'] if r['pool']=='Public500'],key=lambda r:r['score'])
    for field,label,color in [('shared','公共覆盖题',BLUE),('routed','路由边界题',GREEN)]:
        for i in range(len(t)):
            q=route[t[i]['agent']]
            v=[ids[uid] for uid in q[field]]
            a.scatter(v,[i+1]*len(v),s=5,color=color,alpha=.67,label=label if i==0 else None)
    a.set(xlabel='入选题目难度 b',ylabel='公开提交（按真实通过率升序）',title='K = 40 的实做题分布')
    a.legend(loc='upper center',bbox_to_anchor=(.5,0),ncols=2,markerscale=2.5,borderaxespad=3.7)
    a.grid(axis='x',alpha=.15)
    b.plot([0,100],[0,100],ls='--',lw=1,color=GRAY,label='理想校准')
    for name,color,marker in [('Read-Static',BLUE,'s'),('Read-MoE-CAT',GREEN,'o')]:
        part=[r for r in data['predictions'] if r['pool']=='Public500' and r['method']==name and r['k']==k]
        b.scatter([r['actual']*100 for r in part],[r['estimate_mean']*100 for r in part],
                  s=24,alpha=.7,marker=marker,label=name,color=color)
    b.grid(alpha=.16)
    b.set(xlim=(0,100),ylim=(0,100),xlabel='真实通过率（%）',ylabel='估计通过率（%）',title='同一批提交的整卷估分')
    b.legend(loc='lower right')
    save(fig,'routing')


if __name__ == '__main__':
    data=json.loads((REPORT/'study.json').read_text())
    rows=[json.loads(l) for l in PROFILE.read_text().splitlines()]
    panorama(data,rows)
    comparisons(data,'Public500','public','公开榜单 500 题')
    comparisons(data,'Controlled100','controlled','受控七档 100 题')
    route_plot(data,rows)
