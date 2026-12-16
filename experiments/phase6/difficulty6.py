"""Phase 6 post-freeze difficulty audit. Run this file with python -B after HAL finalization."""
from __future__ import annotations

import os
import numpy as np
from scipy.stats import kendalltau, rankdata
from base import A, D, R, js, sha, readcsv, writecsv

SEED, B = 20261211, 1000
GAIA, TAU, CORE = POOLS = ('GAIA165', 'TAU-Airline50', 'CORE45')
LABEL = {GAIA: 'GAIA', TAU: 'τ-bench Airline', CORE: 'CORE-Bench Hard'}
N = {GAIA: 165, TAU: 50, CORE: 45}
TIERS = ('High', 'Middle', 'Low')


def exact_join(path, key, ids):
    rows = readcsv(path)
    idx = {r[key]:r for r in rows}
    if len(rows) != len(idx) or set(idx) != set(ids):
        raise ValueError(f'Duplicate or unmatched item IDs in {path}')
    return [idx[i] for i in ids]


def holm(rows):
    """One set of simultaneous tests per explicitly defined family."""
    test = sorted((r for r in rows if r.get('p') is not None), key=lambda r: r['p'])
    highest = 0.
    for j, r in enumerate(test):
        highest = max(highest, min(1., (len(test)-j)*r['p']))
        r['p_holm'] = highest
        r['tests'] = len(test)


def interval(point, bs, null=None, zero=None):
    if not np.isfinite(point):
        return dict(estimate=None, lo95=None, hi95=None, bootstrap_n=0, p=None, p_holm=None)
    bs = bs[np.isfinite(bs)]
    limits = np.percentile(bs, [2.5,97.5]) if bs.size else (None, None)
    p = None
    if zero is not None and bs.size:
        reference = bs-point if null is None else null[np.isfinite(null)]-zero
        p = (1 + np.sum(abs(reference) >= abs(point-zero)-1e-12))/(len(reference)+1)
    return dict(estimate=point, lo95=limits[0], hi95=limits[1], bootstrap_n=len(bs), p=p, p_holm=None)


def auc_draws(y, b_arms, seed):
    """Tie-aware weighted U-statistics. Shared draws preserve both item and agent pairing."""
    y = np.asarray(y, float)
    if y.ndim != 2 or not np.isin(y, (0,1)).all():
        raise ValueError('Expected complete 0/1 array')
    m,n = y.shape
    kept = np.flatnonzero((y.sum(1)>0) & (y.sum(1)<n))
    if not len(kept):
        return {arm:(np.full(m,np.nan), np.full(B,np.nan)) for arm in b_arms}
    y = y[kept]
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(n), rng.multinomial(n,np.full(n,1./n),size=B)])
    agents = rng.integers(0,len(kept),size=(B,len(kept)))
    pos = w@y.T
    denom = pos*(n-pos)
    out = {}
    for arm, b in b_arms.items():
        if len(b) != n or not np.isfinite(b).all():
            raise ValueError('Invalid frozen difficulty map')
        # A higher ease score (-b) should predict a 1. Ties count one half.
        _, inv = np.unique(-np.asarray(b), return_inverse=True)
        order = np.argsort(inv,kind='stable')
        start = np.r_[0, np.flatnonzero(np.diff(inv[order]))+1]
        counts = np.add.reduceat(w[:,order],start,axis=1)
        mids = (counts.cumsum(1)-.5*counts)[:,inv]
        u = (w*mids)@y.T-.5*pos**2
        scores = np.divide(u, denom, out=np.full_like(u,np.nan), where=denom>0)
        per_agent = np.full(m,np.nan)
        per_agent[kept] = scores[0]
        picked = np.take_along_axis(scores[1:],agents,axis=1)
        n_valid = np.isfinite(picked).sum(1)
        draws = np.divide(np.nansum(picked,axis=1), n_valid,
                          out=np.full(B,np.nan),where=n_valid>0)
        out[arm] = per_agent, draws
    return out


def external_auc(pool, scope, agents, y, arms, seed, rows, detail):
    results = auc_draws(y, arms, seed)
    if 'L1' in results:
        results['L2-minus-L1'] = tuple(u-v for u,v in zip(results['L2'],results['L1']))
    for arm,(a,bs) in results.items():
        available = np.isfinite(a)
        est = np.mean(a[available]) if available.any() else np.nan
        delta = arm == 'L2-minus-L1'
        rows.append(dict(pool=pool, scope=scope, arm=arm, statistic='delta_auc' if delta else 'macro_auc',
                         n_items=y.shape[1], n_agents=len(a), n_defined=int(available.sum()),
                         **interval(est,bs,zero=0. if delta else None)))
        detail.extend(dict(pool=pool,scope=scope,arm=arm,agent=name,n_items=y.shape[1],
                           n_success=int(y[j].sum()),value=a[j] if available[j] else None)
                      for j,name in enumerate(agents))


def staircase(pool, y, b, seed):
    """Fixed pools and ranks. Resample rows and columns independently within each cell."""
    rng = np.random.default_rng(seed)
    scores = y.mean(1)
    tiers = np.floor(3*(rankdata(-scores,method='average')-.5)/len(scores)).astype(int)
    ordered = np.argsort(b,kind='stable')
    bins = np.array_split(ordered,5)
    rows = []
    for t,tier in enumerate(TIERS):
        aa = np.flatnonzero(tiers==t)
        if not len(aa):
            continue
        # Keep the same resampled agents across all five bins.
        wa = rng.multinomial(len(aa),np.full(len(aa),1./len(aa)),B)/len(aa)
        for q,ii in enumerate(bins,1):
            sub = y[np.ix_(aa,ii)]
            wt = rng.multinomial(len(ii),np.full(len(ii),1./len(ii)),B)/len(ii)
            draws = np.sum((wa@sub)*wt,axis=1)
            lo,hi = np.percentile(draws,[2.5,97.5])
            rows.append(dict(pool=pool, tier=tier, quintile=q, n_agents=len(aa),
                             score_min=scores[aa].min(),score_max=scores[aa].max(),
                             n_items=len(ii),b_min=b[ii].min(),b_max=b[ii].max(),
                             pass_rate=sub.mean(), lo95=lo,hi95=hi))
    return rows


def human_stats(b, z, kind, rng):
    keep = np.isfinite(z)
    b,z = b[keep],z[keep]
    n = len(b)
    if n < 2 or np.unique(z).size < 2:
        return []
    obs = np.arange(n)
    # Same item draw for b and target. For randomization tests shuffle target only.
    sampled = rng.integers(0,n,size=(B,n))
    shuffled = np.array([rng.permutation(n) for _ in range(B)])
    x = b[np.vstack((obs,sampled,np.tile(obs,(B,1))))]
    t = z[np.vstack((obs,sampled,shuffled))]
    def row(metric,v,zero=0.,count=n):
        return dict(target=kind,metric=metric,n_items=count,
                    **interval(v[0],v[1:B+1],v[B+1:],zero))
    xr = rankdata(x,axis=1)-(n+1)/2
    tr = rankdata(t,axis=1)-(n+1)/2
    denom = np.sqrt(np.sum(xr*xr,1)*np.sum(tr*tr,1))
    rho = np.divide(np.sum(xr*tr,1),denom,out=np.full(len(x),np.nan),where=denom>0)
    tau = np.array([kendalltau(a,g,method='asymptotic').statistic
                    if np.ptp(a) and np.ptp(g) else np.nan for a,g in zip(x,t)])
    rows = [row('spearman_rho',rho),row('kendall_tau_b',tau)]
    if kind == 'level':
        def auc(pos,neg):
            n1,n0 = pos.sum(1),neg.sum(1)
            r = rankdata(np.where(pos|neg,x,np.inf),axis=1)
            u = (r*pos).sum(1) - n1*(n1+1)/2
            return np.divide(u,n1*n0,out=np.full(len(x),np.nan),where=(n1>0)&(n0>0))
        pairwise = []
        for low,high in ((1,2),(1,3),(2,3)):
            v = auc(t==high,t==low)
            pairwise.append(v)
            # Shuffle only within the two levels for a pair-specific null.
            subset = (z==low)|(z==high)
            ranks = rankdata(b[subset])
            positive = z[subset]==high
            shifts = np.array([rng.permutation(positive) for _ in range(B)])
            n1,n0 = int(positive.sum()),int((~positive).sum())
            null = (shifts@ranks - n1*(n1+1)/2)/(n1*n0)
            rows.append(row(f'auc_L{high}_vs_L{low}',np.r_[v[:B+1],null],.5,n1+n0))
        rows.append(row('auc_macro_ordinal',np.mean(pairwise,0),.5))
        for g in (2,3):
            rows.append(row(f'auc_level_ge_{g}',auc(t>=g,t<g),.5))
    if kind=='steps':
        # Each observed step count is its own ordered class. Each unordered
        # class pair receives equal weight, irrespective of its prevalence.
        i,j=np.triu_indices(n,1)
        macro=[];weighted=[]
        for a,g in zip(x,t):
            _,idx,c=np.unique(g,return_inverse=True,return_counts=True)
            u,v=idx[i],idx[j]
            pairs=u!=v
            value=(.5+.5*np.sign((a[i]-a[j])*(u-v)))[pairs]
            w=1./(c[u]*c[v])[pairs]
            macro.append(np.average(value,weights=w))
            weighted.append(np.mean(value))
        rows.extend([row('auc_macro_ordinal',np.array(macro),.5),
                     row('auc_pair_weighted',np.array(weighted),.5)])
    return rows


def audit_human(ids, f, path):
    gold = exact_join(path,'id',ids)
    levels = np.array([int(r['level']) for r in gold])
    steps = np.array([float(r['steps']) if r['steps'] else np.nan for r in gold])
    assert set(levels) == {1,2,3}
    b = np.array([float(r['b']) for r in f])
    rng = np.random.default_rng(SEED)
    stats = human_stats(b,levels,'level',rng) + human_stats(b,steps,'steps',rng)
    holm(stats)
    joined = [dict(id=i,b=r['b'],valid=r['valid'],level=g['level'],steps_raw=g['steps_raw'],
                   steps=g['steps'],input_sha256=r['inputs_sha256']) for i,r,g in zip(ids,f,gold)]
    return levels, stats, joined


def draw(rows, stairs, human, maps, levels, gaia_fail):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/phase6-difficulty-mpl')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    ink,muted,line = '#142E44','#455C6D','#DDE5EB'
    colors = ['#087F72','#3164AD','#D3642D']
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                          'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7,
                          'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,
                          'ytick.color':muted,'axes.edgecolor':line,'grid.color':line,
                          'axes.spines.top':False,'axes.spines.right':False,
                          'xtick.major.size':0,'ytick.major.size':0})
    fig = plt.figure(figsize=(11.6,7.85), facecolor='white')
    grid = fig.add_gridspec(1,2,width_ratios=(.97,1.08),wspace=.29,
                            left=.079,right=.972,bottom=.12,top=.862)
    g1 = grid[0].subgridspec(2,1,height_ratios=(1.16,1),hspace=.64)
    g2 = grid[1].subgridspec(3,1,hspace=.48)
    fig.text(.048,.961,'Can a read-only estimate distinguish difficult tasks?',
             fontsize=16.6,weight='bold',va='top')
    def title(ax,label,name):
        ax.text(0,1.04,label,transform=ax.transAxes,weight='bold',color=colors[0],fontsize=11,va='bottom')
        ax.text(.061,1.04,name,transform=ax.transAxes,weight='bold',fontsize=11,va='bottom')
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.7)
    def empty(ax):
        ax.set_axis_off()
        ax.text(.5,.5,'No matched observations',ha='center',transform=ax.transAxes,color=muted)
    ax = fig.add_subplot(g1[0])
    if levels is None:
        title(ax,'A','GAIA by observed task failure rate')
        if gaia_fail is None:
            empty(ax)
        else:
            b = maps[GAIA]['L2']
            ax.scatter(b,gaia_fail,s=19,color=colors[1],alpha=.54,lw=0,zorder=2)
            ix = np.array_split(np.argsort(b,kind='stable'),5)
            ax.plot([b[i].mean() for i in ix],[gaia_fail[i].mean() for i in ix],
                    color=colors[2],lw=2,marker='o',ms=6,markeredgecolor='white',zorder=3)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_ylabel('Observed failure rate')
            ax.set_xlabel('Read-only difficulty  b')
            ax.text(.5,-.235,'Orange dots mark quintile means. Human labels unavailable.',
                    transform=ax.transAxes,color=muted,fontsize=9,ha='center')
    else:
        title(ax,'A','GAIA by human difficulty level')
        b = maps[GAIA]['L2']
        rng = np.random.default_rng(SEED)
        series = [b[levels==i] for i in (1,2,3)]
        box = ax.boxplot(series,patch_artist=True,widths=.51,showfliers=False,
                         medianprops={'color':ink,'linewidth':2},
                         whiskerprops={'color':muted},capprops={'color':muted})
        for j,values in enumerate(series):
            box['boxes'][j].set(facecolor=colors[j],edgecolor=colors[j],alpha=.22)
            ax.scatter(j+1+rng.uniform(-.195,.195,len(values)),values,s=13,
                       color=colors[j],alpha=.76,lw=0,zorder=2.05)
        ax.set_xticks([1,2,3],[f'Level {j+1}  (n={len(a)})' for j,a in enumerate(series)],fontsize=9.2)
        ax.tick_params(axis='x',pad=7)
        ax.set_ylabel('Read-only difficulty  b')
        ax.axhline(0,color=muted,ls='--',lw=.8)
        ax.spines[['left','bottom']].set_visible(False)
        rho = next(r['estimate'] for r in human if r['metric']=='spearman_rho' and r['target']=='level')
        macro = next(r['estimate'] for r in human if r['metric']=='auc_macro_ordinal')
        if rho is not None and macro is not None:
            ax.text(.5,-.21,f'Spearman ρ = {rho:.3f}     ·     Level-pair AUROC = {macro:.3f}',
                    transform=ax.transAxes,color=muted,fontsize=9,ha='center')
    ax = fig.add_subplot(g1[1])
    title(ax,'B','Task-level prediction of success')
    rows1 = [(pool,arm,next((r for r in rows if r['pool']==pool and r['arm']==arm and
                             r['scope']=='all' and r['estimate'] is not None),None))
             for pool,arm in ((GAIA,'L2'),(TAU,'L1'),(TAU,'L2'),(CORE,'L2'))]
    ax.grid(False)
    ax.spines[['left','bottom']].set_visible(False)
    ax.set_ylim(-.5,3.65)
    obs = [r for _,_,r in rows1 if r]
    if not obs:
        empty(ax)
    else:
        lo = min([.45]+[r['lo95'] for r in obs])
        hi = max([.65]+[r['hi95'] for r in obs])
        dx = max(.2,hi-lo)
        ax.set_xlim(lo-.82*dx,hi+.39*dx)
        ax.set_yticks([])
        ax.set_xticks(np.arange(np.ceil(10*lo),np.floor(10*hi)+.5)/10.)
        ax.tick_params(axis='x',labelsize=9)
        ax.set_xlabel('Mean AUROC across nonconstant systems',labelpad=7)
        ax.axvline(.5,color=muted,ls='--',lw=1)
        for j,(pool,arm,r) in enumerate(rows1):
            idx = 3-j
            c = muted if arm=='L1' else colors[0]
            title1 = 'Airline '+arm if pool==TAU else 'GAIA' if pool==GAIA else 'CORE Hard'
            label = title1+(f" ({r['n_defined']})" if r else '')
            ax.text(.004,idx,label,ha='left',va='center',fontsize=9.3,transform=ax.get_yaxis_transform())
            if r:
                mid = r['estimate']
                ax.plot([r['lo95'],r['hi95']],[idx,idx],color=c,lw=2,solid_capstyle='round')
                ax.scatter(mid,idx,color=c,s=44,zorder=3,edgecolor='white',lw=.65)
                ax.text(.992,idx,f'{mid:.3f}',transform=ax.get_yaxis_transform(),
                        va='center',ha='right',weight='bold',color=c,fontsize=9.6)
    for j,pool in enumerate(POOLS):
        ax = fig.add_subplot(g2[j])
        title(ax,chr(67+j),LABEL[pool])
        cells = [r for r in stairs if r['pool']==pool]
        if not cells:
            empty(ax)
            continue
        n_agents = sum(r['n_agents'] for r in cells if r['quintile']==1)
        ax.text(1,1.045,f'{n_agents} systems  ·  {N[pool]} tasks',transform=ax.transAxes,
                ha='right',va='bottom',color=muted,fontsize=9.2)
        ax.set_xlim(.85,5.15)
        ax.set_ylim(-.02,1.02)
        ax.set_xticks(range(1,6),['Q1 · easy','Q2','Q3','Q4','Q5 · hard'] if j==2 else [])
        ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(labelsize=9)
        ax.spines[['left','bottom']].set_visible(False)
        if j==1:
            ax.set_ylabel('Observed pass rate')
        if j==2:
            ax.set_xlabel('Read-only difficulty quintile',labelpad=7)
        for tier,c,marker in zip(TIERS,colors,('o','s','^')):
            rr = [r for r in cells if r['tier']==tier]
            if not rr:
                continue
            x = np.arange(1,6)
            ax.fill_between(x,[r['lo95'] for r in rr],[r['hi95'] for r in rr],color=c,alpha=.10,lw=0)
            ax.plot(x,[r['pass_rate'] for r in rr],color=c,marker=marker,ms=5.8,
                    markeredgecolor='white',markeredgewidth=.65,lw=1.85)
    fig.legend(handles=[Line2D([0],[0],lw=1.7,color=c,marker=m,label=t,markersize=5)
                        for t,c,m in zip(TIERS,colors,('o','s','^'))],
               loc='upper right',bbox_to_anchor=(.978,.971),frameon=False,ncol=3,
               handlelength=1.4,columnspacing=1.3,handletextpad=.55,title='System tier by full score',
               title_fontsize=9.2,fontsize=9.8)
    fig.text(.048,.02,'Bars and bands show 95% two-way bootstrap intervals. System tiers and difficulty bins stay fixed across resamples.',
             color=muted,fontsize=9.2)
    for ext in ('pdf','png'):
        fig.savefig(R/f'fig_p6_gaia_human_and_difficulty.{ext}',dpi=300)
    plt.close(fig)


def protocol(rows, stats, stairs, levels):
    def nfmt(x):
        return '—' if x is None else f'{x:.3f}'
    def ci(r):
        return f"{nfmt(r['estimate'])} [{nfmt(r['lo95'])}, {nfmt(r['hi95'])}]"
    doc = ['# 冻结画像的难度检验','',
           '先冻结各题的读题难度 b，再按完整题号集合连接 HAL 逐题成败及人类标注。b 越高，预期题目越难。以下结果不参与选题或调参。','',
           '## GAIA 人类标注','']
    source = A/'GAIA165-source.json'
    if source.exists():
        meta = js(source)
        if meta.get('repo'):
            doc += [f"GAIA 元数据来源为 {meta['repo']}，固定版本为 {meta.get('revision','未记录')}。"]
            if (A/'GAIA165-official-check.json').exists():
                verification = js(A/'GAIA165-official-check.json')
                assert verification['match_all']
                doc += [f"冻结后读取 [GAIA 官方验证集](https://huggingface.co/datasets/gaia-benchmark/GAIA/tree/{verification['revision']}/2023/validation) 的人类标注。全部 165 个题号、题面原文与文件名均逐题匹配，38 个附件逐个通过 Git 对象校验。[比对记录](gaia_official_match.csv)"]
            elif meta.get('official_question_bytes_verified') is False:
                doc += [f"与官方目录核对了 {meta.get('verified_ids','—')} 个题号、{meta.get('verified_attachment_oids','—')} 个附件对象。题面正文未做官方逐字节核验。"]
    if stats:
        doc += ['','各等级题数分别为 '+'、'.join(f"L{i} {np.sum(levels==i)}" for i in (1,2,3))+
                '。步数只采用可解析为整数的标注。等级 AUROC 将较高等级作为阳性，三对等级的算术均值衡量有序多类区分度。','',
                '| 标注 | 指标 | 题数 | 点估计及 95% CI | 双侧 p | Holm p |','|---|---|---:|---|---:|---:|']
        for r in stats:
            doc.append(f"| {r['target']} | {r['metric']} | {r['n_items']} | {ci(r)} | {nfmt(r['p'])} | {nfmt(r['p_holm'])} |")
        doc += ['','人类标注每题只有一份，区间使用单轴题目重抽。双侧 p 值由标注置换获得，相关性以 0 为原假设，AUROC 以 0.5 为原假设。人类检验整表作为一个 Holm 家族。步数用 20 个实测不同整数作有序类，macro 对每次样本中出现的各类对等权，pair_weighted 对步数不同的各题对等权。多个高步数类仅有一条标注，应结合区间与秩相关解读。']
    else:
        doc.append('未取得可直接连接的冻结后人类标注，未推断等级或步数。图 A 按题展示外部系统实测失败率（difficulty_gaia_tasks.csv），橙色点为五分位组均值，此图不用于人类一致性检验。')
    doc += ['','## 跨系统单题区分度','',
            '按系统分别以 −b 区分真实通过与失败，对两类均出现的系统等权取均值。并列得半分。系统栏列出参与均值的系统数与该切片总系统数。','',
            '| 题池 | 范围 | 版本 | 题数 | 有效读题 | 系统 | AUROC 或配对差及 95% CI | Holm p |',
            '|---|---|---|---:|---:|---:|---|---:|']
    for r in rows:
        doc.append(f"| {r['pool']} | {r['scope']} | {r['arm']} | {r['n_items']} | {r['valid_items']} | "
                   f"{r['n_defined']}/{r['n_agents']} | {ci(r)} | {nfmt(r['p_holm'])} |")
    for pool in POOLS:
        if not any(r['pool']==pool for r in rows):
            doc.append(f'| {pool} | 数据未齐 | — | — | — | — | — | — |')
    doc += ['','每次同时重抽系统行和题目列，整行全对或全错时该次 AUROC 未定义。τ-bench 两个版本严格共用题序、系统和重抽权重。L1 输入手册、工具和领域、字符数、句数、编号数摘要。L2 将摘要换成完整用户诉求。差值为 L2 减 L1，双侧 p 比较以观测差为中心的重抽偏差绝对值和原差绝对值。all、只保留网页列名系统的 listed 与只保留 Taubench ToolCalling 的 strict 构成配对检验的 Holm 家族。若 all 含受模拟器停止问题影响的提交，应结合 strict 检查结果。各池有重叠，组内显著性差异不构成组间效应检验。']
    for r in rows:
        if r['arm']=='L2-minus-L1' and r['p_holm'] is not None:
            conclusion = '通过校正后的 5% 显著性检验' if r['p_holm']<.05 else '未通过校正后的 5% 显著性检验'
            doc.append(f"在 {r['scope']} 范围，配对变化为 {ci(r)}，{conclusion}。")
    doc += ['','## 按系统能力和读题难度分组','',
            '按全卷真实得分从高到低分三档，跨分档边界的并列系统按中秩归同一档。按 b 从低到高将题目等分五组，并列按冻结题序排列。表内为组内全部系统 × 题目格子的平均通过率。图中曲线连接观测点，未做单调拟合。区间在既定档和组内分别重抽系统与题目，未包含分档不确定性。','',
            '| 题池 | 档位 | 系统数 | Q1 易 | Q2 | Q3 | Q4 | Q5 难 | Q1−Q5 (pp) |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for pool in POOLS:
        for tier in TIERS:
            cells = [r for r in stairs if r['pool']==pool and r['tier']==tier]
            if cells:
                vals = [r['pass_rate'] for r in cells]
                doc.append(f"| {pool} | {tier} | {cells[0]['n_agents']} | "+
                           ' | '.join(f'{v:.1%}' for v in vals)+f' | {100*(vals[0]-vals[-1]):+.1f} |')
    doc += ['','## 复核','',
            f'固定种子 {SEED}，区间使用 {B:,} 次重抽的 2.5% 与 97.5% 分位数，置换使用 {B:,} 次重排。p 值采用加一校正。有限题池和相关配置会限制独立样本量，不能从未显著的差异推断两个协议等效。','',
            '从仓库根目录运行 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 experiments/math500_control/.venv/bin/python -B experiments/phase6/difficulty6.py。输入 SHA-256 见 difficulty_sources.csv，逐系统结果见 difficulty_auc_agents.csv。若有人类标注，逐题连接见 difficulty_gaia_items.csv。']
    (R/'difficulty_protocol.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')


def main():
    R.mkdir(parents=True,exist_ok=True)
    rows,detail,stairs,stats,joined,sources = [],[],[],[],[],[]
    maps,levels,gaia_fail = {},None,None
    def note(file):
        sources.append(dict(input=str(file.relative_to(D)),sha256=sha(file.read_bytes())))
    for pi,pool in enumerate(POOLS):
        d = D/'hal'/pool
        paths = {'L2':A/(pool+'-frozen.csv')}
        if pool==TAU:
            paths['L1'] = A/(pool+'-L1-frozen.csv')
        if not all(p.exists() for p in [d/'item_ids.json',*paths.values()]):
            continue
        ids = js(d/'item_ids.json')
        assert len(ids)==len(set(ids))==N[pool]
        note(d/'item_ids.json')
        profiles = {arm:exact_join(path,'item',ids) for arm,path in paths.items()}
        maps[pool] = {arm:np.array([float(r['b']) for r in rr]) for arm,rr in profiles.items()}
        valid = {arm:np.array([int(r['valid']) for r in rr],bool) for arm,rr in profiles.items()}
        for arm,path in paths.items():
            note(path)
            assert np.isfinite(maps[pool][arm]).all() and (maps[pool][arm][~valid[arm]]==0).all()
        if pool==GAIA and (A/'gaia_human_postfreeze.csv').exists():
            note(A/'gaia_human_postfreeze.csv')
            if (A/'GAIA165-source.json').exists():
                note(A/'GAIA165-source.json')
            if (A/'GAIA165-official-check.json').exists():
                note(A/'GAIA165-official-check.json')
            levels,stats,joined = audit_human(ids,profiles['L2'],A/'gaia_human_postfreeze.csv')
        for scope,filename in [('all','matrix.csv'),('strict','strict_matrix.csv'),('listed','listed_matrix.csv')]:
            path = d/filename
            if (scope!='all' and pool!=TAU) or not path.exists():
                continue
            note(path)
            matrix = readcsv(path)
            if not matrix:
                continue
            agents = [r['agent'] for r in matrix]
            assert len(agents)==len(set(agents)) and set(matrix[0])==set(ids)|{'agent'}
            y = np.array([[int(r[i]) for i in ids] for r in matrix],float)
            if pool==GAIA and scope=='all':
                gaia_fail = 1-y.mean(0)
                b = maps[pool]['L2']
                group = np.zeros(len(ids),int)
                for j,ix in enumerate(np.array_split(np.argsort(b,kind='stable'),5),1):
                    group[ix] = j
                writecsv(R/'difficulty_gaia_tasks.csv',[
                    dict(item=i,b=b[j],quintile=group[j],n_agents=len(y),
                         n_fail=int(len(y)-y[:,j].sum()),observed_failure_rate=gaia_fail[j])
                    for j,i in enumerate(ids)])
            seed = SEED+100*pi+['all','strict','listed'].index(scope)
            masks = {scope:np.ones(len(ids),bool)}
            if pool==GAIA and levels is not None:
                masks.update({f'level{g}':levels==g for g in (1,2,3)})
            for block,(sub,ix) in enumerate(masks.items()):
                before = len(rows)
                arms = {arm:b[ix] for arm,b in maps[pool].items()}
                external_auc(pool,sub,agents,y[:,ix],arms,seed+block,rows,detail)
                for r in rows[before:]:
                    mask = valid[r['arm']] if r['arm'] in valid else valid['L2']&valid['L1']
                    r['valid_items'] = int(mask[ix].sum())
            if scope=='all':
                stairs += staircase(pool,y,maps[pool]['L2'],seed+10)
    holm(rows)
    for name,data in [('gaia_human_level_alignment',stats),('difficulty_gaia_items',joined),
                      ('difficulty_auc',rows), ('difficulty_auc_agents',detail),
                      ('difficulty_staircase',stairs), ('difficulty_sources',sources)]:
        if data:
            writecsv(R/(name+'.csv'),data)
    if not stats:
        writecsv(R/'gaia_human_level_alignment.csv',[
            dict(target=kind,metric='unavailable',n_items=0,estimate=None,lo95=None,
                 hi95=None,bootstrap_n=0,p=None,p_holm=None,status='no_postfreeze_annotation_file')
            for kind in ('level','steps')])
    draw(rows,stairs,stats,maps,levels,gaia_fail)
    protocol(rows,stats,stairs,levels)
    for r in stats+rows:
        print(r.get('pool',r.get('target')),r.get('scope',''),r.get('arm',r.get('metric')),
              r['estimate'],r['lo95'],r['hi95'],r['p_holm'])


if __name__=='__main__':
    main()
