"""Publish per-budget condition estimates, paired comparisons and sensitivity tables."""
from contrast61 import *
from itertools import groupby
from shutil import copyfile
from pathlib import Path
METHOD={STATIC:'Static',MOE:'MoE 75',FREE:'Unlocked 50',BATCH:'Batch 4',ZERO:'ZeroHist Fluid',GP:GP,ONLINE:'Fluid 2PL',
        UNLOCK75:'Unlocked 75',UNLOCK25:'Unlocked 25',STATIC_HIST:'Hist Static 2PL',INTERCEPT:'Hist intercept',MATCHED:'Hist matched',
        HDS:'2PL on DS',HGP:'2PL on GP',DGP:'DS on GP'}
labels={'gp_total':'gp-IRT → Fluid','gp_remove_shrink':'移除簇加权收缩','gp_drop_replacement':'去掉真值回填','gp_to_online_fixed2pl':'固定历史 2PL，静态 → 在线',
        'zero_to_warm':'固定在线策略，零历史 → 标准热启动','hist_intercept':'单位斜率，替换历史截距','hist_discrimination':'恢复历史区分度',
        'warm_prior':'改用标准历史先验及边界','hist_parameters_same_ridge':'同先验下用历史参数替换读题参数','pure_online':'零历史 Static → 逐题',
        'quota_release':'75% 核心不变，移除配额上限','core_75_to_50':'无配额，核心从 75% 改为 50%','core_50_to_25':'无配额，核心从 50% 改为约 25%',
        'extra_waves':'同约 25% 核心，两波 → 四波','batch_total':'MoE → Batch','unlock_total':'MoE → Unlocked 50'}
for key,prefix in [('ds','DS 静态题'),('gp','历史静态题')]:
    for name,v in [('route_shapley','在线选题平均边际贡献'),('history_shapley','历史参数平均边际贡献'),('interaction','在线收益差，DS 减历史'),
                   ('history_static','静态历史参数收益'),('online_hist','历史参数下在线收益'),('online_ds','读题参数下在线收益')]:
        labels[key+'_'+name]=prefix+' · '+v
def fmt(x,d=3):
    if x is None or x=='':return '—'
    val=float(x)
    if not np.isfinite(val):return '—'
    return f'{val:.{d}f}'
def exact(x):
    if not x:return '—'
    return '<0.001' if float(x)<.001 else fmt(x,4)
def interval(x,main='delta',dec=3,lo='lo',hi='hi'):
    if x.get(main,'')=='':return '—'
    return f"{fmt(x[main],dec)} [{fmt(x.get(lo),dec)}, {fmt(x.get(hi),dec)}]"
def tab(titles,rs):
    return '\n'.join(['|'+'|'.join(titles.split('|'))+'|','|'+'---|'*len(titles.split('|'))]+['|'+'|'.join(str(v).replace('|','∣').replace('\n',' ') for v in row)+'|' for row in rs])
def code(r,p=''):
    tag=r[p+'reader']+' / '+METHOD[r[p+'method']]
    return tag+(' +Y' if r[p+'readout']=='observed' else '')
def drop(name):return rows(R/(name+'.csv'))
def num(r):return int(float(r))
def main():
    metrics=drop('cat_mechanism_ablation')
    pairs=drop('cat_paired')
    entries=['# 阶段 6.1 统计附表','[报告](report.md) · [画像与金标](family_protocol.md) · [计时口径](timing_protocol.md) · [算法与复算](cat_protocol.md)',
    '按题池及预算检索各节。SWE 主卷、补充切片与 Clean150 存在重叠。数值中的方括号为 95% 区间。破折号表示该量不适用或不可估。MAE、RMSE、偏差、误差总体标准差均以百分点为单位。读题人 DS 在 Clean150 使用阶段 5.1 Tree-File-2Call，在另八池使用冻结画像。History 为五折内历史对照。',
    '各模型名称后 +Y 表示已测题真值回填。未标 +Y 时，gp-IRT 使用原生收缩，其余使用全卷概率均值。1PL 使用单位区分度和半倍难度，正则 0.25。历史对照保持训练折不变。',
    tab('简写|代码定义',[(v,k) for k,v in METHOD.items()]),
    '## 一　八池分解和补充对照',
    '八池 30 个预算格等权。每次同时重抽系统与题目，保持重叠 SWE 的配对。表中正值指误差下降，分解路径不可相加。各项均另附仅重抽系统的敏感性区间。详见 [宏平均](macro_means.csv)、[配对差](macro_tests.csv)、[分解](macro_contributions.csv) 和 [仅重抽系统](agent_only_contributions.csv)。',
    tab('因素|MAE 减少 [区间]|双侧 p|Holm p|固定题集 [区间]|固定题集 Holm p',
      [(labels[r['term']],interval(r),exact(r['p']),exact(r['holm_p']),interval(q),exact(q['holm_p'])) for r,q in zip(drop('macro_contributions'),drop('agent_only_contributions')) if r['grid']=='eight' and r['weight']=='cell']),
    '## 二　跨预算配对差',
    'six 为六大主基准，eight 加 Rest400 和 Controlled100。openai5 取 Astra 覆盖的五池，openai2 取 Luna 同时覆盖的两池。格等权，负差有利于左侧 MAE。校正组为同一汇总范围、同一比较类型。区间和 p 值来自 1,000 次双向配对 Bootstrap。']
    for grid,b in groupby((r for r in drop('macro_tests') if r['weight']=='cell'),lambda r:r['grid']):
        entries+=['### '+grid,tab('组别|左|右|更低格数|MAE 差 [区间]|p|Holm p',[(r['comparison'],code(r),code(r,'ref_'),r['better']+'/'+r['budgets'],interval(r),exact(r['p']),exact(r.get('holm_p'))) for r in b])]
    entries+=['## 三　全部估分与排名','来源为 [逐格指标](cat_mechanism_ablation.csv)。误差和排名区间采用共同的系统和题目重采样，选题与折外预测固定。偏差按预测减实际计算。CSV 另列偏差和误差标准差的区间以及非退化重复数。']
    for (d,k),g in groupby(metrics,lambda r:(r['dataset'],r['k'])):
        entries+=['### '+d+' · K = '+k,tab('方法|波|MAE|RMSE|τ-b|ρ|偏差|误差 SD',
            [(code(r),r['waves'],*[interval(r,t,2 if t in METS[:2] else 3,t+'_lo',t+'_hi') for t in METS[:4]],fmt(r['bias'],2),fmt(r['error_sd'],2)) for r in g])]
    entries+=['## 四　逐预算分解','正值表示 MAE 降低。每池每预算共 28 项一组。详见 [分解明细](cat_contributions.csv)。']
    for d,g in groupby(drop('cat_contributions'),lambda r:r['dataset']):
        entries+=['### '+d+' · 分解',tab('K|因素|MAE 减少 [区间]|p|Holm p',[(r['k'],labels[r['term']],interval(r),exact(r['p']),exact(r['holm_p'])) for r in g])]
    entries+=['## 五　实测日志重放','每波按题序加入最早空闲 worker。仅纳入时间完整的系统。负净节省表示评第一个系统时，建图和抽测合计超过全卷。多读题人按串行建图。精确口径与计时分母见 [时间说明](timing_protocol.md) 和 [重放明细](cat_waves_wallclock_pareto.csv)。帕累托列取同一读题人加历史对照及 Full 的跨预算前沿。']
    for d,g in groupby(drop('cat_waves_wallclock_pareto'),lambda r:r['pool']):
        entries+=['### '+d+' · 时间',tab('K|读题人|方法|读出|波|计时系统|MAE|分钟|加速倍数|屏障分钟|首测净省时 %|首测净省费 %|帕累托',[
           (r['k'],r['reader'],METHOD.get(r['method'],r['method']),r['readout'],r['waves'],r['agents']+'/'+r['total_agents'],*[fmt(r.get(x),2) for x in ['mae_pp','our_8w_min','speedup','barrier_min','m1_net_time_saved_pct','m1_net_cost_saved_pct']],r['pareto']) for r in g])]
    entries+=['## 六　逐格配对差与显著性','[全量长表](cat_paired.csv) 的差统一为左侧减右侧。τ-b 与 ρ 越大越好，MAE、RMSE 和误差 SD 越小越好。偏差为有符号量。每池 × 预算 × 指标 × 比较类型分别做 Holm 校正。']
    for (d,k),g in groupby(pairs,lambda r:(r['dataset'],r['k'])):
        entries+=['### '+d+' · 检验 K = '+k,tab('比较类型|指标|左|右|差 [区间]|有效重抽|p|Holm p',[(r['comparison'],r['metric'],code(r),code(r,'ref_'),interval(r),r['n_boot'],exact(r['p']),exact(r.get('holm_p'))) for r in g])]
    for source in ['invalid_sensitivity','boundary_sensitivity']:
        copyfile(DATA/(source+'.csv'),R/(source+'.csv'))
    copyfile(Path(__file__).with_name('cat_protocol.md'),R/'cat_protocol.md')
    (R/'tables.md').write_text('\n\n'.join(entries)+'\n')
    print(len(metrics),len(pairs),'rows')
if __name__=='__main__':main()
