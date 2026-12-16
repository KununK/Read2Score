"""Engineering contrasts on complete measured systems, conditional on the fixed item roster."""
import collections
import math
import numpy as np
from timing_cost import PRICING, CACHE
import cat_io as cat

AGGREGATES={'Controlled100':10,'Terminal89':9,'BFCL800':80,'GAIA165':20,'TAU-Airline50':10,'CORE45':9}


def timed_contrasts(systems):
    """Reuse the same bootstrap rows across arms and K, no simulated missing durations."""
    cells=collections.defaultdict(list)
    for r in systems:
        cells[r['pool'],r['reader'],r['k'],r['method']].append(r)
    rows=[]
    for pool,reader,k,method in sorted(cells):
        if method!=cat.MOE:
            continue
        reference=cells[pool,reader,k,cat.MOE]
        get=lambda rs,key:np.array([r[key] for r in rs])
        truth=get(reference,'actual')
        draw=np.random.default_rng(20261211).integers(len(truth),size=(1000,len(truth)))
        for other in (cat.STATIC,cat.FREE,cat.BATCH,cat.ZERO,cat.GP,cat.ONLINE):
            tag='History' if other in (cat.GP,cat.ONLINE) else reader
            test=cells.get((pool,tag,k,other))
            if not test:continue
            assert np.array_equal(get(reference,'agent'),get(test,'agent'))
            assert np.array_equal(truth,get(test,'actual'))
            paired={'time_min':get(test,'our_8w_min')-get(reference,'our_8w_min'),
                    'mae_pp':100*(abs(get(test,'estimate')-truth)-abs(get(reference,'estimate')-truth))}
            bills=[i for i,t in enumerate(test) if t['off_cost'] is not None]
            if bills:
                assert bills==[i for i,t in enumerate(reference) if t['off_cost'] is not None]
                paired['usd']=np.array([test[i]['our_cost']-reference[i]['our_cost'] for i in bills])
            rec=dict(pool=pool,reader=reader,k=k,reference=method,comparison=other,comparison_reader=tag,agents=len(test),cost_agents=len(bills))
            for key,value in paired.items():
                ix=draw if len(value)==len(test) else np.random.default_rng(20261211).integers(len(value),size=(1000,len(value)))
                delta=float(value.mean()); samples=value[ix].mean(axis=1)
                lo,hi=np.quantile(samples,[.025,.975])
                p=(np.count_nonzero(abs(samples-delta)>=abs(delta)-1e-14)+1)/1001
                rec.update({f'delta_{key}':delta,f'delta_{key}_lo':lo,f'delta_{key}_hi':hi,f'p_{key}':p})
            rec['dominates_moe']=int(rec['delta_time_min']<=0 and rec['delta_mae_pp']<=0 and
                                     min(rec['delta_time_min'],rec['delta_mae_pp'])<0)
            rec['dominated_by_moe']=int(rec['delta_time_min']>=0 and rec['delta_mae_pp']>=0 and
                                        max(rec['delta_time_min'],rec['delta_mae_pp'])>0)
            rows.append(rec)
    # For each pool/reader/outcome correct the contrasts across all K together.
    for metric in ('time_min','mae_pp','usd'):
        families=collections.defaultdict(list)
        for row in rows:
            if 'p_'+metric in row:families[row['pool'],row['reader']].append(row)
        for family in families.values():
            adj=0.
            for j,r in enumerate(sorted(family,key=lambda x:x['p_'+metric])):
                adj=max(adj,min(1.,r['p_'+metric]*(len(family)-j)))
                r['holm_p_'+metric]=adj
    return rows


def protocol(fees,summary,pairs):
    def table(lines,headers,body):
        lines.extend(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|'])
        for row in body:lines.append('|'+'|'.join(str(x) for x in row)+'|')
        lines.append('')
    lines=[
        '# 并行重放与 OpenAI 建图费用',
        '',
        '[逐请求计量汇总](openai_costs.csv) · [按池和预算汇总](cat_waves_wallclock_pareto.csv) · [逐系统波次重放](timing_systems.csv) · [与原两波法的配对差](timing_comparisons.csv)',
        '',
        '## 计量范围',
        '',
        '逐题时长沿用 [阶段 5.2 计时审计](../12_14_runtime_audit/report.md) 与 [阶段六 HAL 核账](../12_15_phase6/runtime_protocol.md)。先在全体系统执行原五折选题，再对完整计时系统重放所选题。主表中 MAE 和墙钟使用同一组系统。单位为百分点和分钟。只缺一题也排除该系统，费用缺失留空。没有按题量补时间或用其他系统的费率代替。',
        '',
        'Controlled100 用解题与官方评测服务时间之和。Terminal89 取锁定 trial 从开始到完成的跨度。BFCL800 累加每题所有已记录的模型请求时长，不含工具执行。HAL 各池取首次计费叶子请求开始至末次结束的跨度，可能漏掉环境初始化与评分。逐题金额按上阶段归属与去重规则汇总，只取和官方总费用相差不超过 10% 且计时完整的系统。HAL 的 GAIA、Airline 计量子集均为 Claude 系列。',
        '',
        '公开 SWE 的 67 份固定归档均缺少可还原单题时间和金额的日志，Clean150、Public500、Rest400 的首系统净收益留空。Controlled100 与 Clean150 题目及系统不同。BFCL800 与 Controlled100 没有对所有计时系统适用的逐题美元金额。',
        '',
        '## 逐波重放',
        '',
        '每波按冻结题号排序，逐题加入 8 个 worker 中最早空闲的队列。仅当整波完成，下一波才能开始。直接复用 `experiments/phase5_2_runtime/simulate.py` 中的 `sched`，另用最小堆独立复核。题目服务时间固定，不调整并发负载、限流、外部排队或硬件竞争。墙钟均为基于真实日志的调度重放。',
        '',
        'Full、Static 与 gp-IRT 各一波。原 MoE 与解除配额的两波法分别用 75% 与 50% 的上取整公共核。BatchCAT 先取四分之一近似整数，剩余三波均分。两种逐题 Fluid 都串行 K 波。批量法将中间 MAP 拟合和路由的实测耗时加入屏障，逐题法包含最后的 MAP。各取 5 次单线程墙钟中位数。离线训练、PAM 和最终向量均值计算耗时未纳入。逐系统表中 `fifo_indices` 为按波记录的零基冻结索引，`wave_seconds` 未含 `route_ms`。',
        '',
        '汇总表的 `mae_pp` 仅对完整计时系统计算，`mae_all_pp` 用全部系统。主读出为 `integral`（指标主表的 `mean`），另附 `observed` 已测真值替换。gp-IRT 仅有原口径。每个 K 重列一次全卷参照。加速比取完整计时系统的平均全卷时间除以平均子集时间。帕累托前沿同时最小化时间与 MAE。若另一个点两者都不大于当前点，且至少一项更小，则当前点被支配。',
        '',
        '`pareto` 在同一池、同一读出内跨 K，按本阅读器与热启动方法、全卷共同判定。热启动与全卷行以 DS 为参照。`pareto_same_k` 另限定同 K。`pareto_cold` 只对比相同阅读器下的零历史方法。`pareto_all_readers` 将所有阅读器合并。所有这些标记使用单系统边际重放时间，不含一次建图。',
        '',
        '下表固定代表预算，对照原两波法与四波微批的时间和误差，读题器为 DeepSeek。具体预算按各池沿用的工程展示档位选择。',
        ''
    ]
    covered=next(r['cost_agents'] for r in summary if r['pool']=='Terminal89')
    statement=(f'在 [Harbor 固定提交](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1) 补查各试次的 `agent_result.cost_usd`，逐文件匹配阶段 5.2 已记录的 SHA-256、内部试次名和首尾时间。59 个完整计时提交依次查验，首个缺失或零值即停止该提交。{covered} 个系统全 89 题均有正值。该字段来自提交归档，无法核对服务商账单。主表时间和 MAE 仍取 59 个系统，美元及其净节省只取 `cost_agents` 个完整系统。[逐系统核验](timing_harbor_coverage.csv)。')
    if covered:
        statement+='[同一费用子集的时间、精度和费用](timing_terminal_usd.csv) 采用三者一致的样本。'
    lines[lines.index('## 逐波重放'):lines.index('## 逐波重放')]=[statement,'']
    base={(r['pool'],r['k'],r['method']):r for r in summary if r['reader'] in ('DS','Full','History') and r['readout']=='integral'}
    rows=[]
    for pool,k in AGGREGATES.items():
        group=[base.get((pool,k,m)) for m in ('Full',cat.STATIC,cat.MOE,cat.FREE,cat.BATCH,cat.ZERO,cat.ONLINE)]
        if not all(group):continue
        ref=group[0]
        rows.append([pool,k,f"{ref['agents']}/{ref['total_agents']}",f"{ref['off_8w_min']:.2f}"]+
                    [f"{g['our_8w_min']:.2f} / {g['mae_pp']:.2f}" for g in group[1:]])
    table(lines,['题池','K','覆盖','全卷分钟','Static 分钟 / pp','MoE','Unlocked','四波','零历史逐题','历史逐题'],rows)
    lines.extend([
        '### 同预算与原两波法比较',
        '',
        '下表覆盖有计时的六个池和全部预算，按同一个 DeepSeek 画像、同一组系统计数。分钟差与 MAE 差均用候选法减去 MoE。各预算之间不独立。配对表另列每一项的条件区间。时间、费用与计时系统子集 MAE 按系统成对有放回抽样 1,000 次，种子 20261211，整卷题序和选题固定。中心化双侧检验使用加一校正。对同一池、阅读器、指标下的全部预算和候选方法合并作 Holm 校正。主报告的双向统计另按系统与题目重抽，目标不同。',
        ''
    ])
    counts=[]
    for method in (cat.STATIC,cat.FREE,cat.BATCH,cat.ZERO,cat.GP,cat.ONLINE):
        subset=[r for r in pairs if r['comparison']==method and r['reader']=='DS']
        counts.append([method,len(subset),sum(r['delta_time_min']<0 for r in subset),sum(r['delta_mae_pp']<0 for r in subset),
                       sum(r['dominates_moe'] for r in subset),sum(r['dominated_by_moe'] for r in subset),
                       sum(r['delta_time_min']<0 and r['holm_p_time_min']<.05 for r in subset)])
    table(lines,['候选法','预算点','更快','误差更低','支配原两波','被原两波支配','显著更快'],counts)
    lines.extend([
        '### 屏障开销的同题检验',
        '',
        '对每个系统固定真实选中题集，依次拼接各波内的冻结顺序，去掉波次之间的等待，再执行一次 FIFO。这个反事实假设提前知道全部动态题，只用于分离屏障损失。它不是可部署的选题方案。总墙钟分钟数可拆为无屏障时间、等待损失和路由时间三项之和。在同一题池内比较两种策略时，无屏障时间差还包含题集和顺序差异。',
        '',
        '表内使用 DeepSeek 画像与两个历史参照。等待份额是各预算点平均等待损失占实际重放时间比例的中位数。慢于全卷按各池的平均重放时长比较。'
    ])
    lines.append('')
    barriers=[]
    for method in (cat.STATIC,cat.MOE,cat.FREE,cat.BATCH,cat.ZERO,cat.GP,cat.ONLINE):
        part=[r for r in summary if r['reader'] in ('History','DS') and r['method']==method and r['readout']=='integral']
        if not part:continue
        barriers.append([method,len(part),f"{np.median([r['barrier_min'] for r in part]):.2f}",
                         f"{np.median([r['barrier_share_pct'] for r in part]):.1f}%",
                         f"{np.median([r['route_ms'] for r in part]):.3f}",sum(r['speedup']<1 for r in part)])
    table(lines,['方法','预算点','等待中位分钟','等待份额中位数','路由中位毫秒','慢于全卷'],barriers)
    lines.extend([
        '## 建图费用与首系统收益',
        '',
        f'按 [OpenAI Standard 价表]({PRICING}) 和 [缓存计量说明]({CACHE}) 分请求计价。每百万普通输入、缓存命中、30 分钟写入、12 小时写入和输出 token 的美元单价如下。短上下文指输入不超过 272,000 token。超出时全请求的各输入项翻倍，输出乘 1.5。',
        ''
    ])
    table(lines,['型号','普通输入','命中','写入 30 分钟','写入 12 小时','输出'],
        [['[Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra)',8,.40,10,20,40],
         ['[Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)',.10,.01,.125,.25,.50]])
    lines.extend([
        '普通输入等于总输入扣除读缓存及写缓存。输出已含推理，不再叠加。按响应 ID 核对所有含 usage 的成功请求，重试产生的有效计量也纳入。未收到 usage 的尝试不计入金额，无法判断服务商是否另行扣款。金额为官方牌价估算，未核对实际支付。算术探测由当次响应读数单列。批次时间为首题开始至末题结束，保留因中断而出现的空档，不含额外冒烟。另列每批含全部尝试的首尾跨度、API 活跃区间并集及最长无请求空档。API 活跃区间不含容器、生成文件清单或其他外部步骤，不能作为完整建图时长。并行冒烟的批次时间不能简单相加解释为实际总时间。',
        ''
    ])
    fee_rows=[[r['pool'],r['reader'],r['stage'],r['n'],r['receipts'],r['unmetered'],r['cached_tokens'],r['cache_write_tokens'],r['output_tokens'],f"{r['usd']:.6f}",f"{r['wall_min']:.3f}" if 'wall_min' in r else '—'] for r in fees]
    table(lines,['题池','模型','阶段','题数','计量请求','无用量','命中','写缓存','输出','美元','分钟'],fee_rows)
    blocked=[r for r in fees if r.get('rejected_requests')]
    for r in blocked:
        lines.extend([f"{r['pool']} {r['reader']} 的 {r['stage']} 批次有 {r['rejected_requests']} 次请求得到 HTTP 400 invalid_prompt，无 usage。相关题目的其他成功调用照常计价，保留拒绝记录并将该题设为无效。",''])
    delayed=[r for r in fees if r.get('max_gap_between_api_windows_s',0.)>60]
    for r in delayed:
        lines.extend([f"{r['pool']} {r['reader']} 的 {r['stage']} 批次最长无请求空档为 {r['max_gap_between_api_windows_s']/60:.2f} 分钟。批次总跨度 {r['wall_min']:.2f} 分钟包含等待，API 活跃区间并集为 {r['api_window_union_s']/60:.2f} 分钟。因网络或中断造成的差异不能归因于模型本身。",''])
    lines.extend([
        '首系统净节省率按 1 减去“全池正式建图开销加上单系统平均子集开销”与“单系统平均全卷开销”之比计算。合并阅读器的画像按依次构建各单画像计入，HAL 历史建图消耗沿用上阶段归档。Terminal89 与 BFCL800 的 DeepSeek 画像时长沿用阶段 5.2，费用按阶段 4.5 与 5 的回执及[官方非高峰单价](https://api-docs.deepseek.com/quick_start/pricing/)折算，百万命中、未命中、生成 token 分别计 0.003、0.15、0.60 美元。Terminal89 额外计入原先的截断批次与恢复批次。`m1_incl_smoke_*` 额外计入同组冒烟，不包含独立算术探测。热启动行只列已有历史时的边际重放时间，未把历史采集当作零成本。',
        '',
        '下面列出各池 Static 在该池全部预算的净节省范围。负值表示首系统尚不能摊平建图支出。具体金额、其余策略与计入冒烟的敏感性见[总表](cat_waves_wallclock_pareto.csv)。',
        ''
    ])
    savings=[]
    def span(rows,key):
        vals=[r[key] for r in rows if r.get(key) is not None]
        return '—' if not vals else f'{min(vals):.1f}% 至 {max(vals):.1f}%'
    for pool in ['Terminal89','GAIA165','TAU-Airline50','CORE45']:
        for reader in ('DS','Astra','Luna','Ensemble'):
            arm=[r for r in summary if r['reader']==reader and r['pool']==pool and r['method']==cat.STATIC and r['readout']=='integral']
            if arm:
                savings.append([pool,reader,span(arm,'m1_net_time_saved_pct'),span(arm,'m1_net_cost_saved_pct')])
    table(lines,['题池','画像','净省时','净省钱'],savings)
    return '\n'.join(lines)+'\n'
