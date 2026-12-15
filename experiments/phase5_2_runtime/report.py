from common import *
import collections,statistics,math
REP={'Controlled100':'SWE 受控','Terminal89':'Terminal','BFCL800':'BFCL'}
BUDGET={'Controlled100':10,'Terminal89':9,'BFCL800':80}
def table(header,records):
    return '\n'.join(['| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*records]])
def n(x,d=2):return '—' if x in ('',None) else f'{float(x):.{d}f}'
def report():
    cov=[r for r in rows(R/'coverage.csv') if r['scope']=='pool'];dia=js(R/'coverage_diagnostics.json');ps=js(R/'profile_totals.json')
    speed=rows(R/'per_benchmark_speedup.csv');wall=rows(R/'parallel_wallclock_sim.csv');life=rows(R/'lifecycle_breakeven.csv')
    sample=[x for x in wall if x['pool'] in BUDGET and int(x['k'])==BUDGET[x['pool']] and x['workers']=='8' and x['queue']=='fifo'];summ={}
    def fmt(r,key):return n(r[key])
    for pool,k in BUDGET.items():
        s={r['method']:r for r in sample if r['pool']==pool};l=[r for r in life if r['pool']==pool and int(r['k'])==k and r['workers']=='8' and r['M']=='1']
        summ[pool]=dict(k=k,timed_agents=int(s['CAT']['agents']),period_minutes={m:float(r['wall_h'])*60 for m,r in s.items()},
            mae_pp={m:float(r['mae_pp']) for m,r in s.items()},tau_b={m:float(r['tau_b']) for m,r in s.items()},
            break_even=[{q:x[q] for q in ('method','m_hist','first_le_full','first_le_static','first_le_cat','saved_vs_full_fraction')} for x in l])
    diagrows=[r for r in cov if r['subset']=='all' and r['measure'] in ('total_s','agent_s','verifier_s','solve_s','grade_s','test_s','model_latency_s')]
    cv=table(['基准','计时边界','整卷完整提交 / 总提交','可计时格 / 总格','逐题 P50 / P95（秒）'],
        [[r['pool'],r['measure'],r['timed_submissions']+' / '+r['total_submissions'],r['timed_cells']+' / '+r['total_cells'],n(r['p50_s'],1)+' / '+n(r['p95_s'],1)] for r in diagrows])
    cs=rows(R/'controlled_items.csv');gps={r['agent']:r for r in rows(R/'gpu_services.csv')}
    ctab=[]
    for a in dict.fromkeys(x['agent'] for x in cs):
        g=[x for x in cs if x['agent']==a];fee=sum(float(x['fee_tariff_rmb']) for x in g if x['fee_tariff_rmb'])
        ctab.append([a,*[n(sum(float(r[key]) for r in g)/3600) for key in ('solve_s','grade_s','total_s')],n(fee) if a not in gps else '—',n(gps[a]['service_card_hours'],3) if a in gps else '—'])
    group_rows=[]
    for pool,k in BUDGET.items():
        for r in speed:
            if r['pool']==pool and r['method']=='CAT' and int(r['k'])==k:
                group_rows.append([REP[pool],k,{'all':'合计','strong':'强','mid':'中','entry':'弱'}[r['tier']],r['agents'],n(r['nominal']),n(r['mean_item_ratio']),n(r['routed_only_ratio']),n(r['cumulative_speedup']),n(r['actual_to_nominal'])])
    mt=table(['基准 / K','方法','平均分钟','全卷 / 子集','MAE（pp）','τ-b'],
        [[REP[p]+' / '+str(BUDGET[p]),m,n(float(x['wall_h'])*60),fmt(x,'ratio_of_mean_hours'),fmt(x,'mae_pp'),n(x['tau_b'],3)] for p in BUDGET for m in ('Full','Uniform','Medoids','gp-IRT','Static','CAT') for x in sample if x['pool']==p and x['method']==m])
    grid=[]
    for x in wall:
        if x['queue']=='fifo' and x['workers']=='8' and x['method']=='CAT' and x['pool'] in BUDGET:
            s=next(r for r in wall if all(r[z]==x[z] for z in ('pool','k','queue','workers')) and r['method']=='Static')
            grid.append([REP[x['pool']],x['k'],n(float(s['wall_h'])*60),n(float(x['wall_h'])*60),n(float(x['wave1_h'])*60),n(float(x['wave2_h'])*60),n(float(x['route_s'])*1000),n(float(x['mae_pp'])-float(s['mae_pp']))])
    life_rows=[]
    for pool in BUDGET:
        ll=[r for r in life if r['pool']==pool and int(r['k'])==BUDGET[pool] and r['M']=='1' and r['workers'] in ('4','8')]
        for w in ('4','8'):
            group=[x for x in ll if x['workers']==w];hist=[x for x in group if x['method']=='gp-IRT']
            def line(metric):return ' / '.join(r[metric] or '无' for r in hist)
            savings=[100*float(next(x['saved_vs_full_fraction'] for x in group if x['method']==m)) for m in ('Static','CAT')]
            life_rows.append([REP[pool],BUDGET[pool],w,*[n(s,1)+'%' for s in savings],line('first_le_full'),line('first_le_static'),line('first_le_cat')])
    sub=[r for r in cov if r['pool']=='BFCL800' and r['subset']!='all']
    horizons=(1,2,5,10,25,50,62,67);horizon_rows=[]
    for pool,k in BUDGET.items():
        for method,hist in [('Full',0),('Static',0),('CAT',0),('gp-IRT',20),('gp-IRT',50)]:
            series={int(x['M']):float(x['total_h']) for x in life if x['pool']==pool and int(x['k'])==k and x['workers']=='8' and x['method']==method and int(x['m_hist'])==hist}
            horizon_rows.append([REP[pool],method+('（'+str(hist)+' 历史）' if hist else ''),*[n(series[m],1) for m in horizons]])
    rt=dia['harbor']; s=js(R/'history-before.json')
    check=js(R/'checks.json') if (R/'checks.json').exists() else {}
    integrity=(f"结束复核覆盖 {check['sha256_files']:,} 个文件，新增、删除、内容变化合计 {len(check['differences'])} 项。" if 'differences' in check else '')
    text=f"""# Phase 5.2 · 真实评测时间与全生命周期效率审计

在 8 个 worker、约 10% 题量下，SWE 受控 7 档的平均单 Agent 墙钟从 **53.5 分钟**降到 **11.2 分钟（Static）**或 **16.2 分钟（MoE-CAT）**。Terminal 59 个完整提交从 **172.1 分钟**降到 **20.1 / 47.1 分钟**，CAT 将 MAE 从 Static 的 **10.55 pp** 降到 **5.71 pp**。BFCL 43 个完整配置的模型推理时间从 **189.6 分钟**降到 **19.4 / 23.6 分钟**，该切片的 Static 同时更快、误差更小。以上是把实际逐题时长送入同一 FIFO 调度器的反事实结果；原始 job 墙钟另列。

![三类计时边界下的单 Agent 与生命周期墙钟](fig_runtime_speedup_and_breakeven.png)

## 1　哪些计时可以使用

{cv}

**Terminal-Bench 2.0。** 逐格联结阶段四锁定的 agent、题号、trial ID、奖励与官方原始文件。62 个提交的 5,518 格中，5,493 格有可信起止时间；其中 59 个提交对 89 题完整。23 个 MAYA Claude 4.5 Sonnet 目录的原始文件不能与锁定 trial ID 对齐；NexAU-AHE GPT-5.5 与 grok-cli 各缺 1 格。检索同一提交各 job 内同题备选路径，只有内部 trial ID 一致才可采用。主分析不以同题另一次 attempt 替换。7 格有端到端时间但欠缺两段时间；另有 1 格 verifier 结束时间早于开始时间，仅剔除 verifier 时长。43 格跨日，0 格超过 24 小时；最长合法端到端时长 8,272.5 秒。228 个 job 均有原始并发数（1–128，中位 4），225 个有完整墙钟（中位 {rt['job_hours']['median']:.2f} 小时，最长 {rt['job_hours']['max']:.2f} 小时）。原始 job 含重复试次、分片、排队和环境初始化。调度重放只用 89 个锁定 trial。[逐题记录](terminal_items.csv) · [原始 job](terminal_jobs.csv) · [固定 Harbor 版本](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1)

**SWE 受控。** 解题取任务回执的宿主侧 elapsed_seconds；评分从官方 run_instance.log 的容器创建到最终清理事件，测试脚本耗时另列。503 次正常清理，1 次最终清理报错但存在时间戳；196 次空补丁由评分器直接判负，没有启动评分容器，评分占用为 0。总服务时间为解题与评分之和，不包含两个历史批次之间的等待。H150 的修复任务和两款 Qwen 的修复/重评分按最终标签及来源回执对齐；同一结果只占一个格。4 个 API 配置的费用按实记 Token 和实验统一费率折算（百万缓存命中 / 未命中 / 输出 Token 分别为 ¥0.02 / ¥1 / ¥4）；没有逐题供应商账单。3 个本地模型共享批处理 GPU。下表卡时取整段服务实际启停乘卡数，包含冒烟等共用工作，逐题卡时留空。[逐题与评分日志哈希](controlled_items.csv) · [历史批次墙钟](controlled_batches.csv) · [GPU 服务启停](gpu_services.csv)

{table(['受控配置（各 100 题）','解题 h','评分 h','总服务 h','API 折算 ¥','GPU 服务卡时'],ctab)}

**SWE 公开榜单。** 核对 67 棵提交目录的 Git 树与阶段三锁定的树对象。该快照列出 README、元数据、徽标、聚合或结果清单，未包含 trajs 或 logs。resolved_by_time.json 按日历年份统计已解决问题，不能还原每题起止。67 × 500 格均标记 no_public_timestamps。本文不给公开 SWE500 报告实测执行加速、生命周期净节省或盈亏平衡点，也不把受控 7 档外推到该池。[67 份目录清单与哈希](swe_public_archive.csv) · [官方固定提交](https://github.com/SWE-bench/experiments/tree/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified)

**BFCL V4。** 2025-12-16 快照实际发布了 436 份 multi_turn 原始生成文件。逐件验证固定 Git blob 并记录 SHA-256。每题累加真实模型查询 latency，要求各步完整、有限、正值且与已返回的生成步数一致。完整原始数据为 109 × 800；84,347 格有真实推理秒数，2,853 格缺可用 latency。公开记录不计工具执行器、评分及进程间空闲，故 BFCL 全部墙钟图线均限于模型调用服务时间。正式时长比较固定 43 个全题完整配置；其余 66 个配置继续参与原冻结标签矩阵的五折训练与选题复现。[逐题 latency、Token 与结构工作量](bfcl_items.csv) · [官方固定快照](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16)

{table(['BFCL 子集','逐题时长覆盖 / 21,800','200 题完整配置 / 109'],[[x['subset'],x['timed_cells'],x['timed_submissions']] for x in sub])}

所有 87,200 格均有官方脚本轮数（每题 1–8 轮，中位 4）；84,347 格另有实际返回轮数、模型生成步数和工具日志。每格中位 9 个生成步骤，5 个步骤包含工具返回，6 条工具响应。一次并行多工具步骤可产生多条响应。未返回轨迹的格保留脚本规模，实际工具步数留空。[覆盖和缺失原因](coverage.csv)

## 2　少做多少题，实际省多少时间

沿用冻结配置 SWE 受控双视图、Terminal **L2（含补齐）**、BFCL **L2-cleanprompt+Domain**。Static 全固定；CAT 第一波有 ⌈0.75K⌉ 道公共题，根据公共题结果重估 Rasch 能力，再贪心选择剩余边界题。每个 agent 的第二波题号与冻结历史实现逐项核对。Uniform 共享相同 1,000 份无放回设计；Medoids 用已冻结的文本距离和按簇大小加权估分。gp-IRT 使用原训练样本，Terminal 每折 49–50 个训练提交、BFCL 87–88 个，受控 SWE 训练于 62 个公开提交。所有 65 个“基准 × 预算 × 方法”组合的整池 MAE、RMSE、τ-b、ρ 均复现到 1e−8 以内。取用真实时长后，成绩与排名指标在同一完整计时子集上重新计算。[冻结题序、选题与数值复核](selections/)

累计服务时间逐题相加；并发主结果按冻结全卷题序 FIFO 分发给最先空闲的 worker。每波独立排队。CAT 在公共核的最慢任务结束后，加上新实测的单 Agent Rasch 拟合与贪心路由时间，再启动第二波。每个路由在 CPU 上重放 5 次，计入单线程设置下的墙钟中位数，同时保留线程 CPU 时间。表中“全卷 / 子集”为完整计时提交等权平均墙钟之比；CSV 另外提供逐提交、逐随机设计加速比的算术平均，两者可不同。随机入队敏感性对确定性设计各取 128 个顺序，Uniform 对 1,000 个随机题集各取一个随机顺序。分数用真实标签，MAE 以百分点计。模拟保持实记服务时长固定，未拟合随并发变化的 API 限流、GPU 动态批处理或环境竞争，也未把回放当作新实跑。[累计时间与分档](per_benchmark_speedup.csv) · [四档并发与两种队序](parallel_wallclock_sim.csv)

{mt}

**路由会选中慢题，但有明显能力与任务差异。** 表中“全选题 / 边界题”分别是所选 K 题、仅第二波每题的均时除以同一 Agent 全卷每题均时，随后按 Agent 等权。档位按全部原始提交真实总分的三分位点切分，保持同分同档，再取有完整计时者。Terminal 强档路由题平均为全卷的 1.77 倍，弱档为 0.72 倍；BFCL 全体路由题仅为 0.86 倍。最后两列按提交取比值后平均。

{table(['基准','K','档','数','N/K','全选题耗时比','边界题耗时比','累计加速 ×','实际 / 名义'],group_rows)}

**单波与两波。** 以下为 W=8 的全部预算。路由计算仅占毫秒量级。即使 K≤W，CAT 也要等待两次批次尾部；Terminal 在 K=9 的两波墙钟比单波多 27 分钟。不同预算的精度变化应与此代价配对阅读。ΔMAE 为 CAT 减 Static。

{table(['基准','K','Static 分','CAT 分','第一波分','第二波分','路由 ms','ΔMAE pp'],grid)}

只取求解阶段的复核另含 SWE 7 档和 Harbor 58 个完整 agent_execution 提交；仅看判分可用 57 个 Harbor 提交。这些组件各自重新取全卷完整的提交，另表列出四档并发与两种队序。[计时组件敏感性](component_sensitivity.csv)

## 3　新基准第 0 天的时间账

SWE500 的 OpenHands 建图记录为 100 题 {831.393/60:.2f} 分钟、400 题 {1990.725/60:.2f} 分钟、单题恢复 {13.643/60:.2f} 分钟，合计 **{ps['Public500']/60:.2f} 分钟**。这是三次作业的实际运行窗口之和，排除跨日期人工作业间隔。受控 100 题只计对应首批 **{ps['Controlled100']/60:.2f} 分钟**。Minimal-Bash 另有 150 题从启动至最后一条任务结束的 **{ps['bash150_s']/60:.2f} 分钟**（150 题全部尝试，136 题给出有效概率）；按同吞吐缩放到 500 题为 {ps['bash500_rate_scenario_s']/60:.2f} 分钟（OpenHands 500 题实测窗口的 {100*ps['bash500_rate_scenario_s']/ps['Public500']:.1f}%）。该情景没有 500 题的直接观测，未进入任何主表交点。

Terminal 原始 L2 的进程起止相差 **9.98 分钟**（61/89 有效）；补齐 28 题归档 wall_seconds 为 **7.44 分钟**，完整建图按两次工作窗口合计 **17.42 分钟**。在上述同方法日志中未复现 14.8 分钟。BFCL 完整 800 题 cleanprompt 的归档 wall_seconds 是 **75.80 分钟**。阶段五的 wall_seconds 源于当时保存的运行配置至最终回执落盘时间差，缺少独立的进程结束时间戳。下表对 Terminal / BFCL 使用该归档建图窗口；若只认进程起止，其 Read2Score 生命周期格在 strict_process_profile_total_h 中留空。SWE 的进程计时不依赖这个约定。[逐次建图时间来源与 SHA-256](profile_windows.csv)

按完整计时提交的平均 FIFO 墙钟，依次评测 M 个与该池同分布的新 Agent。Full 的前置成本为零；Read2Score 前置建图一次；热启动情景按 20 或 50 个历史 Agent 先做全卷，之后沿用实证 gp-IRT 子集耗时。20/50 是计费情景，gp-IRT 精度和选题仍来自原冻结训练池。每个历史 Agent 的成本按同池平均全卷时间作显式情景假设，尤其受控 SWE 的 62 个历史训练提交本身没有公开耗时。该架构账可解释依赖历史矩阵的方法；没有 DualViewEval 自身逐题计时或选题，故不为它单列实测速率。未单列训练服务、下载及模型加载等无统一实测数据的开销。

{table(['基准','K','W','首个 Static 节省','首个 CAT 节省','热启动 ≤ Full','热启动 ≤ Static','热启动 ≤ CAT'],life_rows)}

交点为满足成本不等式的最小正整数 M。热启动三列按“20 / 50 个历史 Agent”展示；“无”表示在此线性情景的任何正整数 M 均不能追平。超过 67 的交点为斜率外推，不是已观测的 Agent 数。接近平行的曲线对时间误差很敏感，例如 BFCL 的 gp-IRT 与 Static 每个配置只差很少时间。W=4 与 W=8 的所有主预算中，按上述窗口三池 Static 和 CAT 在 M=1 均有净节省；此结论以各池完整计时样本和给定计时边界为限。[M=1…67 明细与交点](lifecycle_breakeven.csv)

以下为 W=8、同一参考 K 下依次评测候选系统的累计小时。每列均计入该方法的前置开销。

{table(['基准','方法',*[f'M={m}' for m in horizons]],horizon_rows)}

## 4　复核与使用范围

历史任务秒数取自已有运行回执、评分日志或固定提交的官方元数据；新增计算限于 CPU 统计、选题复现与路由计时、调度与制图。新增模型调用与 GPU 推理次数均为 0。历史保护清单包含 outputs、data、阶段报告和 view 等共 {len(s):,} 个路径项。{integrity}清单配对 SHA-256 验证、冻结指标误差、输出维度和调度恒等式见 [checks.json](checks.json)。归档逐文件内容摘要、索引与本地文件哈希位于 [来源文件清单](source_hashes.csv)。本文数字均为已计时样本上的描述或明确标记的情景值；无耗时提交与完整提交的速度关系不可由这些日志识别。

[机器可读摘要](runtime_summary.json) · [矢量出版图](fig_runtime_speedup_and_breakeven.pdf)
"""
    (R/'report.md').write_text(text)
    dump(R/'runtime_summary.json',dict(coverage=diagrows,diagnostics=dia,reference_cases=summ,profile_seconds=ps,api_inference_calls=0,gpu_processes_started=0,
        explicit_limitations=['Public500 has no timed agents in pinned archive','BFCL model latency only','phase5 profile windows derived from archived receipt-write durations','GPU card-hours only at service level','simulated candidate makespans at fixed realized task durations']))
if __name__=='__main__':report()
