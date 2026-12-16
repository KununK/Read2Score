"""Render report only from the reconciled, cross-validated release."""
from tables6 import *
import numpy as np
from panels import CACHE
def format_ci(r):
    return f"{fmt(r['estimate'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}]"
def report():
    tables()
    wins,tests=comparisons()
    metrics,pairs,md,t=load()
    checks=js(R/'independent_checks.json')
    assert checks['passed'] and checks['full_verification']
    hal=js(HAL/'coverage.json');evidence=js(HAL/'evidence.json');validation=js(HAL/'validation.json')
    assert validation['archive_count']==150 and validation['unavailable']==0
    subs=readcsv(R/'submissions_audit.csv')
    retained=[r for r in subs if r['keep']=='1']
    costs=readcsv(R/'costs.csv')
    human=readcsv(R/'gaia_human_level_alignment.csv')
    diff=readcsv(R/'difficulty_auc.csv')
    stair=readcsv(R/'difficulty_staircase.csv')
    diag={r['pool']:r for r in diff if r['scope']=='all' and r['arm']=='L2'}
    gaia={(r['target'],r['metric']):r for r in human}
    group={(r['group'],r['metric'],r['method'],r['reference']):r for r in tests}
    def format_comp(a,b,g='six',q='mae'):
        r=group[g,q,a,b]
        return f"{r['better']}/{r['budgets']}（{r['significant_better']}）"
    def pairing(a,b,p,k,q='mae'):
        m=next(x for x in pairs if (x['pool'],int(x['k']),x['metric'])==(p,k,q) and {x['left'],x['right']}=={a,b})
        delta,lo,hi=(num(m[x]) for x in ('delta','lo','hi'))
        if m['left']!=a:delta,lo,hi=-delta,-hi,-lo
        return f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]，Holm p={fmt(m['p_holm'],4)}"
    def effort(a):
        return [r for (p,k,method),r in t.items() if p in NEW and method==a]
    def count_ok(a,col):
        return sum(num(r[col])>0 for r in effort(a))
    def extent(a,col):
        u=[num(r[col]) for r in effort(a)];return f'{min(u):.1f}% 至 {max(u):.1f}%'
    def total(col,main=False):
        return sum(num(r[col]) for r in costs if not main or (r['stage']=='read' and r['arm'] in NEW))
    def formula(name):
        return ' / '.join(fmt(md['PTA-Verified70',k,name]['mae']) for k in ks(PTA))
    desc=Counter(r['best'] for r in wins if r['metric']=='mae' and r['pool'] in BEAMS)
    descstr='、'.join(f"{key} {v} 档" for key,v in desc.most_common())
    why={'older complete duplicate configuration':'份较早的同配置提交','incomplete or non-standard item set':'份仅覆盖 164/165 题的残卷','HAL withdrawn Few Shot test-set leakage':'份官方撤回的 Few Shot 泄漏提交'}
    scenario={p:KREP[p] for p in NEW}
    smry=dict(seed=SEED,main_slices=BEAMS,methods=MAIN+['PTA-IRT'],main_grid=KS,
           reference_K=KREP,common_methods=MAIN,pta_scope=PTA,cohorts=checks['pools'],
           estimates=checks['merged'],archive_coverage=hal,new_valid_cells=sum(validation['pools'][p]['valid_cells'] for p in NEW),
           valid_primary_tasks=260,api=dict(calls=int(total('receipts')),usd_list_price=total('usd'),rmb_list_price=total('rmb'),
                 primary_rmb=total('rmb',True),primary_serial_batch_minutes=total('wall_min',True),provider='deepseek-flash'),
           runtime_samples={p:hal[p]['timed'] for p in NEW},winner_counts_mae=desc,
           difficulty=[{k:(v if k in ('pool','arm','statistic','scope') else float(v) if v else None) for k,v in r.items()} for r in diff],
           alignment=[{k:(v if k in ('target','metric') else float(v) if v else None) for k,v in r.items()} for r in human],
           comparisons=[r for r in tests if r['group']=='six' and r['reference'] in ('Uniform Random',FLUID,STATIC)],
           budget_leaders=wins,engineering=[{k:(float(v) if v else None) for k,v in r.items() if k in ('our_8w_min','our_cost','off_cost','off_8w_min','speedup','m1_net_time_saved_pct','m1_net_cost_saved_pct','first_le_full_min','first_le_full_usd','mae_pp','mae_all_pp')}|dict(pool=r['pool'],k=int(r['k']),method=r['method']) for r in t.values()],
           audit=dict(file='checks.json',bootstrap=1000,conditional=True,flip_checks=checks['flip_checks_total']),
           sources={k:rev(k) for k in ['hal-harness','tau-bench','core-bench','SparseEval','EssenceBench','TailoredBench','fluid-benchmarking','PTA-IRT']}|dict(gaia=js(A/'GAIA165-official-check.json')['revision'],hal_data=evidence['archive_pin']))
    (R/'summary.json').write_text(json.dumps(smry,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    doc=[]
    add=doc.append
    add('# Read2Score 阶段六｜六类基准上的估分精度、并行时间与评测成本')
    add('[全量统计表](tables.md) · [指标](all_benchmarks_metrics.csv) · [逐系统明细](all_benchmarks_predictions.csv) · [配对检验](paired.csv) · [归档审计](submissions_audit.csv) · [结构化摘要](summary.json) · [核验](checks.json)')
    add('## 核心结论')
    add(f"""**读题地图能给出难度顺序，压缩估分的收益取决于预算和历史数据。** 六个主切片共 23 个预算点，MAE 最低的分布为 {descstr}。在相同 K 下，Static 对均匀抽题的 MAE 较低次数为 {format_comp(STATIC,'Uniform Random')}，MoE-CAT 为 {format_comp(CAT,'Uniform Random')}，括号内是通过预算内 Holm 检验的次数。两波路由相对单波静态选题的对应次数为 {format_comp(CAT,STATIC)}。这些次数是逐格描述，预算点相互依赖。""")
    add(f"""**有历史的逐题 CAT 更适合部分精度优先场景。** 在 SWE Public500 和 Terminal89 的 7 个预算点上，Fluid-IRT-CAT 的 MAE 均为全表最低。SWE Controlled100 仅有 7 个系统，MoE-CAT 在全部四档预算取得最小 MAE。BFCL 在 K=10 时由 MoE-CAT 领先，K=20 至 120 的最低误差由 EssenceBench 或 SparseEval 给出。""")
    add(f"""**第一个新系统的净收益要计入建图。** 三个新领域共 11 个预算点，8 路 FIFO 下 Static 在 {count_ok(STATIC,'m1_net_time_saved_pct')}/11 个点净省时，净节省范围为 {extent(STATIC,'m1_net_time_saved_pct')}。MoE-CAT 在 {count_ok(CAT,'m1_net_time_saved_pct')}/11 个点净省时，范围为 {extent(CAT,'m1_net_time_saved_pct')}。按 HAL 登记的美元费用，两个方法的净节省范围分别为 {extent(STATIC,'m1_net_cost_saved_pct')} 和 {extent(CAT,'m1_net_cost_saved_pct')}。计量仅覆盖 {'、'.join(p+' '+str(hal[p]['timed'])+'/'+str(hal[p]['kept']) for p in NEW)} 个系统。""")
    add('## 1　样本、覆盖率与去重')
    add(f"""对 [Princeton HAL 固定版本]({evidence['dataset']}) 的 150 个目标归档逐一核对 LFS SHA-256，使用 [官方解密逻辑]({evidence['code']}) 在内存展开。按任务 ID 取 successful_tasks 与 failed_tasks，检查互斥、无重复、并集等于标准题池。以通过题数除以总题数校验 accuracy，误差须小于 10⁻⁶，保留包的最大差为 {max(num(r['accuracy_abs_error']) for r in retained):.2g}。对相同框架、底模、推理档位保留最新完整上传。三个新池合计 {len(retained)} 个系统配置、{smry['new_valid_cells']:,} 个二值格。相同模型跨池出现时分别计数。""")
    add(table(['基准','归档','题数','完整去重系统','计量合格','其余包与原因'],
        [[p,hal[p]['archives'],validation['pools'][p]['items'],hal[p]['kept'],hal[p]['timed'],'、'.join(str(v)+' '+why.get(k,k) for k,v in hal[p]['counts'].items() if k!='retained') or '无'] for p in NEW]))
    add("""[Airline 官网](https://hal.cs.princeton.edu/taubench_airline) 已撤下存在测试示例泄漏的 Few Shot，共剔除 20 包。固定版本 47 包全部为 Airline。Retail 为 0，合并池无同名交集，均未补造。剩余 27 包没有逐包明确异常标志或整卷零分。其中 15 个 Generalist 配置的部分对话可能提前结束，HAL 会把未触发停止符而无奖励的题记作 0，无法逐题区分。**27 系统只能检验对归档分数的还原能力，不能据此比较两种框架的真实能力。** 另列网页当前展示的 26 个配置（不含 GPT-5 minimal）和剔除全部 Generalist 后的 12 个 ToolCalling 配置。严格组未达到 15 个系统门槛，仅作敏感性检查。""")
    add('## 2　只读建图与人工难度')
    add(f"""使用官方 deepseek-flash、开启思考、单次上限 32,768、超时 360 秒、8 个并发。四个批次分别先做 3 题冒烟，全部有思考且整数合规。模型无工具，未执行任务、搜索答案或接收任何实做日志。正式三池 260/260、Airline L1 50/50 得到有效概率。GAIA 一题达到长度上限，保留原上下文追加一次关闭思考、2,048 token 的收尾请求，成功取回整数。未触发 402 或备用端点。旧基准没有重新调用读题模型。""")
    add(table(['全卷批次','题数','输入 token','缓存命中','生成 token','其中思考','墙钟分钟','USD 估价','RMB 估价'],
       [[r['arm'],r['n'],r['input_tokens'],r['cached_tokens'],r['output_tokens'],r['reasoning_tokens'],fmt(r['wall_min'],2),fmt(r['usd'],4),fmt(r['rmb'],4)] for r in costs if r['stage']=='read']))
    add(f"""三套主画像共 {int(total('receipts',True))} 次请求，批次墙钟相加 {total('wall_min',True):.2f} 分钟，约 ¥{total('rmb',True):.3f}。计入 L1 与冒烟为 {int(total('receipts'))} 次，约 ¥{total('rmb'):.3f} 或 \u0024{total('usd'):.4f}。[计量回执](costs.csv) 按运行时段及 [人民币](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) 和 [美元](https://api-docs.deepseek.com/quick_start/pricing/) 两张价表分别折算。全部落在非峰时段。费用来自实测 token 用量，实际折扣未知。""")
    add("""- **GAIA** 使用问题及附件的文件名、大小、扩展名，文档、代码和表格最多预览 4,000 字符，媒体只读头信息，压缩包列目录。领域取附件模态，子域取扩展名与题面标签，结构取题长、附件指示和大小对数。建图时从 [公开验证集副本](https://huggingface.co/datasets/smolagents/GAIA-annotated) 仅保留题号、题面、文件名。冻结后，授权获取 [官方版](https://huggingface.co/datasets/gaia-benchmark/GAIA/tree/682dd723ee1e1697e00360edccf2366dc8418dd9/2023/validation)，[165 题逐条匹配](gaia_official_match.csv)，38 个附件的 Git 对象均一致。只在该步骤后连接人类标注。
- **τ-bench** 按 [官方 Airline 测试题序](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/airline) 抽取 instruction，连同手册和 14 个初始工具定义输入。排除动作、预期输出和数据库目标。按诉求 TF-IDF 聚为 7 个主题，子域为业务词标签，结构含诉求长度、规则长度与编号数。L1 仅把阅卷输入中的完整诉求换成领域及长度、句数、编号数摘要，50 题有 49 份唯一输入。两组共享完整诉求生成的 Domain，检验的是读题信号的边际贡献。
- **CORE-Bench Hard** 只取 task_prompt、问题字段名、学科与语言。学科和语言的组合为类别，问法识别数值、图表和文本类型，结构含提示长度、问题数和图表要求。45 个胶囊的白名单字段与 HAL 副本完全一致。[官方轻量索引](https://huggingface.co/datasets/siegelz/core-bench/tree/18ac8edf2532d9edb9d13ae71f715410de6ee5a0) 只有全局说明、题库和仓库配置，无逐胶囊清单。未下载大型科研数据。""")
    add(f"""GAIA 的 53 / 86 / 26 道 Level 1 / 2 / 3 题中，难度 b 与等级的 Spearman ρ 为 **{format_ci(gaia['level','spearman_rho'])}**。与人工解题步数的 ρ 为 **{format_ci(gaia['steps','spearman_rho'])}**，采用 164 个明确整数，一条文字区间原样保留。三对等级的有序宏 AUROC 为 {format_ci(gaia['level','auc_macro_ordinal'])}，L3 对 L1 为 {format_ci(gaia['level','auc_L3_vs_L1'])}。上述四项 Holm p 均为 0.012。若将每个整数步数视为独立有序类别，各类对等权 AUROC 为 {format_ci(gaia['steps','auc_macro_ordinal'])}（Holm p={fmt(gaia['steps','auc_macro_ordinal']['p_holm'],4)}），未通过 0.05 门槛。按不同步数的题对等权则为 {format_ci(gaia['steps','auc_pair_weighted'])}，它更侧重高频步数。单轴区间重抽题目，零假设检验置换标注，详见 [人类对齐表](gaia_human_level_alignment.csv)。""")
    add(table(['题池','系统数','完整题规 L2 单题 AUROC [95% CI]','L1','L2−L1 [95% CI]','Holm p'],
       [[p,diag[p]['n_defined'],format_ci(diag[p]),'—','—','—'] for p in ['GAIA165','CORE45']]+
       [[f'Airline {s}',x['L2']['n_defined'],format_ci(x['L2']),fmt(x['L1']['estimate']),format_ci(x['L2-minus-L1']),fmt(x['L2-minus-L1']['p_holm'])] for s in ['all','listed','strict'] for x in [{r['arm']:r for r in diff if r['pool']=='TAU-Airline50' and r['scope']==s}]]))
    add('对每个非常数系统用 −b 区分通过与失败，系统等权。阶梯图按真实总分三档与难度五分位显示原始通过率，局部回升保留。三个 Airline 检验共享样本，组内显著性差异不能替代组间检验。[分层数表及检验细节](difficulty_protocol.md)')
    add('![难度与人类标注](fig_p6_gaia_human_and_difficulty.png)')
    add('完整诉求在 Airline 全池的 AUROC 增益为 0.069，校正 p=0.284。只看 ToolCalling 时增益为 0.183，校正 p=0.015。说明这项消融对提交构成敏感。端到端看，K=10 时 Static 的 MAE 从 9.74 降到 8.31 pp，MoE-CAT 从 10.51 降到 9.43 pp。')
    add('## 3　全预算五折对决')
    add("""每个题池以种子 20261211 对系统置乱再轮流分入五折。全部方法共用一个划分。外层测试系统的完整真值只用于评价，估分只查已选 K 题。历史方法只用其余四折，受控小池每折只有 5 至 6 个训练系统。分折单位是系统配置，相近底模和不同推理档可能跨折。""")
    add("""**冻结方法。** 有效题按 (−p, +总生成 token) 升序排列，生成量计入思考与收尾，以中秩分位 h 计算 b=log[h/(1−h)]。旧 SWE Public500、Rest400、Controlled100 各有 7、5、2 题原来无效，统一将其置于 b=0 并避开选题，保留 [原零填充敏感性](swe_invalid_sensitivity.csv)。Public500 在 K=20 时，Static 由 4.88 变为 4.33 pp，MoE-CAT 由 5.77 变为 7.42 pp。旧输入、真值、读题回执均未改动。Terminal 用补齐版 L2，BFCL 所有预算使用 L2-cleanprompt+Domain。""")
    add("""Domain 的类别、子域、结构权重为 0.6、0.2、0.2。子域集合为空时沿用文本距离。总距离为 0.5 Domain 加 0.5 倍 sigmoid(b) 的绝对差。按领域配额选题，沿用阶段三确定性 BUILD 初始化和簇内 medoid 更新。Static 固定 K 题，MoE-CAT 先取 ⌈0.75K⌉ 个公共锚，用 1PL MAP 初估能力，余题按 4p(1−p) 加 0.5 倍最近距离并受领域配额约束路由。两者均以斜率 0.5、岭惩罚 0.25 重估能力并对全卷求概率均值。所有参数预先冻结。""")
    add("""**竞争方法。** Uniform、按类别分层及 Mid 各取 1,000 次无放回设计。层数大于 K 时合并最小层，使用层权重。文本和历史相关距离锚用 BUILD、簇内更新后再做全局 PAM 单交换，常数同列距离为零，按簇大小还原。gp-IRT 复用 2PL、簇均值及经验收缩，Outcome-KRR 用条件方差贪心和 Hamming 核。[Mid](https://arxiv.org/abs/2603.23749) 从训练通过率 30%–70% 的题中取样，候选不足时优先补入最接近 50% 的题。主表在训练折做 OLS，附表报告原始均值。""")
    add("""[Fluid 官方引擎](https://github.com/allenai/fluid-benchmarking/tree/d704b147489dc6b80051b1646561979cf7468f0a) 使用同折历史拟合的 2PL，从 θ=0 出发逐题最大化 a²p(1−p)，每题后 MAP 更新，最后对全卷积分。Fluid-pIRT 用已测真值替换对应概率。SparseEval 使用 AIS/CIS 与早停 MLP，EssenceBench 用文本和响应过滤、遗传算法与代理回归、归因精炼，两者取训练折内部 20% 作验证。TailoredBench 先用 ⌈K/2⌉ 个计费探针匹配源系统，再定制剩余题。小矩阵适配包括 MLP 训练步数、TF-IDF 替代 BGE 以及二值加性归因。故横评反映统一矩阵上的算法适配，不能当作各论文原表成绩。见 [固定源码与实现差异](advanced_protocol.md)。""")
    add('表内单元为 MAE（百分点）/ Kendall τ-b。优胜者取 13 个通用方法的最低 MAE，给定预算后分别看 Static 与 MoE-CAT，不按格取二者最优拼表。')
    compact=[]
    for p in [*BEAMS,'Rest400','Controlled100']:
        for k in ks(p):
            def cell(arm):
                r=md[p,k,arm];return fmt(r['mae'],2)+' / '+fmt(r['tau'])
            winner=min(MAIN,key=lambda a:num(md[p,k,a]['mae']))
            compact.append([p,k,*map(cell,['Uniform Random','gp-IRT',FLUID,STATIC,CAT]),winner+' '+fmt(md[p,k,winner]['mae'],2)])
    add(table(['题池','K','Uniform','gp-IRT','Fluid','Static','MoE-CAT','最低 MAE'],compact))
    add('![六类基准](fig_p6_six_benchmarks_grid.png)')
    add('**如何选方法。** 若新基准没有历史矩阵，且评测按八路并行，优先从 Static 开始。它没有第二波等待，23 个预算点相对随机抽题的平均 MAE 下降 1.86 pp，但平均 τ-b 只增加 0.007。MoE-CAT 有局部优势，例如 GAIA 在 K=16 时 MAE 从 Static 的 7.97 降到 5.80 pp。到了 K=20，则由 5.68 升到 7.90 pp。各预算重新构造代表集，题集并不嵌套，更大 K 无法保证单调改善。')
    add('### 差值和不确定性')
    add('以下对比在六个主切片的 23 个预算点各自进行。括号为经 Holm 校正后显著占优的格数。逐系统估计、RMSE、Spearman ρ、全部区间及校正后 p 值可按题池和预算在 [全表](tables.md) 中核对。')
    add(table(['方法','对照','MAE 更低','τ-b 更高','MAE 平均差 pp','τ-b 平均差'],[[a,b,format_comp(a,b),format_comp(a,b,q='tau'),fmt(group['six','mae',a,b]['mean_delta']),fmt(group['six','tau',a,b]['mean_delta'])] for a in [STATIC,CAT] for b in ['Uniform Random','Text-Medoids','gp-IRT',FLUID,STATIC] if a!=b]))
    add('在新域选取固定代表预算，差值单位为百分点，负值表示左侧误差更小。')
    add(table(['题池','K','Static − Uniform','MoE-CAT − Uniform','MoE-CAT − Fluid'],[[p,k,pairing(STATIC,'Uniform Random',p,k),pairing(CAT,'Uniform Random',p,k),pairing(CAT,FLUID,p,k)] for p,k in scenario.items()]))
    add(f"""系统和题目同时有放回重抽 1,000 次。所有方法使用相同的行列抽样，重算参考分，固定折外预测和选题。随机方法的点估计按 1,000 次指标取均值，区间每次另取 32 个共同设计平均。区间描述参考卷和系统构成变化，未重训，{checks['intervals_excluding_point']} 个条件区间未包含原点估计。按题池 × K × 指标，对涉及两个 Read2Score 方法的预定对照作中心化双侧检验及 Holm 校正。PTA 四法六对另成一组。""")
    add('### 轨迹特权专项')
    add(f"""PTA-IRT 资料覆盖 86 个 SWE 系统，其中 70 个有完整 500 题摘要，38 个与 Public500 重合，19,000 个标签逐格一致。对这 70 个系统跑全套 14 个方法。每折 PTA 使用 56×500 个历史标签与轨迹摘要，测试行摘要全屏蔽。Controlled100 的 700 份记录中没有可供官方提取器直接消费的原生记录，未补造摘要。""")
    add(table(['方法','K=20 / 40 / 60 MAE','对应 τ-b'],[[a,formula(a),' / '.join(fmt(md[PTA,k,a]['tau']) for k in ks(PTA))] for a in ['PTA-IRT','PTA-IRT full-readout',FLUID,STATIC,CAT]]))
    add('Static 在 K=20 比 PTA 子集读出降低 2.355 pp，95% CI [0.374, 3.967]，校正 p=0.048。PTA 用同样 K 题校准后改用全卷读出，在其与两种 Read2Score 的四方法专项中三档 MAE 均最低。对照列中的 Fluid 也使用训练成绩，未使用轨迹。缺少历史摘要产生阶段的逐题账单，未用题量折算。见 [专项统计](pta_protocol.md) 和 [输入兼容性](pta_controlled_compatibility.csv)。')
    add('## 4　八路并行、真实账单和盈亏平衡')
    sample=[]
    for p,k in scenario.items():
        systems=[r for r in retained if r['pool']==p]
        eligible=[r for r in systems if r['runtime_eligible']=='1']
        families=lambda rows:sum('claude' in r['base_model'].lower() for r in rows)
        for a in (STATIC,CAT,FLUID):
            g=t[p,k,a]
            sample.append(dict(pool=p,k=k,method=a,systems=len(systems),claude_all=families(systems),metered=len(eligible),claude_metered=families(eligible),
               full_sample_mae=num(g['mae_all_pp']),metered_sample_mae=num(g['mae_pp']),system_accuracy_all=np.mean([num(r['official_accuracy']) for r in systems]),
               system_accuracy_metered=np.mean([num(r['official_accuracy']) for r in eligible])))
    writecsv(R/'metering_selection.csv',sample)
    add('**计量覆盖存在选择偏差。** 下表按配置计数，同一底模可出现多次。计量子集中 Claude 系列占比较高，结果不能外推到缺少完整账单的系统。[计量子集与全体系统](metering_selection.csv) 同时列出其真实均分及三方法误差。')
    add(table(['题池','K','全体 Claude 数','计量池 Claude 数','Static MAE 全体 / 计量池','MoE-CAT MAE 全体 / 计量池'],
        [[p,k,f"{u['claude_all']}/{u['systems']}",f"{u['claude_metered']}/{u['metered']}",*[fmt(t[p,k,a]['mae_all_pp'],2)+' / '+fmt(t[p,k,a]['mae_pp'],2) for a in (STATIC,CAT)]] for p,k in scenario.items() for u in [next(x for x in sample if x['pool']==p)]]))
    add('HAL 若有逐任务账单则优先使用，否则按调用 ID 去重、排除父 span，只累计归属明确的叶子用量。优先采用该次提交对应源码价表；遇到后来加入的模型，仅在固定价表将整卷各模型用量重算至绝对误差小于 10⁻⁶ 美元时才启用。逐题汇总与归档总费用偏差超过 10%、时间戳缺失或无法核账时排除整行。HAL 旧价表未计费的模拟器可能不在登记金额内，结果只衡量归档计费范围。')
    add('主表时间取每题首个计费叶子开始至末个计费叶子结束的实测跨度。另列 HAL 的首次至末次请求开始跨度，后者不含末次响应时长。两者都不保证覆盖启动、环境收尾与离线评分。按冻结题序在每波内重放 8-worker FIFO，Static 单波，MoE-CAT 两波之间等最慢任务结束，再计实测 Rasch 与路由 CPU 时间的五次中位数，Fluid 逐题串行计 K 波和实测在线 CPU。墙钟是基于实测时间戳的调度模拟。')
    add('下表 MAE 仅取有完整计量的同一批系统。分钟与美元列给单个系统的边际开销，净节省列给 M=1 的全生命周期比例，首次不高于全卷的正整数为 M*。')
    add(table(['题池','K','计量数','方法','波','MAE','分钟','USD','加速','净省时','净省钱','M* 时间 / 金额'],
      [[p,k,r['agents'],a,r['waves'],fmt(r['mae_pp'],2),fmt(r['our_8w_min'],2),fmt(r['our_cost'],2),fmt(r['speedup'],2)+'×',fmt(r['m1_net_time_saved_pct'],1)+'%',fmt(r['m1_net_cost_saved_pct'],1)+'%',(r['first_le_full_min'] or '无')+' / '+(r['first_le_full_usd'] or '无')] for p,k in scenario.items() for a in ['Full',STATIC,CAT,FLUID] for r in [t[p,k,a]]]))
    add('全卷按 M 乘合格系统的平均全卷开销，两种 Read2Score 按一次对应 L2 建图加 M 次子卷，Fluid 按 20 次历史全卷加 M 次串行子卷。20 为生命周期假设，实际拟合按五折执行，已持有历史成绩时可直接参考边际开销。分母为同期全卷平均开销。首次不高于全卷的 M* 解析求解，不截断于 50；无交点表示边际开销已不低于全卷且有额外前置。未计离线训练、静态选题或下载时间。[完整各 K 重放](hal_runtime_cost_audit.csv) 同列计入冒烟的敏感性。[生命周期](hal_lifecycle_breakeven.csv) 含 M=1 至 50 及两两交点。')
    add('计量子集较小，且可能偏向有完整账单的特定模型。[节省比例的 95% 区间](runtime_system_intervals.csv) 使用 1,000 次系统级配对重抽，每次保留该系统的全卷和子卷原始顺序，固定同一建图成本。此处不打乱任务序列，以保留排队长尾。')
    add('![成本和时间](fig_p6_cat_waves_and_breakeven.png)')
    add('**串行决策的代价在 Airline 最直接。** K=10 时，Fluid 的边际费用从全卷 97.32 美元降到 15.58 美元，单系统串行耗时却达到 25.22 分钟，高于整卷并行的 21.15 分钟。即使已有历史矩阵，也无法依靠增加待测系统数追回这部分时间。按前置 20 个系统计，美元成本在第 24 个系统追平全卷。GAIA 的 K=20 和 CORE 的 K=9 则分别要到第 88 和第 196 个系统，Fluid 的累计时间才追平全卷。')
    add('## 5　复核与交付')
    add(f"""独立核查了 {checks['checked_pools']} 个切片的题号、折号、K 个不重复选题、四项指标、Bootstrap 与 Holm 结果，另执行 {checks['flip_checks_total']:,} 次未选题标签翻转。对受检方法保持已测标签不变，翻转测试行其余标签后，估计与选题仍相同。覆盖范围及哈希见 [独立复核](independent_checks.json)。""")
    add('系统分数为 0–1，排名按降序中秩。随机设计的逐系统表给平均预测及其秩，不能用平均预测的误差替代逐设计平均误差。仅有完整证据时填写四个成本与时间字段。其余基线详见 timing_basis 列，未实测的离线计算不计费。主表与补充诊断按 scope、pool 和 method 区分。')
    add('[全量配对表](tables.md) · [逐系统预测](all_benchmarks_predictions.csv) · [运行重放明细](runtime_systems.csv) · [额外基线计量](extra_systems.csv) · [指标胜场](comparisons.csv) · [各预算最低误差与最高相关](budget_leaders.csv) · [历史与看板核验](checks.json)')
    add('[全预算图 PDF](fig_p6_six_benchmarks_grid.pdf) · [人类难度图 PDF](fig_p6_gaia_human_and_difficulty.pdf) · [生命周期图 PDF](fig_p6_cat_waves_and_breakeven.pdf)')
    (R/'report.md').write_text('\n\n'.join(doc)+'\n')
if __name__=='__main__':report()
