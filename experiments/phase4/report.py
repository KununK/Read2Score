from analysis import *
from collections import Counter
from hashlib import sha256
from datetime import datetime
import html
FIGS=['fig1_difficulty_staircase','fig2_public_rest400_2view','fig3_controlled_drift_2view','fig4_routing_calibration_2view','fig5_reader_agnosticism','fig6_second_benchmark']
POOLS=['Public500','Strict500','Rest400','Clean150','Controlled100','Drift6','Controlled100-5fold','Drift6-5fold','CleanReader','BFCL800','Terminal89']
def table(head,rows):
    return '| '+' | '.join(head)+' |\n|'+'|'.join('---' for _ in head)+'|\n'+''.join('| '+' | '.join(str(c).replace('|','／').replace('\n',' ') for c in row)+' |\n' for row in rows)
def clean(name):return {MAIN:'双视图 CAT · DS',THREE:'三视图 CAT',STATIC:'双视图静态','Qwen30B 2-View':'双视图 CAT · Qwen','Qwen difficulty / DS domain':'Qwen 难度 + DS 领域'}.get(name,name)
def read(name):return readcsv(R/name)
def getmetrics():
    for key in ['metrics','predictions','paired','routes','transfer']:
        rs=[r for pool in POOLS if pool!='Drift6' for r in read(pool+'-'+key+'.csv')]
        dump(key+'.csv',rs)
    return read('metrics.csv')
def w(x,n=2):return f'{float(x):.{n}f}'
def intervals(r,k):return f'{w(r[k],2 if k in ("mae","rmse") else 3)} [{w(r[k+"_lo"],2 if k in ("mae","rmse") else 3)}, {w(r[k+"_hi"],2 if k in ("mae","rmse") else 3)}]'
def ci(r,n=3):return f'{w(r["mean"],n)} [{w(r["lo"],n)}, {w(r["hi"],n)}]'
def main():
    data=getmetrics();m={(r['pool'],r['method'],int(r['k'])):r for r in data};au=read('auc_summary.csv');aucmap={(r['pool'],r['reader'],r['group']):r for r in au};cost=read('costs.csv');e=json.loads((R/'evidence.json').read_text());pairs=read('paired.csv')
    f=read('flagships.csv');rr=read('reader_correlation.csv');q=read('reader_parsing.csv');nvalid=sum(r['valid']=='True' for r in q);nstrict=sum(bool(r['strict']) for r in q)
    flagship={r['agent'] for r in f if r['above70']=='True'};cl=[r for r in rr if r['subset']=='all']
    def pan(pool,k,methods):return [[clean(name),intervals(m[pool,name,k],'mae'),intervals(m[pool,name,k],'tau')] for name in methods]
    def delta(pool,k,ref,met):return next(r for r in pairs if r['pool']==pool and int(r['k'])==k and r['reference']==ref and r['metric']==met)
    def linkfig(i):
        fig=FIGS[i-1];return f'\n![图 {i}]({fig}.png)\n\n[图 {i} 矢量 PDF]({fig}.pdf)\n'
    tables='# 阶段四完整实验表\n\n区间为 95% 提交配对 Bootstrap。MAE / RMSE 单位为百分点。随机方法表内值是 1,000 次抽样指标的均值。[全部差值、区间、双侧 p 与 Holm p](paired.csv) · [长表](metrics.csv) · [逐提交估计](predictions.csv) · [报告](report.md)\n'
    for pool in POOLS:
        sub=[r for r in data if r['pool']==pool];tables+='\n## '+pool+'\n\n'+table(['K','方法','MAE [95% CI]','RMSE [95% CI]','τ-b [95% CI]','ρ [95% CI]'],[[r['k'],clean(r['method']),*[intervals(r,k) for k in MEASURES]] for r in sub])
    tables+='\n## 旗舰单题迁移与校准\n\n残差按未入选题的观测减预测计算。ECE 分五个等宽概率箱。单 Agent 的 MAE 等于该预算的绝对偏差。\n\n'+table(['Public 排名','提交','K','真值 %','AUROC [95% CI]','Bias pp','MAE pp','未测残差 pp','未测 ECE pp'],[[r['rank'],r['agent'],r['k'],w(100*float(r['actual'])),f'{w(r["auc"],3)} [{w(r["auc_lo"],3)}, {w(r["auc_hi"],3)}]',*[w(r[k]) for k in ['bias_pp','mae_pp','residual_unseen_pp','ece_unseen_pp']]] for r in f])
    tables+='\n## 迁移 AUROC\n\n'+table(['题池','阅卷人','子组','可定义 / 总计','平均 AUROC [95% CI]'],[[r['pool'],r['reader'],r['group'],r['n']+'/'+r['agents'],ci(r)] for r in au]);(R/'tables.md').write_text(tables)
    costs_public=sum(float(r['cost_yuan']) for r in cost if r['scope']=='new');local=[r for r in cost if r['scope']=='local'];pqs=[m['CleanReader','Qwen30B 2-View',k] for k in [15,20,30,45]]
    summary=dict(default_method=MAIN,weights={'domain':.5,'read_difficulty':.5,'domain_parts':[.6,.2,.2]},params=PARAM|dict(ridge=.25),seed=SEED,bootstrap_agents=1000,mc_designs=1000,main_metrics=[r for r in data if r['method'] in [MAIN,'Qwen30B 2-View']],all_metrics='metrics.csv',paired_tests='paired.csv',auc=au,reader_correlations=rr,costs=cost,total_new_api_yuan=costs_public,phase4_reader=dict(strict=nstrict,normalized_valid=nvalid,attempted=len(q)),provenance={p.stem:p.read_text().strip() for p in D.glob('*.rev')},evidence=e)
    def typed(v):
        if isinstance(v,list):return [typed(i) for i in v]
        if isinstance(v,dict):return {k:typed(x) for k,x in v.items()}
        if isinstance(v,str):
            if v=='':return None
            if re.fullmatch(r'-?\d+',v):return int(v)
            if re.fullmatch(r'-?(?:\d+\.\d*|\d*\.\d+)(?:e[+-]?\d+)?',v,re.I):return float(v)
        return v
    (R/'summary.json').write_text(json.dumps(typed(summary),ensure_ascii=False,indent=2,allow_nan=False))
    tier=read('staircase.csv');sa=lambda t:[r for r in tier if r['pool']=='Public500' and r['tier']==t]
    d20=delta('Rest400',20,'gp-IRT','mae'); d60=delta('Rest400',60,'gp-IRT','mae');dst=delta('Public500',20,THREE,'mae')
    txt=f'''# 两个视图能还原多少整卷信息？
    
**阶段四研究报告 · 2026 年 12 月 12 日**　[全量统计表](tables.md) · [可筛选看板](../view/v2/index.html) · [机器可读摘要](summary.json)

我们把 **2-View Read-MoE-CAT** 定为 SWE-bench 的默认方法。一次短预算仓库阅读得到可跨 Agent 复用的难度秩，之后用每个新 Agent 自己的少量实做标签估计能力。这个结论在软件修复上有直接支持。在多轮工具调用和终端任务上，更便宜的首轮题面阅卷几乎没有分出逐题难度。由此，三个 benchmark 的接口可以统一，难度信号的有效性必须分别检验。

| 试卷与读法 | 逐题 AUROC，提交均值 [95% CI] | 直接观察 |
|---|---|---|
| SWE Public500，DS 5-call | {ci(aucmap['Public500','DeepSeek','all'])} | 强、中、弱三档均随难度五分位降低通过率 |
| SWE Clean150，DS 5-call | {ci(aucmap['Clean150','DeepSeek','all'])} | 同一批 67 个提交 |
| SWE Clean150，Qwen 5-call | {ci(aucmap['CleanReader','Qwen30B','all'])} | 本地开源权重，{nvalid}/150 有效概率 |
| BFCL V4，初始请求和工具 Schema，1-call | {ci(aucmap['BFCL800','DeepSeek','all'])} | 109 行中 104 行同时含有成功与失败 |
| Terminal-Bench 2.0，任务指令，1-call | {ci(aucmap['Terminal89','DeepSeek','all'])} | 62 个 89 题完整提交，每格取一次显式评分 |

## 1　方法定型与开发证据

SWE 沿用冻结配置。仓库差异、主要模块差异、题面长度与结构秩差在 Domain 中分别占 0.6、0.2、0.2。Read-Difficulty 按通过概率从高到低排；同分按总输出 Token 从少到多排，完全相同取中秩。令难度百分秩为 h=(中秩−0.5)/N，b=log(h/(1−h))。两题的难度距离为 |σ(bᵢ)−σ(bⱼ)|，与 Domain 等权。无效读题按 p=0 留在整卷积分内，固定和动态选题都优先使用可解析记录；本批均有足够的合规候选。

每个仓库按题量分配固定核名额，在库内选距离中心。共有 ceil(0.75K) 道公共题，其余按当前能力水位的 4p(1−p) 加 0.5 倍至已选题的最小距离路由，并限制每个仓库的路由名额。单参数曲线为 σ(θ−0.5b)，能力正则 0.25，最后将更新的曲线在整卷上取均值。静态对照全用固定核，其余参数相同。[冻结记录](../../../Read2Score/data/phase3/freeze.json) · [原始方法实现](../../../Read2Score/experiments/phase3/methods.py)

17 个开发 Agent、100 道题形成 4,950 个不含自身的无序题对。用全集 500 题无标签难度秩计算时，双视图距离与开发集成败 Hamming 距离的 Pearson r 为 **0.1641**，三视图为 **0.1504**。用各自题池内秩重算，分别是 **0.1585、0.1434**。二者相关性都较弱。题对共享题目，不能把 4,950 对当作独立观测来宣称显著。视图选择参考过阶段三的测试切片，Clean150 也已揭盲，本次复算不能充当新的盲验。[七种组合](development_views.csv) · [秩和对角线口径复核](development_conventions.csv)

## 2　外部 Agent 的难度阶梯与高分端

按 Public500 总分降序分为 23、22、22 个提交，同分按提交 ID 排序。保持这三组不变，在 500 题和 Rest400 各自按难度秩严格切成五份，每份分别含 100 或 80 题。图 1 的带同时重抽该档提交和该分位内题目，2,000 次；右图的菱形表示总分 Top-15。全榜与 Clean150 的参考线分别取各自题池的均值。

'''+table(['Agent 档位','Q1 易','Q2','Q3','Q4','Q5 难','首尾落差 pp'],[[t,*[w(100*float(r['rate']),1)+'%' for r in sa(t)],w(100*(float(sa(t)[0]['rate'])-float(sa(t)[-1]['rate'])),1)] for t in ['Top','Mid','Entry']])+linkfig(1)+f'''
旗舰表取 Top-15 与真实整卷 ≥70% 的并集，共 {len(set(r['agent'] for r in f))} 个提交。严格 >70% 的 {len(flagship)} 个提交单题 AUROC 均值为 {ci(aucmap['Public500','DeepSeek','public_gt70'])}。每个提交、三个预算的 Bias、绝对误差、未测题校准残差、五箱 ECE 和单题 AUROC 的正负样本分层 Bootstrap 区间均在[旗舰专表](flagships.csv)。读题模型仅有 first100 解题成绩，不能把它与外部 500 题成绩直接相减来判定谁超过阅卷人。曲线估计允许高于阅卷人口头概率的分数，旗舰上仍可能有严重低估和局部失准。

'''+table(['旗舰汇总','K','平均 Bias pp','MAE pp','未测平均残差 pp'],[['>70%',k,*[w(np.mean([float(r[key]) for r in f if r['above70']=='True' and int(r['k'])==k])) for key in ['bias_pp','mae_pp','residual_unseen_pp']]] for k in [20,40,60]])+'''
## 3　与冷启动和历史训练基线的同预算对决

每个 K 同时计算 MAE、RMSE、Kendall τ-b、Spearman ρ。同一 Agent 的两种预测共享一个真值及 Bootstrap 重采样索引。Mid-raw 和 Mid-linear 分别是历史通过率 30%–70% 选题后的原始均值与训练内线性校准。p-IRT、gp-IRT 使用同一训练折的 2PL；Outcome-KRR 使用历史列协方差选锚点，再用核岭回归整卷分。随机法以 1,000 次等预算设计取指标均值，不能先把 1,000 份分数平均再算排名。95% 区间条件于这批题、已训练模型和冻结参数，重抽提交 1,000 次；每次对随机设计用 32 轮积分非线性指标，MAE 使用全部轮的逐提交期望。双侧检验使用以点差为中心的 Bootstrap 零假设分布，每题池、预算、指标内对基线比较作 Holm 校正；共享底模和 Harness 会使按提交重抽的区间偏窄。6–7 个提交的排名区间尤其不稳定。[配对差值与校正 p](paired.csv) · [随机设计标准差](metrics.csv)

公开池沿用固定五折，每个待测 Agent 的全卷标签不进入其折的历史模型。Controlled100 和 Drift6 主分析均使用 62 个公开混合预算提交训练后整批外推。未能证明训练提交均为同一 150 步预算。为给出两种完整对照，我们还将这两个小池各自独立做了五折；这两个补充表的训练样本很少，不代表跨家族漂移。[训练来源](../../../Read2Score/data/phase3/submissions.csv)

'''+table(['题池','K','双视图 MAE','三视图 MAE','gp-IRT MAE','Uniform MAE','双视图 τ-b','gp-IRT τ-b'],[[pool,k,*[w(m[pool,met,k]['mae']) for met in [MAIN,THREE,'gp-IRT','Uniform']],w(m[pool,MAIN,k]['tau'],3),w(m[pool,'gp-IRT',k]['tau'],3)] for pool in POOLS[:6] for k in sorted({int(r['k']) for r in data if r['pool']==pool})])+f'''
Rest400 三档双视图的 MAE 和 τ-b 点估计均优于 gp-IRT。K=20 的 ΔMAE 为 {w(d20['delta'])} pp，配对区间 [{w(d20['lo'])}, {w(d20['hi'])}]，Holm p={w(d20['p_holm'],3)}。K=60 的差值仅 {w(d60['delta'])} pp，区间 [{w(d60['lo'])}, {w(d60['hi'])}]。不能把接近的点估计写成显著反超。Public500 的 K=20、60 上 gp-IRT 的 MAE 更低。相对三视图，Public500 的 K=20 双视图 ΔMAE 为 {w(dst['delta'])} pp，区间 [{w(dst['lo'])}, {w(dst['hi'])}]。Strict500 的 K=40 三视图误差更小。
'''+linkfig(2)+'''
受控池 K=10 时双视图 MAE 从 gp-IRT 的 12.07 pp 降至 5.01 pp，Drift6 由 12.29 降至 5.28 pp。误差优势随预算与对手变化；Controlled100 在 K=15 的双视图 τ-b 为 0.878，低于 gp-IRT 的 0.905。总榜相关较高不能保证相邻 Harness 的顺序正确。
'''+linkfig(3)+linkfig(4)+f'''
## 4　换开源阅卷人后，保留了多少信息？

同一离线 Qwen3-Coder-30B-A3B 权重、4 张空闲 A100-40GB、65,536 上下文、单次最多 4,096 输出 Token；Docker 无外网，经 Unix Socket 调本机 vLLM。沿用 B2 英文模板和 OpenHands CLI 默认工具，前 4 次可探索，第 5 次关闭工具，目标解题条件 150 步 / 1,800 秒。生产流程未启用数字约束解码，未重试不合规答案来挑好成绩。

冒烟使用 first100 的前 3 题，15 次请求、3 次工具关闭收尾、3 个干净工作区。全文严格解析 1/3，末行概率 3/3。正式 150 道中，严格解析 **{nstrict}/150**，取最终回复中最后一个独立的 0..100 整数行并核对状态后为 **{nvalid}/150**，强制收尾 **{e['qwen_forced']}/150**，工作区干净 **{e['qwen_clean']}/150**。严格输出、最后非空行和最后独立整数三列均保留；不从工具输出、百分号或普通句子中猜数。577 条 OpenHands 动作逐项复核；79 条待复核标记均为只读 grep 的包装或诊断输出，没有发现执行仓库代码或改写文件的动作。[解析逐题表](reader_parsing.csv) · [运行时动作审计](qwen_action_audit.csv) · [干净工作区和调用上限](evidence.json)

Qwen 与 DS 的 150 题难度相关为 Pearson {w(cl[0]['r'],3)} [{w(cl[0]['lo'],3)}, {w(cl[0]['hi'],3)}]、Spearman {w(cl[1]['r'],3)} [{w(cl[1]['lo'],3)}, {w(cl[1]['hi'],3)}]。区间按题配对重抽。旗舰子集由外部 Public500 真值固定，Qwen / DS 在 Clean150 上的旗舰平均 AUROC 分别为 {ci(aucmap['CleanReader','Qwen30B','public_gt70'])} / {ci(aucmap['CleanReader','DeepSeek','public_gt70'])}。端到端 Qwen 组自行从仓库读取主模块，选题不需要 DS 轨迹。另外固定 DS 的 Domain 仅换 Qwen 难度，单列为受控消融。两组均沿用同一曲线和配额。25 个旗舰提交在 Clean150 上的独立估分误差、排名与区间另见[旗舰阅卷人替换表](reader_flagship_scores.csv)。

**开源替换没有保住逐题难度信号。** 全体 67 个提交的平均 AUROC 从 0.775 降至 0.510，配对差 −0.265，95% 区间 [−0.276, −0.254]。143 个有效输出中 101 个集中在 75 或 85。在两位阅卷人都有效的 141 题上，Qwen 难度 AUROC 仍为 0.496，格式错误无法解释主要差距。Qwen 在 K=15 的整卷 MAE 略低于 DS，在 K=20、30、45 均升高；K=20 从 4.12 升至 8.32 pp。少量实做仍能恢复一定排名。该对照只覆盖一种本地替代模型，不能推广到所有开源模型。[共同有效样本与并列排序诊断](reader_validity_sensitivity.csv) ·[相关性](reader_correlation.csv) · [配对 AUROC 差值](reader_auc_difference.csv)

'''+table(['K','DS MAE / τ','Qwen MAE / τ','仅换难度 MAE / τ','Uniform MAE / τ','gp-IRT MAE / τ'],[[k,*[w(m['CleanReader',method,k]['mae'])+' / '+w(m['CleanReader',method,k]['tau'],3) for method in [MAIN,'Qwen30B 2-View','Qwen difficulty / DS domain','Uniform','gp-IRT']]] for k in [15,20,30,45]])+linkfig(5)
    txt+=cross(data,m,e,au,cost,costs_public)
    (R/'report.md').write_text(txt)
def cross(data,m,e,au,cost,total):
    return f'''
## 5　BFCL V4 与 Terminal-Bench 2.0 的完整闭环

**公开真值。** [Berkeley 官方榜单](https://gorilla.cs.berkeley.edu/leaderboard.html)直接指向[结果归档](https://github.com/HuanzhiMao/BFCL-Result/tree/cadd76a8dc62984e7bf15ecaf358f070bae745cc/2025-12-16)与[评测代码版本](https://github.com/ShishirPatil/gorilla/tree/f7cf7359b7ac615a0b294831c5ba2bc95ee4a000/berkeley-function-call-leaderboard)。对 base、miss_func、miss_param、long_context 各 200 题核查 total_count=200、correct_count、精确有效失败 ID 集合及其补集，保留 109 个完整模型配置，共 87,200 个二值标签。5 行常数标签的单题 AUROC 无定义，仍保留在估分及排名中。每种 FC / Prompt 配置为一个提交，五折没有按底模家族分组。[覆盖审核](../../../Read2Score/data/phase4/bfcl-coverage.csv)

[Harbor 官方 2.0 归档](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard/tree/572b2614be2c0cb2527e14f5b1e4026f1072e6c1/submissions/terminal-bench/2.0)有 75 个提交目录。对照[89 个任务](https://github.com/harbor-framework/terminal-bench-2/tree/2fd12b88aafdd04a52c298e3940bcb189f9766d6)，检查 job 版本、去重 trial ID，并核对注册表中 Windows 3.11 的点号与连字符别名。仅纳入 89 题全部具有显式二值 verifier reward 的 62 个提交，共 5,518 格。对每格按固定前缀加 trial ID 的 SHA-256 顺序取第一份有分数的试验，顺序与结果无关。纯异常未默认为零。这一定义条件于获得显式评分，低估基础设施失败的影响。多 trial 官方均值与此单次实验真值不同；单次与各题显式 reward 平均的整卷绝对差为 {w(read('terminal_trial_sensitivity.csv')[0]['trial_versus_pooled_mae'])} pp。另 50 个提交可在每题取第二次试验。[逐题试验 ID](../../../Read2Score/data/phase4/terminal-trials.csv) · [覆盖与排除原因](../../../Read2Score/data/phase4/terminal-coverage.csv) · [第二次试验敏感性](terminal_trial_sensitivity.csv)

**阅卷边界。** 两套新试卷均使用 DeepSeek-Flash，无工具、关闭 thinking，每题只输出一个整数。BFCL 只展示首轮用户请求与官方初始函数 Schema，不展示未来轮次、隐藏环境状态、标准路径或评分。官方装配仅移除 missed_function；初次准备额外移除了 excluded_function，复核后修正了 72 道受影响的输入并重新请求，728 个输入逐字段完全相同而复用。Terminal 只展示初始 instruction，策展类别与 tags 只用于 Domain，不使用官方难度、时间估计、测试或解答。三层距离由顶层类别差异、工具或标签集合 Jaccard 距离、结构分位秩差组成。无顶层标签时可退化到 TF-IDF 主题簇，无工具/子域时回退到文本余弦距离；两个真实题池均有类别。BFCL 未来轮数不可见，结构只编码可见首轮。统一接口见[universal_profile.py](../../../Read2Score/experiments/phase4/universal_profile.py)，[多后端调用配置](../../../Read2Score/experiments/phase4/rate.py)。

**难度和排名是不同命题。** BFCL 有 {e['bf_unique_initial']} 种唯一首轮请求加 Schema，{e['bf_duplicate_items']}/800 道与其他题完全同输入，最多 {e['bf_max_identical']} 道相同。最常见的口头概率 {e['bfcl_reader']['modal_p']:.0%} 出现 {e['bfcl_reader']['modal_n']} 次。Terminal 的众数为 {e['terminal_reader']['modal_p']:.0%}，出现 {e['terminal_reader']['modal_n']}/89 次。BFCL 单题 AUROC 略低于随机水平。跨模型排名仍可由少量实做标签恢复，不能据此反推任务难度图有效。

'''+table(['题池','K','方法','MAE pp','RMSE pp','τ-b','ρ'],[[r['pool'],r['k'],clean(r['method']),*[w(r[k],2 if k in ('mae','rmse') else 3) for k in MEASURES]] for r in data if r['pool'] in ('BFCL800','Terminal89') and r['method'] in (MAIN,'Uniform','Category-Stratified','Issue-Medoids',STATIC,'gp-IRT','Outcome-KRR')])+'''
BFCL 的三档 K 上，均匀抽题平均误差均低于双视图。Terminal 在最大预算 K=13 时双视图的 MAE 与 gp-IRT 接近，预算更低时差距明显。两个非 SWE 实验同时改变了任务类型、初始可见信息和读题深度；没有 5-call 同深度对照，不能将变化单独归因于 benchmark 类别。当前证据支持通用评测接口，也给出了首轮阅卷失效的具体样本边界。\n'''+f'\n![图 6]({FIGS[5]}.png)\n\n[图 6 矢量 PDF]({FIGS[5]}.pdf)\n'+f'''
## 6　费用、环境与复核

调用费按阶段一相同口径折算，每百万 Token 缓存命中 ¥0.02、未命中 ¥1、输出 ¥4，未核对供应商账单。新增托管 API 实际请求总费用 **¥{total:.4f}**，已含输入纠正的新增调用。下表按实际新增请求列示。Qwen 行无外部 API 账单，GPU 资源不能记为零成本；本机没有提供租卡单价。历史 SWE 500 题图的复用成本为本阶段新增 ¥0，原建图费用为 ¥18.508，2,360 次调用，逐题累计 19,907 秒。

'''+table(['运行','新请求','输入 Token','输出 Token','公式折算 ¥','墙钟 s','累计任务 s'],[[r['run'],r['calls'],r['input'],r['output'],w(r['cost_yuan'],4) if r['cost_yuan'] else '本地 GPU',w(r['wall_seconds'],1),w(r['task_seconds'],1)] for r in cost if r['scope'] in ('new','local')])+f'''
[成本与有效画像口径](costs.csv)。首轮本地 vLLM 遭遇 localhost 健康探针走代理，服务正常关闭、复验释放后改用直连。仅正式读 150 题的 722.65 秒墙钟折合 0.803 张卡·小时。两次服务的完整占用估计（含首次探针、初始化和冒烟）见 [GPU 审计](checks.json)。正式运行前动态查询空闲卡，显式按 UUID 绑定 4 张 A100，结束通过 SIGTERM 关闭，再查询宿主机。时间与状态见[审计](checks.json)。

**若改在本机生成真值。** BFCL 的多轮交互需要安装官方 bfcl-eval、配置模型工具适配、跑有状态 Python 后端与多轮 checker；800 题的解题调用次数取决于模型轨迹。本机 PATH 未检测到 bfcl 或 harbor；本阶段已真实使用 Docker 跑 SWE 阅卷。Terminal 2.0 的 Harbor 环境还需要各任务镜像和 verifier，单题 agent 时限中位 {e['terminal_seconds'][1]:.0f} 秒，89 题一遍时限合计 {e['terminal_hours_cap']:.2f} 小时，尚不含拉镜像、构建和判分。历史 {e['terminal_archived_job_hours']['n']} 份有完整有效时间戳的 job 墙钟中位 {e['terminal_archived_job_hours']['median']:.2f} 小时，各 job 的 trial 数与并行度不同，不能当作本机成本。较早的 [Terminal-Bench Core](https://github.com/harbor-framework/terminal-bench-1) 使用另一套 tb CLI、数据与榜单；本报告固定在 2.0，未混用 1.x、2.1 或新版本评分。两套主试卷均有官方逐题评分，未额外启动 BFCL 多轮真实交互、Terminal 容器解题或新的 SWE 解题 Harness。

**复现与边界。** [实验脚本与复现顺序](../../../Read2Score/experiments/phase4/README.md) · [完整性与链接检查](checks.json) · [固定版本及摘要](summary.json) · [逐提交估分](predictions.csv) · [路由记录](routes.csv) · [全部配对检验](paired.csv)。这些结果来自固定试卷和自愿公开的提交集。逐题顺序、五折编号、每份公共源文件的 SHA-256 分别保存在[顺序清单](../../../Read2Score/data/phase4/item-order.json)、[折分配](folds.csv)、[来源校验清单](../../../Read2Score/data/phase4/source-sha256.json)。各预算和切片相互嵌套，单个 Agent 家族常有多个提交，所有区间均应与样本定义一起解读。
'''
if __name__=='__main__':main()
