"""Make the Phase 6.1 reader methods and long tables from the frozen CSV exports."""
from family_profiles import D, REPORT, DS, AST, LUN, ENS, CLEAN, TERM, GAIA, TAU, CORE, POOLS, CORE_READERS, rows
from family_analysis import BIASES
from family_figure import NAMES

def v(x):
    return float(x)


def show(x):
    if not x:return '—'
    return f'{v(x):.4f}'


def ci(r, signed=False):
    s=f"{v(r['estimate']):+.3f}" if signed else f"{v(r['estimate']):.3f}"
    return f"{s} [{v(r['lo95']):.3f}, {v(r['hi95']):.3f}]"


def main():
    areas=[]
    def table(cols,data):
        areas.append('| '+' | '.join(cols)+' |')
        areas.append('| '+' | '.join(['---']*len(cols))+' |')
        areas.extend('| '+' | '.join(str(x) for x in line)+' |' for line in data)
        areas.append('')
    def section(text):
        areas.append(text.strip()+'\n')
    auc={(r['pool'],r['group'],r['reader']):r for r in rows(REPORT/'family_auc.csv')}
    order=[(p,t) for p in POOLS for t in CORE_READERS if (p,'all',t) in auc]
    full=[(p,t) for p,t in order if t in (AST,LUN)]
    assert len(order)==17 and len(full)==7
    direct=rows(REPORT/'openai_reader_profiles.csv')
    assert len(direct)==814 and all(r['historical_input_verified']=='True' for r in direct)
    ensembles=rows(D/'family_profiles.csv')
    assert len(ensembles)==1812
    section('''# 阶段 6.1 读题画像与配对检验附录

[返回主报告](report.md) · [正式回执索引](openai_reader_profiles.csv) · [所有系统的单题 AUROC](family_agent_auc.csv) · [读题主图](fig_p61_five_families_and_ceiling.pdf)

## 1　协议检查

下表只含正式批次。分别按完整题池 ID 集合和回执去重核对。SWE 核对第一步的文件树与消息散列，第二步的文件由各模型自行选择。其他题池逐题核对公开输入包 SHA-256。对每份回执，逐次核对输出及思考用量之和。合规率按规范化整数与必要的仓库读取证据判断，严格列记录全文恰为整数的题数。最后两列分别统计定位阶段和最终打分阶段报告正思考用量的题数。单轮协议无定位阶段。''')
    audit=[]
    for pool,reader in full:
        a=auc[pool,'all',reader]
        items=[r for r in direct if r['pool']==pool and r['reader']==reader]
        audit.append([pool,reader,len(items),a['valid'],a['strict'],a['distinct_p'],a['mode']+' ('+a['mode_n']+')',f"{v(a['median_reasoning']):g}",
                      sum(v(r['reasoning_locator'] or 0)>0 for r in items) if pool==CLEAN else '—',
                      sum(v(r['reasoning_final'] or 0)>0 for r in items)])
    table(['题池','阅卷人','总题数','有效','严格','独特概率','众数（各自题数）','单题思考 Token 中位数','定位正值','打分正值'],audit)
    reject=[r for r in direct if int(r['rejected'])]
    if reject:
        section('下列请求明确返回 HTTP 400 invalid_prompt。保留已有回执及用量，拒绝请求本身没有 Token 用量。对应题目保留在整卷，设置 valid=0、p 为空、b=0。文件重合只统计发送的内容，不代表服务端接受了请求。')
        table(['题池','阅卷人','题号','拒绝阶段','已成功调用数'],[[r['pool'],r['reader'],r['item_id'],r['rejection_stage'],r['n_calls']] for r in reject])
    section('''有效题按通过概率降序、总输出 Token 升序排列，后者含思考、可见输出和必要的补救。对并列键取平均秩，令 $h=(rank-0.5)/n_{valid}$，$b=\\log(h/(1-h))$。无效题固定 $h=0.5,b=0$。DS 在 Clean150 上对应阶段 5.1 DeepSeek-Flash Tree-File-2Call，在其他四池对应既有 L2。集成在 Clean150 对 DS、Qwen4 Max、Astra 三个 $h$ 等权平均，其他题池对 DS 与 Astra 等权平均，最后取 Logit。集成使用多个既有模型的输出，不能解释成独立厂商。Qwen4 Max 使用历史 OpenHands 协议，模型效应与框架效应在该分支无法完全分离。

## 2　跨题池主结果

把通过视为正例，使用 $-b$ 打分。逐系统计算带并列修正的 AUROC，再对同时具有通过和失败的系统等权平均。对同一题池的所有画像使用相同的题目权重与系统索引，作 4,000 次双向配对 Bootstrap，种子 20261211。某次重抽使系统全成或全败时，该次统计跳过该系统。所有区间均为 95% 百分位区间。检验用以观测差为中心的双侧 Bootstrap，含有限模拟修正，故双侧 p 与百分位区间不必给出相同的临界判断。''')
    table(['题池','阅卷人','可计算系统 / 总数','AUROC [95% CI]'],
        [[p,t,auc[p,'all',t]['n_defined']+' / '+auc[p,'all',t]['n_systems'],ci(auc[p,'all',t])] for p,t in order])
    section('''[配对明细](family_auc_paired.csv)中，池内校正对同一题池和考生组的主比较统一使用 Holm，四种画像共六对，三种画像共三对。历史扩展比较另分一组。跨池校正将同一方向的全系统主比较在五池间校正，涉及 Luna 时只对两池校正。两列分别从原始 p 值出发。''')
    pairs=[r for r in rows(REPORT/'family_auc_paired.csv') if r['group']=='all' and r['family']=='primary']
    table(['题池','左 − 右','ΔAUROC [95% CI]','原始 p','池内校正 p','跨池校正 p'],
        [[r['pool'],r['left']+' − '+r['right'],ci(r,True),show(r['p']),show(r['p_holm']),show(r['p_holm_pools'])] for r in pairs])

    section('''### 仅移除输出 Token 排序的敏感性

对同一批有效题，只用概率降序计算中位秩，让同概率题并列。无效题保留中位难度。下表的同分率为有效题对中概率相同的比例，增益是主口径 AUROC 减去仅凭概率得到的 AUROC。校正覆盖本表 12 个比较。详见[次级排序检验](family_secondary_key.csv)。''')
    table(['题池','阅卷人','同分率','仅概率 AUROC','含 Token AUROC','增益 [95% CI]','校正 p'],
        [[r['pool'],r['reader'],f"{v(r['tied_pair_fraction']):.1%}",f"{v(r['p_only_auc']):.3f}",
        f"{v(r['primary_auc']):.3f}",ci(r,True),show(r['p_holm'])] for r in rows(REPORT/'family_secondary_key.csv')])
    section('''## 3　Clean150 上的读题共识

[相关性矩阵](cross_family_correlations.csv) 按题目 ID 对齐。Spearman ρ 的区间对题目成对重抽 4,000 次；Pearson r 使用原始 $b$。完整 20 个坐标包含两份历史集成，主图突出 17 个单阅卷人设置与本轮集成。以下旗舰组由 Public500 真实成绩严格高于 70% 的 25 个系统组成。''')
    rho={(r['left'],r['right']):r for r in rows(REPORT/'cross_family_correlations.csv') if r['pool']==CLEAN}
    def agreement(tag,target):
        z=rho[tag,target]
        if tag==target:return '1.000'
        return f"{v(z['spearman']):.3f} [{v(z['spearman_lo95']):.3f}, {v(z['spearman_hi95']):.3f}]"
    table(['代码','阅卷人','有效题','与 Astra 的 ρ','与 Luna 的 ρ','67 系统 AUROC','25 旗舰 AUROC'],
        [[t,n,auc[CLEAN,'all',t]['valid'],agreement(t,AST),agreement(t,LUN),ci(auc[CLEAN,'all',t]),ci(auc[CLEAN,'flagship',t])]
         for t,n in (NAMES|{'3-family':'阶段五三家集成','3-flagship':'阶段五旗舰集成'}).items()])

    section('''## 4　同家族偏心

[系统归类](family_solver_membership.csv)依据公开提交中的模型列表、官方显示名称及 README。纯 GPT 组 6 个，纯 Claude 组 23 个。混合系统、其他家族及未披露系统均不进入主对照。两份 Prometheus 提交只有目录名指明 GPT-5，另报排除它们的敏感性结果。OpenAI 其他系列如 o1 单独排除。Augment v1 的 README 明示 Claude Sonnet 4。所有 67 个系统均保留在总体分析中。

定义交互量为 GPT 组的“OpenAI 阅卷人 AUROC 减 DS AUROC”减去 Claude 组的同一差值。正值表示相对 DS 的增益在 GPT 组较大。按阶段 5.1 以 Public500 全卷分数作匹配变量，匹配过程不使用待比较阅卷人的预测。6 个 GPT 系统若各选 5 个不重复对照需 30 个 Claude 系统，实际有 23 个。主分析按 1 比 1 不放回配对，全局最小化绝对分差。6 对系统的平均绝对分差为 1.8 个百分点，最大值 4.2 个百分点。

固定匹配后共同重抽题目并以配对为单位有放回重抽系统。任一方 AUROC 未定义时跳过该配对。1 比 1 另列独立配对可交换假设下的精确符号翻转 p 值，作为系统级小样本检查。每种匹配设计与参照阅卷人内对 Astra 和 Luna 两项检验作 Holm 校正。未达到显著性仅表示数据不足以检出差异，无法证明偏心为零。''')
    bias=rows(REPORT/'family_bias_audit.csv')
    terms=dict(zip(BIASES,['全局 1 比 1','未匹配','排除 RAG','排除目录推断','近邻五对照可复用','阶段 5.1 至多五个','阶段 5.1 明示组五个','仅 GPT-5','卷外 350 题分数匹配']))
    table(['设计','阅卷人','GPT / Claude','GPT 增益','Claude 增益','交互量 [95% CI]','校正 p','符号翻转 p'],
        [[terms[r['design']],r['reader'],r['n_gpt']+' / '+r['n_claude'],f"{v(r['gpt_gap']):+.3f}",f"{v(r['claude_gap']):+.3f}",
            ci(r,True),show(r['p_holm']),show(r['sign_flip_p'])] for r in bias if r['reference']==DS])
    section('''[匹配名单](family_score_matches.csv)列出每个对照和分差。[偏心明细](family_bias_audit.csv)另附 Qwen4 Max 和 GLM 5.4 作参照的敏感性结果。阶段 5.1 的复现按提交顺序为每个 GPT 系统取最多五个最近且尚未使用的 Claude 对照，再按两组分别重抽系统。使用全 6 个 GPT 时最后一个系统没有剩余对照，合并对照组即全部 23 个 Claude 系统。仅使用明确标记的 4 个 GPT 系统时可实现完整 1 比 5，但低分档供体少，会引入分数差异。允许跨组复用的版本可能重复使用同一 Claude 系统，只作敏感性描述。Public500 包含本次 Clean150，另列以互斥的其余 350 题成绩匹配的结果。模型版本、训练数据及框架仍可混杂。

## 5　GAIA 人工难度金标

两套新画像冻结后按 ID 连接阶段六的独立人工标注表。Level 1、2、3 计 53、86、26 题，步数只用 164 个整数，保留缺失的区间描述。相关系数按题目重抽，L3 对 L1 的 AUROC 在两级内分层重抽，均为 4,000 次。各画像对零关联或 AUROC 0.5 使用标签置换检验。画像间差值采用共同重抽的配对检验。每个指标下四项绝对检验和六项差值检验分别作 Holm 校正。''')
    h=rows(REPORT/'family_gaia_human.csv')
    table(['目标','阅卷人','题数','估计 [95% CI]','校正 p'],
        [[r['metric'],r['reader']+(' − '+r['reference'] if r['reference'] else ''),r['n'],
        ci(r,bool(r['reference'])),show(r['p_holm'])] for r in h])
    section('''[GAIA 检验](family_gaia_human.csv) · [AUROC 汇总](family_auc.csv) · [Static 跨预算均值](family_static_budget_mean.csv) · [各预算估分](cat_mechanism_ablation.csv)''')
    (REPORT/'family_protocol.md').write_text('\n'.join(areas)+'\n')


if __name__=='__main__':main()
