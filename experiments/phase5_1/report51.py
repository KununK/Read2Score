"""Render the Chinese report from the verified Phase 5.1 tables, without changing historical files."""
import csv
import json
from collections import Counter
from integrity import REPORT, OUT
ARMS=('OpenHands','Minimal-Bash','Tree-File-2Call')
def records(file):
    with (REPORT/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def table(head,rows):
    def row(r):return '| '+' | '.join(str(k).replace('|','／') for k in r)+' |'
    return '\n'+'\n'.join([row(head),row(['---']*len(head)),*[row(r) for r in rows]])+'\n'
def f(x,n=3):return f'{float(x):.{n}f}'
def ci(r,x='estimate',n=3):
    return f"{f(r[x],n)} [{f(r['lo'],n)}, {f(r['hi'],n)}]"
def signed(x,n=3):return f'{float(x):+.{n}f}'
def number(x):return f'{int(x):,}'
def wall(x):return '单独墙钟不可得' if x is None else f'{x/60:.2f}'
def source(s):return (REPORT/s).read_text()
def section(heading,data):return '\n## '+heading+'\n\n'+data.strip()+'\n'
def make():
    s=json.loads((REPORT/'summary.json').read_bytes());items=records('items')
    cs=s['costs'];a=s['auc'];pp=s['auc_paired'];bi=s['bias'];mt=s['metrics']
    cls=records('solver_groups');ks=s['budgets'];all_est={r['reader']:r for r in a if r['group']=='All 67'}
    stat=lambda pool:[r for r in a if r['group']==pool]
    audit={r['reader']:r for r in cs}
    def select(k,domain,mode):
        return [r for r in mt if r['k']==k and r['domain']==domain and r['method']==mode]
    ctable=table(['阅卷协议','有效/150（严格）','调用/题','输入','缓存命中','思考','总生成','有效概率熵 bit','费用 ¥/150','折算 ¥/500','墙钟 min'],
        [[r['reader'],f"{r['valid']}/150（{r['strict']}）",f(r['avg_model_calls'],2),number(r['input_tokens']),number(r['cache_hit_tokens']),
          number(r['reasoning_tokens']),number(r['completion_tokens']),f(r['entropy_bits'],2),f(r['fee_yuan_150'],3),f(r['fee_yuan_500'],3),wall(r['wall_seconds'])] for r in cs])
    gtable=table(['配对 A','配对 B','任务','Spearman ρ','Pearson r'],
                 [[r['left'],r['right'],r['n'],f(r['spearman']),f(r['pearson'])] for r in s['geometry']])
    def group_table(rows):
        grouped=list(dict.fromkeys(r['group'] for r in rows))
        return table(['被测提交组','提交数',*ARMS],[[g,next(r['agents'] for r in rows if r['group']==g),
              *[ci(next(r for r in rows if r['group']==g and r['reader']==arm),'auc') for arm in ARMS]] for g in grouped])
    def ptable(rows):
        return table(['被测组','提交数','阅卷 A','阅卷 B','AUROC 差 A−B [95% CI]','p','Holm p'],
             [[r['group'],r['agents'],r['left'],r['right'],ci(r),f(r['p'],4),f(r['p_holm'],4)] for r in rows])
    def btable(rows):
        return table(['非 OpenHands 对照','OH / 对照 n','比较阅卷人','OH 内优势','对照内优势','优势之差 [95% CI]','Holm p'],
               [[r['control'],f"{r['n_oh']} / {r['n_control']}",r['reader'],signed(r['oh_gap']),signed(r['control_gap']),ci(r),f(r['p_holm'],4)] for r in rows])
    def scoretable(rows,intervals=False):
        def cell(r,m,n):
            x=f(r[m],n)
            return x+' ['+f(r[m+'_lo'],n)+', '+f(r[m+'_hi'],n)+']' if intervals else x
        return table(['K','阅卷人','选题 / 估分','Domain','MAE pp','RMSE pp','Kendall τ-b','Spearman ρ'],
                [[r['k'],r['reader'],r['method'],r['domain'],cell(r,'mae',2),cell(r,'rmse',2),cell(r,'tau',3),cell(r,'rho',3)] for r in rows])
    smoke=table(['阅卷人','冒烟题','模型调用','仓库查看动作 / 读入文件','各调用思考 Token','最终百分数','干净'],
                [[r['reader'],r['id'],r['calls'],r['observed'],r['reasoning_by_call'].replace('|',' / '),r['final'],'是' if r['clean'] else '否'] for r in s['smokes']])
    extra=table(['运行','题数','有 usage 的请求','费用 ¥'],[[r['run'],r['items'],r['metered'],f(r['fee_yuan'],4)] for r in s['additional_costs']])
    walltab=table(['阅卷人','墙钟 min','选中任务活跃区间并集 min','单题耗时合计 min','平均单题 s','实测窗口跨度 min','尾次 / 第二次','补救调用','无仓库查看记录'],
           [[r['reader'],wall(r['wall_seconds']),f(r['active_union_seconds']/60,2),f(r['sum_item_seconds']/60,2),f(r['sum_item_seconds']/150,2),
             f(r['first_to_last_seconds']/60,2),r['reserved_or_second_call'],r['recovery_requests'],r['no_repo_action']] for r in cs])
    causes=[(a1,c,n) for a1,v in s['invalid_causes'].items() for c,n in v.items()]
    validtab=table(['阅卷人','归档结束状态 / 可见表现','无效数'],causes) if causes else '全部有效。'
    tables='# Phase 5.1 完整统计表\n\n全卷估分误差用百分点（pp），几何相关、AUROC 与排名相关取原始量纲。CI 为双侧 95% 区间。'
    tables+=section('一、正式 150 题建图与耗时',ctable+'\n'+walltab+'\n'+validtab)
    tables+=section('二、冒烟验收与运行外费用',smoke+'\n'+extra)
    tables+=section('三、难度坐标、逐题区分力与配对差',gtable+'\n'+group_table(a)+'\n'+ptable(pp))
    tables+=section('四、同框架效应与共同有效子集',btable(bi)+'\n三种阅卷人同时有效的 '+str(s['common_valid_n'])+' 道题。\n'+group_table(s['common_valid_auc'])+'\n'+btable(s['common_valid_bias']))
    tables+=section('共同有效且三组均有读仓证据的子集',str(s['grounded_n'])+' 道题。历史组可核查的是工具调用，两个新组另有返回内容或文件回执。\n'+group_table(s['grounded_auc'])+'\n'+btable(s['grounded_bias']))
    for k in ks:
        tables+=section(f'五、K = {k} 的 15 种配置',scoretable([r for r in mt if r['k']==k],True))
    tables+=section('逐行数据','[估分成对差值与 Holm 检验](endpoint_pairs.csv) · [每个提交的逐题 AUROC](agent_auc.csv) · [67 个提交的分组与匹配对象](solver_groups.csv) · [共同有效题的组内配对检验](common_valid_pairs.csv) · [4,020 个逐提交估分](score_predictions.csv) · [450 条任务画像与来源指纹](items.csv)。')
    (REPORT/'tables.md').write_text(tables)
    lower=min(r['spearman'] for r in s['geometry']);upper=max(r['spearman'] for r in s['geometry'])
    oh=audit[ARMS[0]];bash=audit[ARMS[1]];tree=audit[ARMS[2]]
    primary=[r for r in bi if r['control']=='Non-OpenHands']
    effects='；'.join(f"相对 {r['reader']} 为 {signed(r['estimate'])}（95% CI {f(r['lo'])} 至 {f(r['hi'])}，Holm p={f(r['p_holm'],4)}）" for r in primary)
    matches=[r for r in bi if r['control']=='Score-matched non-OH']
    effect_summary=('按 Verified 全卷通过率匹配 10 个其他解题提交后，两项优势之差分别为 '+
                    '、'.join(signed(r['estimate']) for r in matches)+'，两个区间均跨过零。')
    flags=stat('Flagships')
    significance='；'.join(f"{r['left']} − {r['right']} 为 {signed(r['estimate'])}（Holm p={f(r['p_holm'],4)}）"
                           for r in pp if r['group']=='All 67')
    graph='fig_p51_reader_harness_orthogonality'
    shared20=select(20,'shared','CAT')
    file20=next(r for r in shared20 if r['reader']==ARMS[2])
    file45=next(r for r in select(45,'shared','CAT') if r['reader']==ARMS[2])
    deltas=[100*(float(r['prediction'])-float(r['truth'])) for r in records('score_predictions')
            if r['reader']==ARMS[2] and r['method']=='CAT' and r['domain']=='shared' and r['k']=='20']
    assert len(deltas)==67
    diagnostic=(f"Tree-File 在这一档高估了 67 个提交中的 {sum(v>0 for v in deltas)} 个，平均有符号偏差 {sum(deltas)/len(deltas):+.2f} pp，排名 τ-b 为 {file20['tau']:.3f}。"
                f"K=45 时同一方法的 MAE 为 {file45['mae']:.2f} pp、τ-b 为 {file45['tau']:.3f}。")
    flaggap=next(r for r in pp if r['group']=='Flagships' and r['left']==ARMS[0] and r['right']==ARMS[1])
    spent=sum(r['fee_yuan'] for r in s['additional_costs'])+sum(r['fee_yuan_150'] for r in cs[1:])
    bitems=[r for r in items if r['reader']=='Minimal-Bash'];citems=[r for r in items if r['reader']=='Tree-File-2Call']
    denied=sum(int(r['blocked_commands']) for r in bitems)
    nfiles=sum(int(r['selected_files']) for r in citems);limited=sum(int(r['selected_truncated']) for r in citems)
    loc_limit=sum(r['locator_finish']=='length' for r in citems)
    read_detail=(f"正式 Bash 有 {denied} 条命令在执行前被拒绝，{150-bash['no_repo_action']}/150 题有仓库查看回执。"
                 f"Tree-File 有 {150-tree['no_repo_action']}/150 题实际读入文件，共 {nfiles} 个文件片段，其中 {limited} 个达到截取条件。"
                 f"定位请求有 {loc_limit} 次返回 length。未读入文件时第二次请求仍按协议打分。最终评分的 2,048 Token 收尾在 Bash、Tree-File 分别调用 {bash['recovery_requests']}、{tree['recovery_requests']} 次。")
    excluded=next(r['fee_yuan'] for r in s['additional_costs'] if r['run'].endswith('firstpass-minibash-clean150'))
    doc='# Phase 5.1｜同一 DeepSeek 读题模型换用不同 Harness 后，难度信号能保留多少？\n\n'
    doc+=f"在相同的 Clean150、相同的 67 个公开解题提交上，OpenHands、Minimal-Bash、Tree-File-2Call 的平均逐题 AUROC 分别为 **{f(all_est[ARMS[0]]['auc'])}、{f(all_est[ARMS[1]]['auc'])}、{f(all_est[ARMS[2]]['auc'])}**。脱离 OpenHands 后，两种读题协议仍能区分外部解题器的成败。三组难度秩的 Spearman 相关为 **{f(lower)} 至 {f(upper)}**，具体到某一道题的难度次序仍明显依赖协议。\n\n"
    doc+='以 OpenHands 阅卷相对替代阅卷人的 AUROC 优势为度量，比较其在 OpenHands 解题提交中是否更大。主对照的优势之差'+effects+'。'+effect_summary+'榜单只有两个 OpenHands 解题提交，未预设等效界值，不能据此宣称框架等效。\n\n'
    doc+=f'![相同题目上的难度几何、成败区分、同框架交互和整卷估分]({graph}.png)\n\n[高清矢量图]({graph}.pdf) · [全表与置信区间](tables.md) · [结构化摘要](summary.json)。\n'
    doc+=section('1. 固定题池与三种读题协议',
        '选题、定位文件与读题均发生在连接标签之前。读题输入取公开题面及 base commit 的浅克隆源码与原有测试。评分使用冻结的 67×150 官方成败矩阵；旗舰组沿用 Verified 全卷通过率严格高于 70% 的 25 个提交。所有新任务使用同一官方 DeepSeek 端点、deepseek-flash、high thinking、32,768 输出上限、360 秒请求超时，每批最多 8 路并发。目标解题条件始终是独立会话、150 步、1,800 秒。\n\n'
        '- **OpenHands** 复用阶段五 DS-ON 在 Clean150 的原始逐题回执，其中 149 份来自阶段三 rest400 正式批，1 份来自已有补跑。它允许提前交卷，'+str(150-oh['reserved_or_second_call'])+' 题在第五次前结束，其中 1 题首轮结束；历史协议没有本次的 2,048 Token 二次收尾。\n'
        '- **Minimal-Bash** 在断网、只读、无特权的题目容器内执行静态 Bash 文件查看。首轮仅开放 bash，第二至四轮可调用 submit，第五轮移除工具。Bash 原生执行已识别的查看命令与管道，每次 30 秒，合并输出最多 16,000 字符。被拒绝的命令会占用该次模型调用，不计为仓库查看。\n'
        '- **Tree-File-2Call** 由程序读取受版本控制的路径，清单超过 24,000 字符时生成两级目录摘要和按题面词匹配的候选路径。第一次无工具调用选至多 5 个合法文件，第二次阅读带行号的文本。单文件 12,000 字符，合计 48,000 字符。两次调用均计入成本和排序。两套新实现均不导入 OpenHands SDK。\n\n'
        '最终打分只有在服务端返回 length 且可见答案不可解析时才追加无工具、关闭思考的收尾。规范化提取沿用阶段五末行整数规则，submit 直接校验结构化整数。对有效题按通过概率从高到低、总生成 Token 从小到大排秩，双键并列取中秩，经 logistic 分位数得到难度。全体无效题仍进入主分析，难度为 0。源文件指纹和逐项结果在 [items.csv](items.csv)。')
    doc+=section('2. 读仓与计费审计',ctable+'\n'+walltab+
        '\n每百万 Token 的统一折算单价为缓存命中 ¥0.02、未命中 ¥1、总生成 ¥4。总生成已含思考。500 题费用按本卷线性外推；套餐优惠与缓存命中变化会改变实际账单。熵是有效整数百分数的经验离散熵。新组墙钟从各自开始调度到末个任务完成清理，不含等待另一组释放并发锁。OpenHands 随 400 题批次交错运行，无法恢复独立 150 题墙钟。表中用任务文件结束时间减其原始耗时重建活跃时间区间，仅对选中的 150 题求并集；首末跨度含中间空档。历史“仓库查看”统计发出的 terminal/file_editor 动作，新 Bash 需观察到输出，Tree 计实际读入文件。\n\n'
        f'正式 Bash 的 {bash["valid"]}/150 和 Tree-File 的 {tree["valid"]}/150 题有可解析预测。未成功的响应原样保留。'+read_detail+f'两个新正式组工作区检查均为 150/150 干净。全部新运行（含冒烟及下述排除批次）的统一牌价合计 ¥{spent:.3f}，复用历史组未新增 API 调用。'+
        '\n\n第一轮 Bash 容器虽是只读，有命令通过 Python 导入目标包查询版本，也有尝试运行 Sphinx 代码的记录。该批 150 题全部排除，另存回执。审计后以相同提示词、相同工具说明重新跑 3 道冒烟和全部 150 题。正式 Bash 在执行前解析命令，只允许静态查看命令及其组合，两批结果从未拼接。被排除的 150 题单独折算 ¥'+f(excluded,3)+'。冒烟、排除批次及其余支出列于 [additional_costs.csv](additional_costs.csv)。\n'+validtab)
    doc+=section('3. 难度几何与逐题区分',gtable+'\n'+group_table(stat('All 67')+flags)+'\n'+significance+f"。25 个旗舰提交上，OpenHands 相对 Bash 的 AUROC 差值扩大到 {signed(flaggap['estimate'])}（95% CI {f(flaggap['lo'])} 至 {f(flaggap['hi'])}，Holm p={f(flaggap['p_holm'],4)}）。"+'同一提交的 AUROC 以官方通过为正类、负难度为分数；组内对提交等权取平均。区间和差值使用同一套题目权重的 4,000 次双向配对 bootstrap，同时重抽题和提交，以百分位数给出区间。每个组的三组两两比较作 Holm 校正。单个模型一次输出的采样波动未计入。\n\n'
        '三种阅卷人共同给出有效预测的任务有 '+str(s['common_valid_n'])+' 道。只看这些相同任务时，三个总体 AUROC 依次为 '+
        '、'.join(f(next(r['auc'] for r in s['common_valid_auc'] if r['group']=='All 67' and r['reader']==arm)) for arm in ARMS)+'。再限制到三种协议都有读仓证据的 '+str(s['grounded_n'])+' 题，三组 AUROC 为 '+
        '、'.join(f(next(r['auc'] for r in s['grounded_auc'] if r['group']=='All 67' and r['reader']==arm)) for arm in ARMS)+'。这些敏感性分析保留相同任务构成，解释范围限于所选题目。[组内全部配对差](auc_paired.csv) · [共同有效题配对差](common_valid_pairs.csv)。')
    doc+=section('4. 同框架偏置检验',
        'OpenHands 两个解题提交分别搭配 GPT-5（全卷 71.8%）和 Claude Opus 4.5（77.6%）。其余 65 个提交构成主对照。商业系统按官方框架分组；一个 TRAE/Doubao 提交沿用了 OpenHands 系统提示词，另列剔除该提交的结果。另按已知 Verified 全卷分数为每个 OpenHands 提交找最近的五个不同非 OpenHands 对照，不用本次阅卷结果匹配。元数据缺框架的两个提交据各自官方 README 归入 Prometheus。[框架与匹配名单](solver_groups.csv)。\n'+
        group_table([r for r in a if r['group'] in ('OpenHands','Non-OpenHands','SWE-agent','Agentless','Moatless','TRAE/Sonar/Rovo','TRAE','Sonar','Rovo')])+
        '\n下表正值表示 OpenHands 阅卷相对替代协议的优势，在 OpenHands 解题器上更大。每次重抽题目时两组共用同一题目权重，提交在各组内重抽，每种对照的两个替代协议作 Holm 校正。单提交的子组只能反映该提交在重抽题目下的波动。榜单中共享底模或机构的提交可能相关。只按总体通过率匹配无法调整所有开发与训练差异。\n'+btable(bi))
    doc+=section('5. 同一实做预算下的整卷估分与排名',
        '两视图距离取 Domain 与读题难度各 0.5。CAT 选取上取整的 75% 公共题，其余按能力边界及多样性路由；Static 把全部预算给公共代表题。Rasch 斜率 0.5、多样性权重 0.5、正则 0.25，均沿用开发集冻结值。共享 Domain 固定仓库、原 DS 主模块和题面结构；ownDomain 只替换主模块。历史 OpenHands 使用旧轨迹模块，Bash 统计命令与输出中实际出现的 tracked path 对应的模块，Tree 取首个实际读入文件的顶层目录。Bash 模块是观察到的文件路径线索，无法当作内核级文件访问记录。\n\n'
        'Uniform 使用原有 1,000 次无放回抽样，gp-IRT 与 Outcome-KRR 使用同一组跨提交五折。三条基线复用阶段五相同题序、提交与预算下的原值。OpenHands 所有 20 种估分设置均从逐题数据重算，与历史表逐项相符。确定性估分区间对同一组 67 个提交配对重抽 1,000 次，条件于当前任务池。\n\n'
        'K=20 时，同用共享 Domain 与 CAT 的 MAE 为 '+ '、'.join(f"{r['reader']} {r['mae']:.2f} pp" for r in shared20)+'。'+diagnostic+'逐题区分力相近，不能保证每个固定预算的代表题都能校准整卷得分。[逐提交估分](score_predictions.csv)。\n'+
        scoretable([r for k in ks for r in mt if r['k']==k and (r['domain']=='shared' and r['method']=='CAT' or r['reader']=='Baseline')])+
        '\n完整的 75 行主结果同时包含各协议的 Static、ownDomain、RMSE 与排名区间。[完整表](tables.md) · [同题同提交估分配对检验](endpoint_pairs.csv)。')
    doc+=section('6. 可支持的结论与复核边界','在固定底模和相同题池上，逐题成败区分、选题后的整卷误差以及同框架交互是三个不同的检验。前两者的读题协议差异同时涉及 SDK、工具面板、允许提早结束的规则、呈现给模型的文本与调用上限。两步组在文件超过预算时只能看到带行号文本的前缀。历史组与新组采集日期不同，供应商的同名服务也无法据此证明权重完全相同。最直接可解释的是这些完整协议在 Clean150 上的配对表现。对同框架偏置的外推受两个 OpenHands 提交及其旗舰底模限制。\n\n'
        '原始数据入口为 [Bash 正式回执](../../../Read2Score/outputs/p51-reader-minibash-dsflash-clean150/run.json)、[Tree-File 正式回执](../../../Read2Score/outputs/p51-reader-treefile2call-dsflash-clean150/run.json) 和 [历史 DS-ON 来源表](../12_12_phase5/items.csv)。[完整性核验](history-check.json) 对照运行前清单复查全部既有输出、历史报告、看板和封存题单；[交付复核](validation.json) 用独立的逐对比较算法核验 201 个 AUROC。')
    (REPORT/'report.md').write_text(doc)
if __name__=='__main__':make()

