"""Write the Chinese paper report and machine-readable tables from finished receipts only."""
import csv,json,re,shutil
from collections import Counter,defaultdict
from paths import ROOT,DATA,REPORT,OLD,P4,records,csvout,dump,digest
from study import KS,ARMS,OUT
POOLS=('Clean150','Terminal89','BFCL800')
CLEAN=['DS-OFF','DS-ON','Q14-OFF','Q14-ON','Q30-OFF','Q14-grounded']
NAMES={'DS-ON':'DeepSeek-Flash ON','DS-OFF':'DeepSeek-Flash OFF','Q14-ON':'Qwen3-14B ON','Q14-OFF':'Qwen3-14B OFF',
       'Q30-OFF':'Qwen3-Coder-30B 参考','Q14-grounded':'Qwen3-14B ON 先读仓','L0-cap':'L0 同上限 OFF',
       'L2+Domain':'L2 加入规模坐标'}
def num(x,n=3):
    if x is None or x=='':return '—'
    return f'{float(x):.{n}f}'
def interval(r,key='mean',lo='lo',hi='hi',n=3):return f"{num(r[key],n)} [{num(r[lo],n)}, {num(r[hi],n)}]"
def md(headers,lines):
    esc=lambda x:str(x).replace('|','&#124;').replace('\n',' ')
    return '\n'+'\n'.join('| '+' | '.join(map(esc,l))+' |' for l in [headers,['---']*len(headers),*lines])+'\n\n'
def source(name):return records(REPORT/(name+'.csv'))
def sequence(pool):
    if pool=='Clean150':return CLEAN
    return list(ARMS[pool])+(['L2+Domain'] if pool=='BFCL800' else [])
def run():
    for key in ('profiles','items','auc','agent_auc','metrics','paired','predictions'):
        allrows=[]
        for pool in ('First100',*POOLS):
            f=REPORT/(pool+'-'+key+'.csv')
            if f.exists():allrows.extend(records(f))
        if key=='profiles':
            for r in allrows:
                r['valid_rate']=int(r['valid'])/int(r['items'])
                r['strict_rate']=int(r['strict_sum'])/int(r['items']) if r.get('strict_sum') else None
        csvout(REPORT/(key+'.csv'),allrows)
    auc={(r['pool'],r['arm'],r['group'],r['score']):r for r in source('auc')}
    metrics={(r['pool'],r['method'],int(r['k'])):r for r in source('metrics')}
    profiles={(r['pool'],r['arm'],r['slice']):r for r in source('profiles')}
    # A 200/200 official slice is fully evaluable even if the 800-task aggregate is missing.
    for r in source('bfcl_l2_matched_auc'):
        if r['arm']=='L2' and int(r['items'])==200 and '/' in r['pool']:
            pool='BFCL800/'+r['pool'].split('/',1)[1]
            auc.setdefault((pool,'L2',r['group'],r['score']),r)
    for r in source('bfcl_l2_matched_profiles'):
        if r['arm']=='L2' and int(r['items'])==200 and r['slice']!='all':
            profiles.setdefault(('BFCL800','L2',r['slice']),r)
    pairs=source('auc_paired');double=source('auc_two_way_bootstrap')
    def effect(pool,a,b,scope='all',group='all'):
        return next(r for r in pairs if (r['pool'],r['left'],r['right'],r['sample'],r['group'],r['score'])==(pool,a,b,scope,group,'b'))
    def e(pool,a,b,scope='all'):
        try:return interval(effect(pool,a,b,scope),'delta')
        except StopIteration:return '全卷尚缺回执'
    def tw(pool,a,b):return interval(next(r for r in double if (r['pool'],r['group'],r['left'],r['right'])==(pool,'all',a,b)),'estimate')
    def a(pool,arm,g='all'):return auc.get((pool,arm,g,'difficulty'),dict(mean=None,lo=None,hi=None,defined='—'))
    def ar(pool,arm,g='all'):return interval(a(pool,arm,g))
    def prof(pool,arm):return profiles[pool,arm,'all']
    def m(pool,method,k,metric,dp=2):return num(metrics[pool,method,k][metric],dp)
    def rowlist(pool,arms):
        out=[]
        for arm in arms:
            if (pool,arm,'all') not in profiles:continue
            p=prof(pool,arm);u=a(pool,arm)
            out.append([NAMES.get(arm,arm),p['items'],f"{p['valid']} ({100*int(p['valid'])/int(p['items']):.1f}%)",p.get('strict_sum','—') or '—',p['unique_probability'],
                        p['modes'],num(100*float(p['mode_share']),1)+'%',num(p['entropy_bits'],2),p['reasoning_tokens_median'] or '—',
                        ar(pool,arm),ar(pool,arm,'flagship') if pool in ('Clean150','First100') else u['defined']])
        return out
    head=['阅卷条件','题数','有效','全文严格','概率种数','众数','众数占比','熵 bits','思考中位数','平均 AUROC [95% CI]','旗舰 AUROC / 有定义提交数']
    tables='# 阶段 4.5 统计全表\n\n区间为对固定题集按提交配对重抽的 95% 百分位区间。费用来自使用量折算。BFCL L2 的覆盖范围见 [逐题回执覆盖](bfcl_l2_coverage.json)。完整精度保存在同目录 CSV。\n\n'
    for pool,arms in [('First100',['DS-ON','DS-OFF cross','DS-OFF self']),('Clean150',CLEAN),('Terminal89',sequence('Terminal89')),('BFCL800',sequence('BFCL800'))]:
        tables+='## '+pool+' 阅卷分布与难度迁移\n'+md(head,rowlist(pool,arms))
    tables+='## SWE-bench 统一全文严格解析的敏感性\n'+md(head,rowlist('Clean150',[v+'-strict' for v in CLEAN]))
    tables+='## BFCL 分子集\n'
    for category in sorted({k[2] for k in profiles if k[0]=='BFCL800'}-{'all'}):
        cut='BFCL800/'+category
        tables+='### '+category+'\n'+md(['阅卷条件','唯一输入 / 200','有效预测','有定义 / 109','AUROC [95% CI]'],[
            [a0,profiles['BFCL800',a0,category]['unique_inputs'],profiles['BFCL800',a0,category]['valid'],a(cut,a0)['defined'],ar(cut,a0)]
            for a0 in ARMS['BFCL800'] if ('BFCL800',a0,category) in profiles])
    for pool in POOLS:
        tables+='## '+pool+' 整卷估分与排名\n'
        for k in KS[pool]:
            entries=[r for (p,_,kk),r in metrics.items() if p==pool and kk==k]
            tables+='### K = '+str(k)+'\n'+md(['方法','MAE pp [95% CI]','RMSE pp [95% CI]','Kendall τ-b [95% CI]','Spearman ρ [95% CI]'],[
                [r['method']]+[interval(r,z,z+'_lo',z+'_hi',2 if z in ('mae','rmse') else 3) for z in ('mae','rmse','tau','rho')] for r in entries])
    tables+='## 同提交配对的单题 AUROC 差\n'+md(['题池','后条件','前条件','共同题目','提交','Δ [95% CI]','Holm p'],[
        [r['pool'],r['left'],r['right'],r['items'],r['agents'],interval(r,'delta'),num(r['p_holm'],4)] for r in pairs if r['score']=='b' and r['group']=='all'])
    tables+='## 费用与耗时\n'+md(['运行','用途','题','调用','输入','命中','输出（含思考）','折算 ¥','墙钟秒','累计题秒'],[
        [r['run'],r['scope'],r['n'],r['http_requests'],r['input_tokens'],r['cached_tokens'],r['output_tokens'],num(r['fee_yuan'],4),num(r['wall_seconds'],1),num(r['item_seconds'],1)] for r in source('costs')])
    tables+='整卷逐对检验见 [paired.csv](paired.csv)。每行列出比较方向、差值、区间、原始 p 与 Holm p。逐提交预测见 [predictions.csv](predictions.csv)，双向 Bootstrap 见 [auc_two_way_bootstrap.csv](auc_two_way_bootstrap.csv)。\n'
    (REPORT/'tables.md').write_text(tables)
    trigger=json.loads((OUT/'p45-reader-qwen3-14b-think-service-directed/trigger.json').read_text())
    protocol={r['arm']:r for r in source('swe_protocol')}
    armset=[n for n in CLEAN if ('Clean150',n,'all') in profiles]
    term='Terminal89';bf='BFCL800';clean='Clean150'
    checks=json.loads((REPORT/'checks.json').read_text());costs=source('costs');aud=json.loads((REPORT/'input_checks.json').read_text())
    total=sum(float(r['fee_yuan']) for r in costs if r['scope']!='reused' and r['fee_yuan'])
    gpu=sum(float(r['gpu_hours']) for r in source('gpu_services'))
    run_minutes=json.loads((REPORT/'run_window.json').read_text())['elapsed_seconds']/60
    def scoretable(pool,k,methods):
        return md(['方法',f'MAE @ {k} (pp)','RMSE (pp)','Kendall τ-b','Spearman ρ'],[
            [n,m(pool,n,k,'mae'),m(pool,n,k,'rmse'),m(pool,n,k,'tau',3),m(pool,n,k,'rho',3)] for n in methods if (pool,n,k) in metrics])
    smoke=[r for r in source('smoke') if r['run'].endswith('-directed')]
    cover=json.loads((REPORT/'bfcl_l2_coverage.json').read_text())
    coverage_note=(f"BFCL L2 已收齐 {cover['received']}/800 份模型回执。复用中断前的 {cover['original_receipts']} 份，补回其余 {cover['resumed_receipts']} 份。四个官方子集各 200 题。" if cover['missing']==0 else
        f"**BFCL L2 的全集结论待补。** DeepSeek 返回 HTTP 402（insufficient_balance_error），已有 {cover['received']}/800 份回答，尚缺 {cover['missing']} 份。未收到回答的题不赋 0。已完成的同题分析包括 base 200、miss_func 200，其他两类仅零星覆盖，不能外推至全集。")
    fullspec_sentence=(f"加入完整预设用户轮次和解锁表后，平均单题 AUROC 从 {num(a(bf,'L1')['mean'])} 变为 {num(a(bf,'L2')['mean'])}。同题同提交的差值为 {e(bf,'L2','L1')}，同时重抽题目与提交的结果为 {tw(bf,'L2','L1')}。" if not cover['missing'] else f"完整预设用户轮次与解锁表在全卷上的增量仍待余下 {cover['missing']} 题。")
    fullspec_scores=''
    if not cover['missing']:
        links={ (int(r['k']),r['metric']):r for r in source('BFCL800-paired') if r['left']=='CAT/L2' and r['right']=='CAT/L1'}
        fullspec_scores='同一冻结 Domain 上，完整题面改变后各预算的整卷结果如下。差值方向为 L2 减 L1，区间按提交配对重抽。\n'+md(
            ['实做 K','CAT/L1 MAE (pp)','CAT/L2 MAE (pp)','Δ MAE [95% CI]','CAT/L1 τ-b','CAT/L2 τ-b','Δ τ-b [95% CI]'],
            [[k,m(bf,'CAT/L1',k,'mae'),m(bf,'CAT/L2',k,'mae'),interval(links[k,'mae'],'delta',n=2),
              m(bf,'CAT/L1',k,'tau',3),m(bf,'CAT/L2',k,'tau',3),interval(links[k,'tau'],'delta')] for k in KS[bf]])
        new_batches=[r for r in costs if 'p45-read-bfcl-l2-fullspec-think-recovery-resumed' in r['run']]
        resumed_yuan=sum(float(r['fee_yuan']) for r in new_batches)
        resumed_seconds=sum(float(r['wall_seconds']) for r in new_batches)
        original_groups=cover['batches'][0]['groups']
        resumed_groups={category:count-original_groups.get(category,0) for category,count in cover['groups'].items()}
        mix='、'.join(f"{category.removeprefix('multi_turn_')} {n} 题" for category,n in sorted(resumed_groups.items()) if n)
        fullspec_scores+=f"恢复后的 {cover['resumed_receipts']} 题包括 {mix}，折算 ¥{resumed_yuan:.4f}，补跑批次累计墙钟 {resumed_seconds/60:.1f} 分钟。两批使用相同 API 别名和请求设置，采集时刻与子集构成相关。下方全阶段观测窗口包含等待余额恢复的间隔。\n"
    doc=f"""# Phase 4.5 · 思考开关、可见环境与零执行难度估计

{coverage_note}

本实验在冻结的 SWE-bench、Terminal-Bench 2.0 和 BFCL V4 真值矩阵上，把阅卷端的模型思考设置、可见任务材料和实际读仓行为分别与外部提交的成败配对。主要效应以每个提交的单题 AUROC 衡量。整卷效应以相同实做预算下的估分和排名衡量。

| 同输入、同底模比较 | 难度 AUROC 的开关差，提交 Bootstrap 95% CI | 同时重抽题目与提交，95% CI |
|---|---:|---:|
| SWE Clean150，DeepSeek OFF → ON | {e(clean,'DS-ON','DS-OFF')} | {tw(clean,'DS-ON','DS-OFF')} |
| SWE Clean150，Qwen3-14B OFF → ON | {e(clean,'Q14-ON','Q14-OFF')} | {tw(clean,'Q14-ON','Q14-OFF')} |
| Terminal，原指令、相同 16,384 上限，OFF → ON | {e(term,'L1','L0-cap')} | {tw(term,'L1','L0-cap')} |
| BFCL，原首轮与 Schema、相同 16,384 上限，OFF → ON | {e(bf,'L0-Think','L0-cap')} | {tw(bf,'L0-Think','L0-cap')} |

**环境增量的方向取决于题库和评价口径。** Terminal 在开启思考后增加初始环境的全题 AUROC 差为 {e(term,'L2','L1')}，两组均能给出合规概率的共同题目为 {e(term,'L2','L1','both valid')}。BFCL 在首轮同输入开思考后，再加入初始状态的差为 {e(bf,'L1','L0-Think')}。{fullspec_sentence}下文分别给出这些变化对应的逐题排序、整卷误差以及截断率。

## 一、SWE-bench · 同一批 150 题和 67 个提交

四格采用同一份原始 B2 英文模板、相同 150 步／1800 秒目标、同样的默认 OpenHands 工具与提前交卷规则。在每个模型内部，采样条件与生成上限一致。Qwen3-14B 使用相同本地快照，temperature=0.6、top_p=0.95、seed=20261212。开关由每次请求的 chat_template_kwargs.enable_thinking 设置。DeepSeek 每调用 32,768，Qwen3-14B 每调用 16,384，跨模型比较反映整个阅卷配置的差异。旗舰子集用 Public500 总分严格高于 70% 的 25 个提交固定选取。Qwen3-Coder-30B 的既有结果列作参考。

{md(head,rowlist(clean,armset))}
公开 API 与本地工具协议的输出包装略有差异。主表对所有阅卷人统一剥离思考块并取最后一个独立的 0–100 整数，要求任务正常退出且工作区干净。全程严格全文匹配也逐题保留。DeepSeek ON 严格口径复现阶段四 AUROC {ar(clean,'DS-ON-strict')}，统一提取后为 {ar(clean,'DS-ON')}。DeepSeek OFF 的两个结果分别为 {ar(clean,'DS-OFF-strict')} 和 {ar(clean,'DS-OFF')}。截断或缺少数值的任务按冻结规则赋 p=0，单列有效率。Qwen3-Coder-30B 的思考字段缺失，表内用“—”标识。

两家模型的思考开关效应之差（DeepSeek 增量减 Qwen 增量）为 **{e(clean,'DS ON−OFF','Q14 ON−OFF')}**。这是这两个权重或 API 配置上的交互，不能外推为全部开源、闭源模型的属性。各阅卷人难度坐标相对统一解析后的 DeepSeek ON 如下。

{md(['阅卷人','Spearman ρ','Pearson r','实际仅 1 次调用','零仓库工具动作','第 5 次强制收尾','工作区干净'],[[NAMES[r],num(prof(clean,r)['spearman_to_ds']),num(prof(clean,r)['pearson_to_ds']),protocol[r]['first_call_only'],protocol[r]['zero_repo_actions'],protocol[r]['forced'],protocol[r]['clean']] for r in armset])}
### 提前交卷与先读仓对照

两轮原始提示冒烟各 3 题，均首轮交卷。按约定，定向冒烟使用前四次分别只读探索的提示，3/3 题记录工具开关序列 `[true,true,true,true,false]`，工作区全部干净，均有非空思考并成功提取整数，平均每题累计生成 {sum(int(r['output_tokens']) for r in smoke)/3:,.1f} tokens。正式原始提示 ON 中 **{trigger['single_call']}/150** 题只用 1 次调用，另以动作日志核对是否实际调用仓库工具。触发阈值为严格多于 75 题。
"""
    if trigger['triggered']:
        gr=prof(clean,'Q14-grounded')
        doc+=f"""\n同一 vLLM 服务内另跑 Qwen3-14B ON 先读仓组，只替换允许提前作答的那一句。先读仓组实际零仓库动作 {protocol['Q14-grounded']['zero_repo_actions']}/150，原始 ON 为 {protocol['Q14-ON']['zero_repo_actions']}/150。配对 AUROC 差 {e(clean,'Q14-grounded','Q14-ON')}。该结果衡量改变提示的整体效应，实际选读的文件和生成长度也可能随之改变。两份提示之间实际调用仓库工具的同题变化见 [grounding_transition.csv](grounding_transition.csv)。先读仓组有 {protocol['Q14-grounded']['single_call_with_repo_actions']} 题在同一调用中同时发出仓库操作和交卷。此时模型无法在下一次调用中利用工具结果。真正有后续请求可吸收仓库反馈的题目，原始 ON 为 {protocol['Q14-ON']['repo_tool_before_later_request']}/150，先读仓为 {protocol['Q14-grounded']['repo_tool_before_later_request']}/150。工具返回也可能是错误，具体文件名证据另外计数。每题动作数和工作区状态见 [swe_tools_by_item.csv](swe_tools_by_item.csv)。\n"""
    doc+='\n'+scoretable(clean,20,['CAT/'+a for a in armset]+['Uniform','gp-IRT'])+'\n![图 7，同一 Clean150 上的开关对照与读仓行为](fig7_thinking_mechanism_2x2.png)\n'
    hs=source('first100_h150')
    doc+='\n### 阶段二 first100 复核\n\n以固定 H150 的 85 道通过、15 道失败重新配对。另外保留来源实验原本配对的标签。两组关思考自评是独立采集轨迹。\n'+md(['阅卷轨迹','真值来源','通过率','口头概率 AUROC','含总生成量次序的 AUROC'],[
        [r['arm'],r['truth'],num(r['actual'],2),num(next(z['auc'] for z in hs if (z['arm'],z['truth'],z['score'])==(r['arm'],r['truth'],'p'))),num(r['auc'])] for r in hs if r['score']=='-b'])
    doc+=f"""
## 二、Terminal-Bench 2.0 · 62 个提交 × 89 题

历史 L0 的 89 次输出共 89 tokens，55 题输出 42%。新 L0 同上限 OFF 将上限单独调至 16,384。L1 在相同哈希的指令上启用 high thinking。L2 在同一系统提示下增加固定版本 Dockerfile 与构建时复制的初始文件快照，仅做一次无工具阅卷。每次请求只传公开材料，不执行镜像、测试或解题代码。

{md(head,rowlist(term,sequence(term)))}
Terminal 的二值标签复用阶段四公开 trial 定义，每个提交每题在有显式官方 reward 的 trial 中，按预定哈希顺序取一份。它与榜单多次运行均分存在口径差异。

89 个 Dockerfile 对应 {sum(aud['terminal_file_decisions'].values())} 条文件审计记录。其中文本内容入模 {aud['terminal_file_decisions']['copied text']} 条，目录树中仅列名称和大小 {aud['terminal_file_decisions']['inventory_only']} 条，排除测评材料 {aud['terminal_file_decisions']['excluded evaluation material']} 条，另有 {aud['terminal_file_decisions']['build context only']} 条仅属于构建上下文。顶层 solution、tests、task.toml 从输入根物理排除。镜像基础层、构建时生成的状态未实际展开。11 道敏感题仅提供环境清单和基础构建指令。此处的覆盖范围是可审计的初始环境投影。[逐文件审计](terminal_env_audit.csv)

L1、L2 的有效输出分别为 {prof(term,'L1')['valid']}、{prof(term,'L2')['valid']} 题。去除只保留清单的题目，以及限制为有复制文本的题目后的比较，见 [terminal_sensitivity.csv](terminal_sensitivity.csv)。共同有效子集按生成结果筛选，含有选择效应。{scoretable(term,9,['CAT/L0','CAT/L0-cap','CAT/L1','CAT/L2','Static/L2','Uniform','Category-Stratified','Prompt-Medoids','gp-IRT','Outcome-KRR'])}
## 三、BFCL V4 Multi-Turn · 109 个配置 × 800 题

{coverage_note}

四个官方类各 200 题。L0 与 L0-Think 使用逐字节相同的序列化首轮请求、初始 Schema 和系统消息。同上限 OFF 用于分离原 24 tokens 与思考开关的效应。L1 只增加出卷侧 t=0 状态。L2 再增加未来预设用户请求和按轮次解锁的函数 Schema。全卷三种题包在生成回答前均已完成 SHA 审计。首轮输入 484 个唯一包，加入状态后 688 个，完整脚本 800 个。初始 Schema 按官方 missed_function 移除后逐题核对。传入字段采用白名单，输入中没有顶层答案、参考路径或模型轨迹。[逐题消息 SHA](packet_hashes.csv) · [字段、状态字节和解锁次数](bfcl_fields_audit.csv)

{md(['条件','唯一输入 / 800','位于重复输入组的题','有效概率','有定义 / 109','AUROC [95% CI]'],[[NAMES.get(n,n),prof(bf,n)['unique_inputs'],prof(bf,n)['repeated_instances'],prof(bf,n)['valid'],a(bf,n)['defined'],ar(bf,n)] for n in ARMS[bf] if (bf,n,'all') in profiles])}
状态由固定版本官方模拟器的场景初始化构造，未调用被测工具。文件系统与旅行预订在 t=0 即可展开的长上下文按其实现加载。交易、车辆等只有调用工具才生成的扩展响应排除在 t=0 状态之外。长字符串或超大容器保留规模和确定性摘要，原始初始化与组装规模逐题留档。出卷侧的完整脚本可用于先验标定，超出了被测 Agent 在首次交互时的观察权限。全程沿用历史系统提示中的 “Use only the initial information”，这也可能限制 L2 对后续脚本的利用。

{md(['官方子集','L0','L0-Think','L1','L2','L2 有定义提交'],[[c]+[num(a(bf+'/'+c,n)['mean']) for n in ('L0','L0-Think','L1','L2')]+[a(bf+'/'+c,'L2')['defined']] for c in sorted({k[2] for k in profiles if k[0]==bf}-{'all'})])}
同一 L0 输入组内，只比较对某提交真实成败不同的两题，再按提交对一致率取平均。这一诊断排除了跨题面明显差异带来的排序信号。[同题面组内判别](bfcl_within_stem.csv)

共同题集的 L2 模型回执 {cover['received']} 份，其中按严格整数解析有效 {next(r['valid'] for r in source('bfcl_l2_matched_profiles') if r['arm']=='L2' and r['slice']=='all')} 份。在这些共同题目上，与 L1 的 AUROC 差为 {interval(source('bfcl_l2_matched_effect')[0],'delta')}。按题配对结果见 [同题 AUROC](bfcl_l2_matched_auc.csv) 和 [切片内差值](bfcl_l2_matched_effect.csv)。

主对照先固定 Domain 只改变阅卷消息。完整 L2 画像上的 Domain 扩展先用 L2+turns 加入实际总轮数，再用 L2+Domain 加入初始化状态字节规模。此步骤将消息变化与选题距离的变化分开。

{fullspec_scores}
{scoretable(bf,80,['CAT/L0','CAT/L0-Think','CAT/L1','CAT/L2','CAT/L2+Domain','Static/L2','Uniform','Category-Stratified','Prompt-Medoids','gp-IRT','gp-IRT grouped','Outcome-KRR'])}
按家族逐组留出的五折 gp-IRT 在 K=40、80、120 的 MAE 依次为 {', '.join(m(bf,'gp-IRT grouped',k,'mae') for k in KS[bf])} pp，原固定配置五折为 {', '.join(m(bf,'gp-IRT',k,'mae') for k in KS[bf])} pp。按基础家族合并 FC/Prompt、参数规模和已知衍生权重。官方没有公开训练谱系的配置按可核对的系列分组。该检验反映家族外推难度，同时改变了训练分布，不能将差额全归因于信息泄漏。[分组及折号](bfcl_family_folds.csv) · [公开模型卡元数据与版本](family_metadata.json) · [Hammer 模型卡](https://huggingface.co/MadeAgents/Hammer2.1-7b) · [ToolACE 模型卡](https://huggingface.co/Team-ACE/ToolACE-2-Llama-3.1-8B)

![图 8，Terminal 与 BFCL 的阅卷消融、整卷误差及排名](fig8_multibench_ablation.png)

## 四、统计口径、成本与复核

- 有效概率众数占比和 Shannon 熵按有效输出计算，熵的单位为 bits。完整画像计量包括每题的生成总量（含思考）与思考 tokens 的分布。数字解析与工程状态各自留痕。
- 单题按 `(-p, +completion_tokens)` 字典序从易到难排序，同键取中秩，再应用 logit。高分代表难。AUROC 用 `-b` 预测通过。没有正例或没有负例的提交在该切片无定义。另导出纯概率 AUROC，以区分概率和次级排序信号。
- 冻结 Domain 与难度距离各占 0.5。CAT 的公共题比例 0.75，斜率 0.5，多样性权重 0.5，ridge 0.25。Static 只把公共比例改为 1。SWE 同模型比较固定历史 Domain，另列仅用该阅卷人读取模块的可独立部署版本（ownDomain）。严格解析版保留足够有效锚点的预算。全部原有题序、标签和五折在运行前固定。
- 单题区间按提交 2,000 次重抽。题与提交双向不确定性用 1,000 次配对重抽。相同提交的不同配置可能相关，区间不代表全部未来模型。整卷指标按提交配对 Bootstrap 1,000 次，随机抽题方法共同抽题 1,000 次。区间保留共同抽题设计，秩指标每个 bootstrap 积分 32 个设计。检验为双侧中心化 bootstrap，Holm 校正在题池/预算/指标内进行。整卷误差和逐题区分度衡量不同性质。
- 正式每个配置每题取一份生成。Clean150 已用于阶段四，此次是同题复测。主张限于这些固定题集、固定提交及该次生成。本地三组按原始 ON、先读仓 ON、原始 OFF 顺序共用服务，执行顺序与缓存可能影响耗时。对于托管 API，历史 ON 与本轮 OFF 来自不同服务时刻。同一别名及上限下仍可能有服务端随机性或版本漂移。可见输出分散、推理 token 与读仓行为都是机制观测，不能直接证明模型在内部进行了哪一种推理。
- 新增托管调用按每百万输入缓存命中 ¥0.02、未命中 ¥1、输出 ¥4 折算，合计 **¥{total:.4f}**。本地 vLLM 服务（含启动、冒烟和释放）共 **{gpu:.3f} A100 卡时**。从首个已计时阅卷作业启动到最后一组结束的观测窗口为 {run_minutes:.1f} 分钟。成本表的 valid 沿用各运行的日志口径，统一解析后的有效率见画像表。原始 BFCL L2 中断时未落盘的拒绝请求次数无法重建，费用汇总只使用有回执的 usage，原始批次墙钟以最后保存的逐题回执为下界。各组墙钟与累计题时分列。部分组并行，墙钟不可直接相加。GPU 不折算成 API 货币费用。[成本明细](costs.csv) · [GPU 服务记录](gpu_services.csv)
- 文件保护清单共 {checks['protected_entries']:,} 项，作业前后差异 {checks['historical_differences']} 项。GPU 退出时及最终复核已记入 [checks.json](checks.json)。

[全部统计表](tables.md) · [机器可读汇总](summary.json) · [逐题画像](items.csv) · [逐提交 AUROC](agent_auc.csv) · [逐预算指标](metrics.csv) · [配对检验](paired.csv) · [统一解析与源码操作](swe_protocol.csv) · [输入、脚本与 SHA-256](source_inventory.csv) · [公开数据固定版本](upstream_versions.json)
"""
    def compare_summary(pool,arms):
        rs=[]
        for arm in arms:
            if (pool,'CAT/'+arm,KS[pool][0]) not in metrics:continue
            diffs=[float(metrics[pool,'CAT/'+arm,k]['mae'])-float(metrics[pool,'Uniform',k]['mae']) for k in KS[pool]]
            taus=[float(metrics[pool,'CAT/'+arm,k]['tau'])-float(metrics[pool,'Uniform',k]['tau']) for k in KS[pool]]
            rs.append([pool,NAMES.get(arm,arm),', '.join(map(str,KS[pool])),', '.join(f'{v:+.2f}' for v in diffs),', '.join(f'{v:+.3f}' for v in taus)])
        return rs
    route_table=md(['题库','CAT 阅卷条件','实做预算 K','MAE 差（pp）','τ-b 差'],compare_summary('Clean150',['DS-ON','Q14-ON','Q14-grounded'])+compare_summary('Terminal89',['L1','L2'])+compare_summary('BFCL800',['L0-Think','L1','L2','L2+Domain']))
    interpretation='''
## 四、逐题难度能否转化为少题估分收益

同一预算下，表中取该阅卷配置的 CAT 减 Uniform。误差差值为负表示绝对误差更小，排名差值为正表示排序更一致。原始随机抽样为 1,000 份设计的期望。完整显著性、Static、Medoids 及热启动的对应比较见配对表。
'''+route_table
    tie_rows=[]
    for pool in POOLS:
        for arm in sequence(pool):
            if (pool,arm,'all') not in profiles:continue
            raw=auc[pool,arm,'all','probability']; final=a(pool,arm); pp=prof(pool,arm)
            tie_rows.append([pool,NAMES.get(arm,arm),num(pp['output_tokens_mean'],1),pp['unique_probability'],num(raw['mean']),num(final['mean']),f"{float(final['mean'])-float(raw['mean']):+.3f}"])
    interpretation+='\n### 生成量作为同分排序键的实测贡献\n\n两列 AUROC 使用相同提交和同一批概率。只有难度坐标列在概率相同时使用包含思考在内的总生成量排序。\n'+md(['题库','阅卷配置','平均总生成 Token / 题','有效概率种数','仅概率 AUROC','难度坐标 AUROC','差'],tie_rows)
    doc=doc.replace('## 四、统计口径、成本与复核',interpretation+'\n## 五、统计口径、成本与复核')
    if cover['missing']:
        doc=doc.replace('主对照先固定 Domain', '该 '+str(cover['received'])+' 题局部试卷的全基线 MAE、RMSE、τ-b、ρ 和配对检验分别在 [局部试卷指标](bfcl_l2_matched_metrics.csv) 与 [局部配对结果](bfcl_l2_matched_paired.csv)。\n\n主对照先固定 Domain')
    (REPORT/'report.md').write_text(doc)
    summary=dict(version='4.5',pools={p:{'budget':KS[p]} for p in POOLS},
                 reader_profiles=source('profiles'),auc=source('auc'),scores=source('metrics'),
                 matched_auc=[r for r in pairs if r['group']=='all' and r['sample']=='all' and r['score']=='b'],qwen_trigger=trigger,
                 api_cost_yuan=total,gpu_hours=gpu,observed_run_minutes=run_minutes,bfcl_l2_coverage=cover,bfcl_l2_matched_effect=source('bfcl_l2_matched_effect'),checks=checks,files=['tables.md','metrics.csv','paired.csv','predictions.csv','auc_two_way_bootstrap.csv','packet_hashes.csv'])
    def typed(o):
        if isinstance(o,list):return [typed(x) for x in o]
        if isinstance(o,dict):return {k:typed(v) for k,v in o.items()}
        if isinstance(o,str):
            if o=='':return None
            if re.fullmatch(r'-?\d+',o):return int(o)
            if re.fullmatch(r'-?\d+\.\d+(?:e[+-]?\d+)?',o,re.I):return float(o)
        return o
    dump(REPORT/'summary.json',typed(summary))
if __name__=='__main__':run()
