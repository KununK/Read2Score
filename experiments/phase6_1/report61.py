"""Generate the Chinese primary report from completed, audited tables."""
from tables61 import *
from statistics import fmean,median
POOLS=['Clean150','Terminal89','GAIA165','TAU-Airline50','CORE45']
ALLR=['DS','Astra','Luna','Ensemble']
def get(rs,**kw):return [r for r in rs if all(r.get(k)==str(v) for k,v in kw.items())]
def one(rs,**kw):
    z=get(rs,**kw)
    assert len(z)==1,(len(z),kw)
    return z[0]
def avg(g,k):return fmean(float(t[k]) for t in g)
def rng(g,k,dec=1):
    a=[float(t[k]) for t in g if t.get(k,'')!='']
    return f'{min(a):.{dec}f}–{max(a):.{dec}f}' if a else '—'
def load():
    global met,auc,pauc,corr,bias,human,timing,profile,terms,tests,macro,small,switch,docs,output
    met=drop('cat_mechanism_ablation')
    auc=drop('family_auc');pauc=drop('family_auc_paired');corr=drop('cross_family_correlations')
    bias=drop('family_bias_audit');human=drop('family_gaia_human')
    timing=get(drop('cat_waves_wallclock_pareto'),readout='integral')
    profile=drop('openai_costs');terms=get(drop('macro_contributions'),grid='eight',weight='cell')
    tests=get(drop('macro_tests'),weight='cell');macro=get(drop('macro_means'),weight='cell')
    small=get(macro,grid='eight');switch=drop('reader_swap_effects')
    docs=[];output={}
def ma(g,r,m,o='mean'):
    return float(one(macro,grid=g,reader=r,method=m,readout=o)['mae'])
def pair(g,r,m,s,n,ro='mean'):
    return one(tests,grid=g,reader=r,method=m,ref_reader=s,ref_method=n,readout=ro)
def au(pool,r,group='all'):return one(auc,pool=pool,reader=r,group=group)
def start():
    docs.extend(['# Read2Score 阶段 6.1｜更强的阅卷人和更多轮自适应选题能带来多少收益？',
        '[完整统计表](tables.md) · [逐预算数据](cat_mechanism_ablation.csv) · [双向检验](cat_paired.csv) · [时间重放](cat_waves_wallclock_pareto.csv) · [用量](openai_costs.csv) · [摘要](summary.json) · [核验](checks.json)'])
    base=get(met,scope='primary',readout=K0)
    g=pair('openai5','Astra',STATIC,DS,STATIC)
    improvements=sum(float(au(p,'Astra')['estimate'])>float(au(p,'DS')['estimate']) for p in POOLS)
    docs.append(f"""**Q1　更换阅卷人。** Astra 的逐题 AUROC 在五池中有 {improvements} 池高于 DeepSeek。固定抽样算法后，20 档 Static 的 MAE 从 {ma('openai5',DS,STATIC):.2f} 变为 {ma('openai5','Astra',STATIC):.2f} pp，其中 {g['better']} 档降低，配对差 {interval(g)} pp，Holm p = {exact(g['holm_p'])}。难度排序和整卷估分需要分开评价。

**Q2　历史参数和在线选题。** 原八池 30 个预算格等权，gp-IRT 的 MAE 为 6.43 pp，历史 Fluid 为 4.77 pp。二者共享历史 2PL。对同一历史标尺改用逐题选样，误差约降 1.97 pp。若保留零历史难度，从 Static 改为逐题选样，误差反而增加 0.10 pp。性能取决于题目参数和选题策略的搭配。

**Q3　并行代价。** 原两波、解锁两波和四波的平均 MAE 分别为 6.10、6.20 和 6.14 pp。两种改动均未显示跨池显著改善。按完整计时系统重放，四波在 24 个同预算对照中有 15 个误差较低，但同时更快、更准的点为 0 个。若八路并行的首要目标是尽早完成评测，建议保留 Static。若更重视跨池平均 MAE 且目前没有历史数据，可保留 75/25 两波。""")
    docs.append('## 1　比较范围与输入审计')
    docs.append('八个既有题池复用阶段六的五折矩阵和 DeepSeek 画像。Public500 包含 Rest400 与 Controlled100 的题目，后二者分别提供未见题和受控系统视角。Clean150 是 Rest400 的子集，用于同协议换阅卷人，单列在主八池之外。系统在不同切片重现，不把重叠切片加成独立样本。')
    rows0=[]
    for p in ALL:
        a=get(base,dataset=p,reader=DS,method=STATIC)
        rows0.append([p,a[0]['agents'],a[0]['n'],'、'.join(r['k'] for r in a),' / '.join(r for r in ALLR if get(base,dataset=p,reader=r))])
    docs.append(tab('题池|系统|题数|K|零历史画像',rows0))
    docs.append('前六池为六领域主切片。DS 表示 DeepSeek-Flash，Clean150 用两步静态文件协议，其余沿用原版本。BFCL 固定 L2-cleanprompt + Domain。所有历史基线均在同一池、同一折的训练系统上拟合，种子 20261211。受控池只含 7 个系统。GAIA、Airline、CORE 沿用阶段六去重后与官方分数逐格核对的提交。Airline 继承 HAL 停止符的已知限制，27 个系统中有 15 个通用系统的分数可能是下界。')
    docs.append('### 七个正式批次')
    docs.append('通过官方 /v1/models 核对两个标识，用同一道简短算术题测试 Responses API。两者答对，Astra 和 Luna 的推理量分别为 0、12。对正式和冒烟输入统一启用 high，最多 32,768 个输出 Token，8 并发，不设温度，不挂工具。长度截断只允许一次 low、2,048 Token 追加收尾。用量取自 usage.output_tokens_details.reasoning_tokens，排序用包含推理量的总输出。')
    docs.append('七组各 3 题均在正式运行前通过输入白名单、概率整数及每题评分请求正推理量检查。SWE 另验至少一个有效文件与工作区干净。Astra 的 3 道 SWE 冒烟里有 2 道的定位调用报告零推理量，因此最初附加的逐调用门槛只通过 1/3。按本阶段逐题要求核验，三个评分调用分别为 23、508、1,168。保留了初始诊断与逐题结果，未更换冒烟题或重新抽样。')
    docs.append('SWE 严格调用阶段 5.1 的 tree 与隔离 checkout 实现，首轮 Issue 与文件树消息逐题对照旧 SHA-256。完整清单或目录摘要上限 24,000 字符，第二次最多 5 个文件，每个 12,000 字符，总计 48,000 字符。只提供初始提交的合法文件并核对 Git 状态。两个模型可选择不同的文件。Terminal 复核阶段五 89 个 L2 输入哈希。GAIA 只传题面与合法附件预览。Airline 只传规则、14 个工具定义和用户场景。CORE 只传指令、问题名、学科与语言。三个 HAL 池均按阶段六的字段白名单和逐题哈希复核，人工难度标签在建图后单独使用。')
    docs.append(tab('模型|题池|有效 / 总数|定位正推理|评分正推理|每次调用均有推理的题数|收尾次数|计量请求|未获用量|分钟|美元',[
        (r['reader'],r['pool'],r['valid']+'/'+r['n'],r.get('locator_reasoning_positive') or '—',r['final_reasoning_positive'],r['every_call_positive'],r['rescues'],r['receipts'],r['unmetered'],fmt(r['wall_min'],2),fmt(r['usd'],4)) for r in get(profile,stage='read')]))
    bad=get(drop('openai_reader_profiles'),valid=0)
    output['invalid_records']=[{k:r.get(k) for k in ['pool','item_id','reader','b']} for r in bad]
    if bad:docs.append('无效项共 '+str(len(bad))+' 条。Luna 的 django__django-15161 首轮成功，评分调用返回 HTTP 400 invalid_prompt。保留定位用量和失败状态，不改写输入，不填通过概率，难度记为 0。')
    bill={s:sum(float(r['usd']) for r in get(profile,stage=s)) for s in ['read','smoke','probe']}
    bill['total']=sum(bill.values());output['openai_usd']=bill
    docs.append(f"""正式请求按有回执的用量折算为 {bill['read']:.4f} 美元，加 21 道冒烟和 2 次短探测共 **{bill['total']:.4f} 美元**。根据 [OpenAI 标准价](https://developers.openai.com/api/docs/pricing) 与 [缓存规则](https://developers.openai.com/api/docs/guides/prompt-caching) 分别计普通输入、命中、30 分钟写入、12 小时写入及输出，每百万 Token 的美元单价为 Astra 8 / 0.4 / 10 / 20 / 40，Luna 0.1 / 0.01 / 0.125 / 0.25 / 0.5。缓存写入量从普通输入扣除。未返回 usage 的网络尝试共 {sum(int(r['unmetered']) for r in profile)} 次，未估算其金额，最终费用以账单为准。Astra 处理 SWE 时代理中断，恢复前已完成 44 题，两题已有定位回执。逐调用续跑后，Astra 的 SWE 建图历时 22.50 分钟，含最长 9.48 分钟的请求空档。直接用这段时间和 Luna 比推理速度会受网络状况影响。""")
def families():
    docs.extend(['## 2　阅卷人共识、同家族偏心与估分上限','[图 1 矢量版](fig_p61_five_families_and_ceiling.pdf) · [逐题画像](openai_reader_profiles.csv) · [共识矩阵](cross_family_correlations.csv) · [分组及检验细节](family_protocol.md)','![五类画像与同分匹配](fig_p61_five_families_and_ceiling.png)'])
    docs.append('四个模型家族为 OpenAI、DeepSeek、Qwen、GLM。第五类是集成画像。对有效题以负预测概率升序、同分时按总输出升序，完全相同者取中秩。令 h = (rank − 0.5) / 有效题数，b = logit(h)。无效题设 h = 0.5。SWE 对 DS Tree、qwen4-max 和 Astra 的 h 等权平均，其他四池对 DS 和 Astra 等权平均，最后再取 logit。SWE 历史 Qwen 采用不同读仓流程，单独解读。')
    def ai(p,r,g='all'):
        x=get(auc,pool=p,reader=r,group=g)
        return interval(x[0],'estimate',3,'lo95','hi95') if x else '—'
    docs.append(tab('池 / 系统|DS|Astra|Luna|集成',[(p+' / '+au(p,DS)['n_systems'],*[ai(p,r) for r in ALLR]) for p in POOLS]+[('Clean150 / 旗舰 25',*[ai('Clean150',r,'flagship') for r in ALLR])]))
    docs.append('AUROC 以通过为正类、负难度为得分，等价于以失败为正类并使用难度。每个有正负样本的系统等权。区间采用 4,000 次共同重抽系统与题目的百分位数。旗舰按 Public500 严格大于 70% 确定。各池主比较采用双侧中心化检验后做 Holm 校正。未校正区间排除零和校正后显著是两个不同的判断。')
    docs.append(tab('Clean150 参照画像|Astra 的 ρ|Luna 的 ρ|与集成的 ρ',[(x,*[fmt(one(corr,pool='Clean150',left=x,right=y)['spearman']) for y in ['Astra','Luna','Ensemble']]) for x in ['DS','DS-ON','qwen4-max','glm-5.4','Astra','Luna']]))
    key=one(pauc,pool='Clean150',group='all',left='Ensemble',right=DS)
    ast=one(pauc,pool='Clean150',group='all',left='Astra',right=DS)
    docs.append(f"Clean150 上，Astra 较 DS 增加 {interval(ast,'estimate',3,'lo95','hi95')}，池内 Holm p = {exact(ast['p_holm'])}。三模型集成较 DS 增加 {interval(key,'estimate',3,'lo95','hi95')}，池内 Holm p = {exact(key['p_holm'])}。Astra 的 150 题里有 72 题报 99%，即使去掉输出长度排序，AUROC 仍为 0.809。高位聚集的概率也可能带有相对排序信息。仅凭 AUROC 无法证明绝对概率校准。")
    docs.append('同家族比较中，Astra 在 Clean150 全组比 Luna 高 0.082，95% 区间 [0.023, 0.142]，池内 Holm p = 0.032。但 Static 五个预算的平均误差为 Astra 6.04 pp、Luna 4.50 pp、DS 7.24 pp、集成 4.23 pp。三套目录定位输入逐题相同，DS 与 Astra 最终读到的路径平均 Jaccard 为 0.590，第二轮路径顺序及文本均一致的只有 23/150。定位行为也是该协议下模型差异的一部分。[选文件对照](family_files.csv)')
    docs.append('DS 与 DS-ON 分别代表 DeepSeek 的静态文件版和 OpenHands 版。模型只能见到文件目录和自己选中的正文，SWE 画像间差异也包含选文件行为。Terminal 的 Astra 与 DS 逐题 AUROC 相差 +0.053，池内 Holm p = 0.102。集成相对 DS 增加 0.042，池内 Holm p = 0.029。仅用口头概率排序后，Astra 和 DS 分别为 0.752 和 0.697，结果不依赖输出长度破同分。[成对 AUROC](family_auc_paired.csv) 另列跨池校正，[去次级排序对照](family_secondary_key.csv) 可排查排序伪增益。')
    docs.append('### 同水平考生的家族交互')
    docs.append('偏心量定义为 OpenAI 与 DS 的 AUROC 差在 GPT 考生和 Claude 考生上的差中差，正值表示相对偏向 GPT。先在 Public500 得分上固定最近配对，再共同重抽题目与配对。6 个 GPT 对 23 个 Claude 无法为每人分配 5 个不复用的对照。主表用 1:1 全局最小总分差，平均绝对差 1.8 pp、最大 4.2 pp。两份 GPT 归类依赖提交目录名，另列只用明确模型名的 4 个系统、1:5 和仅用其余 350 题匹配的敏感性分析。')
    comp=get(bias,design='Matched 1:1',reference=DS)
    docs.append(tab('阅卷人|GPT AUROC|Claude AUROC|GPT 增量|Claude 增量|差中差 [区间]|Holm p|精确符号翻转 p',[(r['reader'],*[fmt(r[x]) for x in ['reader_gpt_auc','reader_claude_auc','gpt_gap','claude_gap']],interval(r,'estimate',3,'lo95','hi95'),exact(r['p_holm']),exact(r['sign_flip_p'])) for r in comp]))
    docs.append('相对 DS，Astra 在 GPT 考生上的增量比 Claude 多 0.045，区间跨零。具体效应方向应结合上表、匹配敏感性和样本量解释。')
    docs.append('配对只控制成绩，仍有工具编排、答题模型版本和提交时间上的混杂。只有六对系统，不能据未显著结果宣称偏心为零。[全部偏心检验](family_bias_audit.csv) · [具体配对](family_score_matches.csv)')
    docs.append('### GAIA 与人类标注')
    docs.append(tab('读题人|Level ρ，165 题|步数 ρ，164 题|L3 对 L1 AUROC，79 题',[(a,*[interval(one(human,reader=a,metric=t,reference=''),'estimate',3,'lo95','hi95') for t in ['rho_level','rho_steps','auc_L3_vs_L1']]) for a in ALLR]))
    docs.append('按等级分别有 53、86 和 26 题。一题人工步数给出范围，未转为单值。四种画像都与金标显著正对齐，但读题人间差值没有通过校正。Astra 的系统 AUROC 为 0.675，人工等级相关为 0.376，两个指标评价的目标不同。[金标原始检验](family_gaia_human.csv)')
    docs.append('### 同一评价流程下的整卷误差')
    docs.append('各池内部对 K 等权，表内为 MAE（pp）。完整区间、RMSE、Kendall τ-b 及 Spearman ρ 见[全表](tables.md)。所有方法沿用同一只读 Domain。Clean150 的共享模块信息沿用阶段 5.1 的历史 DeepSeek OpenHands 针对同题的访问记录。这是固定领域视图下替换难度的实验。若从零复建共享模块，还需要这份既有记录。')
    rows1=[]
    for p in POOLS:
        for r in ALLR:
            if get(met,dataset=p,reader=r):
                rows1.append((p,r,*[fmt(avg(get(met,dataset=p,reader=r,method=m,readout=K0),'mae'),2) for m in COLD]))
    docs.append(tab('题池|画像|Static|MoE|解锁|四波|零历史逐题',rows1))
    docs.append(tab('换为 Astra，五池 20 档|DS MAE|Astra MAE|集成 MAE|Astra 更低|Astra 减 DS [区间]|Holm p',[
      [METHOD[m],*[fmt(ma('openai5',r,m),2) for r in (DS,'Astra','Ensemble')],q['better']+'/20',interval(q),exact(q['holm_p'])] for m in COLD for q in [pair('openai5','Astra',m,DS,m)]]))
    e=pair('openai5','Ensemble',STATIC,DS,STATIC)
    docs.append(f'五池上，集成 Static 比 DS 的 MAE 低 {-float(e["delta"]):.2f} pp，20 档中有 {e["better"]} 档降低，差的区间为 [{fmt(e["lo"])}, {fmt(e["hi"])}]，Holm p = {exact(e["holm_p"])}。这些数据还没有确立成本更高的集成方案具有普遍优势。')
    docs.append(tab('画像与比较范围|Static MAE|MoE MAE|解锁减 MoE [区间]|四波减 MoE [区间]|四波 Holm p',[(r+' / '+str(b['budgets'])+' 档',fmt(ma(g,r,STATIC),2),fmt(ma(g,r,MOE),2),interval(pair(g,r,FREE,r,MOE)),interval(b),exact(b['holm_p'])) for g,read in [('openai5',[DS,'Astra','Ensemble']),('openai2',ALLR)] for r in read for b in [pair(g,r,BATCH,r,MOE)]]))
    docs.append('为区分选题变化与读出变化，固定每套画像产生的题集，交叉使用两套难度重新估计能力。对替换顺序取平均，得到两个可加的边际效应。正值表示换为 Astra 后误差增加。该分解解释本轮固定矩阵上的差异，不能外推为其他模型的因果效应。')
    docs.append(tab('Static|平均题集 Jaccard|选题效应 pp|读出效应 pp|总 MAE 变化 pp',[[p,fmt(avg(g,'jaccard')),*[fmt(avg(get(g,term=t),'delta')) for t in ['selection_effect','readout_effect','total']]] for p in POOLS for g in [get(switch,dataset=p,method=STATIC)]]))
    docs.append('Terminal 上的单题排序变好，Static 的 MAE 却增加 2.75 pp，其中约 2.52 pp 来自题集变化。逐题 AUROC 关心成败题的相对次序。抽样估分还要求选出的题目足以代表整卷，并且同一条能力曲线能解释选中题与整卷的难度差。[四格交叉估分](reader_swaps.csv) · [效应与重叠率](reader_swap_effects.csv)')
    output.update(bias=comp,auroc=[r for r in auc if r['reader'] in ALLR and r['group'] in ('all','flagship')],gaia=get(human,reference=''),reader_comparisons=[pair('openai5','Astra',m,DS,m) for m in COLD])
def mechanism():
    docs.extend(['## 3　拆开历史校准与逐题 CAT','[图 2 矢量版](fig_p61_cat_anatomy_and_waves.pdf) · [实现和单元测试](cat_protocol.md) · [交叉分解](macro_contributions.csv)','![CAT 误差与并行波数](fig_p61_cat_anatomy_and_waves.png)'])
    docs.append('全部零历史方法固定 0.5 Domain + 0.5 读题难度，使用原版确定性 BUILD 和簇内 medoid 更新，不增加全局交换搜索。1PL 概率为 σ(θ − 0.5b)，岭系数 0.25。Static 只选一次。MoE 先选向上取整的 75% 公共核心，再按领域上限补题。Unlocked 改为向上取整的 50% 并解除上限。四波第一批取 max(1, round(K/4))，半整数按 Python 就近取偶，其余三批均分，余数从前往后分配。每波开始前用累计结果更新能力，波内按 4p(1−p) 加 0.5 倍距已选集的最小距离贪心补题，批内不读取正选题的作答。')
    docs.append('两种逐题 CAT 都直接调用 [AllenAI Fluid 引擎](https://github.com/allenai/fluid-benchmarking/tree/d704b147489dc6b80051b1646561979cf7468f0a)。选题从 θ=0 开始，按 a²p(1−p) 取未测最大值。零历史使用 a=1，阈值 0.5b，先验标准差 2。改写成 a=0.5 和阈值 b 时，θ、标准差和求解区间都要乘二，单元测试逐步对照了 MAP 概率和题号。历史 Fluid 使用折内学习的 a 与截距 d，阈值 d/a，沿用阶段六标准差 1、边界 ±4。另运行标准差 2、边界 ±30 的匹配版，避免把先验改变算作历史信息收益。')
    docs.append('### 各池的平均误差')
    methods=[GP,STATIC,MOE,FREE,BATCH,ZERO,ONLINE]
    def grid(p,m):
        arm=HI if m in [GP,ONLINE] else DS
        if p=='八池 30 格':return fmt(ma('eight',arm,m),2)
        if p=='六池 23 格':return fmt(ma('six',arm,m),2)
        return fmt(avg(get(met,dataset=p,reader=arm,method=m,readout=K0),'mae'),2)
    docs.append(tab('题池|gp-IRT|Static|MoE|解锁|四波|零历史逐题|历史逐题',[[p,*[grid(p,m) for m in methods]] for p in ALL+['六池 23 格','八池 30 格']]))
    docs.append('### 三种问题对应三组不同的差值')
    docs.append('以下正数表示减少了多少 MAE，单位均为 pp。每条路径可以独立加总。不同路径有共同的端点和交互，不宜把它们合成一条贡献百分比。')
    keys=['gp_total','gp_remove_shrink','gp_drop_replacement','gp_to_online_fixed2pl','zero_to_warm','hist_intercept','hist_discrimination','hist_parameters_same_ridge','warm_prior','pure_online','ds_online_hist','ds_route_shapley','ds_history_shapley','gp_route_shapley','gp_history_shapley']
    docs.append(tab('改变|MAE 减少 [95% CI]|Holm p',[(labels[t],interval(v),exact(v['holm_p'])) for t in keys for v in [one(terms,term=t)]]))
    docs.append('**从 gp-IRT 到历史 Fluid。** 不能把两者的 1.66 pp 差距直接归给历史参数，两边的参数完全相同。去掉簇加权收缩后 MAE 增加 0.034 pp，再去掉已测回填增加 0.261 pp。历史参数保持不变，换在线选题后减少 1.951 pp。进一步统一到宽边界和相同求根精度，选题净收益为 1.967 pp，原版 ±4 截断抵消约 0.016 pp。[边界对照](boundary_sensitivity.csv)')
    docs.append('**固定逐题策略。** 从零历史逐题到同先验历史逐题，平均 MAE 从 6.515 降为 4.362 pp。先替换为历史截距，降低 1.112 pp，再加入历史区分度，降低 1.041 pp。两项合计的校正检验显著，分开检验均未达到 0.05。再换阶段六的先验与边界，误差回升 0.412 pp，得到 4.774 pp。区分度同时改变信息量和读出，拆解顺序会影响数值。')
    docs.append('**参数和选题完全交叉。** 用同一先验，在 DS 静态题和逐题在线之间切换，同时切换读题和历史 2PL。固定读题参数，逐题使 MAE 增加 0.097 pp。固定历史参数，逐题使 MAE 降低 1.490 pp。对两种改变顺序取等权平均，在线选题贡献 0.697 pp，历史参数贡献 1.359 pp。将静态起点换成需要历史矩阵的 gp 题集，这两项分别为 1.323 和 1.492 pp。起点变化说明这类贡献量依赖对照。')
    docs.append('### 解除领域上限、减少公共题与增加波次')
    docs.append(tab('单步改动|MAE 减少 [95% CI]|Holm p',[(labels[t],interval(v),exact(v['holm_p'])) for t in ['quota_release','core_75_to_50','core_50_to_25','extra_waves','batch_total','unlock_total'] for v in [one(terms,term=t)]]))
    docs.append('解锁两波在八池 30 档中有 13 档的 MAE 低于原两波，四波有 14 档。保持首批约 25% 一致，把余下 75% 拆为三波可少 0.272 pp，区间跨零。平均收益尚不足以抵消减少公共题的损失。Controlled100 只有七个系统，其优势不能直接推广至新基准。')
    docs.append('旧的 Public500、Rest400 和 Controlled100 各有 7、5、2 道无效画像。官方逐题引擎允许从全卷抽题，它们在 θ=0 时的信息量最大，三个池第一题均选到中位填充项。屏蔽这些题后，Public500 变化 −0.13 至 +0.08 pp，Controlled100 在 K=10 从 6.38 降到 3.63 pp。因此需谨慎解读小池逐题表现。这项敏感性检查未改变主表。[逐格有效题限制](invalid_sensitivity.csv)')
    docs.append('### 已测真值回填的代数核验')
    og=drop('observed_identity')
    docs.append('1PL 的 MAP 一阶条件给出 ∑已测 (Y − p) = 0.25θ。因此回填对整卷估分的改变量**恰为 0.25θ/N**。对同一题池和画像，两种估分都是 θ 的严格增函数，理论排名相同。用未回填估分独立反解 θ 后重算，'+str(sum(int(x['systems']) for x in og))+' 个系统与预算组合中，最大绝对残差为 '+format(max(float(x['max_identity_residual']) for x in og),'.2e')+'。主表保留原始浮点计算，12 位小数处共有 '+str(sum(int(x['rank_pairs_differ_after_rounding']) for x in og))+' 次成对并列状态差异。2PL 得分方程含区分度权重，不能套用同一个恒等式。')
    docs.append(tab('八池方法|原 MAE|回填 MAE|回填更低|回填减原值 [区间]|Holm p',[(METHOD[m],fmt(ma('eight',r,m)),fmt(ma('eight',r,m,K1)),v['better']+'/30',interval(v),exact(v['holm_p'])) for m in [*COLD,ONLINE] for r in [HI if m==ONLINE else DS] for v in [pair('eight',r,m,r,m,K1)]]))
    docs.append('历史 Fluid 的回填在 28/30 个预算格降低误差，平均减少 0.237 pp。零历史五种方式的点估计均略有上升。误差离散程度使用同池系统有符号误差的总体标准差，偏差与标准差的逐格变化及区间见[配对长表](cat_paired.csv)和[恒等式复核](observed_identity.csv)。')
    output.update(eight_budget_effects=terms,means=small,primary_tests=get(tests,grid='eight'))
def life():
    docs.extend(['## 4　8 个 worker 下的可用性','[单系统明细](timing_systems.csv) · [配对检验](timing_comparisons.csv) · [计时来源与假设](timing_protocol.md) · [Terminal 账单](timing_terminal_usd.csv)'])
    docs.append('在每波内按冻结题序放到最早空闲的 worker。波次之间严格等待本波最慢任务完成，并加入单线程 CPU 路由实测五次中位时间。逐题算法需按顺序完成 K 波，评测一个系统时不能同时做下一题。重放的服务时间来自真实档案。Controlled100 计解题加评分，Terminal 计端到端，BFCL 计模型延迟，HAL 计首尾计费叶子请求的跨度。跨池分钟数不作简单平均。离线训练、下载、固定锚点构造时间未计入。动态 CPU 计时见 route_ms。')
    docs.append('下表仅用计时完整的相同系统比较 MAE 与时间。前沿将同一题池的全部预算合并比较，同时最小化两项。固定参考是 DS 画像，含历史方法与全卷。每种方法可有多个预算点上榜。屏障占比用完全相同的选题和相同入队顺序取消等待，保留八个 worker，仅作反事实诊断。')
    rows2=[];by=[]
    for m in [STATIC,MOE,FREE,BATCH,ZERO,GP,ONLINE]:
        arm=HI if m in (GP,ONLINE) else DS
        a=get(timing,reader=arm,method=m)
        assert len(a)==24
        cold=sum(int(q['pareto_cold']) for q in a) if arm==DS else '—'
        slower=sum(float(q['speedup'])<1 for q in a)
        b=median(float(q['barrier_share_pct']) for q in a)
        cpu=median(float(q['route_ms']) for q in a)
        rows2.append((METHOD[m],sum(int(q['pareto']) for q in a),cold,slower,fmt(b,1),fmt(cpu,2)))
        by.append(dict(method=m,frontier=rows2[-1][1],cold_frontier=cold,slower_than_full=slower,median_barrier_pct=b,median_route_ms=cpu))
    docs.append(tab('方法|前沿点 / 24|仅冷启动前沿|慢于全卷|屏障占比中位 %|路由 ms 中位',rows2))
    docs.append('同预算对原 MoE 做比较，解锁两波在 11 档更准、8 档更快，4 档两者兼得。四波在 15 档更准，2 档更快，0 档两者兼得。两种逐题策略各有 11/24 档慢于并行全卷。与毫秒级路由相比，串行等待的影响更大。')
    docs.append('### 首个新系统能否回本')
    docs.append('首测净节省比例为 1 − (一次建图 + 抽测) / 全卷，按整池完整系统均值计算。采用正式批次，含冒烟的敏感性另列。集成按串行累加已有画像的建图时间。没有完整逐题美元或时间证据的地方保留空值。Clean150 在阶段 5.2 归档中没有完整计时提交，不能把 Controlled100 的硬件数据移用到这些公开提交。')
    costs_out=[]
    for p in ['Terminal89','GAIA165','TAU-Airline50','CORE45']:
        for r in ['Astra','Luna']:
            for m in [STATIC,MOE,BATCH]:
                g=get(timing,pool=p,reader=r,method=m)
                if not g:continue
                q=g[0]
                costs_out.append((p,r,METHOD[m],q['agents']+'/'+q['cost_agents'],fmt(q['off_8w_min'],1),fmt(q['off_cost'],2),rng(g,'m1_net_time_saved_pct'),rng(g,'m1_net_cost_saved_pct')))
    docs.append(tab('池|读题人|方法|时间 / 费用系统|全卷分钟|全卷美元|净省时 % 范围|净省费 % 范围',costs_out))
    docs.append('Terminal 额外核验了 701 份同版本试次的 SHA-256，仅 5 个系统有完整逐题美元费用。时间取 59 个完整系统，金额仅取这 5 个。三套 HAL 只有 36/119 个系统同时满足时间和费用门槛，GAIA 与 Airline 的合格系统全部为 Claude。比例只适用于这些样本。不同模型计价时间和工具计费范围并不相同。')
    output['pareto']=by
    output['first_system']=[dict(pool=r[0],reader=r[1],method=r[2],timed_and_cost_cohort_sizes=r[3],time_saved_pct=r[-2],usd_saved_pct=r[-1]) for r in costs_out]
def inference():
    docs.append('## 5　统计、复算与审计边界')
    docs.append('主比较使用八池 30 个预算格等权。换读题人限定相同题目与系统，Astra 五池 20 档，Luna 两池 9 档。另列六个主池 23 档和先在池内平均、再对池等权的汇总。平均每格的指标，不合并不同基准的得分排名。MAE、RMSE、偏差和误差标准差均以百分点表示。')
    outside=sum(1 for r in met for t in METS[:4] if r[t] and not float(r[t+'_lo'])<=float(r[t])<=float(r[t+'_hi']))
    docs.append(f'逐格主指标与成对检验各用 1,000 次两轴重抽。每次共同有放回重抽系统和题目，在选题及折外估分保持不变时重算参考得分。宏平均中 Public500 与 Rest400 共用系统抽样，重叠题按 first100、Clean150、其余 250 题三个互斥层同步抽样。Controlled100 与 Public500 共用 first100 的题目重抽。其他基准分别采样。模型训练、画像生成及选样不在 Bootstrap 内重跑。因此区间反映固定预测面对参照卷与系统构成变化的敏感性，不覆盖重新训练和 API 采样的不确定性。重抽参考得分也会增加噪声，主四项指标有 {outside} 个百分位区间未含点估计。另附固定题集的[仅系统重抽](agent_only_tests.csv)及[分解](agent_only_contributions.csv)。')
    docs.append('区间取 2.5% 与 97.5% 分位，双侧 p 为居中 Bootstrap 与原差绝对值比较，分子分母各加 1。相关性遇到常数样本时排除该次，原始表列出有效次数。Holm 按池、K、指标和比较类型分组，宏平均另按汇总范围与权重分组。分解的 28 项每个范围为一组。单题和人类指标另作 4,000 次重抽，家族偏心按配对块重抽，六对另作精确符号翻转。显著性门槛 0.05，只在列明的检验族中解释。')
    docs.append('### 复现与可核查文件')
    docs.append('脚本在 [experiments/phase6_1](../../../Read2Score/experiments/phase6_1/)。输入沿用只读存档。正式回执路径以 outputs/p61-read- 开头，逐波抽题计划在 outputs/p61-cat。每个池的题序、折号和坐标矩阵在 data/phase6_1/cat。所有指令从 Read2Score 根目录执行，离线复算使用 experiments/math500_control/.venv/bin/python -B。')
    docs.append('1. 用 family_profiles.py 和 family_analysis.py 固定画像并核验 AUROC。离线操作不需要凭据，切勿为了重画图重新计费。\n2. cat_run.py DS History 后接 cat_run.py Astra Luna Ensemble，随后运行 cat_factorial.py、cat_bound.py、cat_mask.py 和 cat_tests.py --final。重测 CPU 开销预期会有微小波动。\n3. 运行 contrast61.py final、macro61.py、observed61.py、swap61.py，再运行 timing_replay.py 和 timing_validate.py。\n4. 运行 family_overlap.py、family_figure.py、family_notes.py、waves61.py、tables61.py、report61.py 及 audit61.py。历史核验仅对比开跑前的只读清单，请保留初始清单。')
    docs.append('47,008 次未测题标签翻转均未改变选择与预测。完成 8,410 次同尺度 MAP 复核、62,384 次零历史读出重算，以及阶段六已有 120 个条件的四项指标复算。逐题费用、逐波队列和 701 个 Harbor 试次哈希也已复核。最终状态以 [checks.json](checks.json) 与 [计时核验](timing_checks.json) 为准。凭据文件只在本地使用，扫描排除该文件。')
    checks=json.loads((DATA/'test_results.json').read_text())
    output.update(phase='6.1',datasets=ALL,metric_rows=len(met),paired_rows=len(drop('cat_paired')),cells=dict(eight=30,six=23,astra=20,luna=9),
                  seed=SEED,interval_reference='fixed OOF predictions, resampled systems and items',bootstrap=dict(cat=1000,auc=4000),
                  sensitivity=dict(percentile_outside=outside),receipt_costs=profile,cat_checks=checks['totals'],final_check='checks.json')
def write_report():
    load();start();families();mechanism();life();inference()
    def typed(x):
        if isinstance(x,dict):return {k:typed(v) for k,v in x.items()}
        if isinstance(x,list):return [typed(v) for v in x]
        if x=='':return None
        if isinstance(x,str):
            try:return int(x)
            except ValueError:
                try:return float(x)
                except ValueError:return x
        return x
    (R/'summary.json').write_text(json.dumps(typed(output),ensure_ascii=False,allow_nan=False,indent=2))
    (R/'report.md').write_text('\n\n'.join(docs)+'\n')
if __name__=='__main__':write_report()
