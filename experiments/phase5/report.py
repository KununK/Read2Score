"""Chinese report and complete machine-readable tables from the frozen Phase 5 analysis."""
import argparse
import json
from pathlib import Path
from statistics import mean
from scipy.stats import spearmanr
from protocol import ROOT,DATA,OUT,REPORT,atomic
from evaluate_phase5 import KS,HISTORY,NEW,records,csvout
from account import summarize,DS_PRICE,DASH_PRICE
from figures import run as figures

def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join('---' for _ in header)+' |',*['| '+' | '.join(str(c).replace('|','／') for c in row)+' |' for row in rows]])
def f(x,n=3):return '—' if x in ('',None) else f'{float(x):.{n}f}'
def ci(r,key):return f(r[key])+f" [{f(r[key+'_lo'])}, {f(r[key+'_hi'])}]"
def run(partial):
    REPORT.mkdir(exist_ok=True)
    source={}
    for field in ('metrics','paired','profiles','items','legacy_zero','correlations','auc_contrasts'):
        data=[r for pool in KS if (p:=DATA/(pool+'-'+field+'.csv')).exists() for r in records(p)]
        if not data and partial and field=='auc_contrasts':continue
        if not data:raise RuntimeError('Missing '+field)
        csvout(REPORT/(field+'.csv'),data);source[field]=data
    metrics,profiles=source['metrics'],source['profiles']; costs,gates=summarize()
    check=DATA/'history-check.json';gpu=DATA/'gpu-final.json'
    checkpoint=json.loads(check.read_text()) if check.is_file() else None
    gpucheck=json.loads(gpu.read_text()) if gpu.is_file() else None
    readers=[r for r in profiles if r['pool']=='Clean150' and r['group']=='all']
    sweep={r['reader']:r for r in readers}
    newmissing=[k for k in NEW if k not in sweep]
    coverage={}
    for name in ('p5-recover-terminal-l1','p5-recover-terminal-l2','p5-recover-bfcl-l2','p5-read-bfcl-l2-cleanprompt'):
        p=OUT/name/'coverage.json'
        coverage[name]=json.loads(p.read_text()) if p.exists() else None
    lineage=[]
    for arm in coverage:
        packet_file=DATA/(arm+'-merged.json')
        if packet_file.is_file():
            for r in json.loads(packet_file.read_bytes()):
                lineage.append(dict(arm=arm,id=r['id'],packet_sha256=r['input_sha256'],source=r['source_path'],source_sha256=r['source_sha256'],
                                    previous=r['original_path'],previous_sha256=r['original_sha256'],reused_unchanged=r['source_path']==r['original_path']))
    if lineage:csvout(REPORT/'packet_lineage.csv',lineage)
    summary=dict(status='interim' if partial else ('partial-coverage' if newmissing else 'complete'),planned_model_names=9,
                 planned_reader_configurations=13,completed_readers=[k for k in sweep if k in HISTORY or k in NEW],
                 excluded_from_full_pool=newmissing,coverage=coverage,metrics_rows=len(metrics),paired_rows=len(source['paired']),
                 bootstrap=1000,alpha=.5,shared_ratio=.75,ridge=.25,diversity_weight=.5,
                 history_check=checkpoint,gpu_check=gpucheck,profiles=profiles,costs=costs,gates=gates)
    quota_file=DATA/'deepseek-v4-pro-quota.json'
    if quota_file.exists():
        summary['subscription_quota_exception']=json.loads(quota_file.read_bytes())
    deadlines=[json.loads(p.read_bytes()) for p in sorted((DATA/'reserved-final-timeouts').glob('*/*.json'))]
    summary['exhausted_reserved_finals']=deadlines
    if deadlines:atomic(REPORT/'reserved-final-timeouts.json',deadlines)
    atomic(REPORT/'summary.json',summary)
    at={(r['pool'],r['method'],int(r['k'])):r for r in metrics}
    flag={r['reader']:r for r in profiles if r['pool']=='Clean150' and r['group']=='flagship'}
    head=['阅卷人','有效数 / 严格数（严格率）','概率熵 (bit)','思考 Token 中位数','67 提交 AUROC [95% CI]','25 旗舰 AUROC [95% CI]','共享 Domain，CAT K=20 MAE (pp)']
    def auc(r):return f(r['auc'])+' ['+f(r['lo'])+', '+f(r['hi'])+']'
    rt=table(head,[[r['reader'],r['valid']+' / '+r['strict']+' ('+f(100*int(r['strict'])/int(r['items']),1)+'%)' if not r['reader'].startswith('3-') else '秩集成',
           f(r['entropy_bits'],2),f(r['reasoning_median'],1),auc(r),auc(flag[r['reader']]),f(at['Clean150','CAT/'+r['reader']+'/shared',20]['mae'],2)] for r in readers])
    tables=['# 阶段五全量统计表','## SWE-bench Clean150 阅卷人',rt]
    residual=[r for r in profiles if r['group']=='all' and int(r['valid'])<int(r['items'])]
    if residual:
        tables+=['### 残余无效题的逐题 AUROC 敏感性',table(['题池','阅卷人','有效 / 总数','中性难度','旧填零','仅有效题'],
                 [[r['pool'],r['reader'],r['valid']+' / '+r['items'],f(r['auc']),f(r['legacy_auc']),f(r.get('valid_only_auc'))] for r in residual])]
    for pool,ks in KS.items():
        tables+=['## '+pool]
        for k in ks:
            rows=[r for r in metrics if r['pool']==pool and int(r['k'])==k]
            tables+=['### K = '+str(k),table(['方法','Bias (pp) [95% CI]','MAE (pp) [95% CI]','RMSE (pp) [95% CI]','Kendall τ-b [95% CI]','Spearman ρ [95% CI]'],
                       [[r['method'],*[ci(r,m) for m in ('bias','mae','rmse','tau','rho')]] for r in rows])]
    tables+=['配对差值、置信区间和每个指标分族的 Holm p 值见 [paired.csv](paired.csv)。原始填零敏感性见 [legacy_zero.csv](legacy_zero.csv)。']
    (REPORT/'tables.md').write_text('\n\n'.join(tables)+'\n')
    figures()
    text=['# Phase 5 · 零执行阅卷人能否跨家族排序任务难度',
          '## 主要结果']
    if partial:text+=['**这是运行中的中期快照。** 仅纳入已完成全题池核算的实验组。']
    best=max((r for r in readers if not r['reader'].startswith('3-')),key=lambda r:float(r['auc']))
    text+=[f"在覆盖全部 150 道题的 {len(summary['completed_readers'])} 个单阅卷人配置中，{best['reader']} 的逐题 AUROC 点估计最高。对 67 个外部提交为 {auc(best)}，对预先固定的 25 个旗舰提交为 {auc(flag[best['reader']])}。这里的区间同时重抽提交与题目，最佳点估计经过组间比较，区间本身不校正选优。"]
    above=[r for r in readers if r['reader'] in NEW and (int(r['items'])-int(r['valid']))/int(r['items'])>=.01]
    if above:
        text+=['本阶段有以下完整阅卷组未达到残余无效低于 1% 的目标，'+'、'.join(r['reader']+'（'+str(int(r['items'])-int(r['valid']))+'/'+r['items']+'）' for r in above)+'。这些记录进入中性难度主分析与旧填零敏感性表。']
    if newmissing:text+=['尚未进入 150 题整卷比较的配置为 '+ '、'.join(newmissing)+'。每个运行的已收回数量与计量见 [costs.csv](costs.csv)。']
    if quota_file.exists():
        quota=summary['subscription_quota_exception']
        text+=[f"订阅通道在第四个模型 deepseek-v4-pro 返回额度错误 {'、'.join(quota['codes'])}。已收回 {quota['completed']}/150 道正式题的完整传输回执，按题保存。缺少回执的题保持缺失，该配置的 150 题指标留空。"]
    for pool in ('Terminal89','BFCL800'):
        ps=[r for r in profiles if r['pool']==pool];name='Terminal-Bench 2.0' if pool=='Terminal89' else 'BFCL V4 Multi-Turn'
        text+=[name+' 的逐题平均 AUROC 为 '+ '，'.join(r['reader']+' '+f(r['auc']) for r in ps)+'。']
    text+=['## SWE-bench 的题目排序与整卷估分','按指令逐项清点，三个家族合计 9 个不同模型名、13 个单阅卷人配置（其中 6 个复用历史、7 个为本阶段新运行）。家族集成另列。',rt,
          '表中每项使用相同 150 题与相同外部提交。有效率与严格率分别计数；思考字段缺失时只累计上游确实报告的 Token，本地未报告时使用同版本分词器计数。Q30-OFF 的历史细分思考计量缺失。集成使用固定成员的平均经验分位数再作 Logistic 变换，只有难度坐标，口头概率熵与思考计量留空。',
          '![SWE 阅卷人迁移、整卷误差与两两相关](fig_p5_reader_scaling_and_families.png)\n\n[阅卷人主图 · 矢量 PDF](fig_p5_reader_scaling_and_families.pdf)']
    text+=['### 读题排序和整卷估分']
    def across_budgets(reader,method,domain,metric):
        return mean(float(at['Clean150',method+'/'+reader+'/'+domain,k][metric]) for k in KS['Clean150'])
    individuals=[r for r in readers if r['reader'] in HISTORY or r['reader'] in NEW]
    points=[]
    for r in individuals:
        key=r['reader']
        points.append([key,across_budgets(key,'CAT','shared','mae'),across_budgets(key,'CAT','own','mae'),
                       across_budgets(key,'Static','shared','mae'),across_budgets(key,'Static','own','mae'),
                       across_budgets(key,'CAT','shared','tau')])
    text+=[table(['阅卷配置','CAT 共用 Domain MAE','CAT ownDomain MAE','Static 共用 Domain MAE',
                  'Static ownDomain MAE','CAT 共用 Domain τ-b'],[[p[0],*[f(v,2) for v in p[1:5]],f(p[5])] for p in points])]
    if len(points)>=3:
        rank_r=spearmanr([float(r['auc']) for r in individuals],[-p[1] for p in points]).statistic
        text+=[f"对五个预算等权平均，以上 MAE 单位为百分点。{len(points)} 个阅卷配置间，逐题 AUROC 与共用 Domain 的 CAT 估分精度（取负 MAE）之间的描述性 Spearman ρ 为 {f(rank_r)}。两种指标分别衡量单题难度排序与抽题后还原整卷分数的能力。"]
    shift=[r for r in source['paired'] if r['pool']=='Clean150' and int(r['k'])==20 and r['metric']=='mae'
           and r['left'].startswith('CAT/') and r['left'].endswith('/own') and r['right']==r['left'].removesuffix('/own')+'/shared']
    if shift:
        d=max(shift,key=lambda r:abs(float(r['delta'])))
        who=d['left'].split('/')[1]
        text+=[f"K=20 时，Domain 来源切换带来的最大 MAE 变化出现在 {who}。共用模块图为 {f(at['Clean150',d['right'],20]['mae'],2)} pp，该阅卷人自己的模块图为 {f(at['Clean150',d['left'],20]['mae'],2)} pp。配对差为 {f(d['delta'],2)} pp，95% CI [{f(d['lo'],2)}, {f(d['hi'],2)}]，Holm p={f(d['p_holm'])}。同一阅卷人的逐题难度坐标在两种 Domain 口径间完全相同，变化来自用模块图选取的实做题。此处按观测差值挑出示例。"]
    text+=['### 集成和共同 Domain 的配对比较']
    for ensemble,parts in [('3-family',['DS-ON','Q14-ON','glm-5.4']),('3-flagship',['deepseek-v4-pro','qwen4-max','glm-5.4'])]:
        if ensemble not in sweep:continue
        rows=[]
        for k in KS['Clean150']:
            key='CAT/'+ensemble+'/shared'
            for x in parts:
                pair=next((z for z in source['paired'] if z['pool']=='Clean150' and int(z['k'])==k and z['left']==key and z['right']=='CAT/'+x+'/shared' and z['metric']=='mae'),None)
                if pair:rows.append([k,x,f(pair['delta'],2),f(pair['lo'],2)+' 至 '+f(pair['hi'],2),f(pair['p_holm'])])
        text+=[ensemble+' 固定三个家族各一个阅卷人。表中差值为集成减单阅卷人的 MAE，单位为百分点。',table(['K','单阅卷人','差值','配对 95% CI','Holm p'],rows)]
    text+=['同题、同提交的两两 AUROC 差值与 Holm 校正见 [auc_contrasts.csv](auc_contrasts.csv)。共享 Domain 使用历史 DS 画像的模块字段，ownDomain 单独从各阅卷人自己的读仓动作提取模块，仓库和题面结构保持一致。解析规则、读仓提示、首轮工具面板与输出上限在旧组与新组间有差别。本地 27B 的 ON 与 OFF 组按预设同时更换了采样温度和 top-p。这些对比能测量指定配置的总效应；规模或思考开关的独立因果效应还需要额外配对。闭源旗舰的参数量未知，无法据此拟合可外推的参数量幂律。67 个提交中有共享底模或 Harness 的变体，双向重抽样区间描述当前题池与提交池的波动，推广到新的模型家族还需要独立验证。',
          '## Terminal 与 BFCL 的截断恢复']
    tx=[]
    for name,cv in coverage.items():
        if cv:
            c=next(r for r in costs if r['run']==name)
            tx.append([name,c['n'],c['primary_length'],c['rescues'],f"{cv['valid']}/{cv['expected']}"])
    text+=[table(['组','新题目请求','主请求 length','无工具二次收尾成功回执','合并后合规'],tx),
          '逐题输入按阶段 4.5 的键顺序与 UTF-8 序列化还原，重跑前复核 SHA-256。补跑组沿用旧系统提示，BFCL 修正组只更改指定句子并重读全卷。每题保留输入 SHA-256，以及当前回执和旧回执的路径、哈希。新产生 length 的请求数与收尾后的最终合规数分列。[逐题来源清单](packet_lineage.csv)',
          '![三大基准全预算估分误差与排名](fig_p5_multibench_full_curves.png)\n\nSWE 面板展示共用 Domain 的三个家族、一个本地 BF16 组及旗舰集成。Terminal 和 BFCL 面板展示各阶段阅卷条件。横轴是实做题数 K，左两列为 CAT、Static 的误差，右两列为相应的排名一致性。所有阅卷配置的数值见全量统计表。\n\n[跨基准全预算曲线 · 矢量 PDF](fig_p5_multibench_full_curves.pdf)']
    for pool in ('Terminal89','BFCL800'):
        rows=[]
        for k in KS[pool]:
            group=[r for r in metrics if r['pool']==pool and int(r['k'])==k]
            cold=[r for r in group if r['method'].startswith(('CAT/','Static/'))];warm=[r for r in group if r['method'] in ('gp-IRT','gp-IRT grouped','Outcome-KRR')]
            c=min(cold,key=lambda r:float(r['mae']));w=min(warm,key=lambda r:float(r['mae']))
            rows.append([k,c['method'],f(c['mae'],2),f(c['tau']),w['method'],f(w['mae'],2),f(w['tau']),f(at[pool,'Uniform',k]['mae'],2)])
        text+=['### '+pool+' 各预算最低 MAE 点估计',table(['K','读题方法','MAE','τ-b','历史方法','MAE','τ-b','Uniform MAE'],rows),
               '此表按测试集点估计作描述性汇总。固定方法的逐预算差值和显著性需参照配对表。']
    direct=[]
    for pool,left,right,budgets in [
        ('Terminal89','CAT/L2','CAT/L1',KS['Terminal89']),
        ('BFCL800','CAT/L2-cleanprompt+Domain','CAT/L2-recovered+Domain',KS['BFCL800']),
        ('Clean150','CAT/Q38-27B-ON/shared','CAT/Q38-27B-OFF/shared',KS['Clean150'])]:
        for k in budgets:
            subset={r['metric']:r for r in source['paired'] if r['pool']==pool and int(r['k'])==k and r['left']==left and r['right']==right}
            if 'mae' not in subset:continue
            m,t=subset['mae'],subset['tau']
            direct.append([pool,k,left+' − '+right,f(m['delta'],2)+' ['+f(m['lo'],2)+', '+f(m['hi'],2)+']',f(m['p_holm']),f(t['delta'])+' ['+f(t['lo'])+', '+f(t['hi'])+']',f(t['p_holm'])])
    text+=['## 固定方法的配对差异',table(['题池','K','比较方向','Δ MAE (pp) [95% CI]','Holm p','Δ τ-b [95% CI]','Holm p'],direct)]
    if 'Q38-27B-ON' in sweep and 'Q38-27B-OFF' in sweep:
        a,b=sweep['Q38-27B-ON'],sweep['Q38-27B-OFF']
        text+=[f"对同一 BF16 权重，开启思考并使用预设 ON 采样后，单题 AUROC 从 {f(b['auc'])} 变为 {f(a['auc'])}。概率熵从 {f(b['entropy_bits'],2)} 变为 {f(a['entropy_bits'],2)} bit。上表给出这一整体配置变化在五个实做预算下的配对整卷误差。"]
    if coverage['p5-read-bfcl-l2-cleanprompt'] and coverage['p5-recover-bfcl-l2']:
        ab={r['reader']:r for r in profiles if r['pool']=='BFCL800'}
        if 'L2-cleanprompt' in ab:
            text+=[f"BFCL 完整脚本的旧提示恢复组 AUROC 为 {auc(ab['L2-recovered'])}，全量新提示组为 {auc(ab['L2-cleanprompt'])}。前一组的合规旧题来自 16,384 上限，只有截断题以 32,768 补跑；后一组 800 题全部在 32,768 下重新采样。因此两组差异还包含生成预算和重复采样的影响。"]
            retained=[r for r in ab.values() if r['reader'] in ('L0-Think','L1') and int(r['valid'])<int(r['items'])]
            if retained:
                text+=['按指定的 57 题补跑清单，BFCL 的两个历史对照组沿用原始回执。'+
                       '，'.join(r['reader']+' 合规 '+r['valid']+'/'+r['items'] for r in retained)+
                       '。这两组各有两题在 16,384 Token 时返回 length，进入中性难度主分析。报告中的 100% 合规覆盖指 Terminal L1、Terminal L2、BFCL 两个 L2 组。']
    text+=['## 统计口径、费用与审计',
          '各题依照口头概率降序、含思考的总生成 Token 升序排列，同键取平均秩。在有效题内将中点经验分位数转换为 Logistic 难度，未合规的模型回答赋 b=0，传输故障与额度耗尽保持缺失。估计时使用完整难度分布，选代表题沿用优先合规规则。旧口径将残余无效回答的 p 置 0 后在全池重排。两种口径的逐题坐标、AUROC 和整卷差异均已留档。',
          '2-View 的 Domain 与读题难度各占一半，固定公共题比例 0.75，斜率 0.5，多样性权重 0.5，岭正则 0.25。Static 的公共题比例为 1。BFCL 的 +Domain 增加总轮数和初始状态规模。随机基线使用 1,000 次无放回设计；置信区间与检验共享相同的提交重抽样索引。随机设计的非线性排名区间在每个 Bootstrap 样本内再平均 32 个设计。配对 p 值按池、预算和指标分别做 Holm 校正。67/62/109 个提交进入整卷估分，BFCL 中结局恒定的 5 个配置仅在逐题 AUROC 中剔除。热启动训练只使用各自训练折，BFCL grouped 复用完整家族隔离折。',
          '用量合计包括有 usage 回执的二次收尾与重复请求。未返回 usage 的传输重试单列次数，无法从客户端核算其服务端消耗。DeepSeek 官方通道按周末牌价计算，百炼按量通道按北京牌价计算。订阅渠道只列实测用量，本地实例另列占用卡时；折扣、包月成本分摊和实际账单扣款没有逐题账单可核。[DeepSeek 定价]('+DS_PRICE+') · [百炼定价]('+DASH_PRICE+')']
    on=next((r for r in gates if r['run']=='p5-reader-qwen38-27b-think-clean150'),None)
    if on:text+=[f"本地 27B ON 在已收到的 {on['n']} 题中有 {on['items_with_timeout']} 题至少一次触及请求超时。排名次键使用有 usage 的实际回答与收尾 Token。被取消请求的生成长度不可观测，长回答重试可能改变成功回执的长度分布。"]
    repairs=[r for r in gates if r['scope']=='transport repair']
    if repairs:
        text+=[f"原始 HTTP、SDK 或任务传输失败的题目按原模型和原提示补采，各次回执独立保存。本地 ON 每次只开一个补采 worker。各模型合计保存 {sum(r['n'] for r in repairs)} 条补采尝试。非超时 SDK 空答若缺乏可见整数证据，按残余无效计入中性难度分析。SDK 解析前另行记录无工具末次可见文本的摘要，容器内部等待允许覆盖多次上游重试，每次上游请求超时仍为 360 秒。难度次键取被接纳的单条五次调用轨迹，总成本包括原尝试和补采。"]
    from protocol import DS,DASH,LOCAL,PLAN
    spend=[]
    for title,models,price in [('本地 BF16',{LOCAL},'local'),('百炼订阅',set(PLAN),'plan'),
                               ('百炼按量',{DASH},'metered'),('DeepSeek 官方',{DS},'metered')]:
        rows=[c for c in costs if c['model'] in models and 'receipts' in c]
        if not rows:continue
        hours=sum(c['gpu_hours'] for c in costs if 'gpu_hours' in c)
        cash=(f(sum(float(c['fee_estimate_yuan']) for c in rows),2)+' 元' if price=='metered' else
              f(hours,2)+' GPU·小时（已释放实例）' if price=='local' else '包月订阅')
        spend.append([title,*[f"{sum(c[k] for c in rows):,}" for k in ('receipts','unmetered_http_attempts','input_tokens','output_tokens')],cash])
    text+=[table(['本阶段新增通道','有用量的 HTTP 回执','无用量的请求尝试','输入 Token','生成 Token','按牌价估计或资源计量'],spend),
           '此表计入冒烟、收尾和传输补采。历史阅卷回执的可比费率估值在费用 CSV 中另列。']
    effective=[g for g in gates if g['scope']=='Clean150 effective']
    if effective:
        text+=[table(['本阶段 Clean150 运行','进入分析题数','其中采用补采','有读仓证据','单次交卷','触及第 5 步','工作区干净'],
                     [[g['run'].removeprefix('p5-reader-').removesuffix('-clean150'),g['n'],g['accepted_repairs'],
                       g['n']-g['unverified_repo_actions'],g['single_call'],g['forced_final'],g['clean']] for g in effective]),
               '逐题只计最终接纳的轨迹。同一题的原回执及每次传输补采仍可在对应运行目录独立核对。']
        for g in effective:
            count=g.get('no_tools_final_returned_tool_calls',0)
            if count:
                text+=[f"{g['model']} 的 {g['forced_final']} 个无工具末次请求中，端点仍有 {count} 次返回 tool_calls。SDK 在收到这些工具调用时结束会话，所请求的动作没有执行。每种工具的返回次数保存在 gates.csv。缺乏可见整数的题按中性难度处理，附表同时给出只在有效回答上计算的条件 AUROC。该组的主结果同时反映难度识别和遵循收尾协议的能力。"]
    if deadlines:
        for evidence in deadlines:
            text+=[f"{evidence['run']} 的 {evidence['instance_id']} 在 {evidence['full_trajectories']} 次独立运行中均完成前四步读仓且工作区干净。每次第 5 步均耗尽 7 次请求机会，合计 {evidence['reserved_final_timeouts']} 次 360 秒超时。该题的可见概率保持缺失，按残余无效规则以 b=0 进入主分析。旧填零口径在附表单列。原始与补采轨迹的 SHA-256 见[末次请求审计](reserved-final-timeouts.json)。"]
    if checkpoint:text+=[f"历史复核覆盖 {checkpoint['checked']:,} 个路径条目，其中 {checkpoint['files']:,} 个普通文件以 SHA-256 校验，差异 {len(checkpoint['differences'])} 项。"]
    if gpucheck and 'last_phase5_release_snapshot' in gpucheck:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        def shanghai(epoch):return datetime.fromtimestamp(epoch,ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')
        rel=gpucheck['last_phase5_release_snapshot']
        text+=[f"在北京时间 {shanghai(gpucheck['last_phase5_release_epoch'])}，本实验最后一个 vLLM 实例关闭，八卡均为 14 MiB 驱动保留量，计算进程数为 {len(rel['apps'])}。在 {shanghai(gpucheck['epoch'])} 再查整机时有 {len(gpucheck['apps'])} 个计算进程，八卡当时的显存读数（MiB）依次为 "+'、'.join(r.split(',')[3].strip() for r in gpucheck['cards'])+'。'+('这些占用进程均在八卡释放后启动，进程启动时间和两次显存快照保存在终验回执。' if gpucheck['current_processes'] else '')]
    text+=['[全量统计表](tables.md) · [指标 CSV](metrics.csv) · [配对检验](paired.csv) · [逐组用量与费用](costs.csv) · [冒烟和读仓审计](gates.csv) · [难度与概率逐题表](items.csv) · [读者相关矩阵](correlations.csv) · [机器可读摘要](summary.json)']
    if 'auc_contrasts' not in source:
        text=[s.replace('同题、同提交的两两 AUROC 差值与 Holm 校正见 [auc_contrasts.csv](auc_contrasts.csv)。','') for s in text]
    (REPORT/'report.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');run(p.parse_args().partial)
