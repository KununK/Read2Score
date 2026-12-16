"""Build complete numeric appendices from verified OOF predictions."""
from base import *
from itertools import groupby
from collections import defaultdict,Counter
from stats6 import ALL,MAIN,MC,MET,STATIC,CAT,FLUID,PTA,NEW,KS,SEED
import math
HAL=D/'hal'
BEAMS=['Public500','Terminal89','BFCL800','GAIA165','TAU-Airline50','CORE45']
KREP=dict(zip(BEAMS,[20,9,20,20,10,9]))
def num(x):return float(x) if x not in (None,'') else float('nan')
def fmt(x,n=3):return f'{num(x):.{n}f}' if math.isfinite(num(x)) else '—'
def ci(row,field):
    return f"{fmt(row[field])} [{fmt(row[field+'_lo'])}, {fmt(row[field+'_hi'])}]"
def table(cols,rows):
    return '\n'.join(['|'+'|'.join(cols)+'|','|'+'|'.join(['---']*len(cols))+'|']+['|'+'|'.join(str(v).replace('|','／') for v in r)+'|' for r in rows])
def load():
    metrics=readcsv(R/'all_benchmarks_metrics.csv')
    pairs=readcsv(R/'paired.csv')
    md={(r['pool'],int(r['k']),r['method']):r for r in metrics};assert len(md)==len(metrics)
    tim=readcsv(R/'hal_runtime_cost_audit.csv')
    t={(r['pool'],int(r['k']),r['method']):r for r in tim}
    return metrics,pairs,md,t
def ks(pool):return KS[pool.removesuffix('-strict').removesuffix('-listed')]
def tables():
    metrics,pairs,md,t=load()
    lines=['# 阶段六全量统计表','[主报告](report.md) · [主指标 CSV](all_benchmarks_metrics.csv) · [配对检验 CSV](paired.csv) · [成本与时间](runtime_protocol.md) · [GAIA 与逐题难度](difficulty_protocol.md)',
    'MAE、RMSE 为百分点，越小越好。Kendall τ-b 与 Spearman ρ 越大越好。方括号内为 1,000 次双向配对 Bootstrap 的条件百分位 95% 区间，同时重抽系统与题目，固定已拟合折外预测，按重抽题目重算真实标尺。因此点估计可在区间外。区间不包含重新选题、重训与读题器随机性。重复记录的秩取中秩，未定义值留空。',
    '每张表先列 13 种通用方法，再列 Mid-raw 和 Fluid-pIRT，对话池另列 L1。PTA-Verified70 加列 PTA-IRT 与同一模型全卷读出。严格工具调用池只有 12 个系统，仅用于敏感性检查。几个 SWE 切片重叠，三个 Airline 切片也重叠。',
    '## 1　误差与排序']
    for pool in ALL:
        lines.append(f'### {pool}　{md[pool,ks(pool)[0],STATIC]["agents"]} 个系统')
        data=[]
        for k in ks(pool):
            for r in metrics:
                if (r['pool'],int(r['k']))==(pool,k):
                    data.append([k,r['method']]+[ci(r,col) for col in MET])
        lines.append(table(['K','方法','MAE','RMSE','τ-b','ρ'],data))
    lines+=['## 2　全部配对差值与 Holm 校正',
     '差值为左列减右列，误差负值或排序正值表示左列占优。按题池 × K × 统计量，在涉及 Static 或 MoE-CAT 的所有对照中作 Holm 校正。PTA 轨迹四方法六组两两比较另作校正，完整四方法配对见 [PTA 独立配对](pta_irt_paired.csv)。跨预算、跨切片的胜场数只作描述。双侧 p 以重抽差值偏离观测差的绝对量与观测差绝对值比较，分子和分母均加一。只用有限配对，n 表示有效重抽次数。']
    for pool in ALL:
        lines.append('### '+pool+' 配对')
        rows=[]
        for r in pairs:
            if r['pool']!=pool:continue
            rows.append([r['k'],r['metric'],r['left'],r['right'],fmt(r['delta'],4),fmt(r['lo'],4),fmt(r['hi'],4),fmt(r['p'],4),fmt(r['p_holm'],4),r['valid_bootstrap'],r['tests']])
        lines.append(table(['K','指标','左','右','差值','下限','上限','p','Holm p','n','家族大小'],rows))
    lines+=['## 3　运行成本与墙钟重放', (R/'runtime_protocol.md').read_text().replace('# ','### '),
            '## 4　人类标注与难度分层',(R/'difficulty_protocol.md').read_text().replace('# ','### ')]
    (R/'tables.md').write_text('\n\n'.join(lines)+'\n')
def comparisons():
    metrics,pairs,md,t=load()
    wins=[];tests=[]
    for pool in ALL:
        for k in ks(pool):
            bench=MAIN+(['PTA-IRT'] if pool==PTA else [])
            for key in MET:
                sign=1 if key in ('mae','rmse') else -1
                def value(arm):return num(md[pool,k,arm][key])
                valid=[a for a in bench if math.isfinite(value(a))]
                order=sorted(valid,key=lambda a:sign*value(a))
                best=order[0];fixed=[a for a in bench[:3]+[STATIC,CAT] if a in valid]
                cold=min(fixed,key=lambda a:sign*value(a))
                row=dict(pool=pool,k=k,metric=key,best=best,best_value=value(best),cold_best=cold,cold_best_value=value(cold))
                for arm in (STATIC,CAT):
                    row[arm]=value(arm);row[arm+'_position']=1+sum(sign*value(a)<sign*value(arm)-1e-10 for a in valid)
                wins.append(row)
    for group,pools in [('six',BEAMS),('new',list(NEW))]+[(p,[p]) for p in ALL]:
        for key in MET:
            sign=1 if key in ('mae','rmse') else -1
            for arm in [STATIC,CAT]:
                for other in MAIN:
                    if arm==other:continue
                    diffs=[];ps=[]
                    for x in pairs:
                        if x['pool'] in pools and {x['left'],x['right']}=={arm,other} and x['metric']==key and x['delta']:
                            diffs.append(num(x['delta'])*(1 if arm==x['left'] else -1))
                            ps.append(num(x['p_holm']))
                    if not diffs:continue
                    tests.append(dict(group=group,method=arm,reference=other,metric=key,budgets=len(diffs),
                      mean_delta=sum(diffs)/len(diffs),better=sum(sign*d<-1e-9 for d in diffs),
                      significant_better=sum(sign*d<0 and p<.05 for d,p in zip(diffs,ps)),
                      significant_worse=sum(sign*d>0 and p<.05 for d,p in zip(diffs,ps))))
    writecsv(R/'comparisons.csv',tests);writecsv(R/'budget_leaders.csv',wins)
    return wins,tests
if __name__=='__main__':tables();comparisons()
