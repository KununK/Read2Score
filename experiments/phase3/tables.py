"""Render every method at every registered budget with its own uncertainty measure."""
import json
from evaluate import REPORT

COLD = ['Uniform','Repo','Issue-Medoids','Read-Static','Read-MoE-CAT']
WARM = ['Mid-raw','Mid-linear','p-IRT','gp-IRT','Outcome-KRR']
ABLATE = ['No-domain','No-interaction','No-difficulty','Read-Static','Static-tuned','Static-GREG',
          'CAT-mean','CAT-weighted','CAT-greg','Read-stratified','Read-MoE-CAT']
NAMES = {'Uniform':'Uniform Random-K','Repo':'Repo-Stratified-K','Issue-Medoids':'Issue TF-IDF K-Medoids',
         'Read-Static':'Read-Static-K','Read-MoE-CAT':'**Read-MoE-CAT**','Mid-raw':'Mid 30–70% 原始均值',
         'Mid-linear':'Mid 30–70% 线性校准','CAT-mean':'CAT 直接等权','CAT-weighted':'CAT 簇加权',
         'CAT-greg':'CAT 分层 GREG','No-domain':'去掉 Domain','No-interaction':'去掉 Interaction',
         'No-difficulty':'去掉 Read-Difficulty','Read-stratified':'读题分簇随机无偏均值',
         'Static-tuned':'静态单独选斜率','Static-GREG':'静态分层 GREG'}
POOLS = {'Public500':'公开榜单 500 题','Rest400':'独立题目 400 题','Clean150':'封存 150 题',
         'Strict500':'零空生成 500 题','Strict400':'零空生成 400 题','Strict150':'零空生成 150 题',
         'Controlled100':'受控七档 100 题','Drift6':'移除 H150 后的六档'}
METRICS = ['mae','rmse','tau','rho']


def md(head,rows):
    def line(values):
        return '| ' + ' | '.join(map(str,values))+' |'
    return '\n'.join([line(head),line(['---']*len(head)),*[line(r) for r in rows]])


def fmt(v,digits=2):
    if v is None:
        return '—'
    return f'{v:.{digits}f}'


def metric(row,key,interval=True):
    count = 2 if key in ('mae','rmse') else 3
    value = fmt(row[key],count)
    if row['type']=='MC':
        return value+' ± '+fmt(row[key+'_sd'],count)
    if interval:
        return value+' ['+fmt(row[key+'_lo'],count)+', '+fmt(row[key+'_hi'],count)+']'
    return value


def index(data):
    return {(r['pool'],r['k'],r['method']):r for r in data['metrics']}


def table(data,pool,methods=None,interval=True,budgets=None):
    lookup=index(data)
    if budgets is None:
        budgets = sorted({k for name,k,_ in lookup if name==pool})
    if methods is None:
        methods = COLD+WARM
    records=[]
    for k in budgets:
        for method in methods:
            row=lookup[pool,k,method]
            family = {'cold':'冷','warm':'热','ablation':'消融'}[row['family']]
            records.append([k,family,NAMES.get(method,method),*[metric(row,key,interval) for key in METRICS]])
    return md(['K','组','方法','MAE / pp','RMSE / pp','Kendall τ-b','Spearman ρ'],records)


def appendix(data):
    parts=['# 阶段三全量结果与不确定性',
           '每个确定性值后为按提交配对重采样 1,000 次得到的 95% 百分位区间。模拟方法给出 1,000 轮均值 ± 样本标准差。秩相关遇到常向量时记缺失，有效次数见 [完整指标](metrics.csv)。',
           '每一组的抽样、训练和估计规则见[主报告](report.md)。']
    for pool,title in POOLS.items():
        parts.extend(['## '+title,table(data,pool),'### '+title+'的组件消融',table(data,pool,ABLATE)])
    (REPORT/'tables.md').write_text('\n\n'.join(parts)+'\n')


if __name__=='__main__':
    appendix(json.loads((REPORT/'study.json').read_text()))
