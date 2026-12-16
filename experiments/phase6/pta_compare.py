"""PTA-IRT and frozen zero-history readers on identical SWE agent rows."""
import json
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from pta_inputs import DATA, OUT, REPORT, ROOT, BUDGETS, SEED, save_rows
from evaluate import matrix, oof
from metrics import measure, MEASURES
from swe6 import swe_space

PRIMARY = "PTA-IRT"
FULL = "PTA-IRT full-readout"
STATIC = "Read2Score-Static"
CAT = "Read2Score-MoE-CAT"


def test_pair(methods, metrics, boots, k):
    result=[]
    for j,name in enumerate(MEASURES):
        tests=[]
        for a,b in combinations(methods,2):
            delta=metrics[a][j]-metrics[b][j]
            diff=boots[a][:,j]-boots[b][:,j]
            diff=diff[np.isfinite(diff)]
            low,high=np.quantile(diff,[.025,.975])
            pv=(1+np.count_nonzero(abs(diff-delta)>=abs(delta)-1e-12))/(len(diff)+1)
            tests.append(dict(k=k,metric=name,left=a,right=b,delta=delta,lo=low,hi=high,
                              p=pv,valid_bootstrap=len(diff)))
        last=0
        for i,row in enumerate(sorted(tests,key=lambda r:r['p'])):
            last=max(last,min(1.,row['p']*(len(tests)-i)))
            row['p_holm']=last
            row['tests']=len(tests)
        result.extend(tests)
    return result


def sensitivity(pta_ids, pta_y):
    """Compare both historical and neutral maps. No calibration or reselection of parameters."""
    orders=json.loads((ROOT/'data/phase4/item-order.json').read_bytes())
    assert pta_ids==orders['Public500']
    rows=[]
    for pool in ('Public500','Rest400','Controlled100','PTA-Verified70'):
        ids=pta_ids if pool=='PTA-Verified70' else orders[pool]
        y=pta_y if pool=='PTA-Verified70' else matrix('controlled' if pool=='Controlled100' else 'public',ids)[1]
        new=swe_space(ids)
        old=swe_space(ids,legacy=True)
        assert np.array_equal(new.valid,old.valid)
        for k in ((10,15,20,30) if pool=='Controlled100' else BUDGETS):
            for method,share in [(STATIC,1.),(CAT,.75)]:
                a,b=(model.estimate(y,k,alpha=.5,shared=share,diversity=.5) for model in (new,old))
                assert new.valid[a['selected']].all() and old.valid[b['selected']].all()
                same=[len(set(i)&set(j)) for i,j in zip(a['selected'],b['selected'])]
                row=dict(pool=pool,k=k,method=method,agents=len(y),items=len(ids),invalid=int((~new.valid).sum()),
                         mean_shared_items=float(np.mean(same)),agents_changed_items=sum(v<k for v in same))
                for col,main,legacy in zip(MEASURES,measure(y.mean(1),a['rasch'])[0],measure(y.mean(1),b['rasch'])[0]):
                    row['neutral_'+col]=main
                    row['legacy_'+col]=legacy
                    row['delta_'+col]=main-legacy
                rows.append(row)
    return rows


def compare():
    meta=json.loads((DATA/'provenance.json').read_text())
    with np.load(DATA/'aligned.npz',allow_pickle=False) as src:
        agents=src['agents'].tolist()
        ids=src['items'].tolist()
        y=src['y']
        folds=src['folds']
    assert np.array_equal(folds,oof(len(y)))
    assert np.unique(y,axis=0).shape==y.shape
    display={r['folder']:r['name'] for r in json.loads((DATA/'metadata.json').read_bytes())['agents']}
    display_folds={}
    for name,fold in zip(agents,folds):
        display_folds.setdefault(display[name],set()).add(int(fold))
    meta['shared_display_names']=sum(len(s)>1 for s in display_folds.values())
    space=swe_space(ids)
    truth=y.mean(axis=1)
    masks=[json.loads((OUT/f'fold-{i}.json').read_text()) for i in range(5)]
    for i,f in enumerate(masks):
        assert f['fold']==i and f['train']==np.flatnonzero(folds!=i).tolist() and f['test']==np.flatnonzero(folds==i).tolist()
        assert f['test_summary_count']==0
    hist=[len(f['train']) for f in masks]
    rng=np.random.default_rng(SEED)
    draws=rng.integers(len(truth),size=(1000,len(truth)))
    counts=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=1000)
    target=np.take_along_axis(counts@y.T/len(ids),draws,axis=1)
    rows=[];pairs=[];predictions=[]
    for k in BUDGETS:
        test=[r for f in masks for r in f['predictions'] if r['k']==k]
        ordered=sorted(test,key=lambda r:r['agent'])
        assert [r['agent'] for r in ordered]==list(range(len(agents)))
        pred={PRIMARY:np.array([r['pred_subset'] for r in ordered]),
              FULL:np.array([r['pred_full'] for r in ordered])}
        selected={PRIMARY:np.array([r['selected'] for r in ordered])}
        selected[FULL]=selected[PRIMARY]
        for m,share in [(STATIC,1.),(CAT,.75)]:
            fit=space.estimate(y,k,alpha=.5,diversity=.5,shared=share)
            pred[m]=fit['rasch'];selected[m]=fit['selected']
        metrics={};boots={}
        for m,p in pred.items():
            z=selected[m]
            assert z.shape==(len(agents),k) and np.all(np.diff(np.sort(z,axis=1),axis=1)>0)
            assert z.min()>=0 and z.max()<len(ids) and np.isfinite(p).all()
            metrics[m]=measure(truth,p)[0]
            boots[m]=measure(target,p[draws])
            warm=m in (PRIMARY,FULL)
            row=dict(pool=f'PTA-Verified{len(y)}',k=k,method=m,agents=len(agents),items=len(ids),cv_seed=SEED,
                     min_train_agents=min(hist) if warm else 0,max_train_agents=max(hist) if warm else 0,
                     test_summaries=0,bootstrap=len(draws),repeats=1,
                     bootstrap_scope='fixed predictions; joint system and item reference')
            for i,name in enumerate(MEASURES):
                lo,hi=np.nanquantile(boots[m][:,i],[.025,.975])
                row.update({name:metrics[m][i],name+'_lo':lo,name+'_hi':hi,
                            name+'_valid_point':int(np.isfinite(metrics[m][i])),
                            name+'_valid_boot':int(np.isfinite(boots[m][:,i]).sum())})
            rows.append(row)
            for idx,(a,ar,pr) in enumerate(zip(agents,rankdata(-truth),rankdata(-p.round(12)))):
                predictions.append(dict(pool=row['pool'],agent=a,k=k,method=m,fold=folds[idx],actual=truth[idx],
                                        estimate=p[idx],true_rank=ar,pred_rank=pr,
                                        selected=json.dumps([ids[i] for i in z[idx]],separators=(',',':'))))
        pairs.extend(test_pair(list(pred),metrics,boots,k))
    comparison=sensitivity(ids,y)
    for test in comparison:
        if test['pool']=='PTA-Verified70':
            ref=next(row for row in rows if row['method']==test['method'] and row['k']==test['k'])
            assert all(ref[k]==test['neutral_'+k] for k in MEASURES)
    save_rows(REPORT/'swe_invalid_sensitivity.csv',comparison)
    save_rows(REPORT/'pta_irt_head2head.csv',rows)
    save_rows(REPORT/'pta_irt_predictions.csv',predictions)
    save_rows(REPORT/'pta_irt_paired.csv',pairs)
    write_report(rows,pairs,meta,hist,masks,comparison)


def write_report(rows,pairs,meta,hist,masks,comparison):
    timing=sum(r['total_s'] for r in masks)
    assert len(set(hist))==1
    by_method={(r['method'],r['k']):r for r in rows}
    def values(method,metric):
        return " / ".join(f"{by_method[method,k][metric]:.3f}" for k in BUDGETS)
    comparisons=[r for r in pairs if r['left']==PRIMARY and r['right'] in (STATIC,CAT) and r['metric']=='mae']
    sig=[r for r in comparisons if r['p_holm']<.05]
    differences='。'.join(f"K={r['k']} 的 {r['right']} 相对主读出降低 {r['delta']:.3f} pp，配对 95% 区间 "
                           f"[{r['lo']:.3f}, {r['hi']:.3f}]，校正 p={r['p_holm']:.3f}" for r in sig)
    text=[f"""# SWE-bench Verified 专项 · PTA-IRT 与 Read2Score

作者发布包共 {meta['n_agents_archive']} 个系统，按其 Verified 门槛保留拥有全部 500 个轨迹摘要且标签完整的 {meta['n_eligible']} 个。摘要可用格 {meta['summary_cells']:,}，其中权重为 1 的格 {meta['full_quality_cells']:,}，降权格 {meta['summary_cells']-meta['full_quality_cells']:,}。各题 ID 逐个对齐 SWE Verified 500 题，沿用冻结题序。入选系统有 {meta['public_matches']} 个与 Public500 同名，重叠提交的标签差异共 {meta['public_disagreements']} 格。这是 PTA 发布矩阵上的独立同题同系统对决，均以 PTA 包内标签为准。[覆盖清单](pta_coverage.csv)

所有方法按提交做同一组五折划分（种子 20261211）。PTA 每折前置 {hist[0]} 个历史系统的完整标签及轨迹摘要，共 {500*hist[0]:,} 格。Read2Score 使用旧的 500 题只读画像，历史实做为 0。每个新系统的实做量均为 K。原始摘要推理的逐题美元账单和时长缺失，未按题量推算。

## 折外结果

在 K=20 / 40 / 60 时，按上游代码主表的子集概率均值计算，PTA-IRT 的 MAE 为 {values(PRIMARY,'mae')} pp。Static 为 {values(STATIC,'mae')} pp，三档点估计均较低。MoE-CAT 为 {values(CAT,'mae')} pp，在 K=20 时较高。两种读题方法与 PTA-IRT 主读出的六次 MAE 比较中，{len(sig)} 项达到各预算内 Holm 校正后的 0.05 显著性水平。{differences}。

固定相同模型与 K 个校准答案，改用上游同时提供的全卷概率均值后，PTA-IRT 的 MAE 降至 {values(FULL,'mae')} pp，三档均最低。Static 的 τ-b 为 {values(STATIC,'tau')}，三档均最高。

MAE、RMSE 单位为百分点。方括号为 1,000 次双向配对 Bootstrap 的 95% 区间。各次同时重抽系统与题目，对所有方法使用同一组抽样，固定已选题和已拟合的折外分数，用重抽的题目重新计算真实参考分。区间体现系统与参考卷构成的不确定性，不包括重新训练或重新选题。每个 K × 指标内的 6 对方法用中心化双侧检验并做 Holm 校正。[配对检验](pta_irt_paired.csv) · [逐系统预测与精确题号](pta_irt_predictions.csv)

| K | 方法 | MAE | RMSE | Kendall τ-b | Spearman ρ |
|---:|---|---:|---:|---:|---:|"""]
    for r in rows:
        vals=[f"{r[m]:.3f} [{r[m+'_lo']:.3f}, {r[m+'_hi']:.3f}]" for m in MEASURES]
        text.append('| '+' | '.join([str(r['k']),r['method'],*vals])+' |')
    text.extend(['', '## 无效读题的敏感性', '',
        '500 题中有 7 道原始阅卷无效。主口径只对 493 道有效题排秩，其余 7 道在全卷积分中取中性难度 b=0。旧口径将这 7 道按预测概率 0 一起排秩。两种口径都保留相同有效性掩码，无效题不进入公共核或动态题集。有效题的分位间距随之改变，可能改变选题。PTA 两种读出均沿用同一份 4PL 折外结果。四个 SWE 切片的 MAE、RMSE、τ-b、ρ、选题重合数及差值见 [敏感性附表](swe_invalid_sensitivity.csv)。', '',
        '| K | 方法 | 中性 MAE | 旧 MAE | 中性 τ-b | 旧 τ-b | 平均重合题数 |',
        '|---:|---|---:|---:|---:|---:|---:|'])
    for r in comparison:
        if r['pool']=='PTA-Verified70':
            text.append(f"| {r['k']} | {r['method']} | {r['neutral_mae']:.3f} | {r['legacy_mae']:.3f} | "
                        f"{r['neutral_tau']:.3f} | {r['legacy_tau']:.3f} | {r['mean_shared_items']:.2f} |")
    text.append(f"""
## 实现与可比性

折间严格按提交目录 ID 隔离。{meta['n_eligible']} 行的 500 题成败模式互不相同，但有 {meta['shared_display_names']} 个展示名称对应的不同提交出现在不同折中，因此评估范围是未见提交，不能解读成未见整个模型家族。

直接导入官方发布的 4PL、Fisher 信息量乘 log-ESS 可靠性、等宽 7 层比例配额、LUPI 教师学生训练和标量能力 LBFGS 校准。复用作者提供的 MiniLM 嵌入和超参文件，训练随机种子 42、最多 50 轮，早停取训练折内部随机 20% 单元格。作者预选题集与当前划分不一致，故逐折重新选择精确 K 题。五折 CPU 作业各自运行时长之和为 {timing:.1f} 秒，包含读取、训练和测试，不等于评测历史 Agent 的成本。

上游默认的校准器在提供摘要掩码时会读取测试系统被抽中题目的历史轨迹。此处训练输入中测试标签设为空值，测试摘要和权重均屏蔽；校准器只收到单个被测系统选中 K 题的结果。保留作者主表的 pred_subset（校准后所选题目的预测概率均值），另列 pred_full 全卷预测概率均值作敏感性检查。因此该表是同折、标签校准版本的实测，不能直接代换原论文不同协议下的数字。

## Controlled100 适用性

逐份核验受控 7 × 100 题原始回执。官方仓库的 traj/summarize.py 需要预先提取的 quadruples、steps_blob 或 action_steps，并通过另一次模型推理产生摘要，再由 MiniLM 编码。700 题回执均未提供该格式，发布包亦未提供这 7 个系统的摘要或可直接解析原生 OpenHands 日志的提取器。遵照直接兼容条件，该切片的 PTA-IRT 记为不可用。未新做摘要推理。[格式审计](pta_controlled_compatibility.csv)

[上游代码与发布数据](https://github.com/DeepSoftwareAnalytics/PTA-IRT/tree/{meta['commit']}) · [论文](https://arxiv.org/abs/2609.01603)

- data.zip SHA-256 `{meta['data.zip']}`
- traj_summaries.zip SHA-256 `{meta['traj_summaries.zip']}`

复现时先在仓库根目录运行 `python -B experiments/phase6/pta_inputs.py`，再用 `python -B experiments/phase6/pta_run.py FOLD` 对 0 至 4 五个折各运行一次，最后运行 `python -B experiments/phase6/pta_compare.py`。训练使用 CPU 单线程，关闭 GPU 枚举。所需依赖包括 PyTorch、NumPy、Pandas、Scikit-learn、PyArrow、SciPy 与 tqdm。
""")
    (REPORT/'pta_protocol.md').write_text('\n'.join(text))


if __name__=='__main__':
    compare()
