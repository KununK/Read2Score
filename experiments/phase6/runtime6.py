"""Phase 6: replay exact, out-of-fold choices on reconciled HAL leaf clocks and costs.

From the Read2Score repository root, run python -B experiments/phase6/runtime6.py.
--self-test and --costs-only can run before all evaluation files are available.
"""
import argparse
from datetime import datetime
import json
import math
import sys
from zoneinfo import ZoneInfo

import numpy as np
from base import D, O, R, ROOT, readcsv, writecsv, js, sha, encode
from panels import CACHE, STATIC, CAT, FLUID, NEW, SEED

# Directly reuse the original deterministic earliest-available FIFO scheduler.
sys.path.insert(0, str(ROOT/'experiments/phase5_2_runtime'))
from simulate import sched
from metrics import measure

WORKERS = 8
HISTORY = 20
BEIJING = ZoneInfo('Asia/Shanghai')
HAL = D/'hal'


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def multiplier(t):
    now = datetime.fromtimestamp(t, BEIJING)
    return 2 if now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18) else 1


def reader_cost(folder):
    """Use every metered API attempt from this run, including length recovery."""
    cfg = js(folder/'run.json')
    completion = js(folder/'complete.json')
    sessions = jsonl(folder/'sessions.jsonl')
    elapsed = sum(s['end'] - s['start'] for s in sessions)
    assert math.isclose(elapsed, completion['elapsed_s']) and elapsed > 0
    assert all(s['end'] >= s['start'] and not s['trigger_402'] for s in sessions)
    assert cfg['model'] == completion['model'] == 'deepseek-flash'
    assert cfg['endpoint'] == 'https://api.deepseek.com/chat/completions'
    assert set(cfg['inputs']) == {p.stem for p in (folder/'items').glob('*.json')}
    assert set(cfg['inputs']) == {p.name.removesuffix('.requests.jsonl') for p in (folder/'items').glob('*.requests.jsonl')}
    ledger, verified = [], []
    for uid, digest in cfg['inputs'].items():
        result = js(folder/'items'/(uid+'.json'))
        events = jsonl(folder/'items'/(uid+'.requests.jsonl'))
        assert result['id'] == uid and result['input_sha256'] == digest
        assert result['model'] == cfg['model']
        usage = [e for e in events if 'usage' in e]
        assert len(usage) == result['n_calls'] >= 1
        assert sum(e['usage']['completion_tokens'] for e in usage) == result['output_tokens']
        assert all(e['end'] >= e['start'] and e.get('status') == 200 for e in usage)
        ledger.extend(events)
        verified.append(result)
    assert completion['total'] == len(verified)
    assert completion['valid'] == sum(x['valid'] for x in verified)
    metered = [e for e in ledger if 'usage' in e]
    usd = rmb = 0.
    prompt = cached = output = peak = 0
    for event in metered:
        usage = event['usage']
        hit = usage['prompt_cache_hit_tokens']
        miss = usage['prompt_cache_miss_tokens']
        out = usage['completion_tokens']
        assert hit + miss == usage['prompt_tokens'] and min(hit, miss, out) >= 0
        factor = multiplier(event['start'])
        peak += int(factor == 2)
        prompt += hit + miss
        cached += hit
        output += out
        usd += factor*(hit*.003 + miss*.15 + out*.6)/1e6
        rmb += factor*(hit*.02 + miss + out*4)/1e6
    stage = 'smoke' if folder.name.startswith('p6-smoke3-') else 'read'
    arm = cfg['pool']
    if stage == 'smoke':
        assert completion['gates'] and len(verified) == 3
    else:
        assert set(cfg['inputs']) == set(js(HAL/arm.removesuffix('-L1')/'item_ids.json'))
        indexed = {r['id']:r for r in js(D/'profile'/(arm+'-ratings.json'))}
        assert all(r == indexed[r['id']] for r in verified)
    return dict(pool=arm.removesuffix('-L1'), arm=arm, stage=stage, run=folder.name, model=cfg['model'],
                n=len(verified), valid=completion['valid'], thinking=completion['thinking'], workers=cfg['workers'],
                input_tokens=prompt, cached_tokens=cached, uncached_tokens=prompt-cached,
                output_tokens=output, reasoning_tokens=sum(r['reasoning_tokens'] for r in verified),
                attempts=len(ledger), receipts=len(metered), unmetered=len(ledger)-len(metered),
                rescues=sum(e['rescue'] for e in metered), primary_length=sum(
                    not e['rescue'] and e['finish']=='length' for e in metered),
                peak_receipts=peak, first_beijing=datetime.fromtimestamp(sessions[0]['start'], BEIJING).isoformat(),
                wall_seconds=elapsed, wall_min=elapsed/60, usd=usd, rmb=rmb,
                basis='DeepSeek list-price estimate, not a transaction receipt',
                source=folder.relative_to(ROOT).as_posix(), ledger_sha256=sha(encode(ledger)))


def costs():
    records = [reader_cost(path) for tag in ['read', 'smoke3'] for path in sorted(O.glob('p6-'+tag+'-*-ds'))]
    assert {(r['arm'],r['stage']) for r in records} == {
        (p, stage) for p in (*NEW, 'TAU-Airline50-L1') for stage in ('read','smoke')}
    return records


def metering(pool, ids, names, y, prefix=''):
    """Join on (system, item), verify labels, then require both time and bill for every item."""
    folder = HAL/pool.removesuffix('-strict').removesuffix('-listed')
    prefix += 'strict_' if pool.endswith('-strict') else 'listed_' if pool.endswith('-listed') else ''
    meta = readcsv(folder/(prefix+'agents.csv'))
    items = readcsv(folder/(prefix+'items.csv'))
    agents = {r['agent']:r for r in meta}
    assert len(meta) == len(agents) == len(names) and set(agents) == set(names)
    assert len(items) == len(names)*len(ids) and len(set(ids)) == len(ids)
    lookup = {(r['agent'],r['item']):r for r in items}
    assert len(lookup) == len(items)
    verified = {}
    for j, name in enumerate(names):
        rec = agents[name]
        rows = [lookup[name, i] for i in ids]
        assert rec['keep'] == '1' and all(
            r['source']==rec['source'] and r['runtime_eligible']==rec['runtime_eligible'] for r in rows)
        assert np.array_equal([int(r['label']) for r in rows],y[j])
        if rec['runtime_eligible'] != '1':
            continue
        assert rec['metering'] == 'complete'
        money, wall, alt = [np.asarray([float(r[key]) for r in rows]) for key in ('usd','leaf_span_s','seconds')]
        invoice = float(rec['official_usd'])
        assert np.isfinite([money,wall,alt]).all() and np.all(wall > 0) and np.all(alt >= 0)
        assert np.all(money >= 0) and invoice > 0 and abs(money.sum()/invoice-1) <= .1+1e-12
        assert math.isclose(money.sum(),float(rec.get('metered_sum_usd') or rec['leaf_sum_usd']))
        verified[j] = (money,wall,alt,invoice,rec['source'])
    return verified


def choices(folder, design, k, actual):
    """Only replay frozen choices and recorded timings. Do not refit after eligibility filtering."""
    n = len(design['ids'])
    count = len(actual)
    folds = np.asarray(design['folds'])
    full = np.tile(np.arange(n),(count,1))
    data = {'Full':(actual,full,np.zeros(count))}
    with np.load(folder/f'cold-k{k}.npz') as z:
        for method in (STATIC,CAT):
            data[method] = z[method],z[method+'_ids'],z[method+'_s']
    assert np.all(data[STATIC][1] == data[STATIC][1][0])
    share = math.ceil(.75*k)
    assert np.all(data[CAT][1][:,:share] == data[CAT][1][0,:share])
    predicted = np.full(count,np.nan)
    serial = np.full((count,k),-1,dtype=int)
    clocks = np.full(count,np.nan)
    for fold in range(5):
        with np.load(folder/f'fold{fold}-k{k}.npz') as z:
            test = z['ii']
            assert np.array_equal(test,np.flatnonzero(folds==fold))
            assert np.array_equal(z['train'],np.flatnonzero(folds!=fold))
            predicted[test] = z[FLUID]
            serial[test] = z[FLUID+'_ids']
            clocks[test] = z['fluid_s']
    data[FLUID] = predicted,serial,clocks
    for method,(est,sel,cpu) in data.items():
        assert est.shape == cpu.shape == (count,) and np.isfinite([est,cpu]).all()
        assert (np.all(cpu > 0) if method in (CAT,FLUID) else np.all(cpu == 0))
        assert sel.shape == (count, n if method=='Full' else k)
        assert np.all(np.diff(np.sort(sel,axis=1),axis=1)>0) and sel.min()>=0 and sel.max()<n
    return data


def replay(times, sel, method):
    """Return per-wave seconds. Fixed competition order inside each independent wave."""
    if method == FLUID:
        return times[sel].copy()  # K waves of size one, no queue order permutation.
    parts = np.split(sel,[math.ceil(.75*len(sel))]) if method == CAT else [sel]
    return np.array([sched(times[np.sort(part)][None,:],WORKERS)[0] for part in parts])


def single(pool, k, method, agent, ids, fold, actual, prediction, selection, cpu_s, meter):
    money,t,alt,invoice,source = meter
    wave = replay(t,selection,method)
    secondary = replay(alt,selection,method)
    full, alternative = [sched(clock[None,:],WORKERS)[0] for clock in (t,alt)]
    sub = wave.sum()+cpu_s
    assert len(wave) == (k if method==FLUID else 2 if method==CAT else 1)
    assert sub > 0
    cut = math.ceil(.75*k)
    queue = ([np.sort(selection[:cut]),np.sort(selection[cut:])] if method==CAT else
             [[i] for i in selection] if method==FLUID else [np.sort(selection)])
    return dict(pool=pool,k=k,method=method,agent=agent,off_cost=money.sum(),our_cost=money[selection].sum(),
                off_8w_min=full/60,our_8w_min=sub/60,workers=WORKERS,waves=len(wave),
                selected_n=len(selection),test_fold=int(fold),actual=actual,estimate=prediction,
                speedup=full/sub,route_ms=cpu_s*1000,wall_before_cpu_min=wave.sum()/60,
                seconds_off_8w_min=alternative/60,seconds_our_8w_min=(secondary.sum()+cpu_s)/60,
                official_total_usd=invoice,relative_cost_error=abs(money.sum()/invoice-1),
                wave_seconds=encode(wave.tolist()),selected_ids=encode([ids[i] for i in selection]),
                fifo_by_wave=encode([[ids[i] for i in part] for part in queue]),archive=source)


def first_le(a,b,c,d):
    """First positive integer M satisfying a+b*M <= c+d*M and whether it persists."""
    if b < d:
        threshold = max(1, math.ceil((a-c)/(d-b)))
        # Use original, unrounded costs when checking for floating point boundary cases.
        if threshold > 1 and a+(threshold-1)*b <= c+(threshold-1)*d:
            threshold -= 1
        if a+threshold*b > c+threshold*d:
            threshold += 1
        return threshold, 'sustained'
    if a+b <= c+d:
        return 1, 'sustained' if b==d else 'initial only'
    return None,'never'


def lifetime(group, profile, smoke):
    """Analytical break-even, including thresholds outside M=1...50. Sums of matched means."""
    full = group['Full']
    curves = {}
    for method,summary in group.items():
        curves[method] = {}
        for unit,field,day0 in [('min','our_8w_min','wall_min'),('usd','our_cost','usd')]:
            hist = HISTORY if method==FLUID else 0
            fixed = profile[day0] if method in (STATIC,CAT) else hist*full[field]
            curves[method][unit] = fixed, summary[field]
    out = []
    for method,terms in curves.items():
        summary = group[method]
        base = {key:summary[key] for key in ('pool','k','method','agents','workers','waves')}
        base['m_hist'] = HISTORY if method==FLUID else 0
        for unit,(a,b) in terms.items():
            base['upfront_'+unit],base['per_agent_'+unit] = a,b
            for key,other in [('full','Full'),('static',STATIC),('cat',CAT),('fluid',FLUID)]:
                idx,status = first_le(a,b,*curves[other][unit])
                base['first_le_'+key+'_'+unit] = idx
                base['cross_'+key+'_'+unit] = status
        for m in range(1,51):
            row = dict(base,M=m)
            for unit,(a,b) in terms.items():
                reference = m*curves['Full'][unit][1]
                row['total_'+unit] = a+b*m
                saved = 100*(1-row['total_'+unit]/reference)
                row['net_saved_pct_'+unit] = saved
                if m==1:
                    name = 'cost' if unit=='usd' else 'time'
                    summary['m1_net_'+name+'_saved_pct'] = saved
                    correction = smoke['usd' if unit=='usd' else 'wall_min'] if method in (STATIC,CAT) else 0.
                    summary['m1_incl_smoke_'+name+'_saved_pct'] = saved-100*correction/reference
                    summary['first_le_full_'+unit] = base['first_le_full_'+unit]
                    summary['first_le_full_'+unit+'_status'] = base['cross_full_'+unit]
            out.append(row)
    return out


def evaluate(pool, cost):
    source = pool.removesuffix('-strict').removesuffix('-listed')
    profile,smoke = (cost[source,tag] for tag in ('read','smoke'))
    folder = CACHE/pool
    design = js(folder/'design.json')
    names,ids = design['names'],design['ids']
    assert design['pool']==pool and design['seed']==SEED and tuple(design['k'])==tuple(NEW[source])
    assert js(HAL/source/'item_ids.json')==ids
    with np.load(folder/'labels.npz') as pack:
        y = pack['y']
    assert sha(y.tobytes()) == design['y_sha'] and y.shape == (len(names),len(ids))
    eligible = metering(pool,ids,names,y)
    truth = y.mean(axis=1)
    systems,averages,curves = [],[],[]
    for k in design['k']:
        data = choices(folder,design,k,truth)
        group = {}
        for method,(pred,sel,cpu) in data.items():
            rows = [single(pool,k,method,names[j],ids,design['folds'][j],truth[j],pred[j],sel[j],cpu[j],eligible[j])
                    for j in eligible]
            systems.extend(rows)
            head = dict(pool=pool,k=k,method=method,agents=len(eligible),total_agents=len(names),
                        n=len(ids),workers=WORKERS,waves=k if method==FLUID else 2 if method==CAT else 1,
                        basis='leaf_span_s',eligible_only=True,mae_all_pp=measure(truth,pred)[0,0],
                        profile_usd=profile['usd'],profile_rmb=profile['rmb'],profile_min=profile['wall_min'])
            if rows:
                for key in ('off_cost','our_cost','off_8w_min','our_8w_min','seconds_off_8w_min',
                            'seconds_our_8w_min','route_ms','official_total_usd','relative_cost_error'):
                    head[key] = math.fsum(r[key] for r in rows)/len(rows)
                head['speedup'] = head['off_8w_min']/head['our_8w_min']
                head['mean_individual_speedup'] = np.mean([r['speedup'] for r in rows])
                head['cost_saved_pct'] = 100*(1-head['our_cost']/head['off_cost'])
                head['time_saved_pct'] = 100*(1-1/head['speedup'])
                head['seconds_speedup'] = (head['seconds_off_8w_min']/head['seconds_our_8w_min']
                                           if head['seconds_our_8w_min']>0 else None)
                for key,value in zip(('mae_pp','rmse_pp','tau_b','rho'), measure(truth[list(eligible)],pred[list(eligible)])[0]):
                    head[key] = float(value) if np.isfinite(value) else None
            group[method] = head
            averages.append(head)
        if eligible:
            curves.extend(lifetime(group,profile,smoke))
    return systems,averages,curves


def protocol(cost_rows,summary):
    lines = ['# HAL 逐题开销与八路并发重放','',
        '## 范围与限制','',
        '按折外预测归档中的系统 ID、题号和标签核对每个单元格。只纳入 `runtime_eligible=1` 且全卷逐题费用与两种计时都齐全的系统。HAL 各题费用由去重后的叶子请求与对应历史费率核算。逐题合计与归档总额偏差超过 10% 的系统整行剔除。主分析全卷和子集都按逐题美元费用相加，不把差额摊回题目。归档总额另列 `official_total_usd`。这里比较 HAL 计量范围内的模型费用，未计入未知的环境、人工和硬件开销。','',
        '主时长 `leaf_span_s` 覆盖各题首个有用量记录的叶子请求开始至最后一个结束的区间。它包含区间内等待，可能遗漏首尾环境准备、判分和无用量的调用。附列 `seconds_*_8w_min` 使用 HAL 首末调用开始时间之差，首末为同次时按归档保留 0。二者均按冻结题序模拟 8 个 worker 的先到先服务队列，复用阶段 5.2 的 `simulate.sched`。保持各题实测时长不变，未预测并发下限流或资源竞争的影响。','',
        'Full 与 Static 单波执行。MoE-CAT 的第一波为 ceil(0.75 K) 题，全部结束后加上同一系统的能力拟合和路由实测时间（5 次中位数），再执行其余题。Fluid-IRT-CAT 每步只能提交一道题，计入 K 道题的串行时间与该系统的 K 步在线选题和 MAP 更新实测耗时。各波的实际选题序列和耗时见 [逐系统重放](runtime_systems.csv)。','',
        '主结果为完整系统等权平均时间之比。MAE 只用相同计时系统，单位为百分点。全体被测系统 MAE 另列。覆盖率低时，结果只代表计量完整的小样本。MAE 全量对照见 [主表](all_benchmarks_metrics.csv)。','',
        '## 一次性建图开销','',
        '建图时间按各批运行会话的开始与结束时间差之和计算。按北京时间请求开始时点计价，每百万缓存命中、未命中、生成 token 分别按 0.003、0.15、0.60 美元或 0.02、1、4 元估算。周一至周五 09:00–12:00、14:00–18:00 按两倍计。生成含思考 token，截断收尾另计。账单仅统计有 usage 的请求，实际交易折扣未知。两币种独立计价，HAL 美元费用未换算成人民币。[计价回执汇总](costs.csv)','',
        '|题集|阶段|题数|有效|请求数|收尾数|分钟|美元估算|人民币估算|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in cost_rows:
        lines.append(f"|{r['arm']}|{r['stage']}|{r['n']}|{r['valid']}|{r['receipts']}|{r['rescues']}|{r['wall_min']:.3f}|{r['usd']:.4f}|{r['rmb']:.4f}|")
    lines.extend(['','## 各预算工程对比','',
        '按每个候选系统依次评测的场景推算。Full 的前置费用与时间为 0。两个 Read2Score 方法各计对应 L2 全卷建图一次。L1 消融与三题冒烟单列，不重复摊入。CSV 同时保留计入冒烟的首个候选系统净节省比例。Fluid 假设先测 20 个历史系统，前置为相同计量完整群体的平均全卷费用和时间各乘 20。该数字是场景假设，与实际五折训练行数分开。未估算热启动拟合或静态选题的离线额外开销。','',
        'M* 为某方法总开销首次小于或等于 Full 的正整数候选数。解析求交点，不截在 50。下表中“无”表示无交点，“缺”表示无合规计量系统。Fluid 与 Static、MoE-CAT 的两两交点与是否持续占优见 [生命周期明细](hal_lifecycle_breakeven.csv)，M 从 1 至 50。节省比例为负表示支出或耗时增加。[八路重放汇总](hal_runtime_cost_audit.csv)','',
        '|题集|系统|K|方法|波数|MAE|美元/系统|分钟/系统|时间加速|M=1 省钱%|M=1 省时%|M* 美元|M* 时间|',
        '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for row in summary:
        prefix = f"|{row['pool']}|{row['agents']}/{row['total_agents']}|{row['k']}|{row['method']}|{row['waves']}|"
        if not row['agents']:
            lines.append(prefix+'缺|'*8)
            continue
        lines.append(prefix + f"{row['mae_pp']:.2f}|{row['our_cost']:.3f}|{row['our_8w_min']:.2f}|{row['speedup']:.2f}×|"
                     f"{row['m1_net_cost_saved_pct']:.1f}|{row['m1_net_time_saved_pct']:.1f}|"
                     f"{row['first_le_full_usd'] or '无'}|{row['first_le_full_min'] or '无'}|")
    return '\n'.join(lines)+'\n'


def self_test():
    """Fixed synthetic timings check barrier mechanics only, never exported as benchmark data."""
    t = np.arange(1,11,dtype=float)
    sel = np.arange(10)
    assert replay(t,sel,STATIC).tolist() == [12.]
    assert replay(t,sel,CAT).tolist() == [8.,10.]
    assert replay(t,sel,FLUID).sum() == 55
    assert first_le(100,2,0,7) == (20,'sustained')
    assert first_le(100,7,0,7) == (None,'never')
    assert first_le(100,8,0,7) == (None,'never')
    assert first_le(1,1,0,2) == (1,'sustained')
    assert first_le(0,3,10,1) == (1,'initial only')
    assert first_le(0,1,0,1) == (1,'sustained')
    for day, hour, expected in [(15,9,2),(15,12,1),(15,14,2),(15,18,1),(19,10,1)]:
        assert multiplier(datetime(2026,12,day,hour,tzinfo=BEIJING).timestamp())==expected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--costs-only',action='store_true')
    cli.add_argument('--self-test',action='store_true')
    args = cli.parse_args()
    self_test()
    if args.self_test:
        print('FIFO, wave barriers, tariff boundaries and break-even checks passed.')
        return
    records = costs()
    print('Stage A:',len(records),'runs,',sum(r['receipts'] for r in records),'requests,',
          sum(r['usd'] for r in records),'USD,',sum(r['rmb'] for r in records),'CNY')
    if args.costs_only:
        writecsv(R/'costs.csv',records)
        return
    cost = {(r['arm'],r['stage']):r for r in records}
    systems,summary,curves = [],[],[]
    pools = list(NEW)
    if (CACHE/'TAU-Airline50-strict'/'design.json').exists():
        pools.append('TAU-Airline50-strict')
    if (CACHE/'TAU-Airline50-listed'/'design.json').exists():
        pools.append('TAU-Airline50-listed')
    for pool in pools:
        s,a,c = evaluate(pool,cost)
        print(pool,len(s),'system-level estimates,',len(a),'budget summaries,',len(c),'lifecycle estimates')
        systems.extend(s)
        summary.extend(a)
        curves.extend(c)
    assert len(curves) == 50*sum(r['agents']>0 for r in summary)
    assert len({(r['pool'],r['k'],r['agent'],r['method']) for r in systems})==len(systems)
    writecsv(R/'costs.csv',records)
    writecsv(R/'runtime_systems.csv',systems)
    writecsv(R/'hal_runtime_cost_audit.csv',summary)
    writecsv(R/'hal_lifecycle_breakeven.csv',curves)
    (R/'runtime_protocol.md').write_text(protocol(records,summary))


if __name__ == '__main__':
    main()
