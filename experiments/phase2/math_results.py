"""Read only fully paired MATH-500 groups. The primary labels remain the original Math-Verify scores."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from statistics_p2 import divide, mean, scores, token_cost

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "math500_control"))
import run_math500 as m

# Sensitivity analysis only. These boxes clearly match the question despite extra formatting.
SENSITIVITY = {
    "Baseline-Think": {296: "选项 B 与对应方程", 379: "年级后缀", 398: "姓名后附收入",
                       408: "列向量的 LaTeX 行距与分数写法"},
    "Baseline-NoThink": {419: "列向量写成坐标"},
}


def group_rows(model, group, items):
    base = m.folder(model, group, 500)
    rows = {}
    for attempt in range(5):
        path = base if not attempt else base.with_name(f"{base.name}-retry{attempt}")
        cfg = json.loads((path / "run.json").read_bytes())
        target, think, cap = m.PLANS[model][group]
        assert (cfg["dataset_sha256"], cfg["model"], cfg["group"], cfg["target"], cfg["thinking"],
                cfg["max_tokens"], cfg["template"]) == (m.DIGEST, model, group, target, think, cap, m.template(target))
        for f in sorted((path/"tasks").glob("*.json")):
            r = json.loads(f.read_bytes())
            if r["status"] != "ok":
                continue
            i = r["index"]
            assert i not in rows and r["source_run"] == path.name
            assert all(r[k] == items[i][k] for k in ("unique_id", "level", "subject"))
            assert r["http_status"] == 200 and r["model_returned"] == model
            assert r["completion_tokens"] == r["reasoning_tokens"] + r["visible_tokens"] <= cap
            if not think:
                assert r["reasoning_tokens"] == 0
            if target:
                s = r["response"].strip()
                valid = (s.isascii() and s.isdecimal() and len(s) <= 3 and int(s) <= 100
                         and r["finish_reason"] != "length")
                assert valid == r["valid"] and r["probability"] == (int(s)/100 if valid else 0)
            else:
                assert m.last_box(r["response"]) == r["boxed_answer"]
                assert r["label"] in (0, 1)
            rows[i] = r
        if len(rows) == 500:
            assert set(rows) == set(range(500))
            return [rows[i] for i in range(500)]
    raise ValueError(f"Incomplete MATH group: {model}, {group}")


def resources(model, group, rows, level):
    def total(key):
        return sum(r[key] or 0 for r in rows)
    cost = token_cost(total("prompt_tokens"), total("cache_hit"), total("completion_tokens"))
    return dict(model=model, group=group, level=level, n=len(rows), prompt_tokens=total("prompt_tokens"),
                reasoning_tokens=total("reasoning_tokens"), visible_tokens=total("visible_tokens"),
                completion_tokens=total("completion_tokens"), cached=total("cache_hit"), cost_proxy=cost,
                seconds=total("elapsed_seconds"), seconds_per_task=total("elapsed_seconds") / len(rows),
                truncated=sum(r["finish_reason"] == "length" for r in rows),
                valid=sum(r.get("valid", r.get("boxed_answer") is not None) for r in rows),
                score=mean(r.get("probability", r.get("label")) for r in rows),
                request_retries=sum(len(r["failures"]) for r in rows))


def summarize(model, items):
    groups = {g: group_rows(model, g, items) for g in m.PLANS[model]}
    usage, metrics, pairs, ratios, audit = [], [], [], [], []
    for group, rows in groups.items():
        target = m.PLANS[model][group][0]
        for level in range(6):
            observed = [r for r in rows if not level or r["level"] == level]
            usage.append(resources(model, group, observed, level))
            if not target:
                continue
            base = [groups[target][r["index"]] for r in observed]
            y = [b["label"] for b in base]
            p = [r["probability"] for r in observed]
            ok = [r["valid"] for r in observed]
            z = [int(b["label"] or b["index"] in SENSITIVITY.get(target, {})) for b in base]
            alt = scores(z, p, ok)
            metrics.append(dict(model=model, assessment=group, target=target, level=level, **scores(y,p,ok),
                                truncated=usage[-1]["truncated"], sensitivity_real=alt["real"],
                                sensitivity_bias_pp=alt["bias_pp"], sensitivity_auroc=alt["auroc"]))
            if group == "Assess-Think-Full":
                a = np.asarray([r["reasoning_tokens"] for r in observed])
                b = np.asarray([r["reasoning_tokens"] for r in base])
                dist = a[b>0] / b[b>0]
                quant = dict(zip(("p10","p25","p50","p75","p90","p95"), np.quantile(dist,[.1,.25,.5,.75,.9,.95]).tolist()))
                ratios.append(dict(level=level, n=len(a), n_ratio=len(dist), read=int(a.sum()), solve=int(b.sum()),
                                   ratio=float(a.sum()/b.sum()), **quant, pair_mean=float(np.mean(dist)),
                                   ge_half=float(np.mean(dist >= .5)), ge_one=float(np.mean(dist >= 1)),
                                   gt_two=float(np.mean(dist > 2)), rank_corr=float(spearmanr(a,b).statistic),
                                   box=sum(r["hidden_box"] for r in observed),
                                   correct_box=sum(bool(r["hidden_box_correct"]) for r in observed)))
        for r in rows:
            i = r["index"]
            if not target:
                if not r["label"] and model == m.DS:
                    audit.append(dict(model=model, group=group, index=i, unique_id=r["unique_id"],
                                      reference=items[i]["answer"], candidate=r["boxed_answer"],
                                      equivalent_variant=SENSITIVITY[group].get(i)))
                continue
            b = groups[target][i]
            pairs.append(dict(model=model, assessment=group, target=target, index=i, unique_id=r["unique_id"],
                              subject=r["subject"], level=r["level"], label=b["label"], p=r["probability"],
                              valid=r["valid"], read_finish=r["finish_reason"], solve_finish=b["finish_reason"],
                              source_read=r["source_run"], source_solve=b["source_run"],
                              reasoning_ratio=divide(r["reasoning_tokens"], b["reasoning_tokens"]),
                              **{f"{side}_{key}":row[key] for row,side in ((r,"read"),(b,"solve"))
                                 for key in ("prompt_tokens", "visible_tokens", "reasoning_tokens", "elapsed_seconds")}))
    return dict(math_levels=metrics, math_resources=usage, math_pairs=pairs, math_reasoning=ratios, math_audit=audit)


def analyze_math(ds_only=False):
    items = m.data()
    result = summarize(m.DS, items)
    if not ds_only:
        local = summarize(m.QWEN, items)
        for k in result:
            result[k].extend(local[k])
    return result
