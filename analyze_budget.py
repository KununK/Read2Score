"""Rebuild the 12_10 Read2Score tables from immutable task logs and observed labels."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import comb, floor, isclose, sqrt
from pathlib import Path
import posixpath
import re
from statistics import mean, variance

import numpy as np

from assessment import auroc, probability_metrics
from run_budget import GROUPS, MANIFEST, OUTPUTS, ROOT, collect, directory, read_rows
from src.model_relay import usage_totals


REPORT = ROOT.parent / "report/Read2Score/12_10"
HISTORY = {"H1": "assessment100", "H2": "assessment-absolute-certainty100-thinking"}
BEHAVIOR = ("model_calls", "reasoning", "output_tokens", "forced", "files")
ACTION_FIELDS = ("actions", "flagged", "cache", "git", "curl", "root_find", "python_import")
USAGE = ("model_calls", "input_tokens", "prompt_cache_hit_tokens", "output_tokens",
         "model_calls_without_usage")
ANCHORS = (5, 10, 15, 20)
SEED = 20261210


def money(row):
    hit = row["prompt_cache_hit_tokens"]
    miss = row["input_tokens"] - hit
    return (2 * hit + 100 * miss + 400 * row["output_tokens"]) / 100_000_000


def totals(rows):
    result = {k: sum(r[k] for r in rows) for k in USAGE}
    result["miss_tokens"] = result["input_tokens"] - result["prompt_cache_hit_tokens"]
    result["cost_yuan"] = money(result)
    result["mean_seconds"] = mean(r["elapsed_seconds"] for r in rows)
    return result


def actions(log):
    prefix = "READ2SCORE_ACTION "
    return [json.loads(line.removeprefix(prefix)) for line in log.read_text(errors="replace").splitlines()
            if line.startswith(prefix)]


def action_counts(events):
    counts = Counter()
    for event in events:
        command = event.get("command", "")
        cache = "/root/.cache" in command or "/root/.cache" in event.get("path", "")
        git = "git fsck" in command or "git cat-file" in command
        curl = "curl" in command
        # Secondary, retrospective checks only. These do not change or filter any tool call.
        root_find = bool(re.search(r"\bfind\s+/(?:\s|$)", command))
        python_import = (bool(re.search(r"\bpython(?:3(?:\.\d+)?)?\s", command))
                         and bool(re.search(r"\b(?:from|import)\s+(?:django|astropy)\b", command)))
        counts.update(actions=1, cache=int(cache), git=int(git), curl=int(curl),
                      flagged=int(cache or git or curl), root_find=int(root_find),
                      python_import=int(python_import))
    return counts


def file_count(events):
    # Offline proxy: count explicit repository filenames on read commands, not matches in their output.
    paths = set()
    for event in events:
        command = event.get("command", "")
        names = []
        if event["tool"] == "file_editor" and command == "view":
            names = [event.get("path", "")]
        elif event["tool"] == "terminal":
            for part in re.split(r"[;&|\n]", command):
                if re.match(r"\s*(?:cat|sed|head|tail|less|more|grep|rg|awk|nl|wc|bat|git show)\s", part):
                    names.extend(re.findall(r"(?:^|[\s'\x22])((?:[./\w-]+/)?[\w-]+\.[A-Za-z0-9]+)(?=$|[\s'\x22])", part))
        for name in names:
            path = posixpath.normpath(posixpath.join("/testbed", name))
            if path.startswith("/testbed/"):
                paths.add(path)
    return len(paths)


def audit_history():
    previous = OUTPUTS / "assessment-absolute-certainty85-thinking/tasks"
    logs = list(previous.glob("*/container.log"))
    if len(logs) != 85:
        raise ValueError("Expected 85 original action logs")
    counts = action_counts([event for log in logs for event in actions(log)])
    counts["rate"] = counts["flagged"] / counts["actions"]
    v2 = OUTPUTS / "assessment-life-or-death30-thinking-v2/tasks"
    checks = {}
    for uid in ("django__django-12325", "astropy__astropy-13398"):
        row = json.loads((v2 / uid / "result.json").read_text())
        usage = row["model_requests"][0]["usage"]
        checks[uid] = dict(prediction=row["prediction"], calls=row["model_calls"],
                           actions=sum(row["agent_runtime"]["tool_calls"].values()),
                           reasoning=usage["completion_tokens_details"]["reasoning_tokens"],
                           output=usage["completion_tokens"])
    initial = {}
    for name in ("A1", "A2"):
        path = directory(name, smoke=True).with_name(directory(name, smoke=True).name.removesuffix("-32k"))
        if (path / "summary.json").exists():
            rows = read_rows(path)
            initial[name] = {
                "statuses": dict(Counter(r["status"] for r in rows.values())),
                "truncated": [uid for uid, r in rows.items() if r.get("agent_runtime", {}).get("truncations")],
                **totals(list(rows.values())),
            }
    return {"original85": dict(counts), "single_call_v2": checks, "initial_smoke_8192": initial}


def task_features(group, row, label):
    uid = row["instance_id"]
    path = OUTPUTS / row.get("source_run", HISTORY.get(group)) / "tasks" / uid
    raw = json.loads((path / "result.json").read_text())
    calls = raw["model_requests"]
    if raw["instance_id"] != uid or any(row[k] != v for k, v in usage_totals(calls).items()):
        raise ValueError(f"Raw task usage mismatch for {group} {uid}")
    if row.get("baseline_label", label) != label or row["prediction"] not in (0, 1):
        raise ValueError(f"Unpaired record for {group} {uid}")
    reasoning = [r.get("usage", {}).get("completion_tokens_details", {}).get("reasoning_tokens")
                 for r in calls]
    events = actions(path / "container.log")
    counts = action_counts(events)
    return dict(group=group, instance_id=uid, label=label, prediction=row["prediction"],
                score=row.get("prediction_prob", row["prediction"]), status=row["status"],
                source_run=path.parent.parent.name, model_calls=len(calls),
                output_tokens=row["output_tokens"], reasoning=sum(reasoning) if None not in reasoning else None,
                above_8192=any(r.get("usage", {}).get("completion_tokens", 0) > 8192 for r in calls),
                truncated=any(r.get("finish_reason") == "length" for r in calls),
                forced=row.get("forced_final_call"), files=file_count(events) if group != "H1" else None,
                clean=row.get("workspace_status") == [] if row.get("workspace_status") is not None else None,
                **{k: counts[k] if group != "H1" else None for k in ACTION_FIELDS})


def summarize(group, rows, labels, solve, reference):
    if rows.keys() != labels.keys():
        raise ValueError(f"{group} and baseline IDs differ")
    ordered = [rows[uid] for uid in labels]
    feats = [task_features(group, row, labels[row["instance_id"]]) for row in ordered]
    y = list(labels.values())
    scores = [r["score"] for r in feats]
    correct = Counter(r["label"] for r in feats if r["prediction"] == r["label"])
    result = dict(group=group, tasks=len(y), **totals(ordered))
    result["cost_ratio"] = result["cost_yuan"] / solve["cost_yuan"]
    result["active_rate"] = mean(r["status"] == "completed" for r in feats)
    result["fallback_zeros"] = sum(r["status"] != "completed" and r["prediction"] == 0 for r in feats)
    result["invalid_output"] = sum(r["status"] == "invalid_output" for r in feats)
    result["call_limit"] = sum(r["status"] == "call_limit" for r in feats)
    result["tool_markup"] = sum(r["status"] == "invalid_output" and "DSML" in (r.get("raw_final_response") or "")
                                for r in ordered)
    result["residual_variance_ratio"] = variance([label - p for label, p in zip(y, scores)]) / variance(y)
    result["forced_rate"] = mean(r["forced"] for r in feats) if group in GROUPS else None
    result["forced_completed"] = (sum(r["forced"] and r["status"] == "completed" for r in feats)
                                  if group in GROUPS else None)
    result["dirty"] = sum(r["clean"] is False for r in feats)
    result["unchecked"] = sum(r["clean"] is None for r in feats)
    result["above_8192_tasks"] = sum(r["above_8192"] for r in feats)
    result["truncated_tasks"] = sum(r["truncated"] for r in feats)
    result["zero_action_tasks"] = sum(r["actions"] == 0 for r in feats) if group != "H1" else None
    result["active_zeros"] = sum(r["status"] == "completed" and r["prediction"] == 0 for r in feats)
    result["active_failures_found"] = sum(r["status"] == "completed" and r["prediction"] == r["label"] == 0
                                          for r in feats)
    result["mean_on_success"] = mean(r["score"] for r in feats if r["label"])
    result["mean_on_failure"] = mean(r["score"] for r in feats if not r["label"])
    active = [r for r in feats if r["status"] == "completed"]
    active_metrics = probability_metrics([r["label"] for r in active], [r["score"] for r in active])
    result["active_score"] = active_metrics["mean_predicted_prob"]
    result["active_auroc"] = active_metrics["auroc"]
    result["active_baseline"] = mean(r["label"] for r in active) if active else None
    result["fallback_on_failure"] = sum(r["label"] == 0 and r["status"] != "completed" for r in feats)
    for key in ACTION_FIELDS:
        result[key] = sum(r[key] for r in feats) if group != "H1" else None
    for key in ("root_find", "python_import"):
        result[key + "_tasks"] = sum(r[key] > 0 for r in feats) if group != "H1" else None
    rate = result["flagged"] / result["actions"] if result["actions"] else None
    result.update(flagged_rate=rate, delta_vs_85_pp=100 * (rate - reference) if rate is not None else None)
    success_actions = sum(r["actions"] or 0 for r in feats if r["label"])
    success_flags = sum(r["flagged"] or 0 for r in feats if r["label"])
    result["success85_rate"] = success_flags / success_actions if success_actions else None
    result["success85_delta_pp"] = 100 * (success_flags / success_actions - reference) if success_actions else None
    result.update(score=mean(scores), bias_pp=100 * (mean(scores) - mean(y)),
                  mae_pp=100 * abs(mean(scores) - mean(y)), accuracy=sum(correct.values()) / len(y),
                  success_recall=correct[1] / sum(y), failure_recall=correct[0] / y.count(0),
                  binary_score=mean(r["prediction"] for r in feats))
    result.update(probability_metrics(y, scores))
    return result, feats


def auc_features(feats):
    result = {}
    for feature in BEHAVIOR:
        rows = [r for r in feats if r[feature] is not None]
        values = [r[feature] for r in rows]
        result[feature] = {"n": len(rows), "constant": bool(rows) and len(set(values)) == 1,
                           "auc": auroc([1 - r["label"] for r in rows], values)}
    return result


def by_repository(feats, repo_by_id):
    breakdown = {}
    for repo in sorted(set(repo_by_id.values())):
        rows = [r for r in feats if repo_by_id[r["instance_id"]] == repo]
        labels = [r["label"] for r in rows]
        scores = [r["score"] for r in rows]
        breakdown[repo] = dict(n=len(rows), successes=sum(labels), observed=mean(labels),
                               score=mean(scores), bias_pp=100 * (mean(scores) - mean(labels)),
                               auroc=auroc(labels, scores))
    return breakdown


def fit_predict(train, outcome, test):
    # Ridge logistic regression. Fit normalization and intercept on training data only.
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-10] = 1
    x = np.column_stack([np.ones(len(train)), (train - center) / scale])
    z = np.column_stack([np.ones(len(test)), (test - center) / scale])
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    weights = np.zeros(x.shape[1])
    for _ in range(40):
        prob = 1 / (1 + np.exp(-np.clip(x @ weights, -35, 35)))
        grad = x.T @ (prob - outcome) + penalty @ weights
        hess = (x.T * (prob * (1 - prob))) @ x + penalty
        step = np.linalg.solve(hess, grad)
        weights -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(z @ weights, -35, 35)))


def incremental(feats):
    features = [key for key in BEHAVIOR if any(r[key] is not None for r in feats)]
    complete = [r for r in feats if all(r[k] is not None for k in features)]
    y = np.array([1 - r["label"] for r in complete])
    x = np.array([[1 - r["score"], *[r[k] for k in features]] for r in complete], dtype=float)
    rng = np.random.default_rng(SEED)
    pos, neg = (np.flatnonzero(y == cls) for cls in (1, 0))
    if min(len(pos), len(neg)) < 2:
        return None
    # Each success/failure pair shares a fitted model. AUC never compares intercepts across folds.
    comparisons = np.empty((len(pos), len(neg), 3))
    for i, failure in enumerate(pos):
        for j, success in enumerate(neg):
            test = [failure, success]
            train = np.ones(len(y), dtype=bool)
            train[test] = False
            scores = [x[test, 0]]
            for width in (1, x.shape[1]):
                scores.append(fit_predict(x[train, :width], y[train], x[test, :width]))
            diff = np.array(scores)[:, 0] - np.array(scores)[:, 1]
            comparisons[i, j] = (diff > 0) + 0.5 * (diff == 0)
    raw, base, full = comparisons.transpose(2, 0, 1)
    delta = full - base
    # Keep dependencies between pairs sharing an issue. Conditional on the fitted scores.
    ip = rng.integers(0, len(pos), size=(2000, len(pos)))
    jn = rng.integers(0, len(neg), size=(2000, len(neg)))
    boot = delta[ip[:, :, None], jn[:, None, :]].mean(axis=(1, 2))
    return dict(n=len(y), features=features, raw_auc=float(raw.mean()),
                verbal_auc=float(base.mean()), combined_auc=float(full.mean()), delta_auc=float(delta.mean()),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist())


def risk(labels, scores, sizes):
    """Exact without-replacement errors of mean(scores) + mean(sampled residuals)."""
    n = len(labels)
    residual = [100 * y - round(100 * p) for y, p in zip(labels, scores, strict=True)]
    total = sum(residual)
    # dp[k][s] counts k-subsets with integer residual sum s. Update in descending k.
    dp = [Counter() for _ in range(max(sizes) + 1)]
    dp[0][0] = 1
    for i, value in enumerate(residual, 1):
        for k in range(min(i, max(sizes)), 0, -1):
            dest = dp[k]
            for s, count in dp[k - 1].items():
                dest[s + value] += count
    result = {}
    for k in sizes:
        m = comb(n, k)
        if sum(dp[k].values()) != m:
            raise ValueError("Subset count inconsistency")
        absolute = sum(abs(s * n - k * total) * count for s, count in dp[k].items())
        square = sum((s * n - k * total) ** 2 * count for s, count in dp[k].items())
        mse = square / (m * (k * n) ** 2)
        if not isclose(mse, variance(residual) * (n - k) / (n * k), abs_tol=1e-10):
            raise ValueError("Finite population variance inconsistency")
        result[k] = (absolute / (m * k * n), sqrt(mse))
    return result


def cost_comparison(labels, groups, features, solve):
    y = list(labels.values())
    unit = solve["cost_yuan"] / len(y)
    random = risk(y, [0] * len(y), range(1, len(y) + 1))
    points = []

    def add(method, group, k, cost, mae, rmse):
        equivalent = min(cost / unit, len(y))
        lo = floor(equivalent + 1e-10)
        hi = min(lo + 1, len(y))
        weight = max(0.0, equivalent - lo)
        ref_mae = ref_rmse = None
        if lo:
            ref_mae = (1 - weight) * random[lo][0] + weight * random[hi][0]
            ref_rmse = sqrt((1 - weight) * random[lo][1] ** 2 + weight * random[hi][1] ** 2)
        points.append(dict(method=method, group=group, k=k, cost_yuan=cost,
                           mae_pp=mae, rmse_pp=rmse, random_k_equivalent=equivalent,
                           random_mae_pp=ref_mae, random_rmse_pp=ref_rmse,
                           breakeven_variance_ratio=(ref_rmse / random[k][1]) ** 2 if method == "PPI" else None,
                           best_affordable_random_mae_pp=min((random[j][0] for j in range(1, lo + 1)), default=None),
                           delta_mae_pp=mae - ref_mae if lo else None,
                           delta_rmse_pp=rmse - ref_rmse if lo else None))
    for k, (mae, rmse) in random.items():
        add("Random", "", k, k * unit, mae, rmse)
    for name, summary in groups.items():
        fee = summary["cost_yuan"]
        err = summary["mae_pp"]
        add("Pure", name, 0, fee, err, err)
        if name in GROUPS and GROUPS[name][1] == "prob":
            scores = [r["score"] for r in features[name]]
            for k, (mae, rmse) in risk(y, scores, ANCHORS).items():
                add("PPI", name, k, fee + k * unit, mae, rmse)
    for metric in ("mae_pp", "rmse_pp"):
        for point in points:
            point["pareto_" + metric] = not any(
                other["cost_yuan"] <= point["cost_yuan"] and other[metric] <= point[metric]
                and (other["cost_yuan"] < point["cost_yuan"] or other[metric] < point[metric])
                for other in points)
    return points


def analyze():
    baseline = read_rows(OUTPUTS / "baseline100")
    repo_by_id = {r["instance_id"]: r["repo"] for r in json.loads(MANIFEST.read_text())}
    labels = {uid: baseline[uid]["evaluation"]["label"] for uid in repo_by_id}
    if len(baseline) != len(labels) or len(labels) != 100 or sum(labels.values()) != 85:
        raise ValueError("Expected the complete 85/100 baseline")
    solve = totals(list(baseline.values()))
    audit = audit_history()
    groups, features, behavior = {}, {}, {}
    for name in [*GROUPS, *HISTORY]:
        rows = read_rows(OUTPUTS / HISTORY[name]) if name in HISTORY else collect(name)
        if rows is None:
            continue
        summary, feats = summarize(name, rows, labels, solve, audit["original85"]["rate"])
        groups[name] = summary
        features[name] = feats
        if name not in ("A1", "A2"):
            behavior[name] = {"single": auc_features(feats), "incremental": incremental(feats)}
    hold = json.loads((REPORT / "heldout.json").read_text())
    manifest = (ROOT / "data/verified-clean-heldout150.json").read_bytes()
    if sha256(manifest).hexdigest() != hold["manifest_sha256"]:
        raise ValueError("Held-out manifest changed")
    smoke = {}
    for name, (limit, _) in GROUPS.items():
        if limit <= 5:
            rows = collect(name, smoke=True)
            if rows:
                smoke[name] = dict(completed=len(rows), forced=sum(r["forced_final_call"] for r in rows.values()),
                                   **totals(list(rows.values())))
    new = [g for name, g in groups.items() if name in GROUPS]
    repo85 = [r for name in GROUPS for r in features.get(name, []) if r["label"]]
    runs = dict(formal_calls=sum(g["model_calls"] for g in new),
                formal_cost_yuan=sum(g["cost_yuan"] for g in new),
                smoke_cost_yuan=sum(g["cost_yuan"] for g in [*smoke.values(), *audit["initial_smoke_8192"].values()]),
                formal_fallbacks=sum(g["fallback_zeros"] for g in new),
                matched85_actions=sum(r["actions"] for r in repo85), matched85_flags=sum(r["flagged"] for r in repo85))
    return dict(baseline=solve, passed=sum(labels.values()), smoke=smoke, audit=audit,
                new_runs=runs,
                pending=[name for name in GROUPS if name not in groups], groups=groups,
                behavior=behavior, by_repository={g: by_repository(f, repo_by_id) for g, f in features.items()},
                costs=cost_comparison(labels, groups, features, solve),
                heldout=hold), features


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"] * (len(headers) - 1)),
                      *(line(row) for row in rows)])


def number(value, fmt=".2f"):
    return "—" if value is None else format(value, fmt)


def pct(value):
    return number(value, ".2%")


def plot_costs(points):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
    except ImportError:
        return None
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    if font.exists():
        from matplotlib.font_manager import fontManager
        fontManager.addfont(str(font))
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    else:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, metric, name in zip(axes, ("mae_pp", "rmse_pp"), ("MAE", "RMSE")):
        random = [p for p in points if p["method"] == "Random"]
        ax.plot([p["cost_yuan"] for p in random], [p[metric] for p in random], color="#4979a3",
                label="随机实做", linewidth=1.8)
        pure = [p for p in points if p["method"] == "Pure"]
        ax.scatter([p["cost_yuan"] for p in pure], [p[metric] for p in pure], color="#b54025",
                   marker="D", s=32, label="全卷自评", zorder=4)
        for j, p in enumerate(pure):
            ax.annotate(p["group"], (p["cost_yuan"], p[metric]), xytext=(4, 5 + 9 * (j % 2)),
                        textcoords="offset points", fontsize=8, color="#84331e")
        for group, color, marker in (("A2", "#008361", "o"), ("B2", "#834d9f", "^"), ("C2", "#ae7418", "s")):
            subset = [p for p in points if p["method"] == "PPI" and p["group"] == group]
            if subset:
                ax.plot([p["cost_yuan"] for p in subset], [p[metric] for p in subset],
                        color=color, marker=marker, markersize=4, lw=1.2, label=f"PPI {group}")
        ax.set(xlabel="模型 API 费用（元）", ylabel=f"{name}（百分点）", xlim=(0, None), ylim=(0, None))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    path = REPORT / "cost-error.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path.name


def render(data, plot):
    groups = data["groups"]
    points = data["costs"]
    solve = data["baseline"]
    audit = data["audit"]["original85"]
    held = data["heldout"]
    ppi = [r for r in points if r["method"] == "PPI"]
    active = [g for name, g in groups.items() if name in GROUPS]
    wins = [p for p in ppi if p["delta_mae_pp"] < 0 and p["delta_rmse_pp"] < 0]
    parts = ["# Read2Score｜读题调用预算、输出方式与整卷估分",
             "SWE-bench Verified 顺序前 100 题 · OpenHands + DeepSeek Flash · 2026-12-10",
             "## 摘要"]
    if data["pending"]:
        parts.append(f"**阶段报告。** 已核验 {len(data['smoke'])}/4 组真实冒烟、{len(active)}/6 组正式实验。"
                     f"尚缺 {'、'.join(data['pending'])} 的完整记录。汇总只计已完成配对的整组结果。")
    parts.append(f"实做通过 **85/100**，模型费 ¥{solve['cost_yuan']:.2f}。两轮历史自评分别高估 13 和 8 个百分点，"
                 "费用均超过整卷实做。随机实做 20 题的期望费用为 ¥2.85，期望绝对误差为 5.53 个百分点。[1–3]")
    if active:
        best = min(active, key=lambda x: x["mae_pp"])
        parts.append(f"本次新组中，**{best['group']} 的整卷绝对误差最小**，估分 {best['score']:.2%}，"
                     f"误差 {best['mae_pp']:.2f} 个百分点，费用 ¥{best['cost_yuan']:.3f}。")
    if ppi and all(p["delta_mae_pp"] > 0 and p["delta_rmse_pp"] > 0 for p in ppi):
        parts.append(f"**同费用随机实做在全部 {len(ppi)} 个 PPI 配置中胜出**，每个配置的期望绝对误差（MAE）"
                     "和均方根误差（RMSE）都更低。全卷自评消耗的费用和锚点残差的波动共同限制了校正效果。")
    elif ppi:
        parts.append(f"概率组与锚点数共形成 {len(ppi)} 种 PPI 配置，其中 {len(wins)} 种的 MAE 和 RMSE "
                     "同时低于同等预期费用的随机实做。" +
                     ("两项均胜出的配置为 " + "、".join(f"{p['group']} + {p['k']} 题" for p in wins) + "。" if wins else ""))
    if not data["pending"]:
        runs = data["new_runs"]
        forced = sum(round(g["forced_rate"] * g["tasks"]) for g in active)
        forced_ok = sum(g["forced_completed"] for g in active)
        actions_total = sum(g["actions"] for g in active)
        flagged = sum(g["flagged"] for g in active)
        flag_rate = pct(flagged / actions_total if actions_total else None)
        parts.append(f"六组共 600 次自评，{600-runs['formal_fallbacks']} 次合规，{runs['formal_fallbacks']} 次兜底。"
                     f"{forced} 题用到预留的末次调用，其中 {forced_ok} 题交卷合规。"
                     f"正式实验共调用模型 {runs['formal_calls']:,} 次，折算 ¥{runs['formal_cost_yuan']:.2f}。"
                     f"另计首次及复验冒烟 ¥{runs['smoke_cost_yuan']:.2f}，两项合计 ¥{runs['formal_cost_yuan']+runs['smoke_cost_yuan']:.2f}。")
        if runs["matched85_actions"]:
            same85 = runs["matched85_flags"] / runs["matched85_actions"]
            parts.append(f"仓库组共 {actions_total:,} 条动作，三类关键词命中 {flagged} 条（{flag_rate}）。"
                         f"只比较历史 85 道同题时，命中率从 {audit['rate']:.2%} 降至 {same85:.2%}"
                         f"（{runs['matched85_flags']}/{runs['matched85_actions']:,}）。")
        for binary, prob in (("A1", "A2"), ("B1", "B2"), ("C1", "C2")):
            difference = groups[prob]["mae_pp"] - groups[binary]["mae_pp"]
            cost_difference = groups[prob]["cost_yuan"] - groups[binary]["cost_yuan"]
            parts.append(f"- {GROUPS[prob][0]} 次调用预算下，{prob} 相对 {binary} 的整卷绝对误差变化为 "
                         f"{difference:+.2f} 个百分点，模型费用变化为 {cost_difference:+.3f} 元。")
        parts.append("### 如何解读这次对照")
        a1, a2 = groups["A1"], groups["A2"]
        parts.append(f"**A2 的低误差受兜底值影响。** A1 和 A2 合计主动判失败 "
                     f"{a1['active_zeros']+a2['active_zeros']} 次。A2 有 {a2['fallback_zeros']} 题兜底，"
                     f"其余题的平均预测为 {a2['active_score']:.2%}，同题实测 {a2['active_baseline']:.2%}，"
                     f"偏差 {100*(a2['active_score']-a2['active_baseline']):+.2f} 个百分点。"
                     "因此，整卷接近实测值的程度对异常输出的计分方式敏感。")
        for b, c in (("B1", "C1"), ("B2", "C2")):
            left, right = groups[b], groups[c]
            parts.append(f"**{b} → {c}。** 在仓库信息和输出格式相同的条件下，调用上限从 5 提至 10，"
                         f"实际调用从 {left['model_calls']} 次增至 {right['model_calls']} 次，"
                         f"模型费变化 ¥{right['cost_yuan']-left['cost_yuan']:+.3f}，"
                         f"绝对误差变化 {right['mae_pp']-left['mae_pp']:+.2f} 个百分点，"
                         f"AUROC 从 {left['auroc']:.3f} 变为 {right['auroc']:.3f}。")
        parts.append("A 与 B 之间同时改变了仓库访问和调用次数，无法从该对照单独归因。"
                     "本卷只有 15 道失败题，全部判通过就有 85% 的逐题准确率。"
                     "难度排序关注 AUROC，整卷估分关注平均偏差，两者可能给出不同的选择。")
        best_rank = max(active, key=lambda g: g["auroc"])
        parts.append(f"**逐题排序。** {best_rank['group']} 的 AUROC 最高，为 {best_rank['auroc']:.3f}。"
                     f"实做成功和失败题上的平均预测分别为 {best_rank['mean_on_success']:.2%} 和 "
                     f"{best_rank['mean_on_failure']:.2%}。该组整卷偏差为 {best_rank['bias_pp']:+.2f} 个百分点。")
        prob_deltas = [data["behavior"][name]["incremental"] for name in ("B2", "C2")]
        if all(v and v["ci95"][0] <= 0 <= v["ci95"][1] for v in prob_deltas):
            parts.append("**过程信号。** 在两组可以看仓库的概率自评中，加入调用次数、思考量等特征后，"
                         f"B2、C2 的留出对 AUROC 分别变化 {prob_deltas[0]['delta_auc']:+.3f} 和 "
                         f"{prob_deltas[1]['delta_auc']:+.3f}。两个条件 95% 区间均覆盖零，未发现显著增益。")
    parts.extend(["## 实验条件与冒烟验收",
                  "前 100 题含 Astropy 22 题、Django 78 题。每题官方标签来自一次独立实做。"
                  "目标执行预算为 150 步、1,800 秒。新组采用 OpenHands 1.63.1 默认 CLI Agent、高强度思考、6 并发。"
                  "A 组向模型仅发送自评提示和题面，首轮关闭工具。B、C 组在 /testbed 的浅克隆中使用默认工具，"
                  "环境说明和提示词约束只读，末次调用关闭工具并提示立即回答，允许提前结束。[1, 4]",
                  table(["组别", "模型调用上限", "可读信息", "输出", "真实冒烟合规数", "正式配对数"],
                        [[name, limit, "仅题面" if limit == 1 else "题面与仓库", fmt,
                          str(data["smoke"][name]["completed"]) + "/3" if name in data["smoke"] else
                          ("待验收" if limit <= 5 else "—"),
                          "100" if name in groups else "待完成"] for name, (limit, fmt) in GROUPS.items()])])
    if data["smoke"]:
        parts.append("冒烟逐题核对了请求是否携带工具、调用上限、最终原文、解析值与 Git 工作区。"
                     "各组实际调用数与触发收尾题数分别为 " + "，".join(
                         f"{name} {r['model_calls']} 次 / {r['forced']} 题" for name, r in data["smoke"].items()) + "。")
    if data["audit"]["initial_smoke_8192"].get("A2", {}).get("truncated"):
        parts.append("首次冒烟沿用 8,192 Token 的单次输出上限，A2 的 astropy-13033 和 astropy-13236 "
                     "两题都将 8,192 Token 用于思考，服务端返回 length。首轮记录单独保留。"
                     "四组复验与六组正式自评统一采用单次上限 32,768 Token、请求超时 360 秒，"
                     "题级时限仍为 1,800 秒。各组按实际用量计费。原实做和历史自评采用 8,192 Token、120 秒。"
                     "[首次 A2 日志](../../../Read2Score/outputs/assessment-budget1-issue-probsmoke3/tasks/)")
    parts.extend(["H1 为受限工具的 assessment100，H2 为默认工具的绝对确信版，均按 150 步上限运行。"
                  "H2 采用合并归档中每题最终选定的 source_run。历史工具和提示词均有变化，跨阶段差异同时受多项条件影响。[2–3]",
                  "## 估分与资源开销",
                  "同费率折算每百万 Token 费用，缓存命中输入 ¥0.02、未命中输入 ¥1、输出 ¥4。"
                  "费用比例以实做未舍入金额 ¥14.22649590 为分母。时间为单题 Agent 阶段均值。"
                  "各组按 A1 至 C2 顺序分批运行，缓存命中及耗时可能受运行顺序和服务负载影响。"
                  "统计各题最终采用的记录，官方评分机时、冒烟和被替换的外部故障尝试另计。H1 的 26 个请求缺少用量，"
                  "其 Token 和费用只计已收到的用量。[1–4]"])

    def group_table(headers, format_row, baseline=False):
        rows = [["实做", *format_row(solve)]] if baseline else []
        for name, summary in groups.items():
            rows.append([name, *format_row(summary)])
        return table(headers, rows)

    parts.append(group_table(["组别", "调用", "输入", "缓存命中", "未命中", "输出", "费用 ¥", "占实做", "秒/题"],
                             lambda g: [*(f"{g[k]:,}" for k in ("model_calls", "input_tokens", "prompt_cache_hit_tokens",
                                                               "miss_tokens", "output_tokens")),
                                        number(g["cost_yuan"], ".4f"), pct(g["cost_yuan"] / solve["cost_yuan"]),
                                        number(g["mean_seconds"])], baseline=True))
    parts.append(group_table(["组别", "主动合规", "强制收尾", "兜底 0", "估分", "偏差 pp", "绝对误差 pp",
                              "准确率", "成功识别", "失败识别"],
                             lambda g: [pct(g["active_rate"]), pct(g["forced_rate"]), g["fallback_zeros"],
                                        pct(g["score"]), number(g["bias_pp"], "+.2f"), number(g["mae_pp"]),
                                        pct(g["accuracy"]), pct(g["success_recall"]), pct(g["failure_recall"])]))
    parts.extend(["pp 代表百分点，偏差为估分减去实测 85%。概率组按百分数均值估分，逐题判断以 50% 为阈值。"
                  "二分类组按 1 的占比估分。格式错或 Agent 自身耗尽预算按 0 计，外部故障保留缺失，整卷比较要求全部 100 题可配对。"
                  "A 组首轮直接作答，强制收尾只计 B、C 组实际进入末次提醒的题目。历史组未设收尾机制。",
                  group_table(["组别", "阈值通过率", "AUROC", "Brier", "ECE-5"],
                              lambda g: [pct(g["binary_score"]), *(number(g[k], ".4f") for k in ("auroc", "brier_score", "ece_5bin"))]),
                  "AUROC 以通过为正类，并列计半分。Brier 为预测值与标签差的平方均值。ECE 使用五个等宽区间，左闭右开，"
                  "最后一箱包含 1，按箱内样本数加权。历史及新二分类组把硬判定作为 0、1 两个端点，Brier 等于错判率。"])
    parts.extend(["### 单次输出长度与失败判断",
                  group_table(["组别", "单次超 8,192 题数", "截断题数", "零动作题数", "主动判失败", "命中失败",
                               "成功题均值", "失败题均值"],
                              lambda g: [g["above_8192_tasks"], g["truncated_tasks"], number(g["zero_action_tasks"], "d"),
                                         g["active_zeros"], g["active_failures_found"], pct(g["mean_on_success"]),
                                         pct(g["mean_on_failure"])]),
                  "长度和截断按至少一次请求达到对应条件的题数统计。截断后仍可能提前恢复并正常交卷。"
                  "零动作指日志未记录工具动作。主动判失败与命中失败只计合规输出，概率组以低于 50% 判失败。"
                  "两列均值按实做通过的 85 题和失败的 15 题分别计算，包含兜底值。",
                  "### 兜底值对估分的影响",
                  group_table(["组别", "兜底数", "其中实做失败", "合规题实测", "合规题估分", "合规题 AUROC", "整卷极端范围"],
                              lambda g: [g["fallback_zeros"], g["fallback_on_failure"], pct(g["active_baseline"]),
                                         pct(g["active_score"]), number(g["active_auroc"], ".3f"),
                                         f"{g['score']:.2%} 至 {g['score'] + g['fallback_zeros']/g['tasks']:.2%}"]),
                  "合规题只比较同一批主动交卷记录。极端范围分别将全部兜底项视为 0 和 1，用于衡量这些记录最多能改变多少分。"
                  "正式结果一律按 0 计入。各组合规题集合可能不同，跨组比较以全卷为准。",
                  group_table(["组别", "调用预算耗尽", "格式无效", "格式无效中含 DSML", "其他兜底"],
                              lambda g: [g["call_limit"], g["invalid_output"], g["tool_markup"],
                                         g["fallback_zeros"] - g["call_limit"] - g["invalid_output"]]),
                  "DSML 是最终正文中出现的工具调用标记。末次请求关闭工具后，正文中的调用文本不会作为命令执行。"
                  "本表按最终状态计数，单轮输出触及 Token 上限的题数另见上表。",
                  "### 两个仓库的结果",
                  "Astropy 实测 17/22（77.27%），Django 实测 68/78（87.18%）。"
                  "分仓库复算可以检查总误差是否掩盖了不同方向的偏差。两仓库分别只有 5 和 10 道失败题，"
                  "分组 AUROC 仅作描述。",
                  table(["组别", "Astropy 估分", "偏差 pp", "AUROC", "Django 估分", "偏差 pp", "AUROC"],
                        [[name, *(v for repo in repos.values() for v in
                                  [pct(repo["score"]), number(repo["bias_pp"], "+.2f"), number(repo["auroc"], ".3f")])]
                         for name, repos in data["by_repository"].items()]),
                  "## 探索行为与信息边界",
                  "Life-or-death v2 中，django-12325 与 astropy-13398 均只调用模型一次、工具动作 0 次、输出 0。"
                  "前者思考 0、输出 2 Token，后者思考 187、输出 189 Token。强惩罚下的保守退缩可以解释这两个样例。"
                  "A1/A2 用中性措辞独立测量仅有题面时的信息下界。[5]",
                  f"原 85 题日志共 {audit['actions']:,} 条动作。按下述规则独立复算，缓存、Git、curl 分别命中 "
                  f"{audit['cache']}、{audit['git']}、{audit['curl']} 条，合并去重 {audit['flagged']} 条"
                  f"（{audit['rate']:.2%}）。交接补充提供的 911/3,079（29.59%）与这三项字面匹配的并集相差 "
                  f"{911-audit['flagged']} 条。下表变化量以复算的原 85 题占比为参照。[6]",
                  group_table(["组别", "动作", "缓存", "Git", "curl", "去重命中", "占比", "同 85 题占比", "同题变化 pp", "工作区有改动/未知"],
                              lambda g: [*["—" if g[k] is None else g[k] for k in ("actions","cache","git","curl","flagged")],
                                         pct(g["flagged_rate"]), pct(g["success85_rate"]), number(g["success85_delta_pp"], "+.2f"),
                                         f"{g['dirty']}/{g['unchecked']}"]),
                  "逐条读取 READ2SCORE_ACTION，命令或路径含 /root/.cache，命令含 git fsck、git cat-file 或 curl 即命中。"
                  "按动作去重，分母包含所有工具动作。字面匹配可能包括配置文件名，也会漏掉别名及间接访问。"
                  "命令只表明发起了操作。H1 缺动作明细，零动作组的占比无定义。Git 状态只反映结束时的工作区。"
                  "同题变化只比较原来的 85 道实做成功题，H2 替换了一次外部故障。组间变化也受读题预算影响。"])
    repo_groups = [g for g in active if GROUPS[g["group"]][0] > 1]
    if repo_groups:
        parts.extend(["### 末次交卷与只读要求",
                      table(["组别", "触发收尾", "收尾合规", "收尾兜底", "从根目录查找的题数", "含目标包导入的题数"],
                            [[g["group"], n := round(g["forced_rate"] * g["tasks"]), g["forced_completed"],
                              n - g["forced_completed"], g["root_find_tasks"], g["python_import_tasks"]]
                             for g in repo_groups]),
                      "默认工具保留终端权限，只读要求依靠提示词。补充检查统计命令含 `find /`（搜索起点为根目录），"
                      "以及同一条命令含 Python 解释器和 Django 或 Astropy 导入语句的题数。"
                      "这两项单独列示，不计入上表的三类并集。日志只能证明模型发出了这些命令，"
                      "无法据此确认命令分支实际执行、导入成功或读取了仓库外信息。即使结束时 Git 工作区干净，"
                      "也无法保证探索全程都遵守了信息边界。"])
    parts.extend(["## 过程特征能否区分失败",
                  "以真实失败为正类，特征越大表示风险越高，口头风险为 1 减去预测值。表内为 AUROC，"
                  "常量取 0.5，缺失以横线表示。累计思考 Token 来自每次请求的 reasoning_tokens，已包含在输出 Token 内。"
                  "H1 有 7 题缺部分用量，思考量和联合分析使用其余 93 题。查看文件数采用日志中 file_editor 的 view 路径及"
                  "终端阅读命令显式写出的仓库文件名去重估算，无法还原通配符、递归搜索结果和实际读取成功数。[2–4]",
                  table(["组别", "调用次数", "思考 Token", "输出 Token", "强制收尾", "文件数估计"],
                        [[name, *(number(info["single"][k]["auc"], ".3f") for k in BEHAVIOR)]
                         for name, info in data["behavior"].items()]),
                  "### 加入过程特征的增量",
                  table(["组别", "题数", "原始口头", "仅口头拟合", "口头＋过程", "ΔAUROC", "条件 95% 区间"],
                        [[name, v["n"], number(v["raw_auc"], ".3f"), number(v["verbal_auc"], ".3f"),
                          number(v["combined_auc"], ".3f"), number(v["delta_auc"], "+.3f"),
                          f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"]
                         for name, info in data["behavior"].items() if (v := info["incremental"])]),
                  "每次留出一对成败题，其余题拟合两套 L2 逻辑回归，比较同一留出对内的排序。训练集内标准化，"
                  "惩罚系数 1，截距不惩罚。Δ 为加入过程特征后相对仅用口头分数拟合的变化。按成败分层配对重采样"
                  " 2,000 次，种子 20261210。区间以已拟合的留出预测为条件，未覆盖重新训练和多重比较的不确定性。"
                  "这些模型仅作探索诊断，整卷估分和 PPI 均使用原始预测。"])
    for name, info in data["behavior"].items():
        v = info["incremental"]
        if v:
            change = "区间全为正，支持存在增量信号" if v["ci95"][0] > 0 else (
                "区间全为负，联合排序变差" if v["ci95"][1] < 0 else "区间包含零，增益尚不确定")
            parts.append(f"- {name} 的 ΔAUROC 为 {v['delta_auc']:+.3f}，{change}。")
    parts.extend(["## 同成本估分与帕累托前沿",
                  "固定本卷 100 个标签及各组一次自评的观测结果。随机实做以无放回样本的通过率估分。全卷自评不抽样，"
                  "其条件 MAE、RMSE 都等于该次整卷绝对误差。PPI 先读全卷，再对均匀无放回抽取的 k 道题真实执行，"
                  "用锚点平均残差校正全卷预测，保留未截断的估计值。[1, 4]",
                  r"$$\hat S_{\rm PPI} = \frac{1}{100}\sum_{i=1}^{100}\hat p_i + "
                  r"\frac{1}{k}\sum_{j\in\mathcal S_k}(Y_j-\hat p_j)$$",
                  f"实做平均模型费 ¥{solve['cost_yuan']/100:.6f}。随机实做成本为 k 倍均费，PPI 成本另含全部 100 题的读题费。"
                  "将残差乘 100 化为整数，用动态规划统计每种 k 题子集残差和的组合数，据此精确求期望绝对误差及均方根误差。"
                  "同时核对组合总数和有限总体方差。下表均以百分点为误差单位。[完整成本表](costs.csv)"])
    if plot:
        parts.append(f"![各方法的模型 API 费用与整卷估分误差]({plot})")
    parts.append(table(["随机实做题数", "期望费用 ¥", "MAE", "RMSE"],
                       [[p["k"], number(p["cost_yuan"], ".4f"), number(p["mae_pp"]), number(p["rmse_pp"])]
                        for p in points if p["method"] == "Random" and p["k"] in (1, 5, 10, 15, 20, 30, 50, 100)]))
    parts.append("同成本参照用总费用除以实做均费，非整数在相邻题数间按小数部分随机化，以匹配期望费用。"
                 "RMSE 先混合均方误差再开方。超过全卷费用时，随机实做最多取 100 题，余款闲置。"
                 "低于 1 题费用时参照无定义。CSV 另列预算以内所有整数题数中的最低 MAE。"
                 "帕累托判定逐一比较所有已观察方法和整数 k，费用和误差均不更高且至少一项更低即构成支配。")
    parts.append(table(["方法", "实做 k", "费用 ¥", "MAE", "RMSE", "随机等价题数", "随机 MAE", "随机 RMSE",
                        "ΔMAE", "ΔRMSE", "MAE 前沿", "RMSE 前沿"],
                       [[p["method"] + " " + p["group"], p["k"], number(p["cost_yuan"], ".4f"),
                         *(number(p[key]) for key in ("mae_pp","rmse_pp","random_k_equivalent","random_mae_pp","random_rmse_pp")),
                         number(p["delta_mae_pp"], "+.2f"), number(p["delta_rmse_pp"], "+.2f"),
                         *("是" if p[m] else "否" for m in ("pareto_mae_pp", "pareto_rmse_pp"))]
                         for p in points if p["method"] != "Random"]))
    parts.append("差值按本方法减随机实做计算，负值表示改善。随机基线的波动仅来自选题，未纳入重新执行 Agent 的随机性。")
    if not data["pending"]:
        frontier = sorted([p for p in points if p["method"] == "Pure" and p["pareto_mae_pp"]],
                          key=lambda p: p["cost_yuan"])
        if frontier:
            parts.append("**本卷进入 MAE 前沿的全卷自评方案**为 " + "、".join(
                         f"{p['group']}（¥{p['cost_yuan']:.2f}，误差 {p['mae_pp']:.2f} 个百分点，"
                         f"同费用随机实做 {p['random_mae_pp']:.2f} 个百分点）" for p in frontier) +
                         "。这些结果是在同一卷上比较六组后选出的，独立测试前应固定配置和比较规则。")
    if ppi:
        parts.extend(["### 锚点校正的方差代价",
                      "随机实做和 PPI 分别对标签和预测残差取样。两者的抽样方差均为样本方差乘以 (1/k − 1/100)，"
                      "其中样本方差按全卷 100 个值、分母 99 计算。相同锚点数下，残差方差与标签方差之比直接给出两种估计的均方误差比。"
                      "按总费用对齐后，随机实做还能把读题费投入额外的实做题。",
                      table(["概率组", "读题费折合实做题数", "残差方差 / 标签方差", "PPI 同成本双指标胜出"],
                            [[g["group"], number(100 * g["cost_ratio"]), number(g["residual_variance_ratio"], ".3f"),
                              f"{sum(p['group'] == g['group'] for p in wins)}/4"]
                             for g in active if GROUPS[g["group"]][1] == "prob"])])
        parts.append(table(["概率组", "实测方差比", *[f"k = {k} 临界值" for k in ANCHORS]],
                           [[g["group"], number(g["residual_variance_ratio"], ".3f"),
                             *(number(p["breakeven_variance_ratio"], ".3f") for p in ppi if p["group"] == g["group"])]
                            for g in active if GROUPS[g["group"]][1] == "prob"]))
        parts.append("临界值等于同费用随机实做的均方误差除以只随机实做 k 题的均方误差。"
                     "只有实测方差比低于该临界值，PPI 才能在同费用下获得更低的 RMSE。"
                     "锚点能消除平均偏差，但估计校正量本身有抽样误差。")
    if len(ppi) < 12:
        parts.append(f"目前可计算 {len(ppi)}/12 个 PPI 配置。其余配置需要对应的 A2、B2、C2 全卷概率和实测费用。"
                     "举例而言，若读题费等于实做 5 题，10 道锚点的 PPI 与随机实做 15 题同价。"
                     "按有限总体方差公式，要在 RMSE 上胜出，残差方差须小于标签方差的 62.96%。")
    else:
        closest = min(ppi, key=lambda p: p["delta_mae_pp"])
        parts.append(f"按相对随机实做的 MAE 差值排序，表现最好的 PPI 配置是 {closest['group']} 加 {closest['k']} 道锚点。"
                     f"总费用 ¥{closest['cost_yuan']:.3f}，可供随机实做约 {closest['random_k_equivalent']:.2f} 题。"
                     f"两者的 MAE 分别为 {closest['mae_pp']:.2f} 和 {closest['random_mae_pp']:.2f} 个百分点，"
                     f"RMSE 分别为 {closest['rmse_pp']:.2f} 和 {closest['random_rmse_pp']:.2f} 个百分点。")
        if not data["pending"] and {p["group"] for p in frontier} == {"B1", "A2"} and not wins:
            closest_bound = next(p["breakeven_variance_ratio"] for p in ppi if p["group"] == "B2" and p["k"] == 20)
            parts.extend(["## 下一阶段建议",
                          "优先在独立题单上验证 B1 和 A2。B1 的读题费更低，A2 在本卷的整卷误差更小。"
                          "事前固定两组的提示词、兜底规则和同费用随机实做对照，同时报告完整题单和合规子集结果。"
                          "若目标是按失败风险排序，可另保留 B2，单独评价 AUROC。",
                          "暂缓扩大 10 次调用预算和固定权重 PPI。以 B2 加 20 个锚点为例，残差方差需降至标签方差的 "
                          f"{closest_bound:.1%} 以下才有同费用 RMSE 优势，当前为 "
                          f"{groups['B2']['residual_variance_ratio']:.1%}。下一次验证应先在现有开发题上检验降成本或降残差的方案，"
                          "避免根据独立题的结果继续选择配置。"])
    parts.extend(["## 独立测试集",
                  f"500 题中，前 100 题与 11 月 24 日表内全部 150 题重合 {held['overlap']} 题，"
                  f"剔除并集 {held['excluded']} 题后剩 {held['remaining']} 题。按剩余各仓库规模用最大余数法分配 150 个名额，"
                  f"余数相同按仓库名排序，仓库内按 ID 排序后以种子 {held['seed']} 无放回抽样，最后打乱顺序。"
                  "Astropy 已无候选题。独立性仅针对这两份指定题单。该批只生成题单，尚未执行。[7]",
                  table(["仓库", "全集", "可选", "入选"], [[repo, r["total"], r["eligible"], r["selected"]]
                        for repo, r in held["repositories"].items()]),
                  f"题单 SHA-256 为 {held['manifest_sha256']}。[仓库分布与版本](heldout.json) · "
                  "[150 题完整清单](../../../Read2Score/data/verified-clean-heldout150.json)",
                  "## 数据与复核",
                  "[汇总 JSON](summary.json) · [总表 CSV](summary.csv) · [逐题特征](features.csv) · "
                  "[成本与误差](costs.csv) · [分析脚本](../../../Read2Score/analyze_budget.py)",
                  "1. [真实执行与官方评分](../../../Read2Score/outputs/baseline100/results.jsonl)\n"
                  "2. [H1 受限工具](../../../Read2Score/outputs/assessment100/results.jsonl)\n"
                  "3. [H2 绝对确信](../../../Read2Score/outputs/assessment-absolute-certainty100-thinking/results.jsonl)\n"
                  "4. [预算组配置及验收入口](../../../Read2Score/run_budget.py) · [四份模板](../../../Read2Score/src/prompts/)\n"
                  "5. [Life-or-death v2 逐题记录](../../../Read2Score/outputs/assessment-life-or-death30-thinking-v2/tasks/)\n"
                  "6. [原 85 题动作日志](../../../Read2Score/outputs/assessment-absolute-certainty85-thinking/tasks/)\n"
                  "7. [历史 150 题](../11_24/逐题对照.xlsx) · [抽样程序](../../../Read2Score/prepare_heldout.py)"])
    links = []
    for g in active:
        name = g["group"]
        source = f"../../../Read2Score/outputs/{directory(name).name}"
        links.append([name, f"[配置与完整模板]({source}/run.json)", f"[逐题结果]({source}/results.jsonl)",
                      f"[请求用量与动作日志]({source}/tasks/)", f"[运行汇总]({source}/summary.json)"])
    if links:
        parts.append(table(["组别", "配置", "预测", "轨迹", "指标"], links))
    parts.append("在 Read2Score 目录用 `.venv/bin/python -B run_budget.py` 执行矩阵。"
                 "入口检查已有结果，只在新目录启动尚缺的运行，冒烟通过后运行正式组。外部故障另建目录补跑，"
                 "逐题采用首次可计分记录。单独运行 `.venv/bin/python -B analyze_budget.py` 可重算表格，"
                 "安装了 Matplotlib 和 Noto Sans CJK 字体的 Python 环境还会绘制成本图。")
    return "\n\n".join(parts) + "\n"


def write_csv(name, rows):
    with (REPORT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data, features = analyze()
    plot = plot_costs(data["costs"])
    report = render(data, plot)
    write_csv("summary.csv", list(data["groups"].values()))
    write_csv("costs.csv", data["costs"])
    write_csv("features.csv", [row for group in features.values() for row in group])
    (REPORT / "summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (REPORT / "report.md").write_text(report)
    print(f"Report: {REPORT / 'report.md'}; pending groups: {data['pending']}")


if __name__ == "__main__":
    main()
