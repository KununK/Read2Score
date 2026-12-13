"""Join the 100 fixed IDs by agent. Verify labels, configuration and transported requests."""
from collections import Counter
import json
from pathlib import Path

from matrix import IDS, DIGEST, OUT, READS, MODELS, check_row, config, run_group
from statistics_p2 import mean, matched, random_k, ranks, scores, token_cost

DS = "dsflash-h150"
CROSS = "dsflash-cross"
NAMES = {DS:"DS-Flash-H150", "dsflash-h25":"DS-Flash-H25", "dsflash-h15":"DS-Flash-H15",
         "dsflash-nothink":"DS-Flash-NoThink", "q25c7":"Qwen2.5-Coder-7B",
         "q25c14":"Qwen2.5-Coder-14B", "q3c30":"Qwen3-Coder-30B-A3B", CROSS:"DS-Flash-H150 × NoThink"}
AGENTS = list(NAMES)[:-1]
FAMILIES = {"harness": AGENTS[:4], "models":[DS, *AGENTS[4:]], "all":AGENTS}
BUDGETS = {"cost":"cost_ratio", "time":"time_ratio", "tokens":"token_ratio", "uncached":"uncached_ratio"}


def detailed(path, rows, tag, group):
    assert set(rows) == set(IDS)
    tag = DS if group == "baseline" and tag == CROSS else tag
    model, think = config(tag)
    cfg = json.loads((path / "run.json").read_bytes())
    assert cfg["model"] == model and cfg["manifest_sha256"] == DIGEST
    assert cfg["task_ids"] == IDS
    data = {}
    for uid in IDS:
        r = rows[uid]
        src = r.get("source_run", path.name)
        raw = json.loads((OUT/src/"tasks"/uid/"result.json").read_bytes())
        calls = raw["model_requests"]
        assert r["instance_id"] == raw["instance_id"] == uid
        assert 0 < len(calls) == r["model_calls"]
        assert r["model_calls_without_usage"] == sum("usage" not in c for c in calls)
        if tag != DS:
            for i, c in enumerate(calls):
                if c.get("http_status") == 200:
                    assert c["returned_model"] == model, (uid, c.get("returned_model"))
                if tag in MODELS:
                    assert not c["thinking"] and not c["reasoning_effort"] and c["max_tokens"] == 4096
                else:
                    assert c["thinking"]["type"] == think
                    assert think != "enabled" or c["reasoning_effort"] == "high"
                if group != "baseline":
                    assert bool(c["tools"]) == (i+1 < READS[group][0])
        if group == "baseline":
            assert r["evaluation"]["label"] in (0, 1)
        else:
            check_row(r, *READS[group], False)
            assert r["prediction"] in (0, 1)
        for k in ("input_tokens", "output_tokens", "prompt_cache_hit_tokens", "status", "elapsed_seconds"):
            assert raw[k] == r[k]
        runtime = raw.get("agent_runtime", {})
        tools = runtime.get("tool_calls")
        repo = None if tools is None else bool(tools.get("terminal") or tools.get("file_editor"))
        hit = r["prompt_cache_hit_tokens"]
        cost = token_cost(r["input_tokens"], hit, r["output_tokens"])
        data[uid] = dict(source=src, state=r["status"], calls=r["model_calls"], missing_usage=r["model_calls_without_usage"],
                         prompt=r["input_tokens"], cached=hit, output=r["output_tokens"], seconds=r["elapsed_seconds"],
                         cost=cost, repo_tool=repo, nonempty_patch=bool(raw.get("generated_patch")) if group == "baseline" else None,
                         http_errors=sum(c.get("http_status") != 200 for c in calls),
                         http400=sum(c.get("http_status") == 400 for c in calls),
                         truncations=sum(c.get("finish_reason") == "length" for c in calls),
                         dirty=r.get("workspace_status") != [] if group != "baseline" else None)
    return data


def aggregate(tag, group, data):
    def total(key):
        return sum(x[key] for x in data.values())
    def count_flag(key):
        vals = [x[key] for x in data.values() if x[key] is not None]
        return sum(vals) if vals else None
    statuses = Counter(x["state"] for x in data.values())
    return dict(agent=tag, group=group, n=len(data), calls=total("calls"), missing_usage=total("missing_usage"),
                prompt=total("prompt"), cached=total("cached"), uncached=total("prompt")-total("cached"),
                output=total("output"), tokens=total("prompt")+total("output"), seconds=total("seconds"),
                cost=total("cost"), uncached_cost=token_cost(total("prompt"),0,total("output")),
                repo_tasks=count_flag("repo_tool"), patch_tasks=count_flag("nonempty_patch"),
                dirty_or_unknown=count_flag("dirty"), http_errors=total("http_errors"), http400=total("http400"),
                truncations=total("truncations"), completed=statuses["completed"], step_limit=statuses["step_limit"],
                timed_out=statuses["execution_timeout"], states=json.dumps(statuses, sort_keys=True),
                sources="|".join(sorted(set(r["source"] for r in data.values()))))


def agent_scores(tag, groups=None):
    base, labels = run_group(tag, "baseline", False)
    if not base:
        raise RuntimeError(f"Missing labels for {tag}")
    y = [labels[i]["evaluation"]["label"] for i in IDS]
    b = detailed(base, labels, tag, "baseline")
    denominator = aggregate(tag, "baseline", b)
    usage = [] if tag == CROSS else [denominator]
    results, pairs, budgets, difficulty = [], [], [], []
    for group in (groups or (["b1","b2"] if tag == CROSS else list(READS))):
        rd, rows = run_group(tag, group, False, base)
        if not rd:
            raise RuntimeError(f"Missing assessments for {tag} {group}")
        assert all(rows[i]["baseline_label"] == v for i,v in zip(IDS,y))
        cfg = json.loads((rd/"run.json").read_bytes())
        assert Path(cfg["baseline"]).resolve() == base.resolve()
        assert cfg["max_calls"] == READS[group][0] and cfg["output_format"] == READS[group][1]
        a = detailed(rd, rows, tag, group)
        numer = aggregate(tag, group, a)
        usage.append(numer)
        p = [rows[i]["prediction" if group=="b1" else "prediction_prob"] for i in IDS]
        ok = [rows[i]["status"] == "completed" for i in IDS]
        # Count plain-text tool descriptions for diagnosis only. Keep the original scores.
        tool_text = {uid: (r["status"] == "invalid_output" and
                           all(k in (r.get("raw_final_response") or "") for k in ('"name"', '"arguments"')))
                     for uid, r in rows.items()}
        v = dict(agent=tag, method=group, **scores(y,p,ok),
                 invalid_with_tool_text=sum(tool_text.values()),
                 forced=sum(r["forced_final_call"] for r in rows.values()), repo_tasks=numer["repo_tasks"],
                 dirty_or_unknown=numer["dirty_or_unknown"], read_cost=numer["cost"], solve_cost=denominator["cost"],
                 token_ratio=numer["tokens"]/denominator["tokens"], time_ratio=numer["seconds"]/denominator["seconds"],
                 cost_ratio=numer["cost"]/denominator["cost"], uncached_ratio=numer["uncached_cost"]/denominator["uncached_cost"])
        results.append(v)
        if group in ("b1","b2") and tag != CROSS:
            for basis, key in BUDGETS.items():
                comp = matched(sum(y), v[key])
                budgets.append(dict(agent=tag, method=group, basis=basis, ratio=v[key], **comp, read_ae_pp=v["ae_pp"],
                                    random_minus_read_pp=comp["random_mae_pp"]-v["ae_pp"] if comp["random_mae_pp"] is not None else None))
        for uid,label,score,valid in zip(IDS,y,p,ok):
            pairs.append(dict(agent=tag,method=group,instance_id=uid,label=label,p=score,valid=valid,
                              invalid_with_tool_text=tool_text[uid],
                              forced=rows[uid]["forced_final_call"], reason=labels[uid]["evaluation"]["reason"],
                              **{f"{side}_{key}":val for row,side in ((a[uid],"read"),(b[uid],"solve")) for key,val in row.items()}))
        for condition in ("passed_le25","passed_gt25","failed"):
            idx = [j for j,(uid,label) in enumerate(zip(IDS,y)) if
                   ("failed" if not label else "passed_le25" if b[uid]["calls"] <= 25 else "passed_gt25")==condition]
            difficulty.append(dict(agent=tag,method=group,stratum=condition,n=len(idx),
                                   estimate=mean(p[j] for j in idx),valid=sum(ok[j] for j in idx)))
    return dict(swe_main=results, swe_usage=usage, swe_pairs=pairs, random_matches=budgets, swe_by_difficulty=difficulty)


def compare(results):
    main = {(r["agent"],r["method"]):r for r in results["swe_main"]}
    stats = []
    for family,tags in FAMILIES.items():
        for method in READS:
            sub = [main[t,method] for t in tags]
            stats.append(dict(family=family,method=method,**ranks([r["real"] for r in sub],[r["estimate"] for r in sub])))
    results["cross_agent"] = stats
    # Hold the agent set constant across methods when removing a degenerate group.
    cohorts = {
        "has_valid_answer_in_all_methods": [t for t in AGENTS if all(main[t,g]["valid"] for g in READS)],
        "both_labels_present": [t for t in AGENTS if 0 < main[t,"a2"]["passed"] < 100],
    }
    results["rank_sensitivity"] = [
        dict(cohort=cohort, agents="|".join(tags), method=g,
             **ranks([main[t,g]["real"] for t in tags], [main[t,g]["estimate"] for t in tags]))
        for cohort, tags in cohorts.items() for g in READS if len(tags) >= 2
    ]
    means = []
    for basis in BUDGETS:
        for group in ("b1","b2"):
            sub = [r for r in results["random_matches"] if r["basis"]==basis and r["method"]==group]
            assert len(sub)==7
            common = [r for r in sub if r["random_mae_pp"] is not None]
            means.append(dict(basis=basis,method=group,n=len(common),capped=sum(r["ratio"]>1 for r in common),
                              wins=sum(r["random_minus_read_pp"]>1e-10 for r in common),
                              ties=sum(abs(r["random_minus_read_pp"])<=1e-10 for r in common),
                              **{key:mean(r[key] for r in common) for key in (
                                  "ratio","k","random_mae_pp","floor_mae_pp","read_ae_pp","random_minus_read_pp")}))
    results["random_means"] = means
    results["random_curve"] = [dict(k=k,mae_pp=mean(random_k(main[t,"a2"]["passed"],k)[0] for t in AGENTS))
                               for k in range(1,101)]
    results["cross_mode"] = [dict(method=g, saved_fraction=1-main[CROSS,g]["read_cost"]/main[DS,g]["read_cost"],
                                  **{f"{mode}_{k}":main[t,g][k] for t,mode in ((DS,"high"),(CROSS,"off"))
                                     for k in ("read_cost","estimate","bias_pp","ae_pp","auroc","brier","valid","accuracy")})
                             for g in ("b1","b2")]


def analyze_swe():
    results = {}
    for tag in NAMES:
        for key, rows in agent_scores(tag).items():
            results.setdefault(key, []).extend(rows)
    compare(results)
    assert len(results["swe_pairs"]) == 2300 and len(results["swe_main"]) == 23
    return results
