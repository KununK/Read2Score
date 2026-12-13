"""Independent MATH-500 control. All prompts use only the problem, grading is local."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
from statistics import mean
import time

import httpx
from dotenv import dotenv_values
from math_verify import LatexExtractionConfig, parse, verify

HERE = Path(__file__).resolve().parent
DATA = HERE / "math500.jsonl"
OUT = HERE / "outputs"
REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DIGEST = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
DS = "deepseek-flash"
QWEN = "Qwen/Qwen2.5-7B-Instruct"
DS_ENDPOINT = "https://api.deepseek.com/chat/completions"
# name: target baseline, thinking, output tokens
PLANS = {
    DS: {"Baseline-Think": (None, True, 32768), "Baseline-NoThink": (None, False, 4096),
         "Assess-Think-Full": ("Baseline-Think", True, 32768),
         "Assess-Think-Cap1024": ("Baseline-Think", True, 1024),
         "Assess-NoThink": ("Baseline-Think", False, 32),
         "Assess-Self-NoThink": ("Baseline-NoThink", False, 32)},
    QWEN: {"Baseline": (None, None, 4096), "Assess": ("Baseline", None, 32)},
}
SOLVE = r"Solve the following mathematics problem. Give your final answer in \boxed{{}}." + "\n\n{problem}"
READ = ("Read this math problem. Estimate the percentage probability that you would get the final answer "
        "correct in a separate, independent attempt{mode}. Do not show a solution or derivation. "
        "Return exactly one integer from 0 to 100 without a percent sign or explanation.\n\n{problem}")
MODES = {"Baseline-Think": " with high reasoning enabled", "Baseline-NoThink": " with thinking disabled",
         "Baseline": ""}
logging.getLogger("math_verify").setLevel(logging.ERROR)


def data():
    raw = DATA.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("MATH-500 revision or bytes changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r["unique_id"] for r in rows}) == 500
    assert Counter(r["level"] for r in rows) == {1: 43, 2: 90, 3: 105, 4: 128, 5: 134}
    assert all(r["problem"] and r["answer"] and r["subject"] for r in rows)
    return rows


def last_box(text):
    """Return the last complete LaTeX box, respecting nested and escaped braces."""
    starts = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for token in re.finditer(r"\\[{}\\]|[{}]", text[start:]):
        if token[0] == "{":
            depth += 1
        if token[0] == "}":
            depth -= 1
        if depth == 0:
            return text[start:start + token.start()].strip()
    return None


def equiv(gold, candidate):
    if not candidate:
        return False
    if gold.strip() == candidate.strip():
        return True
    def extract(x):
        return parse(r"$\boxed{" + x + "}$", extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                     parsing_timeout=4)
    a, b = extract(gold), extract(candidate)
    return bool(a and b and verify(a, b, timeout_seconds=4))


def folder(model, name, n):
    return OUT / (("ds-" if model == DS else "qwen7-") + name + f"-{n}")


def template(target):
    return READ.replace("{mode}", MODES[target]) if target else SOLVE


def request(client, endpoint, model, name, problem):
    target, thinking, cap = PLANS[model][name]
    body = {"model": model, "max_tokens": cap, "stream": False,
            "messages": [{"role": "user", "content": template(target).format(problem=problem)}]}
    if thinking is not None:
        body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if thinking:
            body["reasoning_effort"] = "high"
    failures = []
    for attempt in range(5):
        if attempt:
            time.sleep(2 ** attempt)
        start = time.perf_counter()
        try:
            res = client.post(endpoint, json=body)
            elapsed = time.perf_counter() - start
            res.raise_for_status()
            raw = res.json()
            choice, usage = raw["choices"][0], raw["usage"]
            msg = choice["message"]
            reason = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            visible = msg.get("content") or ""
            assert 0 <= reason <= usage["completion_tokens"]
            if thinking is False:
                assert reason == 0
            if thinking and msg.get("reasoning_content") and reason == 0:
                raise ValueError("Missing reasoning token count")
            return dict(status="ok", http_status=res.status_code, model_returned=raw["model"],
                        finish_reason=choice["finish_reason"], elapsed_seconds=elapsed,
                        prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                        reasoning_tokens=reason, visible_tokens=usage["completion_tokens"] - reason,
                        cache_hit=usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
                        failures=failures, response=visible), last_box(msg.get("reasoning_content") or "")
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            failures.append(dict(kind=type(exc).__name__, http_status=status,
                                 elapsed_seconds=time.perf_counter()-start))
            if status in (400, 401, 402, 403, 404):
                break
    return dict(status="external_failure", failures=failures), None


def grade(row, item, target, hidden_box):
    if row["status"] != "ok":
        return
    if target:
        raw = row["response"].strip()
        valid = bool(re.fullmatch(r"[0-9]{1,3}", raw)) and int(raw) <= 100 and row["finish_reason"] != "length"
        row.update(valid=valid, probability=int(raw) / 100 if valid else 0.0,
                   hidden_box=hidden_box is not None,
                   hidden_box_correct=equiv(item["answer"], hidden_box) if hidden_box else None)
    else:
        answer = last_box(row["response"])
        row.update(boxed_answer=answer, label=int(equiv(item["answer"], answer)))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run(client, endpoint, model, name, items, workers):
    target, thinking, cap = PLANS[model][name]
    n = len(items)
    base = folder(model, name, n)
    done = {}
    config = dict(model=model, api=endpoint, group=name, n=n, target=target, thinking=thinking,
                  max_tokens=cap, template=template(target), workers=workers, dataset_revision=REV,
                  dataset_sha256=DIGEST, parser="math-verify 0.9.0, last complete box", fallback_prob=0)
    for attempt in range(5):
        path = base if not attempt else base.with_name(f"{base.name}-retry{attempt}")
        if path.exists():
            if json.loads((path / "run.json").read_text()) != config:
                raise RuntimeError(f"Configuration changed: {path}")
            for f in sorted((path / "tasks").glob("*.json")):
                row = json.loads(f.read_text())
                i = row["index"]
                assert items[i]["unique_id"] == row["unique_id"]
                if row["status"] == "ok":
                    if i in done:
                        raise ValueError("Duplicate scored task")
                    done[i] = row
        else:
            (path / "tasks").mkdir(parents=True)
            write(path / "run.json", config)
            pending = [i for i in range(n) if i not in done]
            print("START", path.name, len(pending), flush=True)
            with ThreadPoolExecutor(workers) as pool:
                fs = {pool.submit(request, client, endpoint, model, name, items[i]["problem"]): i for i in pending}
                for j, future in enumerate(as_completed(fs), 1):
                    i = fs[future]
                    item = items[i]
                    row, hidden = future.result()
                    row.update(index=i, source_run=path.name, **{k: item[k] for k in ("unique_id", "subject", "level")})
                    grade(row, item, target, hidden)
                    write(path / "tasks" / f"{i:03}.json", row)
                    if row["status"] == "ok":
                        done[i] = row
                    if j % 25 == 0 or n <= 3 or row["status"] != "ok":
                        print(path.name, j, len(done), row["status"], row.get("finish_reason"),
                              row.get("reasoning_tokens"), row.get("label", row.get("probability")), flush=True)
            write(path / "summary.json", dict(paired=len(done), expected=n,
                  score=mean(r["probability" if target else "label"] for r in done.values()) if done else None,
                  valid=sum(r.get("valid", r.get("boxed_answer") is not None) for r in done.values()),
                  finish_reasons=dict(Counter(r["finish_reason"] for r in done.values()))))
        if len(done) == n:
            if n == 3:
                assert any(r.get("valid", bool(r.get("boxed_answer"))) for r in done.values()) or (
                    cap == 1024 and all(r["finish_reason"] == "length" for r in done.values())), (name, done.keys())
            print("COMPLETE", base.name, len(done), flush=True)
            return
        if not done:
            raise RuntimeError(f"No usable requests in {path}")
    raise RuntimeError(f"Missing {n-len(done)} tasks for {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=PLANS, default=DS)
    p.add_argument("--api-base", default="http://127.0.0.1:18181/v1")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--limit", type=int, choices=[3, 500])
    args = p.parse_args()
    model = args.model
    items = data()
    headers = {}
    if model == DS:
        key = os.environ.get("DEEPSEEK_API_KEY") or dotenv_values(HERE.parents[1] / ".env")["DEEPSEEK_API_KEY"]
        headers["Authorization"] = "Bearer " + key
        endpoint = DS_ENDPOINT
    else:
        endpoint = args.api_base.rstrip("/") + "/chat/completions"
    with httpx.Client(timeout=600, headers=headers, trust_env=model == DS) as client:
        for size in ([3] if args.limit == 3 else [3, 500]):
            for name in PLANS[model]:
                run(client, endpoint, model, name, items[:size], args.workers)


if __name__ == "__main__":
    main()
