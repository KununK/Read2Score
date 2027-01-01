"""No live endpoints or user credentials are needed."""

import json
from pathlib import Path

import httpx
import pytest

from read2score import Profiler, TaskSpec
from read2score.cli import main
from read2score.profiler import parse_probability

SAMPLE = Path(__file__).parents[1] / "examples/data/sample_new_benchmark.jsonl"


def test_cli_both_modes(tmp_path, capsys):
    def call(*argv):
        main(list(argv))
        return json.loads(capsys.readouterr().out)

    assert call("list-profiles")["swebench_verified"] == 500
    path = str(tmp_path / "demo.json")
    assert call("profile", "--mock", "--input", str(SAMPLE), "--output", path)["valid"] == 6
    for mode in ("static", "adaptive"):
        flags = ["--profile", path, "--mode", mode, "-k", "4"]
        first = call("select", *flags)
        results = tmp_path / "results.json"
        observed = dict.fromkeys(first["task_ids"], 1)
        score = ["score", *flags, "--results", str(results)]
        results.write_text(json.dumps(observed))
        if mode == "adaptive":
            assert len(observed) == 3
            second = call(*score)
            assert second["wave"] == 2 and len(second["task_ids"]) == 1
            observed.update(dict.fromkeys(second["task_ids"], 0))
            results.write_text(json.dumps(observed))
        obj = call(*score)
        assert len(obj["task_ids"]) == 4
        assert 0 < obj["interval"][0] < obj["score"] < obj["interval"][1] < 1


def test_input_leakage_rejected_before_read(tmp_path):
    path = tmp_path / "private.jsonl"
    path.write_text('{"task_id":"t","text":"public","answer":"hidden"}')
    with pytest.raises(SystemExit):
        main(["profile", "--mock", "--input", str(path), "--output", str(tmp_path / "out")])


def response(text, tokens=7, finish="stop"):
    return httpx.Response(200, json={"usage": {"completion_tokens": tokens},
        "choices": [{"finish_reason": finish, "message": {"content": text}}]})


def test_recovery_and_smoke(monkeypatch):
    seen = []
    def handler(request):
        data = json.loads(request.content)
        seen.append(data)
        assert "tools" not in data
        if len(seen) == 1:
            return response("partial", 32768, "length")
        if len(seen) == 2:
            assert data["max_tokens"] == 2048 and data["thinking"]["type"] == "disabled"
            assert data["messages"][-2]["content"] == "partial"
        else:
            assert data["reasoning_effort"] == "high" and data["max_tokens"] == 32768
        if len(seen) == 5:
            return response("unsure")
        return response("<think>private</think>70")

    monkeypatch.setenv("READ2SCORE_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("READ2SCORE_MODEL", "mock")
    reader = Profiler(provider="deepseek", transport=httpx.MockTransport(handler), api_key="")
    p = reader.profile([TaskSpec(task_id=str(i), text="public") for i in range(4)])
    assert len(seen) == 5
    assert p.valid.tolist() == [True, True, True, False] and p.b[3] == 0
    assert p.b[0] > p.b[1]
    assert "private" not in p.model_dump_json()


def test_bad_smoke_stops_further_requests():
    calls = []
    def handler(req):
        calls.append(req)
        return response("unclear")

    reader = Profiler(base_url="http://localhost/v1", api_key="", model="mock",
                      transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="Smoke"):
        reader.profile([TaskSpec(task_id=str(i), text="public") for i in range(8)])
    assert len(calls) == 3


@pytest.mark.parametrize("reply", ["-1", "70-80", "101", "<think>70", "1.0", "42%"])
def test_ambiguous_answer(reply):
    assert parse_probability(reply) is None


@pytest.mark.parametrize("provider", ["openai", "qwen", "vllm", "compatible"])
def test_provider_recovery_is_tool_free(provider):
    payloads = []

    def handler(req):
        payloads.append(json.loads(req.content))
        assert str(req.url) == "http://localhost/v1/chat/completions"
        return response("50") if len(payloads) == 2 else response("", 32768, "length")

    reader = Profiler(provider=provider, base_url="http://localhost/v1/chat/completions",
                      model="mock", api_key="", transport=httpx.MockTransport(handler))
    p = reader.profile([TaskSpec(task_id="a", text="public")])
    first, last = payloads
    assert p.valid.all() and all("tools" not in body for body in payloads)
    assert len(first["messages"]) == 2 and len(last["messages"]) == 4
    if provider == "openai":
        assert first["max_completion_tokens"] == 32768 and "temperature" not in first
        assert last["max_completion_tokens"] == 2048 and last["reasoning_effort"] == "none"
    else:
        assert first["max_tokens"] == 32768 and last["max_tokens"] == 2048
    if provider == "qwen":
        assert first["enable_thinking"] and not last["enable_thinking"]
    if provider == "vllm":
        assert not last["chat_template_kwargs"]["enable_thinking"]
