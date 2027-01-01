"""Inspect the sandbox boundary offline. No container or remote service is used."""

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from read2score.runners import swebench_openhands as runner


@pytest.fixture
def runtime(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python3.12").touch()
    return dict(
        python_runtime=tmp_path, site_packages=tmp_path, model="example",
        base_url="https://example.invalid/v1", api_key="unit-test-credential",
    )


ROW = {
    "instance_id": "project__issue-1",
    "base_commit": "a" * 40,
    "image": "swebench/example:latest",
    "problem_statement": "An issue with quotes and $(shell syntax)",
    "patch": "private reference",
    "test_patch": "private tests",
}


def test_runner_sandbox(tmp_path, runtime, monkeypatch):
    @contextmanager
    def relay(path, url, model, key, limit):
        assert path.name == "model.sock"
        assert key == runtime["api_key"]
        assert limit == 150
        yield

    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        assert runtime["api_key"] not in repr((command, kwargs))
        if command[1] == "rm":
            return
        assert "--network=none" in command and "--pull=never" in command
        assert "--cap-drop=ALL" in command
        assert ROW["problem_statement"] not in repr(command)
        mounts = [item for item in command if item.startswith("type=bind,")]
        assert len(mounts) == 3 and all(m.endswith(",readonly") for m in mounts)
        root = Path(mounts[-1].split("source=")[1].split(",")[0])
        assert root.parent.stat().st_mode & 0o077 == 0
        issue = json.loads((root / "issue.json").read_bytes())
        assert set(issue) == {"instance_id", "base_commit", "problem_statement", "model", "steps"}
        assert issue["problem_statement"] == ROW["problem_statement"]
        assert runtime["api_key"] not in repr(issue)
        worker = (root / "worker.py").read_text(encoding="utf-8")
        compile(worker, "worker.py", "exec")
        assert "cli_mode=True" in worker and runtime["api_key"] not in worker
        reply = {"id": ROW["instance_id"], "patch": "diff"}
        return subprocess.CompletedProcess(
            command, 0, stdout=b"READ2SCORE_RESULT " + json.dumps(reply).encode()
        )

    monkeypatch.setattr(runner, "_relay", relay)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    agent = runner.OpenHandsRunner([ROW], **runtime)
    assert agent.run(ROW["instance_id"]) == "diff"
    assert commands[1] == ["docker", "rm", "--force", commands[0][4]]


def test_runner_timeout_cleanup(runtime, monkeypatch):
    @contextmanager
    def relay(*_):
        yield

    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(runner, "_relay", relay)
    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        runner.OpenHandsRunner([ROW], **runtime).run(ROW["instance_id"])
    assert commands[1][1:3] == ["rm", "--force"]


@pytest.mark.parametrize("field, value", [("image", "--privileged"), ("base_commit", "HEAD")])
def test_reject_invalid_manifest(runtime, field, value):
    with pytest.raises(ValueError):
        runner.OpenHandsRunner([{**ROW, field: value}], **runtime)


def test_relay_pins_endpoint_and_redacts_key(tmp_path, monkeypatch):
    from io import BytesIO
    from unittest.mock import MagicMock

    upstream = MagicMock()
    upstream.post.return_value.content = b'{"echo":"example-secret"}'
    client = MagicMock()
    client.return_value.__enter__.return_value = upstream
    server = MagicMock()
    monkeypatch.setattr(runner.httpx, "Client", client)
    monkeypatch.setattr(runner, "UnixStreamServer", server)
    path = tmp_path / "socket"
    path.touch()
    url = "https://example.invalid/v1/chat/completions"
    with runner._relay(path, url, "example", "example-secret", 1):
        handler = server.call_args.args[1]

        def send(model):
            body = json.dumps(dict(model=model, messages=[], max_tokens=90000)).encode()
            req = MagicMock(
                path="/v1/chat/completions", headers={"Content-Length": str(len(body))},
                rfile=BytesIO(body), wfile=BytesIO(),
            )
            handler.do_POST(req)
            return req

        send("unapproved").send_error.assert_called_once_with(400)
        response = send("example")
        response.send_response.assert_called_once_with(200)
        assert b"example-secret" not in response.wfile.getvalue()
        send("example").send_error.assert_called_once_with(429)
        upstream.post.assert_called_once_with(
            url,
            headers={"Authorization": "Bearer example-secret"},
            json={"model": "example", "messages": [], "max_tokens": 8192},
        )
