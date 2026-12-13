"""Check one native response to the actual SDK CLI tool schemas. Do not execute it."""
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import time

import httpx
from serve import BASE, MODELS

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["OPENHANDS_SUPPRESS_BANNER"] = "1"
from openhands.sdk import Conversation, LLM
from openhands.tools.preset.default import get_default_agent
from pydantic import SecretStr


def probe(name, folder):
    model = MODELS[name][0]
    url = BASE + "/chat/completions"
    prompt = "Call the terminal tool once now to print the current working directory using pwd. Return a tool call only."
    if MODELS[name][2] == "hermes":
        prompt += (' Use exactly this function invocation, without backticks or any prose.\n'
                   '<tool_call>\n{"name": "terminal", "arguments": '
                   '{"command": "pwd", "summary": "Print the working directory"}}\n</tool_call>')
    with httpx.Client(trust_env=False, timeout=120) as client:
        for _ in range(240):
            try:
                response = client.get(BASE + "/models")
                if response.is_success:
                    break
            except httpx.TransportError:
                pass
            time.sleep(5)
        else:
            raise RuntimeError("No healthy local model")
        info = response.json()["data"][0]
        assert info["id"] == model and info["max_model_len"] == 65536, info
        with tempfile.TemporaryDirectory() as work:
            llm = LLM(model="openai/" + model, api_key=SecretStr("probe"), base_url=BASE,
                      max_input_tokens=61440, max_output_tokens=4096, native_tool_calling=True)
            conv = Conversation(agent=get_default_agent(llm, cli_mode=True), workspace=Path(work),
                                visualizer=None, persistence_dir=work + "/sessions")
            try:
                conv.send_message(prompt)
                tools = [t.to_openai_tool() for t in conv.agent.tools_map.values()]
            finally:
                conv.close()
        names = [t["function"]["name"] for t in tools]
        assert "terminal" in names, names
        choice = "auto"
        messages = [dict(role="system", content="You are OpenHands, an autonomous coding agent. "
                         "Use the provided tools to inspect the workspace. Make a native tool call "
                         "before giving any final answer. Never write shell commands in Markdown.")]
        # A protocol example only in this synthetic, non-executing parser test.
        if MODELS[name][2] == "hermes":
            messages.extend([dict(role="user", content="Find the current working directory."),
                             dict(role="assistant", content="", tool_calls=[dict(type="function", id="example",
                                  function=dict(name="terminal", arguments=json.dumps(
                                      {"command": "pwd", "summary": "Print the working directory"})))]),
                             dict(role="tool", tool_call_id="example", content="/testbed")])
        messages.append(dict(role="user", content=prompt))
        tests = [([dict(role="user", content="Please use the terminal tool to run pwd.")], {}), (messages, {})]
        if MODELS[name][2] == "hermes":
            # Exercise Hermes decoding separately if the model chooses plain text even for pwd.
            xml = prompt[prompt.index("<tool_call>"):]
            tests.append((messages, {"structured_outputs": {"regex": re.escape(xml).replace("\\ ", " ").replace("\\\n", "\\n")}}))
        for i, (probe_messages, options) in enumerate(tests):
            r = client.post(url, json=dict(model=model, tools=tools, tool_choice=choice, temperature=0,
                                           messages=probe_messages, max_tokens=4096, **options))
            r.raise_for_status()
            payload = r.json()
            if payload["choices"][0]["message"].get("tool_calls"):
                break
        else:
            raise RuntimeError(str(payload["choices"][0])[:800])
        call = payload["choices"][0]["message"]["tool_calls"][0]
        assert call["type"] == "function" and call["id"] and call["function"]["name"] == "terminal"
        assert isinstance(json.loads(call["function"]["arguments"])["command"], str)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "probe.json").open("x") as f:
            json.dump(dict(model=model, tools=names, tool_choice=choice, max_model_len=info["max_model_len"],
                           attempt=i + 1, messages=probe_messages, options=options, http_status=r.status_code, call=call,
                           usage=payload["usage"]), f, indent=2)
        print(model, names, r.status_code, call["type"], call["function"]["name"])


if __name__ == "__main__":
    probe(*sys.argv[1:])
