"""Start one idle-GPU server at a time. Gate each official run on real smoke actions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase2"))
from local_sequence import ready, release
from matrix import OUT, ROOT, run_group
from serve import HF


def run(tag, smoke, suffix):
    name = f'p3-{tag}-hermes-baseline' + ('smoke3' + suffix if smoke else '100')
    folder, rows = run_group(tag, 'baseline', smoke, path=OUT / name, execute=True)
    assert len(rows) == (3 if smoke else 100)
    stats = []
    for uid, r in rows.items():
        src = OUT / r['source_run'] / 'tasks' / uid / 'result.json'
        task = json.loads(src.read_text())
        trace = task['model_requests']
        calls = sum(len(c.get('tool_calls', [])) for c in trace)
        actions = (task.get('agent_runtime') or {}).get('tool_calls', {})
        patch = bool((task.get('generated_patch') or '').strip())
        if smoke:
            assert all(c.get('http_status') == 200 and c.get('usage') and c['max_tokens']==4096
                       and not c.get('thinking') and not c.get('reasoning_effort') for c in trace)
            print(uid, calls, actions, patch, flush=True)
        stats.append((calls, sum(actions.values()), patch))
    totals = [sum(x) for x in zip(*stats)]
    print(folder, 'native, executed, nonempty', totals, flush=True)
    if smoke and not all(totals):
        raise RuntimeError("Real tool and patch gate failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag', choices=['q25c7','q25c14'])
    parser.add_argument('--suffix', default='')
    parser.add_argument('--template', type=Path, default=HERE / 'qwen_hermes.jinja')
    args = parser.parse_args()
    os.environ.update(HF_HOME=str(HF), HF_HUB_OFFLINE='1')
    os.environ.pop('DEEPSEEK_API_KEY', None)
    grammar = HERE / 'hermes.ebnf'
    os.environ['READ2SCORE_HERMES_GRAMMAR'] = grammar.read_text()
    print('grammar', sha256(grammar.read_bytes()).hexdigest(), flush=True)
    tag = args.tag
    folder = ROOT / 'logs/p3' / ('serve-' + tag + args.suffix)
    assert not folder.exists() and not (OUT / f'p3-{tag}-hermes-baseline100').exists()
    print('template', sha256(args.template.read_bytes()).hexdigest(), flush=True)
    proc = subprocess.Popen([sys.executable, '-B', '-u', HERE.parent / 'phase2/serve.py',
                             tag, folder, '--chat-template', args.template], cwd=ROOT)
    try:
        while not ready(tag):
            if proc.poll() is not None:
                raise RuntimeError("Server startup failed")
            time.sleep(5)
        run(tag, True, args.suffix)
        run(tag, False, args.suffix)
    finally:
        if proc.poll() is None and (folder / 'server.json').exists():
            release(tag, folder, proc)


if __name__ == '__main__':
    main()
