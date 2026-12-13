"""Prepare public-only inputs, verify the original B2 protocol and resume external gaps."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from dotenv import load_dotenv
from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prepare_data import OUTPUT, SHA256, URL
from run_budget import check_row, OUTPUTS

SOURCE = ROOT / 'data/verified-78f471b.parquet'
REST = ROOT / 'data/verified-rest400.json'
COLS = ['instance_id', 'repo', 'image', 'base_commit', 'problem_statement']
FIRST = OUTPUTS / 'assessment-budget5-repo-prob100'


def public():
    if sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong source revision")
    return read_table(SOURCE, columns=COLS).to_pylist()


def prepare():
    if not SOURCE.exists():
        with urlopen(URL, timeout=60) as resp:
            data = resp.read()
        assert sha256(data).hexdigest() == SHA256
        with SOURCE.open('xb') as f:
            f.write(data)
    rows = public()
    assert len(rows) == len({r['instance_id'] for r in rows}) == 500
    assert sha256(OUTPUT.read_bytes()).hexdigest() == json.loads((FIRST / 'run.json').read_text())['manifest_sha256']
    assert [r['instance_id'] for r in rows[:100]] == json.loads((FIRST / 'run.json').read_text())['task_ids']
    payload = json.dumps(rows[100:], ensure_ascii=False, indent=2)
    if not REST.exists():
        with REST.open('x') as f:
            f.write(payload)
    assert payload == REST.read_text()
    images = subprocess.check_output(['docker', 'image', 'ls', '--format', '{{.Repository}}:{{.Tag}}'], text=True)
    missing = {r["image"] for r in rows[100:]} - set(images.splitlines())
    if missing:
        raise RuntimeError(missing)


def collect(smoke=False, launch=False):
    ids = [r['instance_id'] for r in json.loads(REST.read_text())][:3 if smoke else 400]
    selected = {}
    history = json.loads((FIRST / 'run.json').read_text())
    base = 'p3-read2profile-rest400' + ('-smoke3' if smoke else '')
    for attempt in range(6):
        folder = OUTPUTS / (base + (f'-retry{attempt}' if attempt else ''))
        todo = [uid for uid in ids if uid not in selected]
        if not folder.exists() and launch:
            cmd = [sys.executable, '-B', '-u', 'assessment.py', '--tasks', REST,
                   '--output', folder, '--max-calls', '5', '--output-format', 'prob',
                   '--prompt', 'src/prompts/repo_prob.txt', '--workers', '8']
            if attempt:
                cmd += ['--task-ids', *todo]
            elif smoke:
                cmd += ['--limit', '3']
            subprocess.run(cmd, cwd=ROOT, check=True)
        conf = json.loads((folder / 'run.json').read_text())
        assert conf['task_ids'] == todo and not conf.get('baseline') and conf['workers'] == 8
        assert conf['manifest_sha256'] == sha256(REST.read_bytes()).hexdigest()
        for key in ('agent', 'assessment_prompt', 'model', 'thinking', 'target_budget', 'output_format',
                    'max_calls', 'max_output_tokens', 'final_instruction', 'request_timeout', 'max_steps', 'timeout'):
            assert conf[key] == history[key], key
        for uid in todo:
            src = folder / 'tasks' / uid
            if not (src / 'result.json').exists():
                continue
            row = json.loads((src / 'result.json').read_text())
            if row['prediction'] is not None:
                check_row(row, 5, 'prob', smoke)
                assert row['instance_id'] == uid
                selected[uid] = src
                if smoke:
                    assert all(c['http_status'] == 200 for c in row['model_requests'])
                    print(uid, row['model_calls'], row['raw_final_response'], row['workspace_status'])
        if len(selected) == len(ids):
            return selected
    raise RuntimeError(set(ids) - selected.keys())


if __name__ == '__main__':
    prepare()
    load_dotenv(ROOT / '.env')
    for smoke in (True, False):
        paths = collect(smoke, True)
        print("Validated", len(paths))
