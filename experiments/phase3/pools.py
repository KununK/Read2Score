"""Official result coverage audit. No access to the locked manifest or task source."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'external/swebench-experiments'
DATA = ROOT / 'data/phase3'
CONTROL = {
    'DS-Flash-H150': 'baseline100',
    'DS-Flash-NoThink': 'p2-dsflash-nothink-baseline100-paired',
    'DS-Flash-H25': 'p2-dsflash-h25-baseline100',
    'DS-Flash-H15': 'p2-dsflash-h15-baseline100',
    'Qwen3-Coder-30B': 'p2-q3c30-baseline100',
    'Qwen2.5-Coder-7B': 'p3-q25c7-hermes-baseline100',
    'Qwen2.5-Coder-14B': 'p3-q25c14-hermes-baseline100',
}


def save(name, rows):
    with (DATA / f'{name}.csv').open('x') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_ids():
    ids = [json.loads(s)['instance_id'] for s in (ROOT/'data/read2profile-verified500.jsonl').read_text().splitlines()]
    assert len(set(ids)) == len(ids) == 500
    return ids


def metadata(folder):
    file = folder / 'metadata.yaml'
    meta = yaml.safe_load(file.read_text()) if file.exists() else {}
    tags = meta.get('tags') or {}
    info = meta.get('info') or {}
    readme = folder / 'README.md'
    text = readme.read_text(errors='replace') if readme.exists() else ''
    pattern = r'(\d+) (?:max )?(?:iterations?|steps?)\b'
    match = re.search(pattern, text, re.I)
    models = tags.get('model', [])
    return dict(agent=folder.name, name=info.get('name', ''), framework=tags.get('agent', ''),
                models=' | '.join(map(str, models)) if isinstance(models, list) else str(models),
                steps_in_text=match.group(1) if match else '', step_quote=match.group() if match else '',
                system=str(tags.get('system', '')))


def public():
    ids = load_ids()
    eligible = set(ids)
    first = set(ids[:100])
    DATA.mkdir(parents=True, exist_ok=True)
    index = json.loads((ARCHIVE / 'verified-index.json').read_text())
    digest = json.loads((ARCHIVE / 'download.json').read_text())
    seen, audit, public_rows, dev = {}, [], [], []
    for entry in sorted(index, key=lambda e:e['name']):
        if entry['type'] != 'dir':
            continue
        folder = ARCHIVE / entry['path']
        path = folder / 'results/results.json'
        info = metadata(folder)
        rec = dict(**info, status='', empty='', missing_logs='', reset_failed='', strict=False,
                   drift_train=False, development=False, digest='')
        audit.append(rec)
        if not path.exists():
            rec['status'] = 'no_official_result_list'
            continue
        rec['digest'] = sha256(path.read_bytes()).hexdigest()
        assert digest[folder.name+'/results/results.json'] == rec['digest']
        raw = json.loads(path.read_text())
        if not isinstance(raw.get('resolved'), list) or 'no_generation' not in raw:
            rec['status'] = 'incomplete_schema'
            continue
        resolved = set(raw['resolved'])
        empty = set(raw['no_generation'])
        gaps = set(raw.get('no_logs', []))
        rec.update(empty=len(empty), missing_logs=len(gaps), reset_failed=len(raw.get('reset_failed', [])))
        if not resolved <= eligible or len(resolved) != len(raw['resolved']) or resolved & (empty | gaps):
            rec['status'] = 'invalid_resolved'
            continue
        if not (empty | gaps) <= eligible:
            rec['status'] = 'invalid_coverage'
            continue
        if 'generated' in raw:
            generated = set(raw['generated'])
            if generated | empty != eligible or generated & empty or set(raw['with_logs']) != generated:
                rec['status'] = 'incomplete_legacy'
                continue
        elif 'no_logs' not in raw:
            rec['status'] = 'missing_coverage'
            continue
        if gaps or len(empty) > 5:
            rec['status'] = 'missing_logs' if gaps else 'over_1pct_empty'
            # Development agents do not participate in either test population.
            if ('no_logs' in raw and not ((empty | gaps) & first)
                    and not re.search('qwen|deepseek', str(info), re.I)):
                rec['development'] = True
                dev.append(dict(agent=folder.name, **{i:int(i in resolved) for i in ids[:100]}))
            continue
        key = frozenset(resolved)
        if key in seen:
            rec['status'] = 'duplicate_of_' + seen[key]
            continue
        seen[key] = folder.name
        rec['strict'] = not empty
        rec['status'] = 'included'
        rec['drift_train'] = not re.search('qwen|deepseek', str(info), re.I)
        public_rows.append(dict(agent=folder.name, **{i:int(i in resolved) for i in ids}))
    strict = {r['agent'] for r in audit if r['strict']}
    for name, rows in [('public',public_rows), ('strict',[r for r in public_rows if r['agent'] in strict]),
                       ('development',dev), ('submissions',audit)]:
        print(name, len(rows))
        save(name,rows)


def controlled():
    ids = load_ids()[:100]
    matrix, sources = [], []
    for agent, run in CONTROL.items():
        root = ROOT / 'outputs' / run
        if (root.parent / (run+'-paired') / 'results.jsonl').is_file():
            root = root.parent / (run+'-paired')
        path = root/'results.jsonl'
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        y = {r['instance_id']:r['evaluation']['label'] for r in rows}
        assert len(rows) == len(y) == 100 and set(y)==set(ids) and set(y.values()) <= {0,1}
        matrix.append(dict(agent=agent, **{i:y[i] for i in ids}))
        actions, patches, calls, active, logged = 0, 0, 0, 0, 0
        for row in rows:
            src = ROOT/'outputs'/row.get('source_run', root.name)/'tasks'/row['instance_id']/'result.json'
            if src.exists():
                record = json.loads(src.read_text())
                patches += bool((record.get('generated_patch') or '').strip())
                calls += sum(len(c.get('tool_calls',[])) for c in record['model_requests'])
                logged += 'tool_calls' in (record.get('agent_runtime') or {})
                count = sum((record.get('agent_runtime') or {}).get('tool_calls',{}).values())
                actions += count
                active += bool(count)
        sources.append(dict(agent=agent, folder=root.name, sha256=sha256(path.read_bytes()).hexdigest(),
                            passed=sum(y.values()), logged_tasks=logged, tasks_with_actions=active if logged else '',
                            actions=actions if logged else '', patches=patches,
                            native_calls=calls if run.startswith('p3') else ''))
    save('controlled', matrix)
    save('controlled_sources',sources)
    print([(s['agent'],s['passed'],s['patches']) for s in sources])


if __name__ == '__main__':
    import sys
    {'public':public,'controlled':controlled}[sys.argv[1]]()
