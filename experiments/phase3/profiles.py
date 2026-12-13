"""Read only public parquet columns and assessment task telemetry. No labels."""
from collections import Counter
import csv
import json
from math import log
from pathlib import PurePosixPath
import posixpath
import re
import shlex

SEARCH = {'rg', 'grep', 'ag', 'egrep', 'fgrep', 'find', 'ack'}
READ = {'head', 'tail', 'cat', 'sed', 'nl', 'less', 'awk', 'more', 'wc', 'bat', 'ls'}
PATH = re.compile(r'[\w./+-]+\.(?:pyi?|pyx|pxd|h|c|cpp|txt|md|rst|cfg|ini|yaml|yml|toml|json|js|html|css|xml|sh|tex|csv)$')


def behavior(source):
    files, directories, modules = set(), set(), Counter()
    cwd = '/testbed'
    n = search = 0

    def record(name, is_file):
        path = posixpath.normpath(posixpath.join(cwd, name))
        if not path.startswith('/testbed/'):
            return
        rel = PurePosixPath(path).relative_to('/testbed')
        if is_file:
            files.add(str(rel))
            rel = rel.parent
        directories.add(str(rel))
        modules['/'.join(rel.parts[:2]) or '.'] += 1

    for line in (source / 'container.log').read_text(errors='replace').splitlines():
        if not line.startswith('READ2SCORE_ACTION '):
            continue
        event = json.loads(line.split(' ', 1)[1])
        if event['tool'] not in ('terminal', 'file_editor'):
            continue
        n += 1
        if event.get('path'):
            record(event['path'], bool(PATH.fullmatch(event['path'])))
        command = event.get('command', '')
        search_action = False
        try:
            lex = shlex.shlex(command.replace('\n', ';'), posix=True, punctuation_chars=';&|')
            lex.whitespace_split = True
            tokens = list(lex)
        except ValueError:
            tokens = re.split(r'([;&|]+)|\s+', command)
        words = []
        for token in [*tokens, ';']:
            if not token:
                continue
            if not re.fullmatch('[;&|]+', token):
                words.append(token)
                continue
            if not words:
                continue
            op, *args = words
            words = []
            if op == 'cd' and args:
                cwd = posixpath.normpath(posixpath.join(cwd, args[0]))
                continue
            if op == 'git' and args:
                op, *args = args
            if op in SEARCH:
                search_action = True
            if op not in READ | SEARCH:
                continue
            for arg in args:
                if arg.startswith('-'):
                    continue
                if PATH.fullmatch(arg):
                    record(arg, True)
                elif re.fullmatch(r'(?:/testbed/|\./)?[\w.-]+(?:/[\w.-]+)*/?', arg) and '/' in arg:
                    record(arg, False)
        search += search_action
    return dict(main_module=modules.most_common(1)[0][0] if modules else '',
                files=len(files), directories=len(directories), search_share=search / max(n, 1),
                search_actions=search, actions=n, file_operands=sorted(files), directory_operands=sorted(directories))


def rank_difficulty(rows):
    ordered = sorted(rows, key=lambda r: (-r['p'], r['output_tokens']))
    start = 0
    while start < len(rows):
        end = start + 1
        key = ordered[start]
        while end < len(rows) and all(ordered[end][k] == key[k] for k in ('p', 'output_tokens')):
            end += 1
        hard = (start + end) / (2 * len(rows))
        for row in ordered[start:end]:
            row.update(u=1-hard, b=log(hard / (1-hard)))
        start = end


def extract(task, source):
    uid = task['instance_id']
    row = json.loads((source / 'result.json').read_text())
    assert row['instance_id'] == uid and 'baseline_label' not in row
    text = task['problem_statement']
    hit = row['prompt_cache_hit_tokens']
    miss = row['input_tokens'] - hit
    output = row['output_tokens']
    cost = (2 * hit + 100 * miss + 400 * output) / 1e8
    reasoning = sum(c.get('usage', {}).get('completion_tokens_details', {}).get('reasoning_tokens', 0)
                    for c in row['model_requests'])
    return dict(instance_id=uid, repo=task['repo'], issue_length=len(text),
                code_block=int(bool(re.search(r'(?m)^\s*(?:\x60{3}|~~~)|^(?:    |\t)\S', text))),
                traceback=int('traceback' in text.lower()), **behavior(source),
                model_calls=row['model_calls'], forced_final_call=int(row['forced_final_call']),
                p=row['prediction_prob'], reasoning_tokens=reasoning, output_tokens=output,
                valid=int(row['status']=='completed'), status=row['status'], input_tokens=hit+miss,
                cached_tokens=hit, cost_yuan=cost, seconds=row['elapsed_seconds'],
                clean=int(row.get('workspace_status') == []), source=source.parents[1].name)


def main():
    from scan import FIRST, ROOT, collect, public
    tasks = public()
    sources = collect()
    rows = [extract(t, FIRST / 'tasks' / t['instance_id'] if i < 100 else sources[t['instance_id']])
            for i, t in enumerate(tasks)]
    assert len(rows) == len(set(r['instance_id'] for r in rows)) == 500
    assert all(1 <= r['model_calls'] <= 5 and 0 <= r['p'] <= 1 for r in rows)
    rank_difficulty(rows)
    path = ROOT / 'data/read2profile-verified500'
    with path.with_suffix('.jsonl').open('x') as out, path.with_suffix('.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=out)
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    print(Counter(r['status'] for r in rows), Counter(r['clean'] for r in rows))


if __name__ == '__main__':
    main()
