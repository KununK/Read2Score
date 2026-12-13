"""Independent process audit and derived report summaries, never used for item selection."""
from collections import Counter
import json
import re
import numpy as np
from evaluate import ROOT, REPORT, PROFILE, DATA, digest, load, write_csv, write_json
from metrics import auc

SUM = ('model_calls','valid','forced_final_call','input_tokens','cached_tokens','output_tokens',
       'reasoning_tokens','cost_yuan','seconds','clean','files','actions','search_actions')


def group(name,rows):
    totals = {k:sum(r[k] for r in rows) for k in SUM}
    b = [r['b'] for r in rows]
    return dict(series=name,n=len(rows),**totals,p_mean=np.mean([r['p'] for r in rows]),
                b_mean=np.mean(b),b25=np.quantile(b,.25),b50=np.median(b),b75=np.quantile(b,.75),
                seconds_avg=totals['seconds']/len(rows),search_rate=totals['search_actions']/max(1,totals['actions']))


def action_audit(rows):
    audit = []
    for row in rows:
        path = ROOT/'outputs'/row['source']/'tasks'/row['instance_id']
        counts = Counter()
        for line in (path/'container.log').read_text(errors='replace').splitlines():
            if not line.startswith('READ2SCORE_ACTION '):
                continue
            event = json.loads(line.split(' ',1)[1])
            cmd = event.get('command','')
            counts['events'] += 1
            counts['outside'] += bool(re.search(r'/root/\.cache|\bgit\s+(?:fsck|cat-file)\b|\bcurl\b',cmd))
            counts['python'] += bool(re.search(r'(?:^|[;&|\n])\s*python(?:3(?:\.\d+)?)?\s',cmd))
            counts['test_like'] += bool(re.search(r'(?:^|[;&|\n])\s*(?:(?:python3?\s+(?:-m\s+)?)?(?:pytest|unittest|(?:\S*/)?runtests\.py)|tox)(?:\s|$)',cmd))
            name = row['repo'].split('/')[-1].replace('scikit-learn','sklearn')
            counts['import_like'] += bool(re.search(r'\b(?:from|import)\s+'+re.escape(name)+r'\b',cmd)
                                          and re.search(r'\bpython3?\s',cmd))
        commands = ['events','outside','python','test_like','import_like']
        audit.append(dict(instance_id=row['instance_id'],**{k:counts[k] for k in commands}))
    return audit


def run_audit(rows):
    runs = list(sorted((ROOT/'outputs').glob('p3-read2profile-rest400*')))
    report = []
    for folder in runs:
        raw = [json.loads(p.read_text()) for p in folder.glob('tasks/*/result.json')]
        calls = [c for row in raw for c in row['model_requests']]
        ok = [c for c in calls if c.get('http_status')==200]
        assert all(c.get('thinking')=={'type':'enabled'} and c['reasoning_effort']=='high'
                   and c['max_tokens']==32768 for c in ok)
        assert all(r['model_calls']<=5 for r in raw)
        cost = sum((r['prompt_cache_hit_tokens']*2+(r['input_tokens']-r['prompt_cache_hit_tokens'])*100
                    + r['output_tokens']*400)/1e8 for r in raw)
        summary = json.loads((folder/'summary.json').read_text())
        report.append(dict(folder=folder.name,attempts=len(raw),calls=len(calls),http_ok=len(ok),
                           selected=sum(r['source']==folder.name for r in rows),cost=cost,
                           external=sum(r['status']=='external_failure' for r in raw),
                           wall_seconds=summary['elapsed_seconds']))
    return report


def local_audit():
    stats = []
    for tag in ['q25c7','q25c14']:
        for path in sorted((ROOT/'outputs').glob(f'p3-{tag}-hermes-baseline*')):
            if not (path/'tasks').is_dir():
                continue
            records = [json.loads(p.read_text()) for p in path.glob('tasks/*/result.json')]
            statuses = Counter(r['status'] for r in records)
            requests = [c for r in records for c in r['model_requests']]
            stats.append(dict(run=path.name,tasks=len(records),requests=len(requests),
                tools=sum(len(c.get('tool_calls',[])) for c in requests),
                tool_tasks=sum(any(c.get('tool_calls') for c in r['model_requests']) for r in records),
                patches=sum(bool((r.get('generated_patch') or '').strip()) for r in records),
                bad_http=sum(c.get('http_status')!=200 for c in requests),statuses=dict(statuses)))
    return stats


def summarize(data,rows):
    repos = sorted(set(r['repo'] for r in rows))
    grouped = [group(k,[r for r in rows if r['repo']==k]) for k in repos]
    grouped.sort(key=lambda s:-s['n'])
    grouped += [group('first100',rows[:100]),group('rest400',rows[100:]),group('full500',rows)]
    checks = action_audit(rows)
    clean = np.array([not any(r[k] for k in ('outside','python','test_like')) for r in checks])
    from evaluate import matrix
    ids = [r['instance_id'] for r in rows]
    agents,y = matrix('public',ids)
    score = -np.array([r['b'] for r in rows])
    clean_auc = auc(y[:,clean],score[clean])
    auc_stats = []
    for name in dict.fromkeys(r['pool'] for r in data['transfer']):
        group_rows = [r for r in data['transfer'] if r['pool']==name]
        for key in ['auc_b','auc_p','auc_valid']:
            values = np.array([r[key] for r in group_rows if r[key] is not None])
            sample = np.random.default_rng(20261211).choice(values,(1000,len(values))).mean(axis=1)
            auc_stats.append(dict(pool=name,metric=key,n=len(values),mean=values.mean(),
                                  sd=values.std(ddof=1),minimum=values.min(),q25=np.quantile(values,.25),
                                  median=np.median(values),q75=np.quantile(values,.75),maximum=values.max(),
                                  lo=np.quantile(sample,.025),hi=np.quantile(sample,.975)))
    audit = dict(repositories=grouped,actions=checks,scan_runs=run_audit(rows),
                 hermes=local_audit(),auc_summary=auc_stats,submissions=load('submissions'),
                 controlled_sources=load('controlled_sources'))
    for name,records in audit.items():
        if not records:
            continue
        path = REPORT/f'{name}.csv'
        if not path.exists():
            write_csv(path,[{k:json.dumps(v) if isinstance(v,dict) else v for k,v in row.items()} for row in records])
    audit.update(clean_count=int(sum(clean)),clean_auc=float(np.nanmean(clean_auc)),
                 protocol=dict(statuses=Counter(r['status'] for r in rows),revision=(ROOT/'external/swebench-experiments/commit').read_text().strip(),
                               freeze_sha256=digest(DATA/'freeze.json'),study_sha256=digest(REPORT/'study.json')))
    if not (REPORT/'audit.json').exists():
        write_json(REPORT/'audit.json',audit)
    return audit
