"""Independently verify HAL matrices, official receipts, public source provenance and per-item accounting."""
import sys,csv,math,hashlib,json,collections,subprocess,statistics
from hal_download import SRC, ROOT, REVISION
from pathlib import Path
DST=ROOT/'data/phase6/hal'
REPORT=ROOT.parent/'report/Read2Score/12_15_phase6'
def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def export(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def evidence():
    git=ROOT/'external/hal-harness'
    commit=subprocess.check_output(['git','-C',git,'rev-parse','HEAD'],text=True).strip()
    assert commit=='16bb03ebc11577fb5ea6dc8bb6c968387085e6aa'
    links={'airline':'taubench_airline','gaia':'gaia','corebench_hard':'corebench_hard'}
    ledger={'dataset':'https://huggingface.co/datasets/agent-evals/hal_traces/tree/'+REVISION,
            'archive_pin':REVISION,'metadata_sha256':digest(SRC/'tree.json'),'index_sha256':digest(SRC/'index.json'),
            'code':'https://github.com/princeton-pli/hal-harness/tree/'+commit,
            'official_code_sha256':{p:digest(git/'hal/utils'/p) for p in ('json_encryption.py','decrypt.py','weave_utils.py')},
            'leaderboard_snapshots':{bench:{'url':'https://hal.cs.princeton.edu/'+bench,'sha256':digest(SRC/(name+'-official.html'))} for name,bench in links.items()},
            'clock':'HAL results.latencies[task].total_time, verified against the first and last call START timestamps. Includes intervening waiting time, excludes last-call duration. The alternative leaf_span_s ends at the last metered request END.',
            'price':'Prefer per-task cost aggregates when complete. Otherwise only leaf summary.usage after call-ID deduplication. Archive commit pricing if available. If missing a model, pinned official tariff only after reproducing total_usage to <1e-6 USD. No proportional allocation. A positive total_cost and relative deviation <=10% required. Explicitly excluded unpriced models require exact invoice agreement.',
            'cohort':'Keep the newest complete submission for each scaffold, provider-prefix-normalized model ID, and explicit reasoning effort. Do not infer versions of undated models. Keep unlisted public HF submissions when otherwise eligible.',
            'strict_airline':'Only Taubench ToolCalling. HAL Generalist rows are lower bounds due to a simulator stop-marker issue; excluded from strict but reported with caution when not flagged individually and nonzero. All Few Shot uploads excluded for test leakage.',
            'listed_airline':'Intersection of eligible HF archives with the frozen HAL website download links. A non-listing alone does not imply contamination.',
            'time_limitations':'No imputation, doubling correction or extrapolation. Both official time and a positive model-leaf timestamp window must be present on every task to enter runtime replay.'}
    export(DST/'evidence.json',ledger)
def check(pool,selected,strict=False,preview=False,listed=False):
    folder=DST/pool
    if strict:selected=[r for r in selected if r['strict_keep']=='1']
    if listed:selected=[r for r in selected if r['currently_listed']=='1']
    prefix=('preview_' if preview else '')+('strict_' if strict else 'listed_' if listed else '')
    labels=rows(folder/(prefix+'matrix.csv'))
    items=rows(folder/(prefix+'items.csv'))
    ids=read(folder/'item_ids.json')
    assert len(ids)==len(set(ids))
    assert set(ids)=={str(r['id']) for r in read(DST.parent/'profile'/(pool+'.json'))}
    assert len(labels)==len(selected) and set(labels[0])==set(ids)|{'agent'}
    assert len(items)==len(ids)*len(labels)
    by_agent=collections.defaultdict(dict)
    for r in items:
        assert r['item'] not in by_agent[r['agent']]
        by_agent[r['agent']][r['item']]=r
    cases={row['agent']:row for row in labels}
    assert set(cases)==set(by_agent)=={r['agent'] for r in selected}
    measured=[];errors=[];item_zeros=0;times=[];windows=[]
    for r in selected:
        who=r['agent'];obs=read(SRC/'observations'/(Path(r['source']).stem+'.json'))
        assert set(obs['successful']).isdisjoint(obs['failed'])
        assert set(obs['successful'])|set(obs['failed'])==set(ids)==set(by_agent[who])
        ys=[int(k in set(obs['successful'])) for k in ids]
        assert abs(sum(ys)/len(ys)-float(r['official_accuracy']))<1e-6
        assert ys==[int(cases[who][i]) for i in ids]==[int(by_agent[who][i]['label']) for i in ids]
        metered=[by_agent[who][i] for i in ids]
        assert all(t['valid']==t['runtime_eligible']==r['runtime_eligible'] for t in metered)
        if r['runtime_eligible']=='1':
            measured.append(who)
            assert r['metering']=='complete' and float(r['official_usd'])>0
            assert all(t['official_first_call_start'] and t['official_last_call_start'] and t['leaf_start'] and t['leaf_end'] for t in metered)
            assert all(float(t['seconds'])>=0 and float(t['leaf_span_s'])>0 and float(t['usd'])>=0 and int(t['tokens'])>0 and int(t['leaf_requests'])>0 for t in metered)
            errors.append(abs(math.fsum(float(t['usd']) for t in metered)/float(r['official_usd'])-1))
            assert errors[-1]<=0.1
            if r['invoice_fallback']=='1':assert abs(float(r['fallback_total'])-float(r['official_usd']))<1e-6
            times.extend(float(t['seconds']) for t in metered);windows.extend(float(t['leaf_span_s']) for t in metered)
            item_zeros+=sum(float(t['seconds'])==0 for t in metered)
        else:
            assert r['metering']=='incomplete_timing_or_cost' and r['metering_reason']
    return dict(agents=len(cases),items=len(ids),valid_cells=len(items),all_scores_verified=True,
                clock_and_cost_complete=len(measured),eligible_cells=len(times),
                official_zero_durations=item_zeros,maximum_cost_error=max(errors,default=None),
                eligible_seconds_median=statistics.median(times) if times else None,
                eligible_leaf_window_median=statistics.median(windows) if windows else None,
                max_official_seconds=max(times,default=None),max_leaf_seconds=max(windows,default=None),
                matrix_sha256=digest(folder/(prefix+'matrix.csv')),items_sha256=digest(folder/(prefix+'items.csv')))
def main(preview=False):
    evidence()
    audit=rows(DST/'preview_submissions.csv' if preview else REPORT/'submissions_audit.csv')
    entries={r['path']:r for r in read(SRC/'tree.json') if r['path'].startswith(('gaia_','corebench_hard_','taubench_'))}
    assert len(entries)==150
    if not preview:assert set(entries)=={r['source'] for r in audit} and len(audit)==len(entries)
    digests={};expected=collections.defaultdict(list)
    for r in audit:
        p=SRC/r['source']
        assert r['expected_archive_sha256']==entries[p.name]['lfs']['oid']
        if r['archive_verified']=='0':
            assert not r['archive_sha256'] and not r['official_accuracy'] and r['keep']=='0'
            assert not (SRC/'observations'/(p.stem+'.json')).exists()
            continue
        assert p.stat().st_size==entries[p.name]['size']
        calculated=entries[p.name]['lfs']['oid'] if preview else digest(p)
        assert r['archive_sha256']==calculated==entries[p.name]['lfs']['oid']
        digests[p.name]=calculated
        if r['reason'] in ('retained','older complete duplicate configuration'):
            expected[(r['pool'],r['scaffold'].casefold(),r['base_model'].casefold(),r['reasoning_effort'].casefold())].append(r)
    for key,group in expected.items():
        chosen=[r for r in group if r['keep']=='1']
        assert len(chosen)==1 and int(chosen[0]['timestamp'])==max(int(z['timestamp']) for z in group)
    for r in audit:
        if r['keep']=='1':
            assert r['archive_verified']=='1' and r['reason']=='retained'
            assert r['flags']=='{}' and float(r['accuracy_abs_error'])<1e-6
            if r['pool']=='TAU-Airline50':
                assert r['scaffold'] in {'HAL Generalist Agent','Taubench ToolCalling'}
                assert int(r['successful'])>0
                assert bool(r['stop_caution'])==(r['scaffold']=='HAL Generalist Agent')
    summary={'indexed':len(entries),'archive_count':len(digests),'unavailable':len(entries)-len(digests),
             'all_available_sha256_verified':not preview,'all_source_sha256_verified':not preview and len(digests)==len(entries),
             'latest_complete_within_available_verified':True,'pools':{}}
    for pool in sorted({r['pool'] for r in audit}):
        eligible=[r for r in audit if r['pool']==pool and r['keep']=='1']
        summary['pools'][pool]=check(pool,eligible,preview=preview)
        if pool=='TAU-Airline50':
            summary['pools'][pool+'-strict']=check(pool,eligible,strict=True,preview=preview)
            summary['pools'][pool+'-listed']=check(pool,eligible,listed=True,preview=preview)
    if not preview:
        export(SRC/'archive_sha256.json',digests)
        export(DST/'validation.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main('--preview' in sys.argv)
