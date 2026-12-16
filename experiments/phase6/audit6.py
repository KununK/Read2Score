"""Auditable release gates. The SHA snapshot of protected data runs separately as the last step."""
from tables6 import *
from panels import CACHE
from tasks import validate, read_core_archive
from pathlib import Path
import re,subprocess
def core_check():
    def allowed(path):
        tasks=read_core_archive(path)
        return {r['capsule_id']:{k:r[k] for k in ['task_prompt','language','field']}|{'questions':list(r['results'][0])} for r in tasks}
    core=EXT/'core-bench/benchmark/dataset/core_test.json.gpg'
    same=EXT/'hal-harness/hal/benchmarks/corebench/core_test.json.gpg'
    assert sha(core.read_bytes())==sha((SRC/'core_test.json.gpg').read_bytes())
    rows=allowed(core)
    assert len(rows)==45 and rows==allowed(same)=={r['id']:r['packet'] for r in js(A/'CORE45.json')}
    return {'gpg_sha256':sha(core.read_bytes()),'whitelisted_exact_matches':len(rows),
            'official_hf':js(SRC/'CORE-HF-index.json')}
def inputs():
    profile={}
    for arm in [*NEW,'TAU-Airline50-L1']:
        frozen=readcsv(A/(arm+'-frozen.csv'))
        records={r['id']:r for r in js(A/(arm+'-ratings.json'))}
        tasks=js(A/(arm+'.json'))
        assert len(frozen)==len(tasks)==len(records)
        packets={r['id']:r['packet'] for r in tasks}
        for item in frozen:
            ident=item['item'];p=packets[ident];validate(arm,p)
            assert item['inputs_sha256']==sha(encode(p))==records[ident]['input_sha256']
            if not records[ident]['valid']:assert float(item['b'])==0
        assert all(len(p['attachment'].get('preview',''))<=4000 for p in packets.values() if 'attachment' in p)
        folder=lambda a:O/('p6-'+a+'-'+arm.lower()+'-ds')
        smoke=folder('smoke3');read=folder('read')
        smokejs=js(smoke/'complete.json')
        assert smokejs['gates'] and smokejs['valid']==smokejs['thinking']==smokejs['total']==3
        assert json.loads((smoke/'sessions.jsonl').read_text().splitlines()[-1])['end']<=json.loads((read/'sessions.jsonl').read_text().splitlines()[0])['start']
        models=set();rescues=0
        for batch in [smoke,read]:
            cfg=js(batch/'run.json')
            assert cfg['max_tokens']==32768 and cfg['timeout']==360 and cfg['workers']==8
            assert cfg['model']=='deepseek-flash' and cfg['endpoint']=='https://api.deepseek.com/chat/completions'
            for i,checksum in cfg['inputs'].items():
                assert checksum==sha(encode(packets[i]))
                pth=batch/'items'
                calls=[json.loads(x) for x in (pth/(i+'.requests.jsonl')).read_text().splitlines()]
                calls=[c for c in calls if 'usage' in c]
                assert calls[0]['max_tokens']==32768 and calls[0]['thinking'] and calls[0]['thought_observed']
                assert len(calls)==1+int(calls[0]['finish']=='length')
                if len(calls)==2:
                    assert calls[1]['rescue'] and not calls[1]['thinking'] and calls[1]['max_tokens']==2048
                    rescues+=1
                rec=js(pth/(i+'.json'))
                assert sum(q['usage']['completion_tokens'] for q in calls)==rec['output_tokens']
                assert not rec['valid'] or 0<=rec['p']<=1
                models.update(q['returned_model'] for q in calls)
        assert len(models)==1
        profile[arm]=dict(smoke=3,task_count=len(frozen),unique_inputs=len({i['inputs_sha256'] for i in frozen}),rescues=rescues,
             returned_models=sorted(models),valid=sum(r['valid'] for r in records.values()),frozen_sha256=sha((A/(arm+'-frozen.csv')).read_bytes()))
    return profile
def final():
    validation=js(HAL/'validation.json')
    assert validation['archive_count']==validation['indexed']==150 and validation['all_source_sha256_verified'] and validation['latest_complete_within_available_verified']
    independent=js(R/'independent_checks.json')
    assert independent['checked_pools']==11 and independent['full_verification'] and independent['passed']
    for file,rec in independent['merged'].items():
        assert rec['sha256']==sha((R/file).read_bytes())
    audit=readcsv(R/'submissions_audit.csv');kept=[r for r in audit if r['keep']=='1']
    assert len(audit)==len({r['source'] for r in audit})==150
    assert all(num(r['accuracy_abs_error'])<1e-6 and int(r['expected'])==int(r['matched']) for r in kept)
    predictions=readcsv(R/'all_benchmarks_predictions.csv')
    ct=Counter();bills=Counter()
    for r in predictions:
        if r['pool'] not in validation['pools']:continue
        fields=['off_cost','our_cost','off_8w_min','our_8w_min']
        eligible=all(r[z] for z in fields)
        assert eligible or all(not r[z] for z in fields)
        if eligible:
            assert 0<=num(r['our_cost'])<=num(r['off_cost'])+1e-10 and num(r['off_8w_min'])>0 and num(r['our_8w_min'])>0
            bills[r['pool']]+=1
        ct[r['pool']]+=1
    for pool,rec in validation['pools'].items():
        assert ct[pool]*rec['clock_and_cost_complete']==bills[pool]*rec['agents']
    profiles=inputs()
    tag=js(A/'GAIA165-official-check.json')
    assert tag['match_all'] and tag['question_bytes_equal']==tag['files_equal']==165
    assert sum(r['official_object_match']=='True' for r in readcsv(A/'gaia_attachments.csv'))==38
    level=readcsv(A/'gaia_human_postfreeze.csv')
    assert len(level)==165 and sum(bool(t['steps']) for t in level)==164
    plots={}
    for name in ['six_benchmarks_grid','gaia_human_and_difficulty','cat_waves_and_breakeven']:
        paths=[R/f'fig_p6_{name}.{ext}' for ext in ('png','pdf')]
        png=paths[0].read_bytes()
        j=png.index(b'pHYs');dpi=round(int.from_bytes(png[j+4:j+8],'big')*.0254)
        assert dpi==300
        dump=subprocess.check_output(['pdfinfo',str(paths[1])],text=True)
        assert re.search(r'Pages:\s+1\b',dump)
        pictures=subprocess.check_output(['pdfimages','-list',str(paths[1])],text=True).splitlines()
        assert len(pictures)<=2, pictures[:3]
        plots[name]=dict(dpi=dpi,vector_pdf=True,sha256={p.suffix:sha(p.read_bytes()) for p in paths})
    checked_docs={}
    if not (R/'checks.json').exists():
        save(R/'checks.json',dict(status='validation in progress'))
    for p in R.glob('*.md'):
        targets=re.findall(r'\]\(([^ )]+)\)',p.read_text())
        bad=[x for x in targets if not x.startswith(('http','mailto:','#')) and not (p.parent/x.split('#')[0]).exists()]
        assert not bad,(p.name,bad)
        checked_docs[p.name]=len(targets)
    secret=re.compile(rb'(?:hf_[0-9a-zA-Z]{25,}|sk-(?:sp-|ws-)?[a-zA-Z0-9_\-.]{23,})')
    assert not [p.name for p in [*Path(__file__).parent.glob('*.py'),*R.glob('*')] if p.suffix in ('.py','.csv','.json','.md') and p.name!='history_before.json' and secret.search(p.read_bytes())]
    res=dict(hal=validation,independent_check=independent['merged'],flip_checks=independent['flip_checks_by_method'],
             completed_folds={p:r['fold_sizes'] for p,r in independent['pools'].items()},
             gaia=tag|dict(official_attachments=38,level_count=len(level),steps_count=164),core=core_check(),profiles=profiles,
             historical_model_requests=0,maximum_score_difference=max(float(r['accuracy_abs_error']) for r in kept),
             billed_prediction_rows=bills,total_new_pool_predictions=ct,plots=plots,markdown_targets_checked=checked_docs,
             broken_links=0,credential_literal_scan_matches=0,history_status='see historical_diff and view_diff after protect.py after')
    save(R/'checks.json',res)
    print('release gates passed',len(predictions),dict(bills))
if __name__=='__main__':final()
