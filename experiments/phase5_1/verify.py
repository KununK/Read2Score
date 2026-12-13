"""Independent receipt-level and report checks. Run with the repository interpreter."""
import csv
import io
import json
import re
import struct
from pathlib import Path
from integrity import SNAP,ROOT,OUT,REPORT,atomic
from protocol import sha, parse
from shell_read import permits

def table(name):
    with (REPORT/(name+'.csv')).open() as f:return list(csv.DictReader(f))

def run():
    result=json.loads((REPORT/'summary.json').read_bytes())
    items=table('items');assert len(items)==450
    metrics=table('metrics');assert len(metrics)==75 and len(table('score_predictions'))==4020
    for m in ('mae','rmse','rho','tau'):
        assert all(float(r[m+'_lo'])<=float(r[m+'_hi']) for r in metrics)
    labels={r['agent']:r for r in csv.DictReader((ROOT/'data/phase3/public.csv').open())}
    auc={(r['reader'],r['agent']):float(r['auc']) for r in table('agent_auc')}
    assert len(auc)==201
    clean={r['instance_id'] for r in json.loads((ROOT/'data/verified-clean-heldout150.json').read_bytes())}
    maximum=0;command_counts={};no_seen={}
    for arm in ('OpenHands','Minimal-Bash','Tree-File-2Call'):
        rows=[r for r in items if r['reader']==arm]
        assert len(rows)==len(clean) and {r['id'] for r in rows}==clean
        for r in rows:
            assert r['valid']=='True' or float(r['b'])==0
            assert sha((ROOT/r['source']).read_bytes())==r['sha256']
        for name in labels:
            yh=labels[name];pos=[float(r['b']) for r in rows if yh[r['id']]=='1']
            neg=[float(r['b']) for r in rows if yh[r['id']]=='0']
            u=sum(1 if x<y else .5 if x==y else 0 for x in pos for y in neg)/len(pos)/len(neg)
            maximum=max(maximum,abs(u-auc[arm,name]))
        if arm=='OpenHands':continue
        observed=denied=executed=0;false_seen=[]
        for r in rows:
            raw=json.loads((ROOT/r['source']).read_bytes())
            assert raw['workspace_status']==''
            unreported=[e for c in raw['calls'] for e in c['attempts'] if 'usage' in e and e['reasoning_tokens'] is None]
            assert len(unreported)==raw['unknown_reasoning']
            assert all(e['rescue'] and e['thinking']=={'type':'disabled'} and not e['thought_observed'] for e in unreported)
            if arm=='Minimal-Bash':
                for a in raw['actions']:
                    permitted=permits(a['command'])
                    assert permitted!=bool(a.get('denied')) and len(a['text'])<=16000
                    if not permitted:assert not a['observed']
                    denied+=not permitted;executed+=permitted
                observed+=bool(raw['observed'])
                if not raw['observed']:false_seen.append(r['id'])
            else:
                assert len(raw['calls'])==2 and raw['tree_chars']<=24000
                observed+=bool(raw['files'])
                if not raw['files']:false_seen.append(r['id'])
        command_counts[arm]=dict(items_observed=observed,blocked=denied,executed=executed)
        no_seen[arm]=false_seen
    assert maximum<1e-10
    links=0
    for p in (REPORT/'report.md',REPORT/'tables.md'):
        for match in re.finditer(r'\[[^\]]*\]\(([^)]+)\)',p.read_text()):
            target=match[1]
            if target.startswith(('https://','#')):continue
            if target!='validation.json':assert (p.parent/target).exists(),target
            links+=1
    stem=REPORT/'fig_p51_reader_harness_orthogonality'
    png=stem.with_suffix('.png').read_bytes();size=struct.unpack('>II',png[16:24])
    assert png[:8]==b'\x89PNG\r\n\x1a\n' and size[0]>=3000
    assert stem.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    hist=json.loads((REPORT/'history-check.json').read_bytes());assert not hist['differences']
    folders=[OUT/'p51-smoke3-minibash', OUT/'p51-reader-minibash-dsflash-clean150']
    for d in folders:
        assert json.loads((d/'run.json').read_bytes())['static_view_policy_sha256']==sha(Path(__file__).with_name('shell_read.py').read_bytes())
    receipt=dict(items=450,agents=67,metrics=75,individual_predictions=4020,brute_force_auroc_checks=len(auc),
                 maximum_auc_abs_difference=maximum,local_links=links,figure_pixels=size,historical_sha256=hist['sha256_files'],
                 commands=command_counts,no_verified_view=no_seen)
    atomic(REPORT/'validation.json',receipt)
    assert (REPORT/'validation.json').is_file()
    print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':run()

