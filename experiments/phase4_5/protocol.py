"""Log-level B2 protocol checks and terminal environment sensitivity."""
import json,re,shlex,collections
from pathlib import Path
import numpy as np
from paths import CODE,DATA,OLD,REPORT,ROOT,P4,records,lines,csvout,dump,digest
from study import OUT,ORDER,frozen,SEED
def swe_protocol():
    base=(ROOT/'src/prompts/repo_prob.txt').read_text().replace('{target_steps}','150').replace('{target_seconds}','1800').replace('{max_calls}','5').rstrip('\n')
    folders={'DS-OFF':'p45-reader-dsflash-nothink-clean150','Q14-ON':'p45-reader-qwen3-14b-think-clean150','Q14-OFF':'p45-reader-qwen3-14b-nothink-clean150',
             'Q14-grounded':'p45-reader-qwen3-14b-think-repogrounded-clean150','Q30-OFF':'p4-reader-qwen30b-clean150'}
    old=frozen.ev.features(ORDER['CleanReader']);ids=set(ORDER['CleanReader'])
    sources={r['instance_id']:Path(r['source']) for r in old}
    summary=[];rows=[]
    for arm,folder in folders.items():
        d=OUT/folder
        if not d.exists() and arm=='Q14-grounded':continue
        run=json.loads((d/'run.json').read_text());raw=lines(d/'results.jsonl')
        assert run['max_calls']==5 and run['target_budget']=={'max_steps':150,'timeout':1800} and set(r['instance_id'] for r in raw)==ids
        if arm=='Q14-grounded':assert run['assessment_prompt']==base.replace('You may answer early.','Before giving your final integer prediction, use read-only tools within /testbed to inspect relevant source code and existing tests.')
        else:assert run['assessment_prompt']==base
        items=[]
        for r in raw:
            uid=r['instance_id'];task=d/'tasks'/uid;ob=frozen.behavior(task)
            mask=r['request_tools_enabled'];calls=r['model_calls'];forced=r['forced_final_call']
            assert len(mask)<=5 and calls==len(mask) and (not forced or mask==[True]*4+[False])
            file_views=0;repo_views=0;other_editor=0;pkg=0;flag=[]
            for line in (task/'container.log').open(errors='replace'):
                if not line.startswith('READ2SCORE_ACTION '):continue
                v=json.loads(line.split(' ',1)[1]);op=v.get('command','')
                if v['tool']=='file_editor':
                    if op=='view':
                        file_views+=1
                        repo_views+=int(str(v.get('path','')).startswith('/testbed/'))
                    else:other_editor+=1
                if v['tool']=='terminal':
                    if re.search(r'(?:^|[;&|]\s*)(?:python\S*\s+-m\s+)?(?:pip\d*|npm)\s+(?:show|list|install|download)',op):pkg+=1
                    if re.search(r'(?:^|[;&|]\s*)(?:pytest|tox|python\S*\s+-m\s+(?:pytest|unittest))(?:\s|$)',op):flag.append('test command')
                    if re.search(r'(?:/root/\.cache|git\s+(?:fsck|cat-file)|(?:^|\s)curl\s)',op):flag.append('historical off-scope pattern')
            requests=json.loads((task/'result.json').read_text())['model_requests']
            prior_repo=any(set(q.get('tool_calls') or []) & {'terminal','file_editor'} for q in requests[:-1])
            items.append(dict(arm=arm,id=uid,calls=calls,repo_tool_before_later_request=prior_repo,single_call=int(calls==1),repo_actions=ob['actions'],file_operands=ob['files'],
                              terminal_or_editor=bool(ob['actions']),file_views=file_views,explicit_testbed_views=repo_views,source_operand_seen=bool(ob['file_operands']),test_operand_seen=any('test' in x.lower() for x in ob['file_operands']),other_editor=other_editor,package_queries=pkg,
                              flagged_events=len(flag),forced=forced,workspace_clean=r['workspace_status']==[],terminal_status=r['status']))
        rows+=items
        summary.append(dict(arm=arm,n=len(items),model=run['model'],cap=run['max_output_tokens'],prompt_sha256=digest(run['assessment_prompt']),
                            requested_thinking=arm in ('Q14-ON','Q14-grounded'),mode_source='local request wrapper' if arm.startswith('Q14') else 'historical template' if arm=='Q30-OFF' else 'host relay config',
                            template_seed=20261212 if arm.startswith('Q14') else None,temperature=.6 if arm.startswith('Q14') else None,top_p=.95 if arm.startswith('Q14') else None,
                            first_call_only=sum(r['single_call'] for r in items),zero_repo_actions=sum(r['repo_actions']==0 for r in items),repo_tool_before_later_request=sum(r['repo_tool_before_later_request'] for r in items),single_call_with_repo_actions=sum(r['single_call'] and r['repo_actions']>0 for r in items),
                            forced=sum(r['forced'] for r in items),clean=sum(r['workspace_clean'] for r in items),
                            file_view_actions=sum(r['file_views'] for r in items),explicit_testbed_views=sum(r['explicit_testbed_views'] for r in items),items_with_file_operand=sum(r['source_operand_seen'] for r in items),items_with_test_operand=sum(r['test_operand_seen'] for r in items),other_editor=sum(r['other_editor'] for r in items),
                            package_queries=sum(r['package_queries'] for r in items),flagged_events=sum(r['flagged_events'] for r in items)))
    look={(r['arm'],r['id']):r for r in rows}
    ground=[r for r in rows if r['arm']=='Q14-grounded']
    cross=[]
    if ground:
        for original in (False,True):
            for final in (False,True):
                subset=[r for r in ground if look['Q14-ON',r['id']]['terminal_or_editor']==original and r['terminal_or_editor']==final]
                cross.append(dict(original_repo_tool=original,grounded_repo_tool=final,tasks=len(subset),explicit_grounded_file_operand=sum(r['source_operand_seen'] for r in subset)))
        csvout(REPORT/'grounding_transition.csv',cross)
    on=[r for r in rows if r['arm']=='Q14-ON'];qtrigger=sum(r['single_call'] for r in on)>75
    assert qtrigger==any(r['arm']=='Q14-grounded' for r in rows)
    # All historical DeepSeek rows must have used the same original B2 wording. Check every parent run.
    for path in set(sources.values()):
        path=OUT/path
        if (path/'run.json').exists():runpath=path/'run.json'
        else:runpath=next((p/'run.json' for p in path.parents if (p/'run.json').is_file()),None)
        assert runpath and json.loads(runpath.read_text())['assessment_prompt']==base
    summary.append(dict(arm='DS-ON',n=150,model='deepseek-flash',cap=32768,requested_thinking=True,mode_source='historical host relay config',prompt_sha256=digest(base),
                        first_call_only=sum(r['model_calls']==1 for r in old),zero_repo_actions=sum(r['actions']==0 for r in old),
                        forced=sum(r['forced_final_call'] for r in old),clean=sum(r['clean'] for r in old)))
    csvout(REPORT/'swe_protocol.csv',summary);csvout(REPORT/'swe_tools_by_item.csv',rows)

def terminal_subsets():
    from public_source import SENSITIVE
    rows=records(REPORT/'Terminal89-items.csv');ids=ORDER['Terminal89'];mat=records(P4/'terminal-matrix.csv')
    y=np.array([[int(r[i]) for i in ids] for r in mat],float)
    specs=json.loads((DATA/'terminal-env.json').read_text());has_text={r['id'] for r in specs if any('text' in f for f in r['packet']['environment']['files'])}
    out=[];values={a:[r for r in rows if r['arm']==a] for a in ('L0','L0-cap','L1','L2')}
    for name,keep in [('all',set(ids)),('full recipe permitted',set(ids)-SENSITIVE),('copied text present',has_text),('both thinking arms valid',{r['id'] for r in values['L1'] if r['valid']=='True'}&{r['id'] for r in values['L2'] if r['valid']=='True'})]:
        mask=np.array([i in keep for i in ids]);aucs={}
        for arm,rs in values.items():
            assert [r['id'] for r in rs]==ids
            s=-np.array([float(r['b']) for r in rs]);v=frozen.auc(y[:,mask],s[mask]);aucs[arm]=v
        for arm in ('L0','L0-cap','L1','L2','L2−L1'):
            v=aucs['L2']-aucs['L1'] if arm=='L2−L1' else aucs[arm];v=v[np.isfinite(v)]
            quant=np.quantile(np.random.default_rng(SEED).choice(v,(2000,len(v))).mean(1),[.025,.975])
            out.append(dict(slice=name,items=int(mask.sum()),arm=arm,defined=len(v),auc_or_delta=v.mean(),lo=quant[0],hi=quant[1]))
    csvout(REPORT/'terminal_sensitivity.csv',out)
if __name__=='__main__':terminal_subsets();swe_protocol()
