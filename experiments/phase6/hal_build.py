"""HAL official-pool and metering audit; no answers, prompts, or unobserved durations in outputs."""
from hal_unpack import *
from hal_rates_extra import locate
import functools,ast,subprocess
SETS={'gaia':('GAIA165',165),'corebench_hard':('CORE45',45),'taubench_airline':('TAU-Airline50',50),'taubench_retail':('TAU-Retail115',115)}
PUBLIC={p.name:set(re.findall(r'/([^ /"\']+?UPLOAD\.zip)',p.read_text())) for p in SRC.glob('*-official.html')}
def read(p):return json.loads(p.read_bytes())
def emit(p,records):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.writing')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        w.writeheader();w.writerows(records)
    tmp.replace(p)
def expression(node):
    if isinstance(node,ast.Constant) and isinstance(node.value,(str,int,float)):return node.value
    if isinstance(node,ast.Dict):return {expression(k):expression(v) for k,v in zip(node.keys,node.values)}
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):return expression(node.left)/expression(node.right)
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):return expression(node.left)*expression(node.right)
    raise ValueError(ast.dump(node)[:180])
@functools.lru_cache(None)
def rates(commit):
    path=locate(commit) if commit else None
    if not path:return {},{},'',False
    env={};text=path.read_text()
    for node in ast.parse(text).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('MODEL_PRICES_DICT','CACHED_PRICE_OVERRIDES'):
            env[node.targets[0].id]=expression(node.value)
    # Some HAL versions expressly exclude unpriced models in get_total_cost.
    # Follow the historical ledger only when every item has a priced model and
    # the priced leaf subtotal reconciles exactly to the published invoice.
    skips=bool(re.search(r'if k not in MODEL_PRICES_DICT:\s*continue',text))
    return env.get('MODEL_PRICES_DICT',{}),env.get('CACHED_PRICE_OVERRIDES',{}),hashlib.sha256(path.read_bytes()).hexdigest(),skips
def item_cost(usage,prices,cache,skips):
    tokens=0;usd=0.;bad=[]
    for model,(input_n,hit,create,output_n,count) in usage.items():
        tokens+=input_n+create+output_n
        if model not in prices:
            bad.append(model);continue
        rate=prices[model];rate_in=rate.get('prompt_tokens',0);rate_out=rate.get('completion_tokens',0)
        usd+=(input_n-hit)*rate_in+(hit+create)*cache.get(model,rate_in)+output_n*rate_out
    return tokens if usage else None,usd if usage and (not bad or (skips and len(bad)<len(usage))) else None,bad
def invoice_prices(commit,x):
    prices,cache,digest,skips=rates(commit)
    aliases={}
    # OpenRouter omits the route prefix in Weave model IDs. Only bind an exact
    # suffix to the model named by THIS submission, never a similar model.
    model=x['model']
    if model and model.startswith('openrouter/') and model in prices:
        name=model.removeprefix('openrouter/')
        if name not in prices and any(name in t for t in x['usage'].values()):
            prices={**prices,name:prices[model]}
            if model in cache:cache={**cache,name:cache[model]}
            aliases[name]=model
    return prices,cache,digest,skips,aliases
def canonical(x):
    scaffold=x['scaffold'].split('(')[0].strip()
    if re.match(r'(?i)^hal[ _-]?generalist\b',scaffold):scaffold='HAL Generalist Agent'
    if re.match(r'(?i)^core[ _-]?agent\b',scaffold):scaffold='CORE-Agent'
    if re.search(r'(?i)tool[ _-]?calling',scaffold):scaffold='Taubench ToolCalling'
    if re.search(r'(?i)few[ _-]?shot',scaffold):scaffold='Taubench Few Shot'
    model=str(x['model'] or '').strip()
    effort=str(x.get('effort') or '').strip().lower()
    if not effort:
        m=re.search(r'(?i)[\s(-](low|medium|high|minimal|no)(?:[ )]|$)',x['scaffold'])
        if m:effort=m.group(1).lower()
    base=re.sub(r'^(openrouter/|openai/|anthropic/|google/|gemini/|deepseek/|together_ai/deepseek-ai/)+','',model.lower())
    if not base:
        m=re.search(r'\(([^)]+)\)',x['scaffold'])
        base=m.group(1).lower() if m else x['source']
    return scaffold,base,effort
def process(x,ids):
    good=x['successful'];bad=x['failed'];success=set(good);labels=success|set(bad);n=len(ids)
    pool=SETS[x['benchmark']][0]
    score=len(good)/len(labels) if labels else None
    delta=abs(score-x['accuracy']) if score is not None and isinstance(x['accuracy'],(float,int)) else None
    group=canonical(x)
    airline=x['benchmark']=='taubench_airline'
    listed=any(x['source'] in names for names in PUBLIC.values())
    generalist=airline and group[0]=='HAL Generalist Agent'
    if set(ids)!=labels:reason='incomplete or non-standard item set'
    elif len(good)+len(bad)!=len(labels):reason='conflicting or repeated task IDs'
    elif delta is None or delta>=1e-6:reason='score mismatch or missing official accuracy'
    elif x['flags']:reason='explicit contamination or stop marker'
    elif airline and (group[0]=='Taubench Few Shot' or re.search('few_?shot',x['source'])):reason='HAL withdrawn Few Shot test-set leakage'
    elif not good and x['benchmark'].startswith('taubench'):reason='all-zero tau submission'
    else:reason=''
    agent=' / '.join(q for q in group if q)
    tariff=x['git'];price,cache,digest,skips=rates(tariff);aliases={}
    # Some submission checkouts pre-date the model in their own invoice.
    # Use one pinned HAL price table ONLY if the entire official top-level
    # per-model usage reproduces the invoice to < 1 microdollar. Never
    # allocate the top-level cost across questions, or fit tariffs.
    fallback=SRC/'invoices'/(Path(x['source']).stem+'.json')
    fallback_record=read(fallback) if fallback.exists() else {}
    models={m for y in x['usage'].values() for m in y}
    if models-set(price) and fallback_record.get('exact'):
        assert fallback_record['archive_sha256']==x['sha256']
        tariff=fallback_record['commit'];price,cache,digest,skips,aliases=invoice_prices(tariff,x)
        assert digest==fallback_record['tariff_sha256']
        assert not models-set(price)
        assert abs(item_cost(fallback_record['counters'],price,cache,False)[1]-x['official_usd'])<1e-6
    aggregate=SRC/'task_metrics'/(Path(x['source']).stem+'.json')
    metrics=read(aggregate) if aggregate.exists() else {}
    if metrics:assert metrics['sha256']==x['sha256']
    direct=metrics.get('rows',{})
    cost_key=next((k for k in ['total_cost','estimated_cost'] if set(direct)==set(ids) and
                   all(k in direct[t] and direct[t][k]>=0 for t in ids)),None)
    items=[];unpriced=set()
    for task in ids:
        if task not in labels:continue
        time=x['clocks'][task];usage=x['usage'].get(task,{})
        leaf_tokens,leaf_usd,unknown=item_cost(usage,price,cache,skips);unpriced.update(unknown)
        usd=direct[task][cost_key] if cost_key else leaf_usd
        counters=direct.get(task,{})
        tokens=counters.get('total_tokens',leaf_tokens)
        if 'total_input_tokens' in counters and 'total_output_tokens' in counters:
            tokens=counters['total_input_tokens']+counters['total_output_tokens']
        items.append(dict(agent=agent,item=task,label=int(task in success),seconds=time['seconds'],usd=usd,tokens=tokens,
                          leaf_usd=leaf_usd,leaf_tokens=leaf_tokens,
                          official_first_call_start=time['first'],official_last_call_start=time['last'],
                          leaf_start=time.get('leaf_first'),leaf_end=time.get('leaf_last'),leaf_span_s=time.get('leaf_window'),
                          leaf_requests=sum(v[4] for v in usage.values())))
    timed=sum(t['seconds'] is not None for t in items);costed=sum(t['usd'] is not None for t in items)
    leaf_timed=sum(t['leaf_span_s'] is not None and t['leaf_span_s']>0 for t in items)
    total=sum(t['usd'] for t in items if t['usd'] is not None) if costed==n else None
    leaves=sum(t['leaf_usd'] for t in items) if len(items)==n and all(t['leaf_usd'] is not None for t in items) else None
    billed=x['official_usd'];diff=abs(total-billed)/billed if total is not None and isinstance(billed,(float,int)) and billed>0 else None
    status=[]
    if timed<n:status.append('missing official task clock')
    if costed<n:status.append('missing leaf usage or exact tariff')
    if diff is None:status.append('no verifiable positive total')
    elif diff>.1:status.append('cost discrepancy >10%')
    elif not cost_key and unpriced and diff>1e-6:status.append('unpriced leaf models, no exact tariff reconciliation')
    if x['badclock']:status.append('missing leaf timestamp')
    if leaf_timed<n:status.append('incomplete leaf span')
    if x['unavailable']:status.append('unattributed leaf usage')
    eligible=not status
    for t in items:
        t['valid']=int(eligible);t['runtime_eligible']=int(eligible);t['source']=x['source']
    rec=dict(pool=pool,source=x['source'],archive_sha256=x['sha256'],agent=agent,raw_agent=x['scaffold'],raw_model=x['model'],
        scaffold=group[0],base_model=group[1],reasoning_effort=group[2],timestamp=x['upload'],date=x['date'],currently_listed=int(listed),
        strict_keep=0,stop_caution='HAL Generalist scores are lower bounds; simulator STOP not guaranteed' if generalist else '',
        expected=n,matched=len(labels&set(ids)),successful=len(good),failed=len(bad),official_accuracy=x['accuracy'],
        calculated_accuracy=score,accuracy_abs_error=delta,keep=0,reason=reason,flags=json.dumps(x['flags']),
        raw_spans=x['raw_logs'],leaf_requests=x['leaf_calls'],unattributed=json.dumps(x['unavailable']),timed=timed,positive_leaf_windows=leaf_timed,
        zeros=sum(t['seconds']==0 for t in items),costed=costed,official_usd=billed,leaf_sum_usd=leaves,
        cost_basis='task_metrics.'+cost_key if cost_key else 'leaf_summary_usage',
        metered_sum_usd=total,relative_cost_error=diff,
        submission_commit=x['git'],tariff_commit=tariff,tariff_source_sha256=digest,unpriced_models='|'.join(sorted(unpriced)),
        invoice_fallback=int(tariff!=x['git'] or bool(aliases)),fallback_total=fallback_record.get('recomputed_total'),
        model_route_alias=json.dumps(aliases),
        metering='complete' if eligible else 'incomplete_timing_or_cost',runtime_eligible=int(eligible),metering_reason='; '.join(status))
    return rec,items
def main(partial=False,available=False):
    files=list((SRC/'observations').glob('*.json'));observed=[read(p) for p in files]
    manifest={m['path']:m for m in read(SRC/'tree.json') if m['path'].startswith(('gaia_','corebench_hard_','taubench_'))}
    all_names=set(manifest);scanned={x['source'] for x in observed}
    assert len(all_names)==150 and scanned<=all_names and len(scanned)==len(files)
    if not (partial or available):assert scanned==all_names
    audit=[];metadata={}
    for benchmark,(pool,n) in SETS.items():
        source=[x for x in observed if x['benchmark']==benchmark]
        if not source:
            metadata[pool]={'archives':0,'kept':0,'timed':0};continue
        target=DST/pool
        target.mkdir(exist_ok=True,parents=True)
        if not (target/'item_ids.json').exists():
            canonical_ids=[str(z['id']) for z in read(DST.parent/'profile'/(pool+'.json'))]
            assert len(set(canonical_ids))==n
            (target/'item_ids.json').write_text(json.dumps(sorted(canonical_ids,key=(int if benchmark.startswith('taubench_') else str)),indent=2))
        ids=read(target/'item_ids.json')
        if (DST.parent/'profile'/(pool+'.json')).exists():
            ref=[str(z['id']) for z in read(DST.parent/'profile'/(pool+'.json'))];assert sorted(ids)==sorted(ref)
        assert len(set(ids))==len(ids)==n
        cases=set();kept=[];itemrows=[]
        for x in sorted(source,key=lambda r:(r['upload'],r['source']),reverse=True):
            rec,items=process(x,ids)
            group=tuple(a.casefold() for a in canonical(x))
            if not rec['reason']:
                if group in cases:rec['reason']='older complete duplicate configuration'
                else:
                    cases.add(group);rec['keep']=1;rec['strict_keep']=int(pool!='TAU-Airline50' or rec['scaffold']=='Taubench ToolCalling')
                    rec['reason']='retained';kept.append(dict(agent=rec['agent'],**{t['item']:t['label'] for t in items}));itemrows+=items
            audit.append(rec)
        kept.sort(key=lambda x:x['agent'].casefold());itemrows.sort(key=lambda x:(x['agent'].casefold(),ids.index(x['item'])))
        selected=[x for x in audit if x['pool']==pool and x['keep']]
        assert len(kept)==len(set(k['agent'] for k in kept))
        complete_files={z for z in all_names if z.startswith(benchmark+'_')}=={x['source'] for x in source}
        prefix='preview_' if partial and (not complete_files or '--ready' not in sys.argv) else ''
        if kept:
            for name,rr in [('matrix.csv',kept),('items.csv',itemrows),('agents.csv',selected)]:emit(target/(prefix+name),rr)
            if pool=='TAU-Airline50':
                strict={x['agent'] for x in selected if x['strict_keep']}
                for name,rr in [('matrix.csv',kept),('items.csv',itemrows),('agents.csv',selected)]:
                    emit(target/(prefix+'strict_'+name),[x for x in rr if x['agent'] in strict])
                listed={x['agent'] for x in selected if x['currently_listed']}
                for name,rr in [('matrix.csv',kept),('items.csv',itemrows),('agents.csv',selected)]:
                    emit(target/(prefix+'listed_'+name),[x for x in rr if x['agent'] in listed])
        metadata[pool]=dict(archives=len(source),kept=len(kept),timed=sum(x['runtime_eligible'] for x in selected),
            listed=sum(r['currently_listed'] for r in selected),listed_timed=sum(r['currently_listed']*r['runtime_eligible'] for r in selected),
            nonconstant=sum(0<x['calculated_accuracy']<1 for x in selected),count_with_all_clocks=sum(x['timed']==n for x in selected),
            strict_kept=sum(x['strict_keep'] for x in selected),strict_timed=sum(x['strict_keep']*x['runtime_eligible'] for x in selected),
            counts=collections.Counter(x['reason'] for x in audit if x['pool']==pool))
    for row in audit:row.update(archive_verified=1,analysed_runtime=row['runtime_eligible']*row['keep'])
    if not partial:
        for name in sorted(all_names-scanned):
            bench=next(t for t in SETS if name.startswith(t+'_'))
            pool,n=SETS[bench]
            stamp=re.search(r'_(\d{10})(?:slim)?_UPLOAD',name)
            audit.append(dict(pool=pool,source=name,archive_verified=0,expected=n,
                timestamp=stamp[1] if stamp else '',currently_listed=int(any(name in names for names in PUBLIC.values())),
                keep=0,strict_keep=0,analysed_runtime=0,runtime_eligible=0,
                reason='archive_unavailable: direct HF transfer incomplete; contents not scored',
                metering='incomplete_timing_or_cost',metering_reason='archive not fully available'))
    for row in audit:
        entry=manifest[row['source']]
        row.update(expected_archive_sha256=entry['lfs']['oid'],expected_bytes=entry['size'])
    for benchmark,(pool,n) in SETS.items():
        count=sum(f.startswith(benchmark+'_') for f in all_names)
        meta=metadata[pool];meta.update(indexed=count,unavailable=count-meta['archives'])
    assert metadata['TAU-Retail115']['archives']==0, 'Unexpected revision; re-evaluate paired intersection before export'
    metadata['TAU-Combined165']={'archives':0,'kept':0,'timed':0,'reason':'No retail archives in fixed HF snapshot'}
    print(json.dumps(metadata,ensure_ascii=False,indent=2))
    if partial:emit(DST/'preview_submissions.csv',audit)
    else:
        emit(REPORT/'submissions_audit.csv',audit);(DST/'coverage.json').write_text(json.dumps(metadata,indent=2))
if __name__=='__main__':main('--preview' in sys.argv,'--available' in sys.argv)
