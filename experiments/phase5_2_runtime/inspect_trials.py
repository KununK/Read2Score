"""Audit orphaned trial references against the pinned official job directory tree."""
from official import *
def inspect():
    base=S/'terminal-results';revision=(P/'hf.rev').read_text().strip()
    receipts={x['agent']+'/'+x['trial']:x for x in (js(p) for p in (ARCH/'terminal').glob('*.json'))}
    index=ARCH/'terminal-index';index.mkdir(exist_ok=True)
    locked=rows(P/'terminal-trials.csv')
    for x in locked:
        k=x['agent']+'/'+x['trial'];cache=receipts.get(k,{})
        if cache.get('total_s') is not None:continue
        group=base/'submissions/terminal-bench/2.0'/x['agent']
        sources=[p for p in group.glob('*/result.json') if x['trial'] in p.read_text()]
        for j in sources:
            job=str(j.parent.relative_to(base))
            url='https://huggingface.co/api/datasets/harborframework/terminal-bench-2-leaderboard/tree/'+revision+'/'+quote(job)
            dest=index/(fingerprint(job.encode())+'.json')
            if not dest.exists():
                b=fetch(url);assert b;dest.write_bytes(b)
            entries=js(dest);found=[e['path'] for e in entries if e['path'].split('/')[-1]==x['trial']]
            if not found:print('not listed in original job',k,'entries',len(entries));continue
            if cache and 'exact trial' in cache.get('reason',''):
                suburl='https://huggingface.co/api/datasets/harborframework/terminal-bench-2-leaderboard/tree/'+revision+'/'+quote(found[0])
                dest=index/(fingerprint(found[0].encode())+'.json')
                if not dest.exists():
                    b=fetch(suburl)
                    if b:dest.write_bytes(b)
                if dest.exists():
                    entries=js(dest);files=[e['path'].split('/')[-1] for e in entries]
                    for e in entries:
                        if e['path'].endswith('/config.json'):
                            data=fetch(H+revision+'/'+quote(e['path']))
                            if data:
                                cfg=json.loads(data)
                                print('config',k,cfg.get('trial_name'),[f for f in cfg if f in ('started_at','finished_at','duration','latency')])
                                summary=dict(path=e['path'],sha256=fingerprint(data),internal_trial=cfg.get('trial_name'),times={f:cfg[f] for f in ('started_at','finished_at','duration','latency') if f in cfg})
                                dump(index/(fingerprint(e['path'].encode())+'-metadata.json'),summary)
                    print('trial files',k,files)
            elif k not in receipts and x['agent'].startswith('MAYA'):
                b=fetch(H+revision+'/'+quote(found[0]+'/result.json'))
                if b:
                    raw=json.loads(b);print('sample',x['trial'],raw.get('trial_name'),(raw.get('verifier_result') or {}).get('rewards'),x['label'],raw.get('started_at'),raw.get('finished_at'));return
if __name__=='__main__':inspect()
