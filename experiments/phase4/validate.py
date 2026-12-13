from analysis import *
import hashlib,subprocess,re
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from datetime import datetime,timezone
from collections import Counter
from PIL import Image
from report import FIGS,POOLS
from pathlib import Path
class HTML(HTMLParser):
    def __init__(self):super().__init__();self.urls=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        d=dict(attrs);self.ids.add(d.get('id',''));self.urls.extend(d[k] for k in ('src','href') if k in d)
def refs(file):
    txt=file.read_text()
    if file.suffix=='.html':
        p=HTML();p.feed(txt);return p.urls,p.ids
    return re.findall(r'!?\[[^]\n]*\]\(([^)\s]+)\)',txt),{i.lower().replace(' ','-') for i in re.findall(r'^#+\s+(.+)$',txt,re.M)}
def links(files):
    count=0;bad=[]
    for f in files:
        for s in refs(f)[0]:
            u=urlsplit(s)
            if u.scheme or u.netloc:continue
            dest=(f.parent/unquote(u.path)).resolve() if u.path else f; count+=1
            if not dest.exists() or (u.fragment and dest.suffix in ('.html','.md') and unquote(u.fragment) not in refs(dest)[1]):bad.append([str(f),s])
    return dict(files=len(files),refs=count,broken=bad)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    qpath=ROOT/'outputs/p4-reader-qwen30b-clean150';parse=json.loads((qpath/'parse_audit.json').read_text())
    assert len(parse)==len(set(r['instance_id'] for r in parse))==150
    assert all(r['clean'] and len(r['tool_mask'])<=5 for r in parse)
    smoke=json.loads((ROOT/'outputs/p4-reader-qwen30b-smoke3/parse_audit.json').read_text()); assert len(smoke)==3 and all(r['valid'] and r['forced'] and r['clean'] for r in smoke)
    old={ (r['pool'],int(r['k']),r['method']):r for r in readcsv(ev.REPORT/'metrics.csv')};diff=[]
    metrics=readcsv(R/'metrics.csv');pairs=readcsv(R/'paired.csv')
    for r in metrics:
        method={'2-View Read-MoE-CAT':'No-interaction', 'Read-MoE-CAT (3-View, +Interaction)':'Read-MoE-CAT','Repo-Stratified':'Repo'}.get(r['method'],r['method'])
        ix=r['pool'],int(r['k']),method
        if ix in old:diff.extend(abs(float(r[k])-float(old[ix][k])) for k in MEASURES)
        assert all(np.isfinite(float(r[k])) and float(r[k+'_lo'])<=float(r[k+'_hi']) for k in MEASURES)
    assert diff and max(diff)<1e-7,max(diff)
    assert len(pairs)==4*sum(r['method']!=MAIN for r in metrics)
    ids=[r['instance_id'] for r in jsonl(ev.PROFILE)];held=ev.locked_ids(ids)[0];order={p:(held if p in ('CleanReader','Clean150') else ids[100:] if p=='Rest400' else ids[:100] if ('Controlled' in p or 'Drift' in p) else [r['id'] for r in json.loads((D/(('bfcl' if p=='BFCL800' else 'terminal')+'-input.json')).read_text())] if p in ('BFCL800','Terminal89') else ids) for p in POOLS}
    (D/'item-order.json').write_text(json.dumps(order,indent=1))
    # Warm split assignments sorted in exactly the same order as matrices in analysis.py.
    folds=[]
    for p in POOLS:
        mat='controlled' if 'Controlled' in p or 'Drift' in p else 'strict' if p=='Strict500' else 'public'
        aa=[r['agent'] for r in readcsv(D/(('bfcl' if p=='BFCL800' else 'terminal')+'-matrix.csv'))] if p in ('BFCL800','Terminal89') else ev.matrix(mat,order[p])[0]
        if 'Drift' in p:aa=aa[1:]
        folds.extend(dict(pool=p,agent=a,test_fold=int(fold) if p not in ('Controlled100','Drift6') else 'external vs 62') for a,fold in zip(aa,ev.oof(len(aa))))
    dump('folds.csv',folds)
    # Flip every unobserved outcome for each public agent; K observations and final scores must be invariant.
    agents,y=ev.matrix('public',ids);space=Map(ev.features(ids),'interaction')
    checked=[]
    for k in (20,40,60):
        cat=space.estimate(y,k,**PARAM);z=1-y
        for i,idx in enumerate(cat['selected']):z[i,idx]=y[i,idx]
        replay=space.estimate(z,k,**PARAM);assert np.array_equal(cat['selected'],replay['selected']) and np.allclose(cat['rasch'],replay['rasch']);checked.append(k)
    dimensions={}
    view=R.parent/'view/v2'
    for name in FIGS:
        im=Image.open(R/(name+'.png'));im.verify();dimensions[name]=im.size;assert min(im.size)>1500 and digest(R/(name+'.png'))==digest(view/'assets'/(name+'.png'))
    script=(view/'index.html').read_text();j=json.loads(re.search('<script id="data" type="application/json">(.*?)</script>',script,re.S)[1]);assert len(j)==len(metrics)
    # Exercise filter handling for all pool × K pairs in a DOM stub with actual dashboard JS.
    code=re.findall(r'<script>(.*?)</script>',script,re.S)[-1]
    test="""const fs=require('fs'), datasetText=fs.readFileSync(process.argv[2],'utf8').match(/<script id="data" type="application\\/json">([\\s\\S]*?)<\\/script>/)[1]; class Select{opts=[];value=null;add(o){this.opts.push(o);if(this.value===null)this.value=o.value}set length(v){this.opts=[];this.value=null}};global.Option=class{constructor(t,v){this.value=v}};const els={pool:new Select,budget:new Select,status:{},data:{textContent:datasetText},rows:{r:[],replaceChildren(){this.r=[]},insertRow(){let row={insertCell(){return {} }};this.r.push(row);return row}}};global.document={querySelector:s=>els[s.slice(1)]};"""
    test+=code+";let count=0;for(const x of P.opts){P.value=x.value;P.onchange();for(const b of K.opts){K.value=b.value;K.onchange();if(els.rows.r.length!==dataset.filter(r=>r.p===P.value&&r.k===+K.value).length)throw Error('rows');count++}}console.log(count)"
    js=ROOT/'outputs/p4-analysis/dashboard-test.cjs';js.write_text(test); combinations=int(subprocess.check_output(['node',js,view/'index.html'],text=True))
    # Public sources + analytic products can be verified independently of the protected-history snapshot.
    sources={str(p.relative_to(D)):digest(p) for p in sorted((D/'sources').rglob('*')) if p.is_file()}
    with (D/'source-sha256.json').open('w') as f:json.dump(sources,f,indent=1)
    matrices={p.name:digest(p) for p in D.glob('*matrix.csv')}
    protected=json.loads((D/'protected.json').read_text());oldout={str((ROOT.parent/p).resolve()) for p in protected['roots'] if p.startswith('Read2Score/outputs/')}
    assert all(str(p.resolve()) in oldout or p.name.startswith('p4-') for p in (ROOT/'outputs').iterdir())
    snapshot=subprocess.check_output([sys.executable,'-B',Path(__file__).with_name('protect.py'),'after'],text=True).strip()
    evidence=json.loads((R/'evidence.json').read_text());assert evidence['action_checks']['unresolved']==0 and evidence['qwen_budget_ok']
    gpu=[]
    for server in [ROOT/'outputs/p4-qwen-server',ROOT/'outputs/p4-qwen-server-direct']:
        c=json.loads((server/'server.json').read_text());duration=(server/'released.txt').stat().st_mtime-c['started']
        assert (server/'STOP').exists();gpu.append(dict(run=server.name,gpus=c['gpus'],elapsed_seconds=duration,gpu_hours=duration*len(c['gpus'])/3600,release=(server/'released.txt').read_text().splitlines()))
    host=(ROOT/'outputs/p4-analysis/final-host.txt').read_text().splitlines()
    sentinel=next(i for i,l in enumerate(host) if l.startswith('gpu_uuid, pid,'));assert len(host[sentinel+1:])==1
    audit=dict(swe_reproduced_metric_values=len(diff),maximum_absolute_discrepancy=max(diff),metrics=len(metrics),paired=len(pairs),paired_bootstrap=1000,route_leakage_flip_test=checked,source_files=len(sources),matrix_sha256=matrices,protected_entries=len(protected['hashes']),protected_files=sum(len(x)==64 for x in protected['hashes'].values()),protected_before_sha256=digest(D/'protected.json'),heldout_sha256=digest(ROOT/'data/verified-clean-heldout150.json'),protected_after=snapshot,gpu=gpu,final_host=host,active_compute_processes=0,dashboard_filter_states=combinations,figures=dimensions)
    # Create the target before checking self-referential audit links.
    file=R/'checks.json';file.write_text(json.dumps(audit,indent=2));audit['v2_links']=links(sorted([*view.rglob('*.md'),*view.rglob('*.html')]));audit['report_links']=links([R/'report.md',R/'tables.md']);assert not audit['v2_links']['broken'] and not audit['report_links']['broken'],(audit['v2_links'],audit['report_links'])
    audit['verified_at']=datetime.now(timezone.utc).isoformat()
    file.write_text(json.dumps(audit,indent=2));print(json.dumps({k:audit[k] for k in ['protected_entries','protected_files','protected_after','metrics','paired','v2_links','report_links','active_compute_processes','dashboard_filter_states']},ensure_ascii=False))
if __name__=='__main__':main()
