"""Final checks. Read every protected file once for the SHA-256 and secret scans."""
from pathlib import Path
import stat,subprocess,os,json,hashlib,csv,re,sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from urllib.parse import unquote
from protect import root,report,manifest,digest
secretfile=root/'.env.openai'
def js(path):return json.loads(path.read_bytes())
def data(name):
    with (report/name).open() as h:return list(csv.DictReader(h))
def git(*args):return subprocess.check_output(['git','-C',str(root),*args])
def scan():
    assert stat.S_IMODE(secretfile.stat().st_mode)==0o600 and not secretfile.is_symlink()
    assert not git('ls-files','--','.env.openai') and git('check-ignore','--','.env.openai').strip()==b'.env.openai'
    key=secretfile.read_bytes().strip().split(b'=',1)[1]
    assert len(key)>50
    pre=js(manifest)
    seen={};files=[];hits=[];counts=Counter()
    def inspect(item):
        p,protected=item
        h=hashlib.sha256()
        last=b'';found=False;size=0
        with p.open('rb') as f:
            while buf:=f.read(2**20):
                if protected:h.update(buf)
                size+=len(buf)
                if key in buf or key in last+buf[:len(key)]:found=True
                last=buf[-len(key):]
        return p,protected,h.hexdigest(),found,size
    for group in [root,report.parent]:
        for p in group.rglob('*'):
            if p==secretfile:continue
            q=p.relative_to(group)
            protected=((group==root and q.parts[0] in ('data','outputs') and len(q.parts)>1
                        and not (q.parts[:2]==('data','phase6_1') or (q.parts[0]=='outputs' and q.parts[1].startswith('p61-'))))
                        or (group==report.parent and q.parts[0]!=report.name))
            name=str(p.relative_to(root.parent))
            if p.is_symlink():
                if protected:seen[name]='symlink:'+os.readlink(p)
                if key in os.fsencode(os.readlink(p)):hits.append(name)
            elif p.is_dir():
                if protected:seen[name]='directory'
            elif p.is_file():
                if group==root or protected or report in p.parents:files.append((p,protected))
            else:raise RuntimeError('unexpected filesystem object: '+name)
    print('scan files',len(files),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for p,protected,h,found,nbytes in pool.map(inspect,files):
            name=str(p.relative_to(root.parent))
            if protected:seen[name]=h
            if found:hits.append(name)
            counts['repo_files' if root in p.parents else 'report_files']+=1
            counts['bytes']+=nbytes
    # Include Git blobs even when packed. Never print their contents.
    items=git('cat-file','--batch-all-objects','--batch-check=%(objectname) %(objecttype)').splitlines()
    for line in items:
        oid,t=line.decode().split()
        if t in ('blob','commit','tag'):
            if key in git('cat-file',t,oid):hits.append(oid)
            counts['git_objects']+=1
    diff=sorted(k for k in set(pre)|set(seen) if pre.get(k)!=seen.get(k))
    print('historical differences',len(diff),'credential hits',len(hits))
    return dict(historical_files=sum(len(v)==64 for v in pre.values()),protected_entries=len(pre),before_sha256=digest(manifest),
           view_files=sum('/view/' in k and len(v)==64 for k,v in pre.items()),historical_diff=diff,
           view_diff=[k for k in diff if '/view/' in k],history_added=len(seen.keys()-pre.keys()),history_deleted=len(pre.keys()-seen.keys()),
           history_modified=sum(pre[k]!=seen[k] for k in pre.keys()&seen.keys()),
           credential_permissions='0600',git_ignored=True,tracked=False,credential_literal_scan_matches=len(hits),
           scan_scope='All regular files in worktree including ignored files except .env.openai, git objects, reports. Exact credential bytes.',scan_counts=dict(counts))
def preflight():
    summary=js(report/'summary.json')
    tests=js(root/'data/phase6_1/cat/test_results.json')
    assert tests['tests_passed']==4 and tests['final']['item_matches']==1812
    assert tests['totals']['flipped_unchanged']==tests['totals']['n']
    manifest_rows=data('openai_reader_profiles.csv')
    assert len(manifest_rows)==814
    costs=data('openai_costs.csv')
    assert len(costs)==16 and all(int(r['n'])==3 and r['gate']=='True' for r in costs if r['stage']=='smoke')
    assert sum(int(r['n']) for r in costs if r['stage']=='read')==814
    assert len({(r["pool"],r["reader"],r["item_id"]) for r in manifest_rows})==814
    assert all(r["historical_input_verified"]=="True" for r in manifest_rows)
    invalid=[r for r in manifest_rows if int(r["valid"])==0]
    assert all(not r["p"] and float(r["b"])==0 for r in invalid)
    assert abs(float(js(report/'timing_checks.json')['openai']['total_usd'])-sum(float(t['usd']) for t in costs))<1e-9
    result=[]
    for cfg in sorted(root.glob('outputs/p61-*/run.json')):
        if not cfg.parent.name.startswith(('p61-read-','p61-smoke3-')):continue
        v=js(cfg);d=cfg.parent;f=js(d/'complete.json')
        assert v['max_output_tokens']==32768 and v['effort']=='high' and v['workers']==8 and not v['tools']
        assert f['total']==len(v['inputs']) and ('smoke3' not in d.name or f['gates'])
        for uid,h in v['inputs'].items():
            row=js(d/'items'/(uid+'.json'))
            assert row['input_sha256']==h and row['model']==v['model']
            calls=row['calls'];n=2 if row['pool']=='Clean150' else 1
            assert len([c for c in calls if not c['rescue']])+len(row.get('rejected',[]))==n
            if row.get('rejected'):assert not row['valid'] and row['p'] is None and all(v['code']=='invalid_prompt' for v in row['rejected'])
            for j,c in enumerate(calls):
                assert c['effort']==('low' if c['rescue'] else 'high')
                if c['rescue']:assert j>0 and calls[j-1]['finish']=='max_output_tokens' and not calls[j-1]['rescue']
                if c['finish']=='max_output_tokens' and not c['rescue']:assert calls[j+1]['rescue']
            if n==2:
                assert row['clean'] and len(row['files'])<=5 and sum(q['chars'] for q in row['files'])<=48000
                assert all(q['chars']<=12000 for q in row['files']) and row['tree_chars']<=24000
            if row['valid']:assert 0<=row['p']<=1 and abs(100*row['p']-round(100*row['p']))<1e-10
        result.append(dict(tag=d.name,**f))
    assert len(result)==14
    for v in result:
        if 'smoke3' not in v['tag']:
            sm=next(q for q in result if q['tag']==v['tag'].replace('p61-read-','p61-smoke3-'))
            assert sm['end']<v['start'] and sm['total']==3 and sm['gates']
    assert sum(r['total'] for r in result if 'smoke3' not in r['tag'])==814
    metrics=data('cat_mechanism_ablation.csv')
    m={(r['dataset'],r['reader'],r['method'],r['k'],r['readout']):r for r in metrics}
    assert len(m)==len(metrics)==1701
    assert len(data('cat_contributions.csv'))==35*28
    timed=data('cat_waves_wallclock_pareto.csv')
    for r in timed:
        if r['method']=='Full':continue
        j=m[(r['pool'],r['reader'],r['method'],r['k'],'mean' if r['readout']=='integral' else 'observed')]
        assert abs(float(j['mae'])-float(r['mae_all_pp']))<1e-8
        assert abs(float(r['unblocked_8w_min'])+float(r['barrier_min'])+float(r['route_ms'])/60000-float(r['our_8w_min']))<1e-7
    assert len(set(r['pool'] for r in timed))==6
    charts={}
    from PIL import Image
    for fig in ['fig_p61_five_families_and_ceiling','fig_p61_cat_anatomy_and_waves']:
        pdf=report/(fig+'.pdf');png=report/(fig+'.png')
        with Image.open(png) as im:
            assert min(im.info['dpi'])>=299.9 and im.width>=3000
            charts[fig]=dict(png_sha=digest(png),pdf_sha=digest(pdf),size=im.size,dpi=im.info['dpi'])
        assert pdf.read_bytes().startswith(b'%PDF-')
    broken=[];links=0
    for p in report.glob('*.md'):
        for x in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if x.startswith(('https:','http:','#')):continue
            links+=1
            if not (p.parent/unquote(x.split('#')[0].strip('<>'))).exists():broken.append(x)
    print('links',links,'missing',broken[:8])
    assert not broken
    return dict(valid_direct=814-len(invalid),neutral_invalid=len(invalid),broken_links=broken,checked_links=links,openai_batches=result,tests=tests['totals'],offline_tests=tests['final'],
       plots=charts,cat_metric_rows=len(metrics),verified_timing_rows=len(timed),paired_tests=len(data('cat_paired.csv')),
       controlled_historical_forecasts=tests['totals']['legacy_verified'],historical_model_calls=0)
if __name__=='__main__':
    out=report/'checks.json'
    if not out.exists():out.write_text('{}')
    x=preflight()
    if '--quick' not in sys.argv:
        x.update(scan())
        x['passed']=not x['historical_diff'] and not x['credential_literal_scan_matches']
        out.write_text(json.dumps(x,indent=2,ensure_ascii=False))
        assert x['passed']
