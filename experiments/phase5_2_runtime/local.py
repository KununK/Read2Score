from common import *
from official import fetch, BF
import collections, re, subprocess, concurrent.futures as cf
from urllib.parse import quote
from zoneinfo import ZoneInfo
def control():
    out=[];batches=[];svc=[];folders=set()
    for m in rows(D/'phase3/controlled_sources.csv'):
        root=O/m['folder'];f=root/'results.jsonl';assert digest(f)==m['sha256'] or digest(root/'run.json')==m['sha256'] or digest(root/'summary.json')==m['sha256']
        for l in f.read_bytes().splitlines():
            r=json.loads(l);uid=r['instance_id'];a=m['agent'];src=O/r.get('source_run',root.name);grade=src
            if a=='DS-Flash-H150' and uid in js(src/'summary.json')['repair']['task_ids']:src=grade=src/'repairs/astropy-submodules'
            if a=='Qwen2.5-Coder-7B' and uid in js(root/'summary.json')['verified_patch_bytes_sha256']:grade=O/(src.name+'-original')
            folders.update([src,grade]);p=src/'tasks'/uid/'result.json';raw=js(p)
            assert raw['elapsed_seconds']==r['elapsed_seconds']
            candidates=list(grade.glob(f'evaluation/*/logs/run_evaluation/*/*/{uid}/run_instance.log'))
            assert len(candidates)<=1
            cost=(r['input_tokens']-.98*r['prompt_cache_hit_tokens']+4*r['output_tokens'])/1e6 if a.startswith('DS-') else None
            x=dict(agent=a,item=uid,label=r['evaluation']['label'],solve_s=r['elapsed_seconds'],grade_s=None,test_s=None,total_s=None,source=str(p.relative_to(ROOT)),sha256=digest(p),fee_tariff_rmb=cost,gpu_card_hours=None,grade_status='missing instance boundaries')
            if candidates:
                g=candidates[0];t=g.read_text(errors='replace');sha=digest(g)
                def stamp(phrase):
                    matches=re.findall(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - \w+ - '+phrase,t,re.M)
                    return matches[0].replace(',','.') if len(matches)==1 else None
                start=stamp(r'Creating container for ');end=stamp(r'Container \S+ removed successfully\.')
                failed_cleanup=not end and stamp(r'Failed to remove container ')
                end=end or failed_cleanup
                tests=re.findall(r' - INFO - Test runtime: ([0-9.]+) seconds',t)
                gsec=duration(start,end);x.update(grade_s=gsec,grade_start=start,grade_end=end,test_s=float(tests[0]) if len(tests)==1 else None,
                    grade_status='docker create to final failed cleanup' if failed_cleanup else 'docker create to remove' if gsec is not None else 'missing log boundary',grade_source=str(g.relative_to(ROOT)),grade_sha256=sha)
            elif r['evaluation'].get('reason')=='empty_patch' and not raw.get('generated_patch'):
                x.update(grade_status='empty patch; no grading dispatched',grade_s=0.,test_s=0.)
            if x['grade_s'] is not None:x['total_s']=x['solve_s']+x['grade_s']
            out.append(x)
    for d in sorted(folders|{O/'baseline100',O/'baseline100/repairs/astropy-submodules/previous'}):
        p=d/'summary.json';j=js(p) if p.exists() else {}
        batches.append(dict(folder=str(d.relative_to(ROOT)),task_count=j.get('tasks'),grading_s=j.get('grading_seconds'),overall_s=j.get('elapsed_seconds'),sha256=digest(p) if p.exists() else None))
    for label,name in [('Qwen3-Coder-30B','p2/serve30'),('Qwen2.5-Coder-7B','p3/serve-q25c7-xml'),('Qwen2.5-Coder-14B','p3/serve-q25c14-edit')]:
        d=ROOT/'logs'/name;p=d/'server.json';j=js(p);log=d/'server.log'
        stamps=re.findall(r'(\d\d-\d\d \d\d:\d\d:\d\d).*API server: signalling HTTP server shutdown',log.read_text(errors='replace'))
        start=datetime.fromtimestamp(j['started'],ZoneInfo('Asia/Shanghai'));end=datetime.strptime(str(start.year)+'-'+stamps[-1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=start.tzinfo) if stamps else None
        svc.append(dict(agent=label,gpus=len(j['gpus']),start=start.isoformat(),shutdown=end.isoformat() if end else None,service_card_hours=(end-start).total_seconds()*len(j['gpus'])/3600 if end else None,scope='service incl smoke/other work; tasks concurrently batched',source=str(d.relative_to(ROOT)),metadata_sha256=digest(p),log_sha256=digest(log)))
    assert len(out)==700;write(R/'controlled_items.csv',out);write(R/'controlled_batches.csv',batches);write(R/'gpu_services.csv',svc)
def public():
    ext=ROOT/'external/swebench-experiments';rev=(ext/'commit').read_text().strip();repo='/tmp/read2score-p52-official-trees.git'
    agents=[r['agent'] for r in rows(D/'phase3/public.csv')];meta={e['name']:e for e in js(ext/'verified-index.json')}
    def job(a):
        pref='evaluation/verified/'+a
        dst=ARCH/'swe-trees';dst.mkdir(parents=True,exist_ok=True);file=dst/(a+'.txt')
        if file.exists():tree=file.read_bytes()
        else:
            tree=subprocess.check_output(['git','-C',repo,'ls-tree','-r',rev,pref]);file.write_bytes(tree)
        # Authenticate the exported recursive listing against the frozen official subtree,
        # even when replayed offline without the temporary Git object database.
        nested={}
        for line in tree.decode().splitlines():
            head,path=line.split('\t',1);mode,kind,oid=head.split();assert kind=='blob' and path.startswith(pref+'/')
            node=nested;parts=path[len(pref)+1:].split('/')
            for part in parts[:-1]:node=node.setdefault(part,{})
            node[parts[-1]]=(mode,bytes.fromhex(oid))
        def tree_id(node):
            chunks=[]
            for name,value in sorted(node.items(),key=lambda kv:kv[0]+('/' if isinstance(kv[1],dict) else '')):
                mode,oid=('40000',tree_id(value)) if isinstance(value,dict) else value
                chunks.append(mode.encode()+b' '+name.encode()+b'\0'+oid)
            blob=b''.join(chunks)
            return hashlib.sha1(b'tree '+str(len(blob)).encode()+b'\0'+blob).digest()
        assert tree_id(nested).hex()==meta[a]['sha']
        paths=[x.split('\t',1)[1] for x in tree.decode().splitlines()]
        logs=[x for x in paths if re.search(r'/(trajs?|logs?|trajectories)/',x)]
        assert not logs,'Explicit time-bearing files require inspection'
        rel=pref+'/results/resolved_by_time.json';sha=next(t.split()[2] for t in tree.decode().splitlines() if t.endswith('\t'+rel))
        p=ARCH/'swe-results-time'/a;p.parent.mkdir(exist_ok=True)
        if not p.exists():
            b=fetch('https://raw.githubusercontent.com/SWE-bench/experiments/'+rev+'/'+quote(rel));assert b;p.write_bytes(b)
        b=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha
        return dict(agent=a,expected=500,complete=0,reason='no_public_timestamps in pinned Git submission',tree_path=pref,tree_sha=meta[a]['sha'],tree_listing_sha256=digest(file),resolved_by_time_sha256=digest(p),archive_file_count=len(paths),trajectory_log_files=len(logs),revision=rev)
    with cf.ThreadPoolExecutor(8) as ex:out=list(ex.map(job,agents))
    write(R/'swe_public_archive.csv',out)
if __name__=='__main__':{'control':control,'public':public}[sys.argv[1]]()
