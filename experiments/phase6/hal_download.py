"""Fetch only the three requested public HAL benchmarks pinned to a single revision."""
from pathlib import Path
import concurrent.futures as cf
import hashlib,json,os,requests,threading,time,zipfile
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'outputs/p6-hal-sources'
BASE='https://huggingface.co'
REPO='agent-evals/hal_traces'
REVISION='e7dcedc82b4f4bc819a170fd6616bdb44841c71e'
_clients=threading.local()
def direct(url,**options):
    """Public HF only. Explicit proxy opt-in, no implicit HF or netrc credentials."""
    if not hasattr(_clients,'hf'):
        client=requests.Session()
        client.trust_env=False
        if os.getenv('HAL_USE_ENV_PROXY')=='1':
            client.proxies.update(requests.utils.get_environ_proxies(url))
        _clients.hf=client
    return _clients.hf.get(url,**options)
def metadata():
    SRC.mkdir(parents=True,exist_ok=True)
    p=SRC/'index.json'
    if not p.exists():
        r=direct(BASE+'/api/datasets/'+REPO+'/revision/'+REVISION,timeout=40);r.raise_for_status();p.write_bytes(r.content)
    meta=json.loads(p.read_bytes());rev=meta['sha'];assert rev==REVISION
    info=SRC/'tree.json'
    if not info.exists():
        r=direct(BASE+'/api/datasets/'+REPO+'/tree/'+rev,timeout=40);r.raise_for_status();info.write_bytes(r.content)
    tree={v['path']:v for v in json.loads(info.read_bytes())}
    return meta,rev,tree
def download():
    meta,rev,tree=metadata()
    jobs=[]
    for lead in ['taubench_','gaia_','corebench_hard_']:
        members=[x['rfilename'] for x in meta['siblings'] if x['rfilename'].startswith(lead) and x['rfilename'].endswith('_UPLOAD.zip')]
        sizes=[tree[x]['size'] for x in members]
        print(lead,len(members),sum(sizes),min(sizes),max(sizes),flush=True)
        jobs.append(sorted(members,key=lambda x:tree[x]['size']))
    jobs=[x[i] for i in range(max(map(len,jobs))) for x in jobs if i<len(x)]
    def fetch(f):
        q=SRC/f;expected=tree[f];candidate=q.with_suffix('.partial')
        for retry in range(8):
            try:
                if not q.exists():
                    with direct(BASE+'/datasets/'+REPO+'/resolve/'+rev+'/'+quote(f),stream=True,timeout=(20,150)) as r:
                        r.raise_for_status()
                        with candidate.open('wb') as handle:
                            for chunk in r.iter_content(1024*1024):handle.write(chunk)
                    assert candidate.stat().st_size==expected['size']
                    candidate.replace(q)
                with q.open('rb') as h:sha=hashlib.file_digest(h,'sha256').hexdigest()
                if expected.get('lfs'):assert sha==expected['lfs']['oid']
                return f,sha
            except Exception as e:
                message=(str(e.response.status_code) if isinstance(e, requests.HTTPError) else type(e).__name__)
                if retry==7:return f,'error:'+message
                if retry in (0,3):print(f,message,flush=True)
                time.sleep(min(60,2**retry))
    results={}
    with cf.ThreadPoolExecutor(6) as ex:
        for future in cf.as_completed([ex.submit(fetch,v) for v in jobs]):
            f,status=future.result();results[f]=status
            if len(results)%10==0:print('downloaded',len(results),flush=True)
    (SRC/'archive_sha256.json').write_text(json.dumps(results,sort_keys=True,indent=2))
    assert not [x for x in results.values() if x.startswith('error:')]
if __name__=='__main__':download()
