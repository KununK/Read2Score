"""Resumable, bounded and SHA256-checked downloads of selected public HAL archives."""
from hal_download import *
import shutil,sys
QUANTUM=40*1024*1024
def main():
    revision=json.loads((SRC/'index.json').read_text())['sha']
    assert revision=='e7dcedc82b4f4bc819a170fd6616bdb44841c71e'
    sources=[e for e in json.loads((SRC/'tree.json').read_text()) if e['path'].startswith(('gaia_','taubench_','corebench_hard_'))]
    assert len(sources)==150
    def priority(e):
        return (0 if e['path'].startswith('taubench_') else 1 if e['path'].startswith('corebench_') else 2,e['size'])
    jobs=[];counts={};guard=threading.Lock()
    for row in sorted(sources,key=priority):
        dest=SRC/row['path']
        if dest.exists() or ('--skip-huge' in sys.argv and row['size']>10**9):continue
        chunks=dest.with_suffix('.resume');chunks.mkdir(exist_ok=True)
        prefix=chunks/'00000000000'
        options=[dest.with_suffix(ext) for ext in ['.airline','.partial','.backfill']]
        prefix_source=max([q for q in options if q.exists()]+[None],key=lambda q:q.stat().st_size if q else 0)
        if not prefix.exists():
            if prefix_source:
                shutil.copyfile(prefix_source,prefix)
            else:prefix.touch()
        counts[dest]=0
        # If no pre-existing bytes existed on the first run, offset 0
        # is a regular (possibly interrupted) segment, not a prefix.
        prefix_size=prefix_source.stat().st_size if prefix_source else 0
        for start in range(prefix_size,row['size'],QUANTUM):
            end=min(row['size'],start+QUANTUM)-1
            jobs.append((row,start,end))
            counts[dest]+=1
        if not counts[dest]:jobs.append((row,None,None));counts[dest]=1
    def finish(row):
        dest=SRC/row['path'];chunks=dest.with_suffix('.resume');complete=dest.with_suffix('.assembled')
        reference=hashlib.sha256()
        with complete.open('wb') as out:
            for p in sorted(chunks.iterdir()):
                assert p.name.isdigit() and out.tell()==int(p.name)
                with p.open('rb') as src:
                    while block:=src.read(1024*1024):
                        out.write(block);reference.update(block)
        assert complete.stat().st_size==row['size'] and reference.hexdigest()==row['lfs']['oid']
        complete.replace(dest);print('verified',dest.name,flush=True)
    def fetch(job):
        row,start,end=job;dest=SRC/row['path']
        if start is None:return finish(row)
        path=dest.with_suffix('.resume')/f'{start:011d}'
        for attempt in range(12):
            try:
                if path.exists() and path.stat().st_size==end-start+1:break
                offset=start+(path.stat().st_size if path.exists() else 0)
                url=BASE+'/datasets/'+REPO+'/resolve/'+revision+'/'+quote(row['path'])
                with direct(url,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(20,125)) as resp:
                    resp.raise_for_status()
                    assert resp.status_code==206 and resp.headers['Content-Range']==f"bytes {offset}-{end}/{row['size']}"
                    with path.open('ab') as f:
                        for chunk in resp.iter_content(512*1024):f.write(chunk)
                assert path.stat().st_size==end-start+1
                break
            except Exception as err:
                if attempt in (1,5,10):print('retry',row['path'],start,type(err).__name__,flush=True)
                time.sleep(min(75,2**attempt))
        else:raise RuntimeError(row['path'])
        with guard:
            counts[dest]-=1;done=counts[dest]==0
        if done:finish(row)
    print('sources',len(counts),'parts',len(jobs),flush=True)
    with cf.ThreadPoolExecutor(int(os.getenv('HAL_WORKERS','28'))) as ex:
        for i,f in enumerate(cf.as_completed([ex.submit(fetch,j) for j in jobs]),1):
            f.result()
            if i%25==0:print(i,len(jobs),'parts done',flush=True)
if __name__=='__main__':main()
