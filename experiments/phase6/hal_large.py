"""Retry 2GB HAL archives as independently verified HF byte ranges and retain final LFS digest."""
from hal_download import *
import shutil,os
def run():
    rev=json.loads((SRC/'index.json').read_text())['sha']
    entries=[e for e in json.loads((SRC/'tree.json').read_text()) if e['path'].startswith('gaia_') and e['size']>10**9]
    jobs=[]
    for e in entries:
        dst=SRC/e['path']
        if dst.exists():continue
        tmp=dst.with_suffix('.ranges');tmp.mkdir(exist_ok=True)
        prefix=tmp/'00000000000'
        if not prefix.exists():
            fresh=dst.with_suffix('.backfill')
            if fresh.exists():
                with prefix.open('wb') as out,fresh.open('rb') as inp:shutil.copyfileobj(inp,out)
            else:prefix.touch()
        chunks=32*1024*1024
        for start in reversed(range(prefix.stat().st_size,e['size'],chunks)):
            end=min(start+chunks,e['size'])-1
            jobs.append((e,start,end))
    def fetch(task):
        e,start,end=task
        dst=SRC/e['path'];tmp=dst.with_suffix('.ranges');chunk=tmp/f'{start:011d}'
        if dst.exists() or (chunk.exists() and chunk.stat().st_size==end-start+1):return
        target=chunk.with_suffix('.writing')
        for i in range(8):
            if dst.exists():return
            try:
                offset=start+(target.stat().st_size if target.exists() else 0)
                if offset==end+1:target.replace(chunk);return
                u=BASE+'/datasets/'+REPO+'/resolve/'+rev+'/'+quote(e['path'])
                with direct(u,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(20,120)) as r:
                    r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range']==f"bytes {offset}-{end}/{e['size']}"
                    with target.open('ab') as f:
                        for block in r.iter_content(1024*1024):f.write(block)
                assert target.stat().st_size==end-start+1;target.replace(chunk);return
            except Exception as err:
                if i in (0,3):print('retry',start,type(err).__name__,flush=True)
                time.sleep(min(60,2**i))
        raise RuntimeError((e['path'],start))
    with cf.ThreadPoolExecutor(12) as ex:
        for i,f in enumerate(cf.as_completed([ex.submit(fetch,j) for j in jobs])):
            f.result()
            if i%10==0:print('range',i,len(jobs),flush=True)
    for e in entries:
        dst=SRC/e['path'];tmp=dst.with_suffix('.ranges')
        if dst.exists():continue
        combined=dst.with_suffix('.combined')
        with combined.open('wb') as out:
            for p in sorted(tmp.iterdir()):
                assert p.name.isdigit() and out.tell()==int(p.name)
                with p.open('rb') as inp:shutil.copyfileobj(inp,out)
        with combined.open('rb') as inp:assert hashlib.file_digest(inp,'sha256').hexdigest()==e['lfs']['oid']
        combined.replace(dst);print('completed',dst.name,flush=True)
if __name__=='__main__':run()
