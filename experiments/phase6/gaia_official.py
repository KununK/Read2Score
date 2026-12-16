"""Read only whitelisted validation fields; authenticate directly at huggingface.co."""
from base import *
import sys,getpass,hashlib
from gaia import OFF
P=SRC/'gaia-validation-official.parquet'
def fetch():
    import requests
    s=requests.Session()
    token=getpass.getpass('HF credential (hidden): ')
    url=f'https://huggingface.co/datasets/gaia-benchmark/GAIA/resolve/{OFF}/2023/validation/metadata.parquet'
    for attempt in range(3):
        try:
            resp=s.get(url,headers={'Authorization':'Bearer '+token},timeout=(12,40))
        except requests.RequestException as e:
            print(type(e).__name__);continue
        print('HTTP',resp.status_code,'bytes',len(resp.content),'code',resp.headers.get('X-Error-Code'))
        if resp.status_code in [403,401]:break
        if resp.ok:
            obj=next(r for r in js(SRC/'gaia-official-tree.json') if r['path'].endswith('/metadata.parquet'))
            raw=resp.content
            assert len(raw)==obj['size']
            blob=f'version https://git-lfs.github.com/spec/v1\noid sha256:{sha(raw)}\nsize {len(raw)}\n'.encode()
            assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==obj['oid']
            with P.open('wb') as fh:
                os.fchmod(fh.fileno(),0o600);fh.write(raw)
            print('pinned LFS pointer verified',sha(raw))
            return
    raise SystemExit(1)
def verify():
    import pyarrow.parquet as pq
    public={t['task_id']:t for t in js(SRC/'gaia-public-input.json')}
    official=pq.read_table(P,columns=['task_id','Question','file_name']).to_pylist()
    assert len(official)==len(public)==len({t['task_id'] for t in official})==165
    diffs=[];hashes=[]
    for r in official:
        uid=r['task_id'];r['file_name']=r['file_name'] or ''
        comparison=public[uid];comparison['file_name']=comparison['file_name'] or ''
        if r!=comparison:diffs.append(uid)
        hashes.append(dict(item=uid,official_sha=sha(encode(r)),profile_source_sha=sha(encode(comparison)),question_match=r['Question']==comparison['Question'],attachment_match=r['file_name']==comparison['file_name']))
    writecsv(R/'gaia_official_match.csv',hashes)
    print('input disagreements',len(diffs),diffs)
    record=dict(official_repo='gaia-benchmark/GAIA',revision=OFF,parquet_sha256=sha(P.read_bytes()),question_bytes_equal=sum(h['question_match'] for h in hashes),files_equal=sum(h['attachment_match'] for h in hashes),match_all=not diffs)
    save(A/'GAIA165-official-check.json',record)
    assert not diffs
    src=A/'GAIA165-source.json'
    save(src,js(src)|dict(initial_official_access_http=403,official_access_http=200,official_question_bytes_verified=True,postfreeze_check=record))
    assert len(readcsv(A/'GAIA165-frozen.csv'))==165
    rows=pq.read_table(P,columns=['task_id','Level','Annotator Metadata']).to_pylist()
    gold=[]
    for row in rows:
        m=row['Annotator Metadata'] or {}
        if isinstance(m,str):m=json.loads(m)
        steps=str(m.get('Number of steps','')).strip()
        gold.append(dict(id=row['task_id'],level=int(row['Level']),steps_raw=steps,steps=int(steps) if steps.isdigit() else None))
    print('human postfreeze',len(gold),sum(x['steps']!=None for x in gold))
    writecsv(A/'gaia_human_postfreeze.csv',gold)
if __name__=='__main__':{'fetch':fetch,'verify':verify}[sys.argv[1]]()
