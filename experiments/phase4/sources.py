"""Cache only public data and score summaries at resolved repository revisions."""
import requests, json, time, threading, hashlib, sys
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'data/phase4'; CACHE=D/'sources'
POOL=threading.local()
def get(url,kind='bytes',cache=None):
    p=CACHE/cache if cache else None
    if p and p.exists(): data=p.read_bytes()
    else:
        if not hasattr(POOL,'s'): POOL.s=requests.Session()
        for i in range(5):
            try:
                r=POOL.s.get(url,timeout=(9,45)); r.raise_for_status(); data=r.content; break
            except requests.RequestException:
                if i==4 or (r.status_code==404 if 'r' in locals() else False):raise
                time.sleep(1+i)
        if p:
            p.parent.mkdir(exist_ok=True,parents=True); tmp=p.with_suffix(p.suffix+'.part'); tmp.write_bytes(data); tmp.replace(p)
    return json.loads(data) if kind=='json' else data
BF='HuanzhiMao/BFCL-Result'; G='ShishirPatil/gorilla'; TB='harbor-framework/terminal-bench-2'; H='harborframework/terminal-bench-2-leaderboard'
def tree(repo,rev):
    return get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1','json',repo.split('/')[1]+'-tree.json')
def raw(repo,rev,path):
    return get(f'https://raw.githubusercontent.com/{repo}/{rev}/'+quote(path),cache=repo.split('/')[1]+'/'+path)
def htree(rev,path):
    return get(f'https://huggingface.co/api/datasets/{H}/tree/{rev}/'+quote(path)+'?limit=1000','json','hf-index/'+path+'.json')
def hraw(rev,path):
    return get(f'https://huggingface.co/datasets/{H}/resolve/{rev}/'+quote(path),cache='terminal-results/'+path)
def main():
    g='f7cf7359b7ac615a0b294831c5ba2bc95ee4a000'
    fixed={BF:'cadd76a8dc62984e7bf15ecaf358f070bae745cc',G:g,TB:'2fd12b88aafdd04a52c298e3940bcb189f9766d6','hf':'572b2614be2c0cb2527e14f5b1e4026f1072e6c1'}
    def scan(v):
        rev=fixed[v]
        if v=='hf':
            items=htree(rev,'submissions/terminal-bench/2.0');return v,rev,len(items),[r['path'] for r in items[:3]]
        t=tree(v,rev); assert t['sha']==rev
        return v,rev,len(t['tree']),[r['path'] for r in t['tree'] if r['path'].count('/')<2][:10]
    with ThreadPoolExecutor(4) as e:
        for v,rev,n,s in e.map(scan,[BF,G,TB,'hf']):
            (D/(v.split('/')[-1]+'.rev')).write_text(rev);print(v,rev,n,s,flush=True)
if __name__=='__main__': main()
