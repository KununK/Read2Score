"""Read official per-revision HAL price tables; no dynamic service calls."""
from hal_download import *
import subprocess
repo=ROOT/'external/hal-harness'
prices=SRC/'prices';prices.mkdir(exist_ok=True)
def git(*args):return subprocess.check_output(['git','-C',repo,*args],text=True).strip()
def main():
    commits=git('rev-list','--all','--','hal/utils/weave_utils.py').splitlines();blobs={}
    for c in commits:
        s=git('ls-tree',c,'hal/utils/weave_utils.py')
        if s:blobs[s.split()[2]]=c
    def get(item):
        blob,commit=item;path=prices/(blob+'.txt')
        if path.exists():return
        url='https://raw.githubusercontent.com/princeton-pli/hal-harness/'+commit+'/hal/utils/weave_utils.py'
        for delay in range(3):
            try:
                r=requests.get(url,timeout=(25,60));r.raise_for_status()
                data=r.content
                assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==blob
                path.write_bytes(data)
                break
            except Exception as e:
                if delay==2:print(commit,type(e).__name__)
                else:time.sleep(2**delay)
    print('official pricing source versions',len(blobs),flush=True)
    with cf.ThreadPoolExecutor(6) as ex:list(ex.map(get,blobs.items()))
    (prices/'index.json').write_text(json.dumps(blobs,indent=2))
if __name__=='__main__':main()
