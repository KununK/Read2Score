"""Resolve checkout-specific HAL tariffs for releases outside the main commit graph."""
from hal_prices import *
import re,sys,subprocess
def locate(c):
    if not re.fullmatch(r'[0-9a-f]{40}',c):return
    proc=subprocess.run(['git','-C',repo,'ls-tree',c,'hal/utils/weave_utils.py'],capture_output=True,text=True,env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))
    if not proc.returncode and proc.stdout:
        sha=proc.stdout.split()[2];path=prices/(sha+'.txt')
        if path.exists():return path
    dst=prices/(c+'.source')
    if dst.exists():return dst
def resolve(c):
    if locate(c) or (prices/(c+'.missing')).exists():return
    for project in ['princeton-pli','benediktstroebl']:
        u='https://raw.githubusercontent.com/'+project+'/hal-harness/'+c+'/hal/utils/weave_utils.py'
        try:
            response=requests.get(u,timeout=(12,50))
            if response.status_code==404:continue
            response.raise_for_status()
            if b'MODEL_PRICES_DICT' in response.content:
                (prices/(c+'.source')).write_bytes(response.content);(prices/(c+'.url')).write_text(u);return
        except requests.RequestException:return
    (prices/(c+'.missing')).write_text('No public weave_utils.py recovered at either official project path')
if __name__=='__main__':
    while True:
        meta=[json.loads(p.read_bytes()) for p in (SRC/'observations').glob('*.json')]
        commits={r['git'] for r in meta if r['git']}
        with cf.ThreadPoolExecutor(4) as ex:list(ex.map(resolve,commits))
        if '--watch' not in sys.argv or len(meta)==150:break
        time.sleep(40)
