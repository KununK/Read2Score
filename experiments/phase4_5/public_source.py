"""Fetch only pinned, allowlisted initial materials. Never run a Docker build or a benchmark tool."""
from paths import DATA,P4,digest
import json,hashlib,time,threading
from pathlib import PurePosixPath
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
CACHE=DATA/'public'
BF_ROOT='berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/func_source_code/'
BF_FILES={'gorilla_file_system.py','long_context.py','math_api.py','message_api.py','posting_api.py','ticket_api.py','trading_bot.py','travel_booking.py','vehicle_control.py'}
EXCLUDE_PARTS={'solution','solutions','tests','verifier','.git'}
SENSITIVE={'break-filter-js-from-html','fix-code-vulnerability','vulnerable-secret','git-leak-recovery','password-recovery','crack-7z-hash','feal-differential-cryptanalysis','feal-linear-cryptanalysis','dna-assembly','dna-insert','protein-assembly'}
BINARY={'.gz','.bz2','.xz','.zip','.enc','.7z','.jpg','.jpeg','.png','.bmp','.pdf','.db','.bundle','.so','.bin','.pkl','.npy','.tar','.mp4','.pt','.safetensors'}
clients=threading.local()
def tree(name):return json.loads((P4/'sources'/(name+'-tree.json')).read_text())['tree']
def classify(p,size):
    path=PurePosixPath(p);parts=path.parts
    if len(parts)<3 or parts[1]!='environment' or '..' in parts:return 'outside'
    if EXCLUDE_PARTS.intersection(parts[2:]) or path.name in {'test_outputs.py','test.sh'}:return 'excluded_verifier'
    if parts[0] in SENSITIVE and parts[2:]!=('Dockerfile',):return 'inventory_only'
    if path.suffix.lower() in BINARY or size>65536:return 'inventory_only'
    return 'candidate'
def fetch(repo,rev,path,meta):
    import requests
    dest=CACHE/repo.split('/')[-1]/path
    if dest.exists():body=dest.read_bytes()
    else:
        if not hasattr(clients,'client'):clients.client=requests.Session()
        for n in range(4):
            try:
                res=clients.client.get(f'https://raw.githubusercontent.com/{repo}/{rev}/'+quote(path),timeout=(10,40));res.raise_for_status();body=res.content;break
            except requests.RequestException:
                if n==3:raise
                time.sleep(2+n)
        assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==meta['sha']
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(body)
    assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==meta['sha']
def main():
    jobs=[]
    for repo,short in [('ShishirPatil/gorilla','gorilla'),('harbor-framework/terminal-bench-2','terminal-bench-2')]:
        rev=(P4/(short+'.rev')).read_text().strip()
        for meta in tree(short):
            path=meta['path']
            if meta['type']!='blob':continue
            if short=='gorilla':
                if path not in {BF_ROOT+p for p in BF_FILES}:continue
            elif classify(path,meta['size'])!='candidate':continue
            jobs.append((repo,rev,path,meta))
    with ThreadPoolExecutor(8) as pool:list(pool.map(lambda a:fetch(*a),jobs))
    print('Verified public blobs',len(jobs))
if __name__=='__main__':main()
