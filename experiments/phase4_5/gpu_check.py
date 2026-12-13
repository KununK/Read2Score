"""Read the host NVIDIA process table after all owned vLLM services have released."""
import subprocess,time,json,sys
from paths import DATA,ROOT,dump
def query(cols):
    return subprocess.check_output(['nvidia-smi',cols,'--format=csv,noheader,nounits'],text=True).strip()
services=list((ROOT/'outputs').glob('p45-reader-*-service*'))
assert services and all((s/'released.json').is_file() for s in services)
apps=query('--query-compute-apps=gpu_uuid,pid,process_name,used_memory')
cards=query('--query-gpu=index,uuid,name,memory.used,utilization.gpu')
owned=set(g for s in services for g in json.loads((s/'service.json').read_text())['gpus'])
active_on_selected=[r for r in apps.splitlines() if r.split(',')[0] in owned]
assert not active_on_selected,active_on_selected
dump(DATA/'final_gpu.json',dict(utc_epoch=time.time(),cards=cards.splitlines(),compute_processes=apps.splitlines(),occupied_on_selected=active_on_selected,services=len(services)))
print(cards);print('Compute processes:',len(apps.splitlines()))
