"""Pin ambiguous model cards/configs and record declared ancestry for grouped sensitivity."""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import requests
from paths import DATA,dump
MODELS=['BitAgent/BitAgent-Bounty-8B','MadeAgents/Hammer2.1-7b','katanemo/Arch-Agent-32B','katanemo/Arch-Agent-3B','katanemo/Arch-Agent-1.5B','phronetic-ai/RZN-T','uiuc-convai/CoALM-8B','uiuc-convai/CoALM-70B','Salesforce/xLAM-2-32b-fc-r','Salesforce/xLAM-2-3b-fc-r','Salesforce/xLAM-2-1b-fc-r','Team-ACE/ToolACE-2-8B','speakleash/Bielik-11B-v2.3-Instruct','speakleash/Bielik-11B-v2','Nanbeige/Nanbeige4-3B-Thinking-2511','Nanbeige/Nanbeige3.5-Pro']
def get(model):
    for base in ('https://huggingface.co','https://hf-mirror.com'):
        try:
            r=requests.get(base+'/api/models/'+quote(model,safe='/'),timeout=12);r.raise_for_status();j=r.json()
            card=j.get('cardData') or {};conf=j.get('config') or {}
            return dict(model=model,canonical=j['id'],revision=j['sha'],base_model=card.get('base_model'),
                        architecture=conf.get('model_type'),tags=[t for t in j.get('tags',[]) if t.startswith('base_model:')])
        except (KeyError,ValueError,requests.RequestException):pass
    return dict(model=model,status='unknown')
if __name__=='__main__':
    with ThreadPoolExecutor(8) as ex:rows=list(ex.map(get,MODELS))
    dump(DATA/'family_metadata.json',rows)
    for r in rows:print(r['model'],r.get('base_model'),r.get('architecture'),r.get('status',''))
