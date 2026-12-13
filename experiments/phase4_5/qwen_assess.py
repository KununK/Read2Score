"""Instrument response usage in the existing host relay. Keep only token counts and visible text."""
import os,sys,runpy,re,json
import httpx
from tokenizers import Tokenizer
from paths import ROOT
tok=Tokenizer.from_file(os.environ['P45_TOKENIZER'])
original=httpx.Client.post
def metered(self,url,*args,**kwargs):
    if str(url)!=os.environ['P45_ENDPOINT']:return original(self,url,*args,**kwargs)
    req=kwargs['json']
    req.update(temperature=0.6,top_p=0.95,seed=20261212)
    req['chat_template_kwargs']={'enable_thinking':os.environ.get('P45_MODE','on')=='on'}
    response=original(self,url,*args,**kwargs)
    if not response.is_success:return response
    j=response.json();message=j['choices'][0]['message']
    thought=message.pop('reasoning',None) or message.pop('reasoning_content',None) or ''
    visible=message.get('content') or ''
    blocks=re.findall(r'<think>(.*?)</think>',visible,flags=re.S)
    if blocks:
        thought+=''.join(blocks);message['content']=re.sub(r'<think>.*?</think>','',visible,flags=re.S).strip()
    usage=j['usage'];detail=usage.get('completion_tokens_details') or {}
    detail.update(p45_nonempty=bool(thought.strip()),p45_reasoning_retokenized=len(tok.encode(thought,add_special_tokens=False).ids) if thought else 0)
    usage['completion_tokens_details']=detail
    return httpx.Response(response.status_code,json=j,request=response.request)
httpx.Client.post=metered
sys.path.insert(0,str(ROOT))
runpy.run_path(str(ROOT/'assessment.py'),run_name='__main__')
