"""Phase 5 request policy. The three remote hosts never share an authorization header."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/phase5'
OUT = ROOT / 'outputs'
REPORT = ROOT.parent / 'report/Read2Score/12_12_phase5'
LOCAL = 'Qwen/Qwen3.8-27B'
PLAN = ('qwen4-max', 'glm-5.4', 'qwen3.8-flash', 'deepseek-v4-pro')
DASH = 'qwen4-35b-a3b'
DS = 'deepseek-flash'
ROUTES = {**dict.fromkeys(PLAN, ('https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions', 'BAILIAN_TOKENPLAN_KEY')),
          DASH: ('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions','DASHSCOPE_WS_KEY'),
          DS: ('https://api.deepseek.com/chat/completions','DEEPSEEK_API_KEY')}
TAGS = dict(zip((*PLAN, DASH), ('qwen4-max','glm54','qwen38-flash','deepseek-v4pro','qwen4-35ba3b')))
RESCUE = 'Your reasoning budget is finished. Now output ONLY one integer from 0 to 100 on a single line, with no explanation.'
INTEGER = r'(?:100|[1-9]?[0-9])'
TOKEN = re.compile(r'\b'+INTEGER+r'\b', re.ASCII)
def sha(blob):
    return hashlib.sha256(blob if isinstance(blob,bytes) else blob.encode()).hexdigest()
def visible(content):
    return re.sub(r'<think\b[^>]*>.*?(?:</think>|$)', '', content or '', flags=re.S | re.I).strip()
def parse(content):
    s = visible(content)
    last = s.splitlines()[-1].strip() if s else ''
    strict = bool(re.fullmatch(INTEGER, s, re.ASCII))
    if re.fullmatch(INTEGER,last,re.ASCII):
        return int(last), strict
    # Common answer wrappers are formatting; arbitrary XML/code is not.
    tag = re.fullmatch(r'<(answer|final|final_answer|prediction|probability|score)>\s*(.*?)\s*</\1>',last,re.I)
    if tag:last=tag.group(2)
    boxed=re.fullmatch(r'\\boxed\{('+INTEGER+r')\}',last)
    if boxed:last=boxed.group(1)
    hits = TOKEN.findall(last)
    # Limit affixes to answer-like words and ordinary sentence punctuation.
    decorated = r'(?:(?:only|answer|final|probability|prediction|is|the|score|my|estimated|estimate|would|be|of|success|pass|i|at)\b[\s:]*)*(?:答案|预测|概率)?[：:]?\s*[\*“\x22(]*('+INTEGER+r')[\*”\x22)]*[.!。！]?\s*'
    if len(hits)==1 and re.fullmatch(decorated,last,re.I | re.ASCII):
        return int(hits[0]), strict
    return None, strict
def atomic(path, obj):
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
def routing(model, on=True):
    if model==LOCAL:
        return f'http://127.0.0.1:{18251 if on else 18252}/v1/chat/completions',{}
    endpoint, name = ROUTES[model]
    path = ROOT/'.env' if model==DS else DATA/'.env'
    if path.stat().st_mode & 0o077: raise ValueError('Credential file permissions exceed 0600')
    return endpoint, {'Authorization':'Bearer '+dotenv_values(path)[name]}
def configure(body, model, on, rescue=False):
    req=dict(body)
    req['model']=model
    req.pop('max_completion_tokens',None)
    req['max_tokens']=2048 if rescue else 32768
    for k in ('thinking','enable_thinking','reasoning_effort','chat_template_kwargs'):
        req.pop(k,None)
    think=on and (not rescue or model=='glm-5.4')
    if model==LOCAL:
        req.update(temperature=1.0 if on else .7, top_p=.95 if on else .80,
                   chat_template_kwargs={'enable_thinking':think} | ({'preserve_thinking':False} if think else {}))
    elif model==DS:
        req['thinking']={'type':'enabled' if think else 'disabled'}
        if think:req['reasoning_effort']='high'
    else:req['enable_thinking']=think
    return req
class UpstreamError(Exception):
    def __init__(self, status, code, ledger):
        self.status,self.code,self.ledger=status,code,ledger
        super().__init__(f'upstream {status} {code}')
def completion(client, model, on, body, final, tokenizer=None, record=None):
    url,headers=routing(model,on)
    ledger=[]
    def send(req):
        for attempt in range(7):
            start=time.time()
            entry=dict(rescue=req['max_tokens']==2048, max_tokens=req['max_tokens'],attempt=attempt+1,
                       tools=[t['function']['name'] for t in req.get('tools') or []],
                       thinking=req.get('enable_thinking',req.get('thinking',req.get('chat_template_kwargs'))))
            ledger.append(entry)
            try:
                reply=client.post(url, json=req, headers=headers,timeout=360,follow_redirects=False)
                entry.update(http_status=reply.status_code,seconds=time.time()-start)
                if reply.status_code!=200:
                    try: code=str((reply.json().get('error') or {}).get('code') or '')[:80]
                    except (ValueError,AttributeError):code=''
                    raise UpstreamError(reply.status_code,code,ledger)
                data=reply.json()
                choice=data['choices'][0]; message=choice['message']; usage=data['usage']
                if 'completion_tokens' not in usage:raise KeyError('completion_tokens')
                reason=message.get('reasoning_content') or message.get('reasoning') or ''
                if not reason:reason=''.join(re.findall(r'<think>(.*?)(?:</think>|$)',message.get('content') or '',re.S))
                rt=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                source='upstream'
                if rt is None and tokenizer is not None:
                    rt=len(tokenizer.encode(reason,add_special_tokens=False).ids) if reason else 0
                    source='local_tokenizer'
                entry.update(usage=usage,finish_reason=choice.get('finish_reason'),reasoning_tokens=rt,
                             reasoning_source=source if rt is not None else 'unreported',thought_observed=bool(reason.strip()))
                if record: record(entry)
                return data
            except (httpx.RequestError,ValueError,KeyError,IndexError,UpstreamError) as exc:
                status=getattr(exc,'status',0); code=getattr(exc,'code',type(exc).__name__)
                entry.update(error=code,seconds=time.time()-start)
                if record: record(entry)
                if (status and status not in (408,429) and status<500) or attempt==6:
                    raise UpstreamError(status,code,ledger) from None
                delay = (reply.headers.get('Retry-After') if status==429 else None)
                time.sleep(max(min(60,2**attempt),float(delay) if delay and delay.isdigit() else 0))
    req=configure(body,model,on)
    data=send(req)
    choice=data['choices'][0]; msg=choice['message']
    if final and choice.get('finish_reason')=='length' and parse(msg.get('content'))[0] is None:
        previous={'role':'assistant','content':msg.get('content') or ''}
        # Preserve the prior assistant message for providers requiring thinking replay.
        for field in ('reasoning','reasoning_content'):
            if msg.get(field):previous[field]=msg[field]
        follow=configure(req,model,on,True)
        follow.pop('tools',None);follow.pop('tool_choice',None)
        follow['messages']=[*req['messages'],previous,{'role':'user','content':RESCUE}]
        data=send(follow)
    return data,ledger
