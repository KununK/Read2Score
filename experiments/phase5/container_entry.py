"""Small Phase 5 adapter around the pinned OpenHands container entry point."""
import argparse
import json
import hashlib
import re
import sys
import httpx
import openhands_runner as runner

base_send=httpx.Client.send
def metered_socket_send(client,request,*args,**kwargs):
    response=base_send(client,request,*args,**kwargs)
    if request.url.host=='localhost' and request.url.path.endswith('/chat/completions') and response.is_success:
        body=json.loads(request.content)
        if not body.get('tools'):
            response.read()
            msg=response.json()['choices'][0]['message']
            content=re.sub(r'<think\b[^>]*>.*?(?:</think>|$)','',msg.get('content') or '',flags=re.S|re.I).strip()
            last=content.splitlines()[-1].strip() if content else ''
            info=dict(visible_chars=len(content),strict=bool(re.fullmatch(r'(?:100|[1-9]?[0-9])',content,re.ASCII)),
                      sha256=hashlib.sha256(content.encode()).hexdigest(),last_line=last if len(last)<=128 and re.search(r'\d',last) else '')
            print('P5_WIRE_FINAL '+json.dumps(info),file=sys.stderr,flush=True)
    return response
httpx.Client.send=metered_socket_send
native_callback=runner.log_assessment_action
def audit(event):
    native_callback(event)
    if getattr(event,'tool_name',None) not in ('file_editor','terminal'):
        return
    if isinstance(event,runner.ActionEvent):
        info=dict(kind='action',tool=event.tool_name,id=event.id,
                  args=event.action.model_dump(include={'command','path','is_input'}) if event.action else {})
    elif isinstance(event,runner.ObservationEvent):
        ob=event.observation
        code=getattr(ob,'exit_code',None)
        if code is None:code=getattr(getattr(ob,'metadata',None),'exit_code',None)
        info=dict(kind='observation',tool=event.tool_name,id=event.action_id,exit_code=code,
                  error=bool(getattr(ob,'is_error',False)),cwd=getattr(getattr(ob,'metadata',None),'working_dir',None))
    else:return
    print('P5_AUDIT '+json.dumps(info,default=str),file=sys.stderr,flush=True)
runner.log_assessment_action=audit
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--max-steps',type=int,required=True);a.add_argument('--assessment',action='store_true')
    a.add_argument('--no-thinking',action='store_true')
    args=a.parse_args()
    task=json.loads((runner.RUN/'task.json').read_text())
    # The socket can span two 360s upstream requests and exponential backoff.
    task['request_timeout']=5600
    r=runner.solve(task,args.max_steps,True,no_thinking=args.no_thinking)
    print('READ2SCORE_RESULT '+json.dumps(r),flush=True)
