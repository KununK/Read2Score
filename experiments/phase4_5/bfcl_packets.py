"""Construct time-zero simulator state and evaluator-visible user scripts at the pinned BFCL revision."""
import copy,json,sys,importlib
from paths import DATA,P4,dump,csvout,digest
from public_source import BF_ROOT,CACHE
BASE=next((P4/'sources/gorilla').glob('*/bfcl_eval/data'))
MODELS={'TwitterAPI':'posting_api','MessageAPI':'message_api','TravelAPI':'travel_booking','VehicleControlAPI':'vehicle_control','MathAPI':'math_api','TicketAPI':'ticket_api','GorillaFileSystem':'gorilla_file_system','TradingBot':'trading_bot'}
sys.path.insert(0,str(CACHE/'gorilla'/'berkeley-function-call-leaderboard'))
def fs(node):
    if hasattr(node,'contents'):return dict(name=node.name,contents={k:fs(v) for k,v in node.contents.items()})
    return dict(name=node.name,content=node.content)
def initial_state(task,long):
    state={}
    for name in task['involved_classes']:
        if name=='MathAPI':state[name]={};continue
        cls=getattr(importlib.import_module('bfcl_eval.eval_checker.multi_turn_eval.func_source_code.'+MODELS[name]),name)
        env=cls()
        env._load_scenario(copy.deepcopy(task['initial_config'].get(name,{})),long_context=long)
        fields={}
        for k,v in vars(env).items():
            if k in ('_random','_current_dir'):continue
            fields[k]=fs(v) if k=='root' else sorted(v) if isinstance(v,set) else v
        state[name]=fields
    return state
def state_summary(obj):
    if isinstance(obj,str) and len(obj)>1024:
        return {'text_bytes':len(obj.encode()),'text_prefix':obj[:180],'text_sha256':digest(obj)}
    if isinstance(obj,dict):
        if len(obj)>60:return {'entry_count':len(obj),'serialized_bytes':len(encode(obj).encode()),'examples':{k:state_summary(v) for k,v in list(obj.items())[:3]}}
        return {k:state_summary(v) for k,v in obj.items()}
    if isinstance(obj,list):
        if len(obj)>60:return {'entry_count':len(obj),'serialized_bytes':len(encode(obj).encode()),'examples':[state_summary(v) for v in obj[:3]]}
        return [state_summary(v) for v in obj]
    return obj
def encode(obj):return json.dumps(obj,ensure_ascii=False)
def build():
    base={r['id']:r for r in json.loads((P4/'bfcl-input.json').read_text())}
    schemas={cl:[json.loads(s) for s in (BASE/'multi_turn_func_doc'/(file+'.json')).read_text().splitlines() if s] for cl,file in MODELS.items()}
    init=[];full=[];audit=[]
    for category in ('base','miss_func','miss_param','long_context'):
        path=BASE/f'BFCL_v4_multi_turn_{category}.json'
        for line in path.read_text().splitlines():
            # Project a fixed allowlist before any processing. No possible_answer file is opened.
            obj=json.loads(line);r={k:obj[k] for k in ('id','question','initial_config','involved_classes','missed_function') if k in obj}
            uid=r['id'];b=base[uid];state=initial_state(r,category=='long_context')
            for cl in r['involved_classes']:
                if cl!='MathAPI':assert cl in state
            init_packet=dict(initial_user_request=b['text'],initial_tool_schemas=b['schemas'],initial_config={'serialized_bytes':len(encode(state).encode()),'state':state_summary(state)})
            turns=[[m['content'] for m in messages if m['role']=='user'] for messages in r['question']]
            assert '\n'.join(turns[0])==b['text']
            candidates=[s for cl in r['involved_classes'] for s in schemas[cl]];unlock={}
            for turn,names in r.get('missed_function',{}).items():
                released=[]
                for name in names:
                    index=next(i for i,s in enumerate(candidates) if s['name']==name);released.append(candidates.pop(index))
                unlock[str(turn)]=released
            assert candidates==b['schemas']
            full_packet={**init_packet,'future_user_turns':turns[1:],'tool_schema_releases_zero_based_turn':unlock}
            allowed={'initial_user_request','initial_tool_schemas','initial_config','future_user_turns','tool_schema_releases_zero_based_turn'}
            assert set(full_packet)==allowed and all(full_packet[k]==v for k,v in init_packet.items())
            init.append(dict(id=uid,packet=init_packet));full.append(dict(id=uid,packet=full_packet))
            audit.append(dict(id=uid,category=category,turns=len(turns),config_bytes=len(encode(state).encode()),raw_config_bytes=len(encode(r['initial_config']).encode()),schema_count=len(candidates),release_count=sum(map(len,unlock.values())),l0=digest(encode({k:init_packet[k] for k in ('initial_user_request','initial_tool_schemas')})),l1=digest(encode(init_packet)),l2=digest(encode(full_packet)),initial_fields=','.join(init_packet),full_fields=','.join(full_packet)))
    assert len(init)==len(set(r['id'] for r in init))==800
    dump(DATA/'bfcl-init.json',init);dump(DATA/'bfcl-full.json',full);csvout(DATA/'bfcl_fields_audit.csv',audit)
if __name__=='__main__':build()
