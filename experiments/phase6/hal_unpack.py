"""Use the HAL published Fernet implementation while keeping decrypted content in memory only."""
import ast,sys,json,zipfile,base64,hashlib,re,csv,datetime as dt,os,time,collections,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'outputs/p6-hal-sources';DST=ROOT/'data/phase6/hal';REPORT=ROOT.parent/'report/Read2Score/12_15_phase6'
sys.path.insert(0,str(ROOT/'external/hal-harness/hal/utils'))
from json_encryption import JsonEncryption
_official=ROOT/'external/hal-harness/hal/utils/decrypt.py'
_fn=next(n for n in ast.parse(_official.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='decrypt_raw')
_fmt=next(n.args[0].value for n in ast.walk(_fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='JsonEncryption')
def unpack(file):
    with zipfile.ZipFile(file) as arc:
        members=arc.namelist()
        path=next(name for name in members if name.endswith('_UPLOAD.json.encrypted'))
        encrypted=json.loads(arc.read(path))
        key=JsonEncryption(_fmt,salt=base64.b64decode(encrypted['salt']))
        data=base64.b64decode(encrypted['encrypted_data'])
        del encrypted
        plain=key.cipher.decrypt(data);del data
        return json.loads(plain)
def inspect(file):
    data=unpack(file)
    def types(d):
        return [(k,type(v).__name__,len(v) if isinstance(v,(str,list,dict)) else v) for k,v in d.items()][:40] if isinstance(d,dict) else type(d).__name__
    print(file.name,types(data))
    for name in ['config','results','metrics','summary','run_config','agent_args','metadata']:
        if name in data:print(name,types(data[name]))
    for name in ['raw_logging_results','traces','raw_logging','tasks','task_results']:
        raw=data.get(name)
        if raw:
            x=raw[0] if isinstance(raw,list) else next(iter(raw.values()))
            print(name,types(x))
            if isinstance(x,dict):
                for k in ['attributes','summary','input','inputs','output','outputs','usage','costs','metrics']:
                    if k in x:print(k,types(x[k]))
if __name__=='__main__':
    for prefix in sys.argv[1:]:
        files=sorted(SRC.glob(prefix+'*.zip'),key=lambda p:p.stat().st_size)
        if files:inspect(files[-1])
