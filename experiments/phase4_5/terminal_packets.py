from paths import DATA,P4,REPORT,dump,csvout,digest
from public_source import CACHE,tree,classify,fetch,SENSITIVE
from pathlib import PurePosixPath
import json,shlex,re,fnmatch
PUBLIC_NESTED={'circuit-fibsqrt/environment/tests/sim.c','overfull-hbox/environment/tests/main.tex','overfull-hbox/environment/tests/input.tex','overfull-hbox/environment/tests/synonyms.txt','schemelike-metacircular-eval/environment/tests/interp.py'}
def docker_sources(text):
    result=[]
    for line in re.sub(r'\\\r?\n',' ',text).splitlines():
        parts=line.strip().split(None,1)
        if len(parts)!=2 or parts[0].upper() not in ('ADD','COPY'):continue
        if '--from=' in parts[1]:continue
        v=re.sub(r'^(?:--\S+\s+)*','',parts[1])
        tokens=json.loads(v) if v.startswith('[') else shlex.split(v,comments=True)
        result.extend(s.removeprefix('./').rstrip('/') for s in tokens[:-1])
    return result
def build():
    src=CACHE/'terminal-bench-2';rev=(P4/'terminal-bench-2.rev').read_text().strip();index=tree('terminal-bench-2')
    inputs=json.loads((P4/'terminal-input.json').read_text()); packets=[];audit=[]
    for task in inputs:
        uid=task['id'];base=uid+'/environment/';files=[r for r in index if r['type']=='blob' and r['path'].startswith(base)]
        docker=(src/base/'Dockerfile').read_text();copies=docker_sources(docker)
        # Omit comments and instructions that expose a checker or privileged build-time input.
        cleaned=[]
        for line in docker.splitlines():
            op=line.strip().split(' ',1)[0].upper()
            if not op or op.startswith('#'):continue
            if re.search(r'test_outputs\.py|\btest\.sh\b|/solution/|/verifier/|--mount=type=secret',line,re.I):continue
            if uid in SENSITIVE and op not in {'FROM','WORKDIR','COPY','ADD','USER','EXPOSE'}:continue
            cleaned.append(line)
        packet={'initial_user_request':task['text'],'environment':{'Dockerfile':'\n'.join(cleaned),'files':[]}}
        for entry in sorted(files,key=lambda v:v['path']):
            path=entry['path'];rel=path[len(base):];size=entry['size'];decision=classify(path,size)
            copied=any(s in ('.','') or rel==s or rel.startswith(s+'/') or fnmatch.fnmatch(rel,s) for s in copies)
            if rel=='Dockerfile':decision='build recipe projection'
            elif path in PUBLIC_NESTED and copied:
                fetch('harbor-framework/terminal-bench-2',rev,path,entry);decision='candidate'
            elif decision=='excluded_verifier':decision='excluded evaluation material'
            if decision in ('candidate','inventory_only'):
                if not copied:decision='build context only'
                else:
                    record={'path':rel,'bytes':size}
                    if decision=='candidate':
                        try:
                            raw=(src/path).read_bytes();value=raw.decode()
                            if '\x00' in value:raise UnicodeError()
                            if re.search(r'Harbor-Canary|Terminal-Bench Canary',value,re.I):value='\n'.join(l for l in value.splitlines() if 'canary' not in l.lower())
                            if uid in SENSITIVE or re.search(r'(?:ground.truth|/tests/test_outputs|/solution/solve\.sh|/logs/verifier/reward)',value,re.I):decision='inventory_only'
                            else:record['text']=value;decision='copied text'
                        except UnicodeError:decision='inventory_only'
                    packet['environment']['files'].append(record)
            audit.append(dict(id=uid,path=path,bytes=size,git_blob=entry['sha'],copy_source_match=copied,decision=decision))
        assert all('..' not in PurePosixPath(r['path']).parts and PurePosixPath(r['path']).name not in ('test_outputs.py','test.sh') for r in packet['environment']['files'])
        packets.append(dict(id=uid,packet=packet))
    assert len(packets)==89
    dump(DATA/'terminal-env.json',packets);csvout(DATA/'terminal_env_audit.csv',audit);csvout(REPORT/'terminal_env_audit.csv',audit)
if __name__=='__main__':build()
