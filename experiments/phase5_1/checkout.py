"""An ephemeral read-only base checkout. Only controlled Docker argv run on the host."""
import json
import os
import re
import subprocess
import uuid
from collections import Counter
from pathlib import Path, PurePosixPath
from contextlib import contextmanager

def docker(*args, timeout=120, data=None, check=True):
    return subprocess.run(['docker', *args], input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=timeout, check=check)

ISOLATION=['--network=none','--cap-drop=ALL','--security-opt=no-new-privileges','--read-only']
# Materialize only the benchmark base tree and one commit of history. The image
# repository is never visible beneath the /testbed mount during model access.
STAGE=r'''
set -eu
git init -q /base
git -C /base -c protocol.file.allow=always fetch -q --no-tags --depth=1 file:///testbed "$1"
git -C /base -c core.hooksPath=/dev/null checkout -q --detach FETCH_HEAD
test "$(git -C /base rev-parse HEAD)" = "$1"
'''
USE=['--user','65534:65534','--mount',f'type=bind,source={Path(__file__).with_name("safe.gitconfig").resolve()},target=/etc/gitconfig,readonly',
     '--env','GIT_OPTIONAL_LOCKS=0','--env','HOME=/tmp',
     '--workdir','/testbed','--pids-limit','100','--memory','2g','--cpus','2']
PY='/opt/miniconda3/bin/python'
BASH_CAPTURE=r'''
import sys,json,subprocess,os
p=subprocess.Popen(['timeout','-k','1','30','/bin/bash','--noprofile','--norc','-c',sys.argv[1]],
                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
first=bytearray(); size=0
while True:
    buf=p.stdout.read(65536)
    if not buf:break
    size+=len(buf)
    first.extend(buf[:max(0,64004-len(first))])
text=first.decode('utf8','replace')
print(json.dumps(dict(text=text[:16000],truncated=len(text)>16000 or size>len(first),returncode=p.wait())))
'''
FILE_READ=r'''
import json,os,stat,sys
from pathlib import Path
root=Path('/testbed'); blocks=[]; total=0
for name in json.load(sys.stdin):
    p=root/name
    if p.resolve()!=p or not p.is_file() or not stat.S_ISREG(p.stat().st_mode):continue
    with p.open('rb') as f: raw=f.read(48001)
    if b'\0' in raw:continue
    try:text=raw[:48000].decode('utf8','strict')
    except UnicodeDecodeError as e:
        if e.end==48000 and e.reason=='unexpected end of data':text=raw[:e.start].decode('utf8')
        else:continue
    numbered='\n'.join('%d  %s'%(i,line) for i,line in enumerate(text.splitlines(),1))
    cap=min(12000,48000-total)
    if not cap:break
    content=numbered[:cap]
    blocks.append(dict(path=name,text=content,truncated=len(numbered)>cap or len(raw)>48000))
    total+=len(content)
print(json.dumps(blocks))
'''

class Checkout:
    def __init__(self,name):
        self.name=name
        self.paths=sorted(x.decode() for x in self.cmd('git','ls-files','-z').split(b'\0') if x)
    def cmd(self,*args,data=None,timeout=60):
        return docker('exec',*(['-i'] if data is not None else []),self.name,*args,data=data,timeout=timeout).stdout
    def bash(self,command):
        from shell_read import permits
        if not permits(command):
            return dict(text='This reader accepts static Bash viewing commands and pipelines. Inspect files with find, ls, git ls-files, grep, sed -n, nl, head, tail, or cat.',truncated=False,returncode=126,denied=True)
        return json.loads(self.cmd(PY,'-Ic',BASH_CAPTURE,command,timeout=45))
    def files(self,names):
        good=list(dict.fromkeys(p for p in names if isinstance(p,str) and p in self.paths
                                and not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts))[:5]
        return json.loads(self.cmd(PY,'-Ic',FILE_READ,data=json.dumps(good).encode()))

@contextmanager
def checkout(task):
    token=uuid.uuid4().hex;name='p51-read-'+token;v='p51-base-'+token
    image=task['image'];commit=task['base_commit']
    assert image.startswith('swebench/') and re.fullmatch('[a-f0-9]{40}',commit)
    docker('volume','create',v)
    mount='type=volume,source='+v+',volume-nocopy,target='
    try:
        docker('run','--rm','--pull=never',*ISOLATION,'--mount',mount+'/base','--entrypoint','/bin/bash',image,'-c',STAGE,'stage',commit,timeout=240)
        docker('run','-d','--pull=never','--name',name,*ISOLATION,*USE,'--mount',mount+'/testbed,readonly','--entrypoint','/bin/sleep',image,'infinity')
        repo=Checkout(name)
        if repo.cmd('git','rev-parse','HEAD').decode().strip()!=commit or repo.cmd('git','status','--porcelain'):
            raise RuntimeError('initial checkout mismatch')
        yield repo
    finally:
        docker('rm','-f',name,check=False)
        docker('volume','rm',v)

def tree_packet(paths,issue):
    listing='\n'.join(paths)
    if len(listing)<=24000:return listing,'complete'
    tokens=set(re.findall(r'[a-z0-9_]{3,}',issue.lower()))
    explicit={p.strip('./') for p in re.findall(r'[\w./-]+\.[a-zA-Z0-9]{1,6}',issue)}
    skip={'the','and','with','from','this','that','for','not','line','file','test','tests','python','when','should'}
    tokens-=skip
    def score(path):
        terms=set(re.findall(r'[a-z0-9]+',path.lower()))|set(re.findall(r'[a-z0-9_]+',path.lower()))
        return 12*int(path in explicit)+7*int(PurePosixPath(path).name in explicit)+len(terms&tokens)
    folders=Counter('/'.join(PurePosixPath(p).parent.parts[:2]) or '.' for p in paths)
    # Fairly report large subtrees; the lexical tie break and truncation are fixed.
    summary=['Top two directory levels (tracked file counts)']
    for folder,n in sorted(folders.items(),key=lambda x:(-x[1],x[0])):
        line=f'{folder}/  {n}'
        if sum(map(len,summary))+len(summary)+len(line)>8500:break
        summary.append(line)
    summary.append('Candidate tracked paths matching terms in the issue')
    count=sum(len(x)+1 for x in summary)
    for s,p in sorted(((score(p),p) for p in paths),key=lambda x:(-x[0],x[1])):
        if not s:break
        if count+len(p)+1>24000:break
        summary.append(p);count+=len(p)+1
    return '\n'.join(summary),'two-level and lexical candidates'

