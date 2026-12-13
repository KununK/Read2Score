"""Resolve ambiguous compound-command exit codes against the immutable base tree."""
import argparse
import json
from pathlib import PurePosixPath
import re
import shlex
import subprocess
from protocol import ROOT,DATA,OUT,atomic

def operands(td):
    actions={};candidates=set()
    for line in (td/'container.log').read_text(errors='replace').splitlines():
        if not line.startswith('P5_AUDIT '):continue
        ev=json.loads(line[9:])
        if ev['kind']=='action':
            actions[ev['id']]=ev;continue
        if ev.get('error') or ev['id'] not in actions:continue
        a=actions[ev['id']];cwd=ev.get('cwd') or '/testbed'
        if ev['tool']=='file_editor':
            words=a['args']; paths=[words.get('path','')] if words.get('command')=='view' else []
        else:
            # A nonzero status may come from a subsequent grep in a semicolon list.
            # Only credit unconditional invocations; resolve literal operands in the base tree.
            paths=[]
            for cmd in re.split(r'[;\n]',a['args'].get('command') or ''):
                try:words=shlex.split(cmd)
                except ValueError:continue
                if not words:continue
                if words[0]=='cd' and len(words)==2 and words[1].startswith('/testbed'):cwd=words[1];continue
                if words[0] not in ('cat','head','tail','sed','grep','rg','nl','less','ls','find','awk'):continue
                for v in words[1:]:
                    if v=='|' or v in ('&&','||'):break
                    if re.fullmatch(r'(?:/testbed/|[.]/)?[\w./+-]+\.(?:py|pyi|pyx|c|h|cpp|md|rst|txt|toml|cfg|json|yaml|yml|ini)',v):paths.append(v)
        for name in paths:
            p=PurePosixPath(cwd)/name
            if p.is_relative_to('/testbed') and '..' not in p.parts:
                candidates.add(str(p.relative_to('/testbed')))
    return candidates
def run():
    tasks={}
    for manifest in ('verified-first100.json','verified-clean-heldout150.json'):
        tasks.update({r['instance_id']:r for r in json.loads((ROOT/'data'/manifest).read_text())})
    audit=[];cache={}
    previous=DATA/'grounding.json'
    if previous.exists():
        cache={(r['id'],s):True for r in json.loads(previous.read_text()) for s in r['confirmed_operands']}
    for d in sorted(OUT.glob('p5-*')):
        if not (d/'tasks').is_dir():continue
        for file in sorted(d.glob('tasks/*/result.json')):
            r=json.loads(file.read_bytes());uid=r['instance_id'];literal=[]
            if not r['repo_views']:
                task=tasks[uid]
                paths=sorted(operands(file.parent))
                untested=[p for p in paths if (uid,p) not in cache]
                if untested:
                    # Constant program, no model command executed; operands and commit are argv data.
                    script='commit=$1; shift; for p do if test "$(git -C /testbed cat-file -t "$commit:$p" 2>/dev/null)" = blob; then printf "%s\\n" "$p"; fi; done'
                    cmd=['docker','run','--rm','--pull=never','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges',
                         '--entrypoint','/bin/sh',task['image'],'-c',script,'p5-tree',task['base_commit'],*untested]
                    hit=set(subprocess.check_output(cmd,text=True,timeout=90).splitlines())
                    for p in untested:cache[uid,p]=p in hit
                literal=[p for p in paths if cache[uid,p]]
            audit.append(dict(run=d.name,id=uid,successful_observations=len(r['repo_views']),confirmed_operands=literal,
                              verified=bool(r['repo_views'] or literal),first_call_tools=(r['model_requests'] or [{}])[0].get('tool_calls',[])))
    atomic(previous,audit)
    print(len(audit),'items,',sum(not r['verified'] for r in audit),'without confirmed repo evidence')
if __name__=='__main__':run()
