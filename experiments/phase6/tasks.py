"""Whitelist public initial tasks. No simulation, evaluation or answer values."""
from base import *
import ast,re,subprocess,tempfile,sys
from collections import Counter
ALLOW={'TAU-Airline50':{'wiki','tools','user_scenario'},'TAU-Airline50-L1':{'wiki','tools','request_summary'},
       'CORE45':{'task_prompt','questions','field','language'},'GAIA165':{'Question','attachment'}}
def validate(pool,x):
    assert set(x)==ALLOW[pool]
    if pool.startswith('TAU'):
        assert len(x['tools'])==14 and len(x['wiki'])>1000
        assert all(set(t)=={'type','function'} and t['type']=='function' for t in x['tools'])
        if pool.endswith('L1'):assert set(x['request_summary'])=={'domain','characters','sentences','identifier_count'}
    if pool=='CORE45':assert all(isinstance(q,str) for q in x['questions']) and len(x['questions'])
    if pool=='GAIA165':
        assert isinstance(x['Question'],str) and set(x['attachment'])<={'filename','extension','bytes','preview','media'}
    def check(y):
        if isinstance(y,dict):
            for k,v in y.items():
                assert k.lower() not in ['ground_truth','ground_truth_actions','actions','outputs','final answer','annotator metadata','level','number of steps','results','answers','correct_answer','scoring_function','expected_output']
                check(v)
        elif isinstance(y,list):
            for t in y:check(t)
    check(x)
def publish(pool,data,provenance):
    assert len({x['id'] for x in data})==len(data)=={'TAU-Airline50':50,'TAU-Airline50-L1':50,'CORE45':45,'GAIA165':165}[pool]
    audit=[]
    for r in data:
        validate(pool,r['packet'])
        r['sha256']=sha(encode(r['packet']))
        audit.append(dict(pool=pool,id=r['id'],whitelist='|'.join(sorted(r['packet'])),sha256=r['sha256'],bytes=len(encode(r['packet']).encode()),identity_ok=True))
    save(A/(pool+'.json'),data);save(A/(pool+'-source.json'),provenance);writecsv(A/(pool+'-whitelist.csv'),audit)
    print(pool,len(data),len(set(x['sha256'] for x in data)),flush=True)
def airline():
    d=EXT/'tau-bench/tau_bench/envs/airline'
    wiki=(d/'wiki.md').read_text()
    paths=[d/'wiki.md',d/'tasks_test.py',d/'tools/__init__.py']
    schemas={}
    for path in sorted((d/'tools').glob('*.py')):
        for cls in ast.parse(path.read_text()).body:
            if not isinstance(cls,ast.ClassDef):continue
            for fn in cls.body:
                if isinstance(fn,ast.FunctionDef) and fn.name=='get_info':
                    schemas[cls.name]=ast.literal_eval(next(z.value for z in fn.body if isinstance(z,ast.Return)))
                    paths.append(path)
    names=next(node.value.elts for node in ast.parse(paths[2].read_text()).body if isinstance(node,ast.Assign) and node.targets[0].id=='ALL_TOOLS')
    tools=[schemas[a.id] for a in names]
    source=ast.parse((d/'tasks_test.py').read_text())
    tasks=next(x.value.elts for x in source.body if isinstance(x,(ast.Assign,ast.AnnAssign)) and isinstance(x.value,ast.List))
    instructions=[ast.literal_eval(next(q.value for q in x.keywords if q.arg=='instruction')) for x in tasks]
    kw={'refund':'refund|reimburse','cancel':'cancel','change':'chang|reschedul|switch','payment':'pay|credit|card|debit','luggage':'bag|luggage','reservation':'book|reserv','compensation':'certificat|compensat','transfer':'human|supervisor','routing':'nonstop|stopover|one.stop|direct flight|connect','upgrade':'upgrade|business class|seat','insurance':'insur','passengers':'passenger|child|family'}
    for arm in ['TAU-Airline50','TAU-Airline50-L1']:
        data=[]
        for j,s in enumerate(instructions):
            mentions=len(re.findall(r'\b(?:[a-z]+_[a-z_]+_\d+|[A-Z0-9]{5,8}|\d{3,})\b',s))
            packet=dict(wiki=wiki,tools=tools)
            if arm.endswith('L1'):packet['request_summary']=dict(domain='airline customer service',characters=len(s),sentences=len(re.findall('[.!?]+',s)),identifier_count=mentions)
            else:packet['user_scenario']=s
            data.append(dict(id=str(j),packet=packet,text=s,category=None,tools=[k for k,pat in kw.items() if re.search(pat,s,re.I)],structure=[len(s),len(wiki),mentions]))
        publish(arm,data,dict(repo='sierra-research/tau-bench',commit=rev('tau-bench'),sha256={str(p.relative_to(d)):sha(p.read_bytes()) for p in paths}))
def read_core_archive(path):
    """Keep the dataset passphrase off the command line and plaintext off disk."""
    env = os.environ.copy()
    phrase = env.pop('COREBENCH_PASSPHRASE', None)
    if not phrase:
        raise RuntimeError("Set COREBENCH_PASSPHRASE from the official CORE-Bench release")
    with tempfile.TemporaryDirectory() as home:
        cmd = ['gpg', '--homedir', home, '--batch', '--pinentry-mode', 'loopback',
               '--passphrase-fd', '0', '--decrypt', str(path)]
        return json.loads(subprocess.check_output(cmd, input=phrase.encode()+b'\n', env=env,
                                                  stderr=subprocess.DEVNULL))

def core():
    path=SRC/'core_test.json.gpg'
    tasks=read_core_archive(path)
    data=[]
    for t in tasks:
        questions=list(t['results'][0].keys())
        packet={k:t[k] for k in ('task_prompt','field','language')};packet['questions']=questions
        text=t['task_prompt']+'\n'+'\n'.join(questions)
        plot=int(bool(re.search(r'plot|figure|graph|chart|visuali[zs]|heatmap|image',text,re.I)))
        kinds=[]
        if plot:kinds.append('visual')
        if re.search(r'value|accuracy|score|mean|median|number|percentage|rate|decimal|count|precision|float|error|correlation|coefficient|ratio|average|how many|probability|numeric|estimate|percent|statistic',text,re.I):kinds.append('numeric')
        if not kinds or re.search(r'name of|label|which|title|describe|what is the name|string|textual|true or false',text,re.I):kinds.append('text')
        data.append(dict(id=t['capsule_id'],category=t['field']+'_'+t['language'],text=text,packet=packet,tools=kinds,structure=[len(t['task_prompt']),len(questions),plot]))
    publish('CORE45',data,dict(repo='siegelz/core-bench',commit=(SRC/'core.rev').read_text(),gpg_sha256=sha(path.read_bytes()),hal_copy_same_bytes=sha(path.read_bytes())==sha((EXT/'hal-harness/hal/benchmarks/corebench/core_test.json.gpg').read_bytes())))
if __name__=='__main__':
    for mode in sys.argv[1:]:{'core':core,'airline':airline}[mode]()
