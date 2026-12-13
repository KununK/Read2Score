from sources import *
import tomllib,re
def rev(x):return (D/(x+'.rev')).read_text().strip()
cats=['multi_turn_'+s for s in ['base','miss_func','miss_param','long_context']]
gd='berkeley-function-call-leaderboard/bfcl_eval/data/'
def listing(repo,sha,deep=False):
    return get(f'https://api.github.com/repos/{repo}/git/trees/{sha}'+('?recursive=1' if deep else ''),'json',f'{repo.split("/")[-1]}-{sha}-{deep}.json')
def bf():
    commit=rev('BFCL-Result'); roots=listing(BF,commit)['tree']; print('BF directories',[(i['path']) for i in roots][-16:],flush=True)
    date=max(i['path'] for i in roots if re.fullmatch(r'20\d\d-\d\d-\d\d',i['path']))
    snap=next(i['sha'] for i in roots if i['path']==date)
    t=listing(BF,snap,True);assert not t['truncated']
    scores=[i['path'] for i in t['tree'] if any(i['path'].endswith('BFCL_v4_'+c+'_score.json') for c in cats)];print('BF score files',date,len(scores),scores[:1],flush=True)
    (D/'bf_archive.json').write_text(json.dumps(dict(date=date,scores=scores,commit=commit)))
    with ThreadPoolExecutor(8) as e:
        for _ in e.map(lambda p:raw(BF,commit,date+'/'+p),scores):pass
def questions():
    t=tree(G,rev('gorilla'))['tree']
    paths=[gd+'BFCL_v4_'+c+'.json' for c in cats]+[i['path'] for i in t if i['path'].startswith(gd+'multi_turn_func_doc/') and i['path'].endswith('.json')]
    paths2=[i['path'] for i in tree(TB,rev('terminal-bench-2'))['tree'] if i['path'].count('/')==1 and i['path'].split('/')[-1] in ('instruction.md','task.toml')]
    with ThreadPoolExecutor(8) as e:
        for _ in e.map(lambda p: raw(G,rev('gorilla'),p),paths):pass
        for _ in e.map(lambda p: raw(TB,rev('terminal-bench-2'),p),paths2):pass
def terminal():
    revhf=rev('hf');path='submissions/terminal-bench/2.0'
    subs=[r['path'] for r in htree(revhf,path) if r['type']=='directory']
    def one(p):
        runs=[r['path'] for r in htree(revhf,p) if r['type']=='directory']
        for run in runs:
            try: hraw(revhf,run+'/result.json')
            except requests.HTTPError as e:
                if e.response.status_code!=404:raise
        return len(runs)
    with ThreadPoolExecutor(8) as e: print('TB jobs',sum(e.map(one,subs)),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as e:
        for f in [e.submit(f) for f in (bf,questions,terminal)]:f.result()
