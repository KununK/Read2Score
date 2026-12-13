from fetch_public import *
paths=['berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py','berkeley-function-call-leaderboard/bfcl_eval/eval_checker/multi_turn_eval/multi_turn_utils.py','berkeley-function-call-leaderboard/bfcl_eval/utils.py']
for p in paths:
    try:raw(G,rev('gorilla'),p)
    except requests.HTTPError:pass
root=CACHE/'terminal-results/submissions/terminal-bench/2.0'
def conf(path):
    p=str(path.parent.relative_to(CACHE/'terminal-results'))+'/config.json'
    try:hraw(rev('hf'),p)
    except requests.HTTPError as e:
        if e.response.status_code!=404:raise
with ThreadPoolExecutor(8) as ex:list(ex.map(conf,list(root.glob('*/*/result.json'))))
