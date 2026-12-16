"""Postfreeze GAIA human-label availability audit. Inspect schema keys only, never trajectories or predictions."""
from hal_unpack import *
import concurrent.futures as futures

def check(p,x=None):
    if x is None:x=unpack(p)
    def keys(v):
        return sorted(v) if isinstance(v,dict) else []
    def schema(rows):
        rows=rows.values() if isinstance(rows,dict) else rows
        return sorted({k for r in rows or [] for k in keys(r)})
    r=x.get('results',{})
    fields={'source':p.name,'top':keys(x),'result':keys(r),'task_result':schema(x.get('raw_eval_results')),
            'metadata':keys(x.get('metadata')),'task_metadata':schema(x.get('task_metadata')),'task_metrics':schema(x.get('task_metrics')),
            'latencies':schema(r.get('latencies'))}
    target={'level','number_of_steps','annotator_metadata','task_level','human_level','human_steps'}
    fields['task_human_metadata_fields']=sorted({k for group in fields.values() if isinstance(group,list) for k in group if k.casefold().replace(' ','_') in target})
    with zipfile.ZipFile(p) as z:
        fields['additional_metadata_packages']=sum('metadata' in v.lower() for v in z.namelist())
    return fields
def run():
    assert (DST.parent/'profile'/'GAIA165-frozen.csv').exists()
    out=DST/'GAIA165'/'human_schema_audit.json'
    available={r['source']:r for r in json.loads(out.read_bytes())} if out.exists() else {}
    for p in (SRC/'gaia_schema').glob('*.json'):
        row=json.loads(p.read_bytes());available[row['source']]=row
    paths=sorted(SRC.glob('gaia*UPLOAD.zip'))
    with futures.ProcessPoolExecutor(3) as pool:
        for r in pool.map(check,[p for p in paths if p.name not in available]):available[r['source']]=r
    rows=[available[p.name] for p in paths]
    for row in rows:
        evidence=SRC/'task_metrics'/(Path(row['source']).stem+'.json')
        if 'task_metrics' not in row:
            row['task_metrics']=json.loads(evidence.read_bytes())['keys']
            row['task_human_metadata_fields']+=sorted(k for k in row['task_metrics'] if k.casefold().replace(' ','_') in {'level','number_of_steps','annotator_metadata','task_level','human_level','human_steps'})
    print(len(rows),'submissions')
    for name in rows[0]:
        if name!='source':print(name,collections.Counter(tuple(row[name]) if isinstance(row[name],list) else row[name] for row in rows))
    out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':run()
