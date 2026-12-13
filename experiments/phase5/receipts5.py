"""Resolve transport repairs without replacing the original item or choosing by prediction."""
import json
from protocol import DATA,OUT,ROOT,parse,sha
def wire(row,td):
    calls=row.get('model_requests') or []
    if not calls or calls[-1].get('index')!=5 or calls[-1].get('http_status')!=200:return None
    entry=calls[-1].get('visible_final')
    if entry is not None:return entry
    with (td/'container.log').open(errors='replace') as f:
        last=None
        for line in f:
            if line.startswith('P5_WIRE_FINAL '):last=json.loads(line[len('P5_WIRE_FINAL '):])
        return last
def missing(row,td):
    if row.get('residual_final_deadline'):return False
    if not row.get('upstream_success'):return True
    if row.get('status')=='execution_timeout':return True
    return (row.get('status')=='external_failure' and
            ('timeout' in str(row.get('reason')).lower() or 'timeout' in str(row.get('error')).lower()) and wire(row,td) is None)
def final_value(row,td):
    if row.get('residual_final_deadline'):return None,False
    if row.get('workspace_status')!=[]:return None,False
    if row.get('status') in ('invalid_output','completed'):
        number,strict=parse(row.get('raw_final_response'))
        if number is not None:return number,strict
    w=wire(row,td)
    if w is not None:return parse(w['last_line'])[0],w['strict']
    return None,False
def accepted(original):
    first=json.loads(original.read_bytes())
    if not missing(first,original.parent):return original,first
    run=original.parents[2].name
    for folder in sorted(OUT.glob(run.replace('p5-reader-','p5-repair-')+'-a[0-9][0-9]')):
        path=folder/'tasks'/original.parent.name/'result.json'
        if path.is_file():
            row=json.loads(path.read_bytes())
            if not missing(row,path.parent):return path,row
    certificate=DATA/'reserved-final-timeouts'/run/(original.parent.name+'.json')
    if certificate.is_file():
        info=json.loads(certificate.read_bytes())
        assert info['instance_id']==first['instance_id'] and info['full_trajectories']>=4
        assert all(sha((ROOT/e['source']).read_bytes())==e['sha256'] for e in info['evidence'])
        return original,dict(first,residual_final_deadline=True)
    return original,first
