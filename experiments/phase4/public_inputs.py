"""Build independent reader inputs from initial public material only."""
from fetch_public import *
import hashlib
classes={'TwitterAPI':'posting_api','MessageAPI':'message_api','TravelAPI':'travel_booking','VehicleControlAPI':'vehicle_control','MathAPI':'math_api','TicketAPI':'ticket_api','GorillaFileSystem':'gorilla_file_system','TradingBot':'trading_bot'}
def build():
    d=CACHE/'gorilla'/gd
    docs={k:[json.loads(s) for s in (d/'multi_turn_func_doc'/(v+'.json')).read_text().splitlines() if s.strip()] for k,v in classes.items()}
    rows=[]
    for c in cats:
        for r in map(json.loads,(d/('BFCL_v4_'+c+'.json')).read_text().splitlines()):
            schemas=[sc for cl in r['involved_classes'] for sc in docs[cl]]
            for names in r.get('missed_function',{}).values():
                for name in names:
                    for ix,sc in enumerate(schemas):
                        if sc['name']==name:
                            schemas.pop(ix); break
            question='\n'.join(m['content'] for m in r['question'][0] if m['role']=='user')
            # No future messages, solution paths, hidden initial state or eventual function release times.
            rows.append(dict(id=r['id'],category=c,text=question,tools=sorted({s['name'] for s in schemas}),schemas=schemas,turns=1))
    assert len(rows)==len({r['id'] for r in rows})==800
    (D/'bfcl-input.json').write_text(json.dumps(rows,ensure_ascii=False))
    rows=[]
    for f in sorted((CACHE/'terminal-bench-2').glob('*/instruction.md')):
        meta=tomllib.loads((f.parent/'task.toml').read_text())['metadata'];text=f.read_text()
        rows.append(dict(id=f.parent.name,category=meta['category'],text=text,tools=[],subdomain=meta.get('tags',[]),turns=1))
    assert len(rows)==89
    (D/'terminal-input.json').write_text(json.dumps(rows,ensure_ascii=False))
if __name__=='__main__':build()
