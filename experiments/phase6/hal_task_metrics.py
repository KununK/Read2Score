"""Audit optional HAL per-task aggregates before falling back to de-duplicated Weave leaves."""
from hal_unpack import *
from concurrent.futures import ProcessPoolExecutor
TARGET=SRC/'task_metrics'
def one(p,raw=None,meta=None):
    TARGET.mkdir(exist_ok=True)
    out=TARGET/(p.stem+'.json')
    if out.exists():return
    if meta is None:meta=json.loads((SRC/'observations'/out.name).read_bytes())
    assert meta['source']==p.name
    if raw is None:raw=unpack(p)
    metrics=raw.get('task_metrics') or {}
    whitelist=('estimated_cost','total_cost','total_time','duration','duration_s','latency','total_input_tokens','total_output_tokens','total_tokens')
    rows={};keys=set()
    if isinstance(metrics,dict):
        for uid,x in metrics.items():
            if not isinstance(x,dict):continue
            keys.update(x)
            rows[str(uid)]={k:x[k] for k in whitelist if isinstance(x.get(k),(int,float)) and math.isfinite(x[k])}
    clocks=raw.get('wall_clock_times') or {}
    wall={str(k):v for k,v in clocks.items() if isinstance(v,(int,float)) and math.isfinite(v) and v>=0} if isinstance(clocks,dict) else {}
    receipt=dict(source=p.name,sha256=meta['sha256'],top_fields=sorted(raw),keys=sorted(keys),rows=rows,wall=wall)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(receipt));tmp.replace(out)
    if rows:
        print(p.name,len(rows),{k:sum(v.get(k,0) for v in rows.values()) for k in whitelist if any(k in row for row in rows.values())},meta['official_usd'],flush=True)
def main():
    TARGET.mkdir(exist_ok=True)
    jobs=sorted(SRC.glob('*UPLOAD.zip'),key=lambda p:p.stat().st_size)
    with ProcessPoolExecutor(4) as ex:list(ex.map(one,jobs))
if __name__=='__main__':main()
