"""Check archive invoices against the fixed public code-price ledger, without estimating missing costs."""
from hal_build import *
from concurrent.futures import ProcessPoolExecutor
TARIFF='16bb03ebc11577fb5ea6dc8bb6c968387085e6aa'
INVOICES=SRC/'invoices'
def fallback_needed(x):
    if not x['usage'] or not x['official_usd'] or len(x['usage']) < SETS[x['benchmark']][1]:return False
    models={m for y in x['usage'].values() for m in y}
    prices,cache,_,skips=rates(x['git'])
    altprices,altcache,_,altskips,_=invoice_prices(TARIFF,x)
    return bool(models-set(prices)) and not models-set(altprices)
def attach(p,raw=None,x=None):
    INVOICES.mkdir(exist_ok=True)
    if x is None:x=read(p)
    dst=INVOICES/p.name
    if raw is None:raw=unpack(SRC/x['source'])
    usage=raw.get('total_usage') or {}
    # Only aggregate model-level numerical counters, never traces.
    valid=isinstance(usage,dict) and all(isinstance(t,dict) and isinstance(t.get('prompt_tokens'),(int,float)) and isinstance(t.get('completion_tokens'),(int,float)) for t in usage.values())
    counters={m:[t['prompt_tokens'],t.get('cache_read_input_tokens',0),t.get('cache_creation_input_tokens',0),t['completion_tokens'],0] for m,t in usage.items()} if valid else {}
    rates_,cache,digest,_,aliases=invoice_prices(TARIFF,x)
    total=item_cost(counters,rates_,cache,False)[1]
    row=dict(commit=TARIFF,source=x['source'],archive_sha256=x['sha256'],tariff_sha256=digest,counters=counters,recomputed_total=total,official_total=x['official_usd'],
             exact=bool(total and abs(total-x['official_usd']) < 1e-6),route_alias=aliases)
    tmp=dst.with_suffix('.partial');tmp.write_text(json.dumps(row));tmp.replace(dst)
    print('invoice',dst.stem,row['exact'],flush=True)
def run():
    INVOICES.mkdir(exist_ok=True)
    while True:
        meta=list((SRC/'observations').glob('*.json'))
        paths=[p for p in meta if not (INVOICES/p.name).exists() and fallback_needed(read(p))]
        if paths:
            with ProcessPoolExecutor(2) as ex:list(ex.map(attach,paths))
        if '--watch' not in sys.argv or len(meta)==150:break
        time.sleep(25)
if __name__=='__main__':run()
