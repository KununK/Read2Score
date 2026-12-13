"""Recognize explicit subscription credit exhaustion, distinct from rate limiting."""
def monthly_codes(rows):
    codes={str(e.get('error','')).lower() for r in rows for c in r['model_requests'] for e in c.get('attempts',[])}
    return sorted(c for c in codes if ('monthly' in c and ('credit' in c or 'quota' in c)) or c in {'insufficient_quota','monthlyquotaexceeded','insufficientcredits'})

