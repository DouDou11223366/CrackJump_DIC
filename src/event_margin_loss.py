"""V5 targeted comparator scalar. No new oracle calls or simulated labels."""
import math
POS={'MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE'}
def window(vals,n=5):
    return max((min(vals[i:i+n]) for i in range(len(vals)-n+1) if all(v is not None and math.isfinite(v) for v in vals[i:i+n])),default=None)
def margin(flag,kind):
    contact,critical,g,t=flag
    if g is None or not math.isfinite(g):return None
    c=(-.05-g)/.1
    if kind=='OBB':return max(-10.,min(10.,c))
    if critical is None:return None
    if t is None or not math.isfinite(t):v=(1.5-g)/1.5 if critical is False and g>1.5 else c if critical is True else None
    else:v=min((1.5-g)/1.5,(2.-t)/2.)
    if v is None:return None
    return max(-10.,min(10.,max(c,v)))
def road_margin(p):
    a=p.get('uncovered_area_m2')
    if p.get('state') is None or a is None or not math.isfinite(a):return None
    return max(-10.,min(10.,(a-.05)/.05))
def scalar(full,c):
    if full['status'] in POS:return -1/(1+c)
    if full['status']!='NO_FOUND_WITHIN_BUDGET':return 3.
    # The fixed oracle is authoritative. Complete known-window negative margins only.
    v=[q['rho'] for m in full['review_event_margins'].values() for q in m.values() if q['rho'] is not None and q['unknown_samples']==0 and q['rho']<=0]
    if not v:return 2. # neutral confirmed-negative fallback; never invent a margin
    d=max(0.,-max(v));return 1+d/(1+d)
