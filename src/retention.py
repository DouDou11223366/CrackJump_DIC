"""Three-level fixed-intervention selector. Checks are supplied by the caller."""
import json
from risk_audit import selection

def joint(h,a,checks,field='nominal'):
 def eligible(t):
  if t['state']!='positive' or t['road']!=True or t['K']!=a['K'] or t['X']!=a['X']:return False
  b=checks.get(t['key'])
  if not b or set(b)!={'1.0','0.9','1.1'}:return None
  return all(v['state']=='positive' and v['road']=='1' and sorted(map(tuple,json.loads(v['witnesses'])))==a['K'] for v in b.values())
 if not a:return {'state':'no_comparable_anchor'}
 if a['road']!=True:return {'state':'anchor_not_road_qualified'}
 if eligible(a) is None:return {'state':'missing_replay'}
 if not eligible(a):return {'state':'anchor_unstable'}
 candidates=[(z,eligible(z)) for z in h]
 if any(ok is None for z,ok in candidates):return {'state':'missing_replay'}
 sel=selection([z for z,ok in candidates if ok],'exact_road',a,field)
 return sel
