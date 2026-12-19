"""Combine evidence-constrained choices, shared speed bounds and common-response checks.
Uses only the strict histories supplied by the caller. Optional sensitivity evidence is
limited to the replayed requests. See README.md. No simulation, optimizer or download.
"""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import csv,json,sys
from cost_bounds import max_difference
from risk_audit import prefix,audit,anchor
from retention import joint

def explain(data,replays=None):
    answer=audit(data)
    speed=data.get('observed_speed_mps',{})
    h={name:prefix(pool,speed) for name,pool in data['histories'].items()}
    a,_,_=anchor(list(h.values()),require_all_six=data.get('independent_six',False))
    answer['paired_target_utility_bounds']=[]
    def lines(seq):
        return [dict(unknown=x['unobserved_slopes'],target_lb=x['price_floor'])
                for x in seq if x['state']=='positive']
    for left,right in combinations(h,2):
        r=dict(left=left,right=right,condition='any verified positive',measure='left minus right')
        if h[left] is None or h[right] is None:r['state']='missing_history'
        else:
            x,y=lines(h[left]),lines(h[right])
            lo,hi=-max_difference(y,x),max_difference(x,y)
            assert lo<=hi+1e-9
            r.update(lower_J=lo,upper_J=hi,state='identified' if abs(hi-lo)<=1e-10 else 'interval')
        answer['paired_target_utility_bounds'].append(r)
    if replays is not None:
        checks=defaultdict(dict)
        for r in replays:
            if r['scene']!=data['scene']:continue
            assert r['lam'] not in checks[r['key']]
            checks[r['key']][r['lam']]=r
        answer['common_request_three_levels']={m:{f:joint(pool,a,checks,f) for f in ['nominal','target']}
                    if pool is not None else {'state':'missing_history'} for m,pool in h.items()}
    return answer
if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text())
    replay=None
    if len(sys.argv)>2:
        with open(sys.argv[2],encoding='utf-8-sig') as fp:replay=list(csv.DictReader(fp,delimiter='\t'))
    print(json.dumps(explain(data,replay),indent=2,allow_nan=False))
