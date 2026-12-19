"""Read-only decoder for strict paid histories. No calls to the optimizer or simulator.
CLI: python risk_audit.py example/input.json
"""
import math,json,hashlib,sys
from pathlib import Path
from collections import defaultdict
EPS=1e-10
G='R10C_GATED'
POS={'MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE'}
def utility(c):
    return 0. if c is None else max(0.,1.-c/2.)
def minimum(pool,field):
    if not pool:return None
    c=min(t[field] for t in pool)
    return min((t for t in pool if t[field]<=c+EPS),key=lambda t:t['q'])
def triples(t):
    return {tuple(x) for x in t['K']}
def support_changes(old,new):
    a,b=defaultdict(set),defaultdict(set)
    for m,t,p in old:a[t,p].add(m)
    for m,t,p in new:b[t,p].add(m)
    return dict(new_pairs=sorted(b.keys()-a.keys()),lost_pairs=sorted(a.keys()-b.keys()),
        support_by_common_pair=[dict(pair=k,added=sorted(b[k]-a[k]),lost=sorted(a[k]-b[k]),replaced=a[k].isdisjoint(b[k])) for k in sorted(a.keys()&b.keys())])
def road(f,actors,support):
    if not support:return None
    unknown=False
    for m in support:
        e=f['model_records'][m].get('eh_physical',{})
        if set(e)!=actors:unknown=True
        for k in actors:
            r=e.get(k,{})
            if r.get('road_sampled_offroad',0)>0:return False
            if r.get('road_sampled_unknown',1) or r.get('road_sampled_n')!=13 or r.get('road_sampled_offroad') is None:unknown=True
    return None if unknown else True
def record(x,q,speeds=None):
    f=x['full'];actions=x['interventions'];K=sorted(set(map(tuple,f['eh_sampled_witness_keys'])))
    X=[(str(z['target']),z['family']) for z in actions]
    h=hashlib.sha256(json.dumps(actions,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:24]
    if x['key']!=h or not f['all_exogenous_matched']:raise ValueError('invalid key or exogenous match')
    cost=float(x['cost']);assert abs(cost-f['requested_do_cost_m_equivalent'])<1e-8
    ispos=f['status'] in POS and f['baseline_class']=='FACTUAL_CLEAN_ALL_MODELS'
    support={m for m,_,_ in K}
    if ispos:assert K and support=={m for m,r in f['model_records'].items() if r['new_failure_indicator'] is True}
    early=[];times=[]
    for m in sorted(support):
        r=f['model_records'][m]
        if r.get('considered_in_CAL_supported_set',True):early.append([m,sorted(r.get('new_event_types',[])),r.get('first_event_actor')])
        times.extend([[m,e['type'],e['peer'],e['onset']] for e in r.get('eh_event_witnesses',[])])
    fixed=0.;slopes={}
    for z in actions:
        c=abs(z['magnitude'])*z['duration_s'];a=str(z['target'])
        if z['family']=='LATERAL_BIAS':slopes[a]=slopes.get(a,0.)+c
        else:
            if z['family'] not in ('ARRIVAL_SHIFT','SPEED_INTENT','YIELD_BRAKE'):raise ValueError('unrecognized axis')
            fixed+=c*(.5 if z['family']=='ARRIVAL_SHIFT' else 1.)
    available={};unknown={}
    for a,c in slopes.items():
        v=(speeds or {}).get(a)
        if v is None or not math.isfinite(v) or v<0:unknown[a]=c
        else:available[a]=max(2.,v)
    lower=fixed+sum(c*available.get(a,2.) for a,c in slopes.items())
    status='positive' if ispos else 'negative' if f['status']=='NO_FOUND_WITHIN_BUDGET' and f['baseline_class']=='FACTUAL_CLEAN_ALL_MODELS' else 'unknown_or_ineligible'
    return dict(q=q,key=h,valid_cpu_s=x.get('common_cpu_complete_s',x.get('cpu_complete_s')),state=status,raw_status=f['status'],X=X,K=K,coarse=[early,sorted(X)],onsets=sorted(times),road=road(f,{'AV'}|{a for a,g in X},support),non_gated=bool(support-{G}),nominal=cost,target=lower if not unknown else None,price_floor=lower,unobserved_slopes=unknown,effective_speeds=available,intercept=fixed,lateral_slopes=slopes,source=x.get('source'),mechanism=x.get('mechanism'))
def prefix(v,speeds=None):
    if v is None:return None
    if len(v)>12:raise ValueError('prefix exceeds the start limit')
    rr=[record(x,q,speeds) for q,x in enumerate(v,1)]
    t=[z['valid_cpu_s'] for z in rr]
    if any(v is None or not 0<=v<=100 for v in t) or t!=sorted(t):raise ValueError('input must be a strict, timed prefix')
    if len({r['key'] for r in rr})!=len(rr):raise ValueError('duplicate paid key')
    return rr
def anchor(prefixes,n=6,require_all_six=False):
    if not prefixes or any(p is None for p in prefixes):return None,'missing_history',None
    h=min([n]+[len(p) for p in prefixes])
    if require_all_six and h<n:return None,'insufficient_initialization',h
    for j in range(h):
        a=prefixes[0][j]
        if any(any(p[j][k]!=a[k] for k in ('key','state','nominal','X','K','road')) for p in prefixes[1:]):
            return None,'prefix_mismatch',h
    v=minimum([x for x in prefixes[0][:h] if x['state']=='positive'],'nominal')
    return v,'common_positive' if v else 'no_common_positive',h
def compare(x,a):
    def times(t):return {tuple(r[:3]):sum(r[3])/2 for r in t['onsets'] if r[3]}
    t,u=times(a),times(x);k,h=triples(x),triples(a)
    return dict(same_coarse=x['coarse']==a['coarse'],same_X=x['X']==a['X'],same_K=k==h,added=sorted(k-h),lost=sorted(h-k),changes=support_changes(h,k),onset_differences_s=[[*i,u[i]-t[i]] for i in sorted(t.keys()&u.keys())])
def selection(pool,rule,a=None,field='nominal'):
    if pool is None:return dict(state='missing_history',J=None,cost=None)
    if rule in ('same_K','exact','exact_road','coarse') and a is None:return dict(state='no_comparable_anchor',J=None,cost=None)
    if rule=='exact_road' and a['road'] is not True:return dict(state='anchor_road_not_verified',J=None,cost=None)
    def admitted(z):
        if rule=='any':return True
        if rule=='road':return z['road'] is True
        if rule=='nonG_support':return z['non_gated']
        if rule=='road_and_nonG':return z['road'] is True and z['non_gated']
        if rule=='coarse':return z['coarse']==a['coarse']
        if rule=='same_K':return z['K']==a['K']
        if rule not in ('exact','exact_road'):raise ValueError(rule)
        return z['K']==a['K'] and z['X']==a['X'] and (rule=='exact' or z['road'] is True)
    pos=[z for z in pool if z['state']=='positive']
    allowed=[z for z in pos if admitted(z)]
    meta=dict(n_paid=len(pool),n_positive=len(pos),n_unknown=sum(z['state']=='unknown_or_ineligible' for z in pool),n_eligible=len(allowed),road_unknown=sum(z['road'] is None for z in pos))
    if not allowed:
        return dict(**meta,state='no_qualifying_positive' if pos else 'unresolved_without_positive' if meta['n_unknown'] else 'no_paid_positive',J=0.,cost=None)
    priced=[z for z in allowed if z[field]!=None];x=minimum(priced,field)
    if len(priced)<len(allowed):
        lower=min(t['price_floor'] for t in allowed)
        upper=x[field] if x else None
        possible=[t for t in allowed if t[field] is None and (x is None or t['price_floor']<upper-EPS or t['price_floor']<=upper+EPS and t['q']<x['q'])]
        if possible:
            L,U=utility(upper),utility(lower)
            return dict(**meta,state='price_or_identity_unresolved',possible_keys=[y['key'] for y in possible],J=L if abs(L-U)<EPS else None,cost=upper if upper!=None and abs(upper-lower)<EPS else None,J_interval=[L,U],cost_interval=[lower,upper],upper_unbounded=upper is None)
    c=x[field];d=dict(**meta,state='verified_below_threshold' if c<2 else 'verified_at_or_above_threshold',cost=c,J=utility(c),query=x['q'],key=x['key'],evidence=x)
    if a:
        d.update(identity=compare(x,a),saving=a[field]-c if a[field] is not None else None)
    return d
def audit(dataset):
    if 'histories' not in dataset:raise ValueError('missing histories')
    rr={m:prefix(h,dataset.get('observed_speed_mps')) for m,h in dataset['histories'].items()}
    a,reason,h=anchor(list(rr.values()),require_all_six=dataset.get('independent_six',False))
    rules=('any','coarse','same_K','exact','exact_road','road','nonG_support','road_and_nonG')
    result={}
    for m,v in rr.items():
        result[m]={}
        for field in ('nominal','target'):
            ans={r:selection(v,r,a,field) for r in rules}
            result[m][field]=ans
            for left,right in [('any','same_K'),('same_K','exact'),('exact','exact_road')]:
                x,y=ans[left]['cost'],ans[right]['cost']
                if x!=None and y!=None:assert x<=y+EPS
    return dict(scene=dataset['scene'],anchor_state=reason,common_n=h,anchor=a,methods=result)
if __name__=='__main__':
    d=json.loads(Path(sys.argv[1]).read_text());print(json.dumps(audit(d),indent=2,allow_nan=False))

