"""Exercise M3-J, two cost selections and the intersection rule on invented inputs.

This example tests interfaces. All responses are manufactured by a test double.
No data file or trained model is used. Do not report its numbers as evidence.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from m3_seed import M3
from s3s4_closedloop import InitialAgent
from r10d_frontier import BracketBudget
from r10_frontier import cost
from risk_audit import prefix,anchor,selection
from retention import joint

def make_seed():
    positions = [('AV',0.,0.,10.,0.), ('lead',13.,0.,7.,0.),
                 ('side',6.,3.6,9.,0.),('cross',18.,-12.,6.,1.57),
                 ('second',26.,0.,11.,0.),('left',4.,-4.,10.,0.)]
    agents={k:InitialAgent(k,'VEHICLE',x,y,v,h,0.,0.,v,4.5,1.9,0.1)
            for k,x,y,v,h in positions}
    return SimpleNamespace(scene_id='synthetic-api-example',agents=agents,horizon=6.)

def fake_return(z):
    # A deterministic test double that labels selected input amplitudes.
    # The label is deliberately artificial and has no interpretation as traffic risk.
    hit = any(abs(a.magnitude) >= (0.045 if a.family=='LATERAL_BIAS' else 0.45) for a in z)
    support='test_only'
    event='CRITICAL'
    peer=z[0].target
    road={k:dict(road_sampled_offroad=0,road_sampled_unknown=0,road_sampled_n=13)
          for k in {'AV'}|{a.target for a in z}}
    r=dict(new_failure_indicator=hit,new_event_types=[event] if hit else [],
           first_event_actor=None,eh_physical=road,eh_event_witnesses=[])
    return dict(status='MODEL_DEPENDENT_FAILURE' if hit else 'NO_FOUND_WITHIN_BUDGET',
                requested_do_cost_m_equivalent=cost(z,10.),all_exogenous_matched=True,
                baseline_class='FACTUAL_CLEAN_ALL_MODELS',model_records={support:r},
                eh_sampled_witness_keys=[[support,event,peer]] if hit else [])

def run():
    with TemporaryDirectory() as out:
        engine=M3(make_seed(), fake_return, Path(out),
                  BracketBudget(full_queries=12,cpu_s=100.),('test_only',),variant='M3_J')
        engine.run()
        raw=engine.data['records']
    # The clock here is the test engine clock. Paper comparisons used a separate
    # common outer clock. This example only exercises the data interface.
    for t in raw:
        t['cpu_complete_s']=t['cpu_cumulative_s']
    h=prefix(raw)
    a,reason,_=anchor([h])
    if reason!='common_positive':
        raise ValueError(reason)
    free=selection(h,'any',a)
    fixed=selection(h,'exact_road',a)
    checks={r['key']:{level:dict(state=r['state'],road='1',witnesses=json.dumps(r['K']))
            for level in ['0.9','1.0','1.1']} for r in h if r['state']=='positive'}
    # Remove one witness at a single level to test rejection of the smaller edit.
    if fixed['cost'] < a['nominal']:
        checks[fixed['key']]['0.9']['witnesses']='[]'
    common=joint(h,a,checks)
    slots=[i for i,t in enumerate(raw,1) if 'anchor_reference' in t]
    return dict(label='SYNTHETIC SOFTWARE TEST ONLY',n=len(h),local_slots=slots,
                anchor=a['nominal'],any_cost=free['cost'],exact_cost=fixed['cost'],
                all_levels_cost=common['cost'])

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
