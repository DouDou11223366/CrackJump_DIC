"""Paired partition proposals with matched motion refits."""

from branch_observation import BranchLattice
from joint_solver import Context, fit
from native_partition import assemble, partition
from transport import RelabelOnly, transport, violations

def contained(models):
    states=[]
    for m in models:
        _,s=violations(m)
        j=float(m.legality())
        states.append(dict(sampled_minimum_det=j,constraint_minimum=s,
                           feasible=bool(s is not None and s>=-1.1e-5 and j>=.10)))
    return states

def risk(context,models):
    q=context.score(models,1)
    q['far']=context.far_risk(models)
    q['loss']=float(.64*q['common_loss']+.00036*(q['trace']['risk'] if q['trace'] else .65))
    q.pop('held_prediction',None)
    return q

def admission(q,ref):
    if q['far'] is None or ref['far'] is None:
        return False
    return q['loss']+1.2e-5<ref['loss'] and q['far']<=1.12*ref['far']+.016

def propose(obs,start,camera):
    g=start[0].geometry
    scan=BranchLattice(obs,start,camera)
    one,notes1=scan.curve(g,[0])
    c,notes2=scan.curve(g)
    d,notes3=scan.curve(g,material=True)
    raw=assemble(obs,start,camera,c,770)
    C,nc=partition(obs,start,camera,c,blocks=raw)
    D,nd=partition(obs,start,camera,d,True,blocks=raw)
    specs=[('one_state',one,notes1),('photo',c,notes2),('photo_trace',d,notes3),
           ('native_photo',C,nc),('native_photo_trace',D,nd)]
    fields={};details={};diagnostic={}
    for name,curve,notes in specs:
        u=[RelabelOnly(m,curve) for m in start]
        v=[transport(m,curve) for m in start]
        fields[name]=[p[0] for p in v]
        details[name]=dict(notes,transport=[p[1] for p in v],candidate=curve.to_dict(),
                           fixed_branch_sampling=contained(u),transported_sampling=contained(fields[name]))
        diagnostic[name]=u
    return scan,fields,diagnostic,details

def optimize_no_geometry(context,start):
    f,log=fit(context,start,'fixed_geometry',1,False,14,'evidence_scaled')
    return f.models,log

def inference(obs,start,smooth,canonical,previous,camera):
    ctx=Context(obs,start,smooth,canonical,camera)
    scan,fields,relabels,details=propose(obs,start,camera)
    fields['fixed_initial_side'],log0=optimize_no_geometry(ctx,start)
    motion_log=dict(fixed_initial_side=log0)
    for key,name in (('photo_trace','branch_refit'),('native_photo_trace','native_refit')):
        if all(v['feasible'] for v in details[key]['transported_sampling']):
            fields[name],motion_log[name]=optimize_no_geometry(ctx,fields[key])
    fields.update(start=start,previous_auto=previous,continuous_control=smooth)
    compare={}
    for k,m in fields.items():
        v=risk(ctx,m)
        v['legality']=contained(m) if k!='previous_auto' and hasattr(m[0],'radius') else None
        compare[k]=v
    ref=compare['previous_auto']
    deploy_keys=('photo_trace','branch_refit','native_photo_trace','native_refit')
    good=[k for k in deploy_keys if k in compare and all(t['feasible'] for t in compare[k]['legality'])
          and admission(compare[k],ref)]
    chosen=min(good,key=lambda k:compare[k]['loss']) if good else 'previous_auto'
    fields['deployed']=fields[chosen]
    held={}
    for k,m in fields.items():
        q=ctx.score(m,2)
        q.pop('held_prediction',None)
        held[k]=q
    return fields,relabels,dict(selected=chosen,selection=compare,held_native=held,profiles=details,
          motion_updates=motion_log,frozen_pixel_counts=[list(map(len,v)) for v in ctx.sites]),scan
