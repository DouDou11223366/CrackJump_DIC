"""Image-only candidate construction and complete-field selection."""

from joint_solver import Context, fit
from variational import infer as inherited_infer

KEYS=('deployed','narrow','mat_joint','mat_joint_0.00','mat_joint_0.10','mat_joint_0.25',
      'mat_fixed_geometry','mat_fixed_identity','mat_native','mat_one_way','coupled','legacy_budget','native_0.00','strong_visible')

def candidates(previous,obs,camera,arms,rounds,information,mode_count=14,policy='fixed'):
    initial=previous['mat_joint_0.00'].models
    smooth=previous['mat_joint_0.10'].models
    canon=previous['native_0.00'].models
    ctx=Context(obs,initial,smooth,canon,camera)
    outputs={'previous_auto':previous['deployed'],**{k:previous[k] for k in KEYS if k in previous and k!='deployed'}}
    quality={}
    reports={}
    for arm in arms:
        outputs[arm],reports[arm]=fit(ctx,initial,arm,rounds,information and arm=='joint',mode_count,policy)
    if 'joint' in outputs:
        outputs['joint_continuous'],reports['joint_continuous']=fit(
            ctx,smooth,'joint',rounds,False,mode_count,policy)
    evaluated=('previous_auto','narrow','mat_joint','mat_joint_0.00','mat_joint_0.10',
               *arms,*(['joint_continuous'] if 'joint_continuous' in outputs else []))
    for key in evaluated:
        models=outputs[key].models
        v=ctx.score(models)
        v['far_risk']=ctx.far_risk(models)
        c=0.64*v['common_loss'] + .00036*(v['trace']['risk'] if v['trace'] else .65)
        v['joint_evidence']=float(c)
        quality[key]=v
    ref=quality['previous_auto']
    chosen='previous_auto'
    admissible=[]
    for key in ('joint','joint_continuous'):
        if key not in quality:
            continue
        q=quality[key]
        stable_far=ref['far_risk'] is None or q['far_risk'] is None or q['far_risk']<=1.12*ref['far_risk']+.016
        if q['joint_evidence']+1.2e-5<ref['joint_evidence'] and stable_far:
            admissible.append(key)
    if admissible:
        chosen=min(admissible,key=lambda x:quality[x]['joint_evidence'])
    outputs['deployed']=outputs[chosen]
    holdout={k:ctx.score(outputs[k].models,2) for k in (
        'previous_auto','narrow','mat_joint',*arms,*(['joint_continuous'] if 'joint_continuous' in outputs else []),'deployed')}
    return outputs,dict(selected=chosen,updates=reports,validation=quality,held_native=holdout,
                  frozen_native_counts=[list(map(len,s)) for s in ctx.sites],
                  conditional_motion_modes_per_component=mode_count,policy=policy)

def pure(ref,targets,camera,block=28,budget=73,real=False,policy='fixed'):
    r=inherited_infer(ref,targets,camera,block=block,budget=budget,real=real,controls=False)
    prior={k:r['alternatives'][k] for k in KEYS if k in r['alternatives']}
    outputs,stats=candidates(prior,r['obs'],camera,('joint',),2,False,14,policy)
    lead=outputs['deployed']
    return dict(scene_shape=ref.shape,selected=stats['selected'],fit=lead,
        curve=lead.models[0].geometry,alternatives=outputs,geometries=[lead.models[0].geometry],
        seconds=r['seconds']+stats['updates']['joint']['seconds']+stats['updates']['joint_continuous']['seconds'],
        budget=stats,geometry_diagnostics={'upstream_selected':r['selected'],'original_camera_plan':{'pitch':camera.pitch}})
