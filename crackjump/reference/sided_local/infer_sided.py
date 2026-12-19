"""Numerical kernel for reference-coordinate discontinuous DIC."""

import time
import cv2
import numpy as np
from sided_motion import Family, Intervals
from lip_tracks import patch_sample
from sided_fit import fit_candidate, join_tracks, uncertainty, validate
from feedback import adjust_interval, feedback_curve
from fitting import Fit
from forward_dic import radiometry, sample
from joint_optics import JointOptics
from geometry_joint import dense_flow
from infer_joint import common_geometry_samples, solve as run_joint, target_edge_observations, transferred

NARROW=(.05,.10,.18,.25)

WIDTHS=(0.,*NARROW,4.5)

def rough_models(obs,curve,track):
    a=Family(obs.reference.shape,curve,0.)
    b=Family(obs.reference.shape,curve,7.6)
    for model in (a,b):
        model.fit(track)
        model.make_legal()
    return a,b

def collect_lips(obs,curve,tracks):
    result=[]
    for t,d in enumerate(tracks):
        a,b=rough_models(obs,curve,d)
        result.append(patch_sample(obs,t,curve,a,b))
    return result

def remember(f,diagnostics):
    return Fit([p.model for p in f],[p.coef for p in f],diagnostics,
               float(np.mean([p.validation['value'] for p in f])),[p.validation for p in f])

def photo_ops(obs,entry,order=3):
    (a,near_a),(b,near_b)=entry
    return (JointOptics(a[:174],obs.texture,near_a[:174],order=order),
            JointOptics(b[:132],obs.texture,near_b[:132],order=order))

def transfer_calibrated(fit,obs,lips,pixels):
    coefs,metrics,queries=[],[],[]
    for m,img,tr,uniform,entry in zip(fit.models,obs.targets,obs.validation,lips,pixels):
        p,v=photo_ops(obs,entry,order=5)
        d,_=p.design(m)
        e=radiometry(d,sample(img,p.xy))
        metrics.append(validate(m,tr,uniform.validation,img,v,e))
        coefs.append(e)
        queries.append(dict(training=p.counts(),validation=v.counts()))
    return Fit(fit.models,coefs,fit.logs,float(np.mean([r['value'] for r in metrics])),metrics),queries

def initial_interval(model,record,curve):
    if model.geometry.to_dict()==curve.to_dict():
        x=record.get('interval')
        if x is not None:
            return Intervals(**x)
    return transferred(model,curve)

def construct(obs,curve,prior,lips,edges,pixels,ablate):
    start=time.monotonic()
    primary,hard,wide,narrow=[],[],[],[]
    fixed_motion,fixed_material,fixed_activation,without_lip,interval_update=[],[],[],[],[]
    evidence,info=[],[]
    per=[]
    for t,(im,ref,acquisition,d,new,old,query) in enumerate(zip(obs.targets,obs.validation,lips,obs.tracks,
                            prior['material_tracks'],prior['fit'].models,pixels)):
        trace=join_tracks(new,acquisition.train)
        aq=acquisition.validation
        original=initial_interval(old,prior['fit'].logs[t],curve)
        interval,audit=adjust_interval(original,acquisition,im.shape)
        full=Intervals(((0.,im.shape[0]-1.),),interval.taper)
        train,val=photo_ops(obs,query)
        def fit(s,w,x,photo):
            return fit_candidate(im.shape,curve,s,w,x,d,ref,aq,im,old,edges,t,train,val,photo)
        material={}
        support=interval if interval.bounds else full
        for w in WIDTHS:
            material[w]=fit(support,w,trace,False)
        nd=min(NARROW,key=lambda w:material[w].validation['value'])
        finalists={}
        for w in (0.,nd,4.5):
            finalists[w]=fit(material[w].model.interval,w,trace,True)
        f,rr,b=(finalists[x] for x in (0.,nd,4.5))
        preferred=min((nd,4.5),key=lambda w:finalists[w].validation['value'])
        err=f.validation['value']-finalists[preferred].validation['value']
        gap=curve.gap>.78
        # Preserve finite relative motion in the continuous profiles. Only
        # allow a hard conditional solution where interval observations exist.
        lack=err<(.047 if gap else .018 if original.bounds else -.025)
        mode=0. if interval.bounds and lack else preferred
        selected=finalists[mode]
        interval_update.append(selected)
        config=original if mode==0. or original.bounds else full
        retained=fit(config,mode,trace,True)
        change=selected.validation['value']-retained.validation['value']
        lip_difference=selected.validation['lip']-retained.validation['lip']
        extension=sum(b-a for a,b in original.bounds)-sum(b-a for a,b in interval.bounds)
        trim=curve.gap>.78 and extension>.22*im.shape[0]
        prefer_original=change>(-.014 if trim else .005) and lip_difference>-.050
        # The shape decision is a complete conditional refit on the same
        # split and pixels, with no value from the scoring domain.
        if prefer_original:
            selected=retained
        primary.append(selected)
        hard.append(f)
        narrow.append(rr)
        wide.append(b)
        if ablate:
            fixed_motion.append(fit(selected.model.interval,mode,trace,False))
        if ablate:
            base=join_tracks(d,acquisition.train)
            fixed_material.append(fit(selected.model.interval,mode,base,True))
            without_lip.append(fit(selected.model.interval,mode,new,True))
            fixed_activation.append(retained)
        u=uncertainty(selected.model,selected.information)
        info.append(u)
        evidence.append(dict(interval=selected.model.interval.to_dict(),prior=original.to_dict(),chosen_width=mode,
                       interval_comparison=dict(proposed=interval.to_dict(),prior_retained=prefer_original,
                                                fixed_score=retained.validation['value'],updated_score=interval_update[-1].validation['value']),
                       conditional_mode='lip_split' if mode==0. else 'continuous',
                       active_measurements=acquisition.metadata,
                       fitted_width_trials={str(w):dict(risk=m.validation,constrained=m.diagnostics) for w,m in material.items()},
                       fit=selected.diagnostics,interval_feedback=audit,raw_left_right_matches=acquisition.rows.tolist()))
        per.append(dict(conditional_fits=len(WIDTHS)+4+3*ablate,
                        photo_fits=4+2*ablate, comparison_fits_extra=1,
                        train=train.counts(),validation=val.counts(),matched=acquisition.metadata))
    return dict(curve=curve,fit=remember(primary,evidence),
                narrow=remember(narrow,[]),wide=remember(wide,[]),hard=remember(hard,[]),
                interval_update=remember(interval_update,[]),
                diagnostics=evidence,information=info,
                budget=dict(frames=per,wall_seconds=time.monotonic()-start),
                **({'fixed_material':remember(fixed_material,[]),'fixed_activation':remember(fixed_activation,[]),
                    'without_lip':remember(without_lip,[]),'fixed_motion':remember(fixed_motion,[])} if ablate else {}))

def solve(reference,targets,block=32,budget=100,real=False,previous=None,ablate=False):
    start=time.monotonic()
    cv2.setNumThreads(1)
    prior=run_joint(reference,targets,block,budget,real,ablate=False) if previous is None else previous
    obs=prior['obs']
    base=prior['curve']
    flow=dense_flow(reference,targets)
    obs0=collect_lips(obs,base,prior['material_tracks'])
    proposed,delta=feedback_curve(base,obs0,reference.shape)
    geom_changed=delta['amended']
    obs1=collect_lips(obs,proposed,prior['material_tracks']) if geom_changed else obs0
    edges,edge_queries=target_edge_observations(obs,base,flow,prior['prior']['pulled'])
    pixels=common_geometry_samples(flow,obs,(base,proposed))
    a=construct(obs,base,prior,obs0,edges,pixels,ablate)
    b=construct(obs,proposed,prior,obs1,edges,pixels,ablate) if geom_changed else a
    choose=b['fit'].risk_u+.007<a['fit'].risk_u if geom_changed else False
    selected=b if choose else a
    lip_check=obs1 if choose else obs0
    warm,old_queries=transfer_calibrated(prior['fit'],obs,lip_check,pixels)
    # Compare complete fields on the same measured material correspondences
    # and calibration. Retain the inherited joint field if the newly measured
    # local material/photometry evidence gives no support to the refit.
    new,new_queries=transfer_calibrated(selected['fit'],obs,lip_check,pixels)
    dr=new.risk_u-warm.risk_u
    old_tr=np.mean([x['track'] for x in warm.frame_risk])
    new_tr=np.mean([x['track'] for x in new.frame_risk])
    keep=dr<(.017 if real else .041) and new_tr<old_tr+(.032 if real else .085)
    winner=new if keep else warm
    diag=dict(geometry_profile=delta,chosen_feedback=choose,
              curve_risks=[a['fit'].risk_u,b['fit'].risk_u],main_risks=[new.risk_u,warm.risk_u],
              common_edge_query_count=edge_queries,final_common_order=5)
    alts=dict(sided_raw=new,fixed_gamma=a['fit'],material_feedback=b['fit'],
              same_capacity_narrow=selected['narrow'],same_capacity_wide=selected['wide'],
              sided_split=selected['hard'],updated_interval_only=selected['interval_update'])
    if ablate:
        alts.update({key:selected[key] for key in ('fixed_material','fixed_activation','without_lip')})
        alts['fixed_photometric_motion']=selected['fixed_motion']
    return dict(scene_shape=reference.shape,obs=obs,prior=prior,fit=winner,selected=('sided' if keep else 'prior_joint'),
                alternatives=alts,geometry_diagnostics=diag,geometries=[base,proposed],
                curve=selected['curve'] if keep else base,
                budget={'fixed_gamma':a['budget'],'material_feedback':b['budget'] if geom_changed else None,
                        'common_calibration':{'sided':new_queries,'prior_joint':old_queries}},
                notes=selected['diagnostics'],information=selected['information'],seconds=time.monotonic()-start)
