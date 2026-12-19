"""Numerical kernel for reference-coordinate discontinuous DIC."""

import time
import cv2
import numpy as np
from evaluate_sided import compare as previous_compare
from infer_sided import photo_ops, remember, transfer_calibrated
from infer_joint import common_geometry_samples, fit_profile, photo_fit, target_edge_observations
from geometry_joint import dense_flow
from identity_tracks import acquire, reconcile
from joint_material import activation_update, adjust_with_covariance, geometry_update
from sided_fit import fit_candidate, join_tracks, project_x, validate, x_constraints
from sided_motion import Intervals
from forward_dic import Tracks, radiometry, sample
from fitting import Fit
from lip_tracks import LipMeasurements

NARROW=(.05,.10,.18,.25)

def replay_old(row,metadata):
    x=np.asarray(row).reshape(-1,11)
    def make(s):
        v=x[x[:,7]==s]
        q=v[:,4].copy()
        if len(v):
            _,i,c=np.unique(v[:,[6,10]],axis=0,return_inverse=True,return_counts=True)
            q/=np.sqrt(c[i])
        return Tracks(v[:,:2],v[:,2:4],q)
    return LipMeasurements(make(1),make(2),x,metadata)

def tighter_contact(item,image,ordinary,lp,train,held):
    m=item.model
    order=m.edge_order()
    if order is None or (m.width and m.geometry.gap==0.):
        item.diagnostics['contact']=dict(checked=order is not None,clearance=None)
        return item
    a,b=order
    initial=float(np.min(a+b@m.parameters[:,0]))
    checked=initial
    change=0.
    if initial<-.0008:
        p=m.parameters[:,0].copy()
        dif=m.basis(m.check_points(),None,True)[1]
        domain=x_constraints(m,dif,m.parameters[:,1])
        if domain is not None:
            A,v=domain
            v[-len(a):]+=.0032
            B=m.basis(ordinary.reference)
            H=B.T@(ordinary.quality[:,None]*B)+np.eye(m.size)*.068
            target,_=project_x(p,H,A,v,p)
            if target is not None:
                m.parameters[:,0]=target
                change=float(np.linalg.norm(target-p))
                checked=float(np.min(a+b@target))
                item.coef=radiometry(train.design(m)[0],sample(image,train.xy))
                item.validation=validate(m,ordinary,lp,image,held,item.coef)
    item.diagnostics['contact']=dict(checked=True,before=initial,clearance=checked,
                  numerical_tolerance=.0008,coefficient_change=change,sampled_det=m.legality())
    return item

def identity_fields(r, baseline, all_controls=True):
    start=time.monotonic()
    obs=r['obs']
    raw=baseline['sided_raw']
    curve=raw.models[0].geometry
    flow=dense_flow(obs.reference,obs.targets)
    old=[replay_old(log['raw_left_right_matches'],log['active_measurements']) for log in r['notes']]
    measured=acquire(obs,curve,baseline['old_joint'].models,flow,
                     mode='all' if all_controls else 'joint',old_lips=old)
    reconciled,meta=reconcile(obs,measured,old)
    next_curve,proposal=geometry_update(curve,measured,obs.reference.shape)
    edges,edge_queries=target_edge_observations(obs,curve,flow,r['prior']['prior']['pulled'])
    grids=common_geometry_samples(flow,obs,(curve,next_curve))
    reweighted=r['prior']['material_tracks']
    opts=dict(legacy_fixed=old,identity_fixed=reconciled,identity_joint=reconciled,
              identity_fixed_geometry=reconciled)
    if all_controls:
        for k,z in measured.modes.items():
            opts['observer_'+k]=z
    results={k:[] for k in opts}
    results['new_narrow']=[]
    bridges={k:[] for k in ('bridge_legacy_fixed','identity_bridge')} if all_controls else {}
    runtime=[]
    cfgs=[]
    for t,(m,bkg,im,base,tr,held,query) in enumerate(zip(raw.models,baseline['old_joint'].models,obs.targets,
                         reweighted,obs.tracks,obs.validation,grids)):
        pre=m.interval
        proposal_interval,hi=activation_update(m,baseline['same_capacity_narrow'].models[t],reconciled[t],measured,t)
        width=m.continuous_width if m.width else 0.
        common_observations=old[t].validation
        # Test/ground-truth data are not passed into acquisition or fitting.
        for key,acq in opts.items():
            timer=time.monotonic()
            learn=key in ('identity_joint','identity_fixed_geometry')
            g=next_curve if key=='identity_joint' else curve
            interval=proposal_interval if learn else pre
            traces=join_tracks(base,acq[t].train)
            op0,op1=photo_ops(obs,query)
            item=fit_candidate(im.shape,g,interval,width,traces,tr,held,common_observations,
                               im,bkg,edges,t,op0,op1,True)
            if learn:
                item=adjust_with_covariance(item,base,acq[t].rows,meta[t],measured.paths['joint'][t],
                                            measured.sites,bkg,im,held,common_observations,op0,op1)
                item=tighter_contact(item,im,held,common_observations,op0,op1)
            results[key].append(item)
            runtime.append(dict(frame=t,candidate=key,train=op0.counts(),held=op1.counts(),
                                seconds=time.monotonic()-timer))
        fits=[]
        op0,op1=photo_ops(obs,query)
        support=pre if pre.bounds else Intervals(((0.,im.shape[0]-1.),),max(4.,.05*im.shape[0]))
        for w in NARROW:
            cur=fit_candidate(im.shape,curve,support,w,join_tracks(base,reconciled[t].train),tr,held,
                  common_observations,im,bkg,edges,t,op0,op1,False)
            fits.append(cur)
        narrow=min(fits,key=lambda o:o.validation['value'])
        w=narrow.model.continuous_width
        narrow=fit_candidate(im.shape,curve,support,w,join_tracks(base,reconciled[t].train),tr,held,
               common_observations,im,bkg,edges,t,op0,op1,True)
        results['new_narrow'].append(narrow)
        if bridges:
            for key,a0 in zip(bridges,(old,reconciled)):
                a,b=photo_ops(obs,query)
                trb=join_tracks(base,a0[t].train)
                fit=fit_profile(obs,curve,pre,width,im,trb,held,a,b,edges,t,bkg)
                fit=photo_fit(fit,im,trb,a,b,held,edges,t)
                bridges[key].append(fit)
        cfgs.append(dict(phase=t,geometry=proposal,activity=hi,width=width,narrow_selected=narrow.model.continuous_width,
                        narrow_profiles=[f.validation for f in fits]))
    output={k:remember(v,[f.diagnostics for f in v]) for k,v in results.items()}
    for key,v in bridges.items():
        output[key]=Fit([q.model for q in v],[q.coef for q in v],[q.record for q in v],
                        float(np.mean([q.risk['value'] for q in v])),[q.risk for q in v])
    # Train and compare radiometry on exactly the same pixel coordinates.
    choice=None
    candidates=['identity_fixed','identity_joint','identity_fixed_geometry']
    crop=['prior_sided','new_narrow',*candidates]
    audit={}
    for k in crop:
        f=r['fit'] if k=='prior_sided' else output[k]
        ff,queries=transfer_calibrated(f,obs,old,grids)
        audit[k]=dict(risk=ff.risk_u,track=float(np.mean([u['track'] for u in ff.frame_risk])),
                      photo=float(np.mean([u['rmse'] for u in ff.frame_risk])),queries=queries)
        output[k]=ff
    warm=audit['prior_sided']
    admissible=[k for k in candidates if audit[k]['risk']+(.008 if obs.real else .005)<warm['risk']
                and audit[k]['track']<warm['track']+(.018 if obs.real else .055)
                and audit[k]['photo']<warm['photo']+.008]
    # A continuous hypothesis can dominate on held image and material even
    # where both acquisitions give a strong finite-distance contrast.
    choice=min(admissible,key=lambda k:audit[k]['risk']) if admissible else 'prior_sided'
    if choice!='prior_sided':
        n=audit['new_narrow']
        c=audit[choice]
        if n['risk']+.014<c['risk'] and n['track']<c['track']+.012:
            choice='new_narrow'
    field=output[choice]
    notes=dict(local_proposal=proposal,activity=cfgs,calibration=audit,edge_queries=edge_queries,
               fitting_budget=runtime,observation_budget=measured.counts,retained=choice)
    return dict(scene_shape=obs.reference.shape,obs=obs,fit=field,selected=choice,
                alternatives=output,geometry_diagnostics=notes,
                geometries=[curve,next_curve],curve=field.models[0].geometry,budget=runtime,
                seconds=time.monotonic()-start,material=measured,legacy=old,reconciled=reconciled,meta=meta)

def solve(ref,targets,block=32,budget=100,real=False,controls=True):
    cv2.setNumThreads(1)
    r,baseline=previous_compare(ref,targets,block,budget,real,False)
    z=identity_fields(r,baseline,controls)
    baseline.update(z['alternatives'])
    baseline['deployed']=z['fit']
    return z,baseline
