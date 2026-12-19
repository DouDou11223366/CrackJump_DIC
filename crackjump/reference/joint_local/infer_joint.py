"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from joint_motion import Curve, Family, Intervals, JointFamily
from geometry_joint import dense_flow, dense_ridge, gather, geometry_support, refine_source_edges
from joint_evidence import combine_tracks, measure
from joint_optics import JointOptics
from discovery import stripe_trace
from fitting import Fit
from forward_dic import huber, radiometry, refine, sample
from correlation import revise_tracks
from infer_multi import solve as inherited_interface

WIDTHS=(0.,.05,.10,.18,.25,1.6,4.5)

NARROW=(.05,.10,.18,.25)

@dataclass
class Branch:
    model: JointFamily
    coef: np.ndarray
    risk: dict
    record: dict

def common_geometry_samples(flow,obs,curves):
    """Use identical train and validation queries for every legal hypothesis."""
    h,w=obs.reference.shape
    query=[]
    for u in flow:
        g=[]
        for c in curves:
            y=np.linspace(0,h-1,75)
            p=np.c_[c.sample(y)[0],y]
            shift,_=gather(u,p)
            z=p+shift
            g.append(z[np.argsort(z[:,1])])
        def origin(f,n,m):
            dist=np.min([abs(f[:,0]-np.interp(f[:,1],p[:,1],p[:,0])) for p in g],axis=0)
            order=np.argsort(dist,kind='stable')
            ids=order[:m]
            far=np.setdiff1d(np.arange(len(f)),ids,assume_unique=True)
            ids=np.r_[ids,far[:max(0,n-len(ids))]]
            return f[ids],np.arange(len(ids))<m
        query.append((origin(obs.train,204,16),origin(obs.select,144,12)))
    return query

def target_edge_observations(obs,curve,flow,prev):
    h,w=obs.reference.shape
    y=np.linspace(0,h-1,45)
    p=np.c_[curve.sample(y)[0],y]
    records=[]
    n=0
    for i,b in enumerate(obs.targets):
        v,_=gather(flow[i],p)
        z=p+v
        ids=np.argsort(z[:,1])
        knots=np.linspace(0,h-1,15)
        guess=np.interp(knots,z[ids,1],z[ids,0])
        moved=Curve(tuple(knots),tuple(guess),tuple(knots*0.),'observed_capture_guide')
        output=stripe_trace(b,moved,obs.train_mask,max(3.8,.009*w))
        if output is not None:
            n+=len(output.y)
            distance=abs(moved.sample(output.y)[0]-output.x)
            ok=output.reliable&(distance<max(3.8,w*.008))
            if ok.sum()>=5:
                records.append(dict(frame=i,target_y=output.y[ok],target_x=output.x[ok],target_gap=output.gap[ok],
                                    strength=float(np.median(output.strength[ok]))))
                continue
        records.extend(x for x in prev if x['frame']==i)
    return records,n

def matched_edges(model,records,frame):
    if not records:
        return None
    h,w=model.shape
    y=np.linspace(0,h-1,165)
    l,r=model.geometry.edges(y)
    p,q=model.map(l,-1),model.map(r,1)
    if min(np.min(np.diff(p[:,1])),np.min(np.diff(q[:,1])))<=0:
        return None
    basis,truth,quality=[],[],[]
    for k in records:
        if k['frame']!=frame:
            continue
        s=np.asarray(k['target_y'])
        x=np.asarray(k['target_x'])
        gap=np.asarray(k['target_gap'])
        c0=.5*(np.interp(s,p[:,1],p[:,0])+np.interp(s,q[:,1],q[:,0]))
        ok=(s>=max(p[0,1],q[0,1]))&(s<=min(p[-1,1],q[-1,1]))
        ok&=(abs(c0-x)<max(4.2,w*.008))
        ok&=gap>1.18
        if not ok.any():
            continue
        ll,_=model.geometry.edges(np.interp(s[ok],p[:,1],y))
        _,rr=model.geometry.edges(np.interp(s[ok],q[:,1],y))
        jl,jr=model.basis(ll,-1),model.basis(rr,1)
        gap_corrected=np.maximum(.25,gap[ok]-.65)
        desired_gap=gap_corrected-(rr[:,0]-ll[:,0])
        desired_center=x[ok]-.5*(rr[:,0]+ll[:,0])
        basis.extend([*(jr-jl),*(.5*(jr+jl))])
        truth.extend([*desired_gap,*desired_center])
        confidence=np.clip((gap[ok]-.85)/1.5,.20,1.)
        quality.extend([*(.46*confidence),*(.17*confidence)])
    if not truth:
        return None
    return np.array(basis),np.array(truth),np.array(quality)

def fit_material(model,data,records,frame,seed):
    """Fit measured material and edge observations with matched penalties."""
    model.parameters[:model.base]=seed.parameters[:model.base]
    prior=model.parameters.copy()
    edge=matched_edges(model,records,frame)
    x=model.basis(data.reference)
    yy=data.target-data.reference
    scale=max(14.,data.quality.sum())
    pen=scale*(.85*model.penalty + np.diag(np.r_[np.full(model.base,.00017),np.zeros(model.extra)]))
    for _ in range(5):
        error=np.linalg.norm(x@model.parameters-yy,axis=1)
        robust=np.clip(2.45*np.median(error),.23,1.55) if len(error) else .5
        wt=data.quality/np.maximum(1.,error/robust)
        a=x.T@(wt[:,None]*x)+pen
        b=x.T@(wt[:,None]*yy)+pen@prior
        model.parameters=np.linalg.solve(a,b)
        if edge is not None:
            B,Y,Q=edge
            delta=B@model.parameters[:,0]-Y
            w=Q/np.maximum(1.,abs(delta)/.95)
            model.parameters[:,0]=np.linalg.solve(a+B.T@(w[:,None]*B),b[:,0]+B.T@(w*Y))
    return 0 if edge is None else len(edge[1])//2

def legality(model,traces):
    rec=model.enforce_order(traces,tolerance=.012)
    value=model.legality()
    return rec['order_pass'] and value>.065,dict(rec,det_min=value)

def legalize(model,tr):
    p=model.parameters.copy()
    good,check=legality(model,tr)
    if good:
        return dict(check,enrichment_scale=1.,applied_parameter_change=float(np.linalg.norm(model.parameters-p)))
    # First reduce the localized correction. Then shorten the displacement
    # toward a legal smooth/translation field, preserving the geometry.
    start=16 if model.q4 else 6
    for scale in (.72,.48,.29,.15,0.):
        model.parameters=p.copy()
        model.parameters[model.base:]*=scale
        good,check=legality(model,tr)
        if good:
            return dict(check,enrichment_scale=scale,applied_parameter_change=float(np.linalg.norm(model.parameters-p)))
    for scale in (.56,.24,0.):
        model.parameters=p.copy()
        model.parameters[start:]=p[start:]*scale
        if scale==0:
            model.parameters[:start]=model.initial_shift() if model.q4 else 0.
            if not model.q4:
                model.parameters[0]=p[0]
        good,check=legality(model,tr)
        if good:
            return dict(check,enrichment_scale=scale,applied_parameter_change=float(np.linalg.norm(model.parameters-p)))
    raise ValueError('No sampled legal geometry and motion state')

def evaluation(m,check,img,optics,c,records,frame):
    d,status=optics.design(m)
    pe=d@c-sample(img,optics.xy)
    resid=np.linalg.norm(m.map(check.reference)-check.target,axis=1)
    qe=check.quality
    trace=float(np.average(huber(resid/.54)[0],weights=qe)) if len(qe) and qe.sum()>0 else 0.
    p95=float(np.quantile(resid,.90)) if len(resid) else 0.
    e=matched_edges(m,records,frame)
    edge=None
    if e is not None:
        a,b,q=e
        edge=float(np.average(np.minimum(abs(a@m.parameters[:,0]-b),5.),weights=q))
    gain=float(np.mean(huber(pe/.042)[0]))
    return dict(value=.62*trace+.28*gain+.09*p95+.09*(edge or 0.)+1.25*float(status[:,0].mean()),
                material=trace,photo=gain,proxy_tail=p95,edge=edge,status=status.mean(axis=0).tolist(),
                rmse=float(np.sqrt(np.mean(pe*pe))))

def fit_profile(obs,curve,interval,width,image,tr,validation,train,optical,records,frame,seed):
    m=JointFamily(image.shape,curve,interval,width)
    edge_count=fit_material(m,tr,records,frame,seed)
    y=np.linspace(8,image.shape[0]-9,31)
    b0=m.mapped_boundary(y)[2]
    lg=legalize(m,tr)
    b1=m.mapped_boundary(y)[2]
    obj=sample(image,train.xy)
    coef=radiometry(train.design(m)[0],obj)
    val=evaluation(m,validation,image,optical,coef,records,frame)
    lg['edge_measurements']=edge_count
    lg['boundary_relative_before']=float(np.mean(np.linalg.norm(b0,axis=1)))
    lg['boundary_relative_after']=float(np.mean(np.linalg.norm(b1,axis=1)))
    return Branch(m,coef,val,lg)

def photo_fit(item,img,trace,train,test,check,records,frame,enabled=True):
    m=item.model
    if not enabled:
        return item
    before=m.parameters.copy()
    cf=item.coef.copy()
    val=item.risk.copy()
    _,stat=legality(m,trace)
    log=refine(m,trace,train,sample(img,train.xy),1,.72)
    good,g1=legality(m,trace)
    coef=radiometry(train.design(m)[0],sample(img,train.xy))
    new=evaluation(m,check,img,test,coef,records,frame)
    keep=good and new['material']<=val['material']+.02 and new['value']<=val['value']+.002
    if not keep:
        m.parameters=before
        coef,new=cf,val
    return Branch(m,coef,new,dict(item.record,optimizer=log,photometric_update=bool(keep),legal=(g1 if keep else stat)))

def signed_winner(s,c,w,row):
    open_e=float(np.mean(np.asarray(row['opening'])))
    measured=float(np.mean(np.asarray(row['edge'])))
    occupancy=sum(b-a for a,b in s.model.interval.bounds)/s.model.shape[0]
    if not s.model.interval.bounds:
        return (c,'narrow_continuous') if c.risk['value']<w.risk['value'] else (w,'inactive')
    gap=s.model.geometry.gap>.95 or (open_e>.40 and measured>.095)
    dw=min(c.risk['value'],w.risk['value'])-s.risk['value']
    finite=occupancy<.93
    pulse=float(np.quantile(row['dense_interval_evidence'],.83))
    margin=.105 if gap else .071 if finite and pulse>.27 else .030 if finite else -.025
    if dw>=-margin:
        return s,'conditional_opening' if gap else 'conditional_split'
    return (c,'narrow_continuous') if c.risk['value']<=w.risk['value'] else (w,'resolved_continuity')

def summarize_fit(branches,notes):
    return Fit([b.model for b in branches],[b.coef for b in branches],notes,
               float(np.mean([b.risk['value'] for b in branches])),[b.risk for b in branches])

def transferred(src,curve):
    h,w=src.shape
    aa=getattr(src,'activation',None)
    if aa is None and src.width>0:
        return Intervals((),max(3.5,.035*h))
    y=np.linspace(0,h-1,max(72,h))
    old=np.c_[src.geometry.sample(y)[0],y]
    new=np.c_[curve.sample(y)[0],y]
    indices=cKDTree(old).query(new)[1]
    q=(aa.at(y[indices])[0]>.5) if aa is not None else np.ones(len(y),bool)
    idx=np.flatnonzero(np.diff(np.r_[False,q,False]))
    intervals=[(float(y[a]),float(y[b-1])) for a,b in idx.reshape(-1,2)]
    return Intervals(tuple(intervals),max(3.5,.035*h))

def trial(obs,curve,old,prior,flow,edges,query,updated=True,fixed_activation=None,steps=True,ablations=False):
    start=time.monotonic()
    base=prior['hypotheses']['global_split'].models
    best=prior['hypotheses'][prior['best_continuous']].models
    rough,cont=[],[]
    for b,c,data in zip(base,best,obs.tracks):
        rect=[]
        for width,m in [(0.,b),(5.,c)]:
            f=Family(obs.reference.shape,curve,width,parameters=m.parameters)
            f.fit(data)
            f.make_legal()
            rect.append(f)
        rough.append(rect[0])
        cont.append(rect[1])
    if updated:
        updates=[revise_tracks(obs.reference,b,data,m) for b,data,m in zip(obs.targets,obs.tracks,rough)]
        traces=[u[0] for u in updates]
        correlation=[u[1] for u in updates]
    else:
        traces=obs.tracks
        correlation=[]
    profiles=measure(obs,curve,old,rough,cont,flow,traces,edges)
    main,cs,ws,hs,raw,rec=[],[],[],[],[],[]
    controls={'fixed_material':[],'fixed_activation':[]}
    elementary=2*len(obs.targets)
    optical_budget=[]
    names=[]
    for frame,(image,check,pack,seed,seed_data) in enumerate(zip(obs.targets,obs.validation,profiles,cont,obs.tracks)):
        interval,data,trace,local_probe=pack
        if fixed_activation is not None:
            interval=transferred(fixed_activation[frame],curve)
        (a,aa),(b,bb)=query[frame]
        photo=JointOptics(a,obs.texture,aa)
        val=JointOptics(b,obs.texture,bb)
        branches={}
        full=Intervals(((0.,image.shape[0]-1.),),interval.taper)
        for w in WIDTHS:
            support=interval if interval.bounds or w==0 else full
            branches[w]=fit_profile(obs,curve,support,w,image,data,check,photo,val,edges,frame,seed)
        elementary+=len(WIDTHS)
        wg=min((w for w in WIDTHS if w>=1.6),key=lambda w:branches[w].risk['value'])
        ng=min(NARROW,key=lambda w:branches[w].risk['value'])
        costs={str(k):[v.risk['value'],v.record['enrichment_scale'],v.record['boundary_relative_before'],
                        v.record['boundary_relative_after']] for k,v in branches.items()}
        selected=(wg,ng,0.)
        snapshots={i:(branches[i].model.parameters.copy(),branches[i].coef.copy(),branches[i].risk.copy())
                   for i in selected}
        for i in selected:
            branches[i]=photo_fit(branches[i],image,data,photo,val,check,edges,frame,steps)
        w,c,s=branches[wg],branches[ng],branches.get(0.,branches[wg])
        winner,name=signed_winner(s,c,w,trace)
        width=0. if winner is s else ng if winner is c else wg
        p,coef,rv=snapshots[width]
        clone=JointFamily(obs.reference.shape,curve,winner.model.interval,width,parameters=p)
        raw.append(Branch(clone,coef,rv,{}))
        main.append(winner); hs.append(s); cs.append(c); ws.append(w)
        if ablations:
            # Hold geometry, interval, width and local probes fixed.
            no_revision=combine_tracks(seed_data,local_probe)
            cm=fit_profile(obs,curve,winner.model.interval,width,image,no_revision,check,photo,val,edges,frame,seed)
            controls['fixed_material'].append(photo_fit(cm,image,no_revision,photo,val,check,edges,frame,steps))
            old_model=prior['hypotheses'][prior['choice_j']].models[frame]
            fixed=transferred(old_model,curve)
            q=fit_profile(obs,curve,fixed,width,image,data,check,photo,val,edges,frame,seed)
            controls['fixed_activation'].append(photo_fit(q,image,data,photo,val,check,edges,frame,steps))
        rec.append(dict(trace,interval=interval.to_dict(),selected_width=width,interpretation=name,
                        narrow_width=ng,wide_width=wg,profile_search=costs,chosen_log=winner.record))
        optical_budget.append(dict(train=photo.counts(),validation=val.counts()))
        names.append(name)
    hist=dict(seconds=time.monotonic()-start,rough_and_conditioned_motion_fits=elementary,
              condition_photo_solve_attempts=3*len(rec) if steps else 0,
              extra_ablation_fits=2*len(rec) if ablations else 0,
              same_configured_profile_widths=list(WIDTHS),optical=optical_budget,
              repeat_material_searches=[r['queries'] for r in correlation],
              bilateral_patch_searches=[r['trial_queries'] for r in rec],
              additional_training_tracks=[r['train_probes'] for r in rec])
    return dict(curve=curve,fit=summarize_fit(main,rec),hard=summarize_fit(hs,rec),
                narrow=summarize_fit(cs,rec),wide=summarize_fit(ws,rec),
                raw=summarize_fit(raw,rec),conditional=names,logs=rec,budget=hist,material_tracks=traces,
                **{k:summarize_fit(v,rec) for k,v in controls.items() if v})

def solve(reference,targets,block=32,budget=100,real=False,prior=None,ablate=False):
    t=time.monotonic()
    cv2.setNumThreads(1)
    if prior is None:
        prior=inherited_interface(reference,targets,block,budget,real,ablate=False)
    obs=prior['observations']
    flow=dense_flow(reference,targets)
    old=prior['theory_curve']
    proposed,path=dense_ridge(obs,flow,old)
    proposed,dual=refine_source_edges(reference,proposed,obs.train_mask)
    edges,measured=target_edge_observations(obs,proposed,flow,prior['pulled'])
    xy=common_geometry_samples(flow,obs,(old,proposed))
    fixed=trial(obs,old,old,prior,flow,edges,xy,ablations=ablate)
    moved=trial(obs,proposed,old,prior,flow,edges,xy,ablations=ablate)
    stations=np.linspace(.08*reference.shape[0],.92*reference.shape[0],35)
    response=[geometry_support(c,flow,reference.shape,stations) for c in (old,proposed)]
    rv=[m['fit'].risk_u for m in (fixed,moved)]
    delta=rv[1]-rv[0]
    support=np.clip((response[1]-response[0])/np.maximum(.10,.40*response[0]),-.6,1.2)
    choose=delta < (.04 if real else .07)*support-.009
    primary=moved if choose else fixed
    alternatives={'fixed_Gamma':fixed['fit'],'geometry_proposal':moved['fit'],
                  'fixed_motion_photo':primary['raw'],'equal_capacity_split':primary['hard'],
                  'equal_capacity_narrow':primary['narrow'],'equal_capacity_wide':primary['wide']}
    if ablate:
        alternatives.update(fixed_material=primary['fixed_material'],fixed_activation=primary['fixed_activation'])
    return dict(scene_shape=reference.shape,obs=obs,prior=prior,fit=primary['fit'],selected='geometry_proposal' if choose else 'fixed_Gamma',
                curve=primary['curve'], alternatives=alternatives, geometries=[old,proposed],
                geometry_diagnostics=dict(path,reference_edge_queries=dual,target_edge_queries=measured,
                        fixed_profile_risk=rv[0],proposal_profile_risk=rv[1],ridge_value=response,
                        section_shift=np.mean(abs(old.sample(stations)[0]-proposed.sample(stations)[0]))),
                budget={'fixed_Gamma':fixed['budget'],'geometry_proposal':moved['budget']},
                notes=primary['logs'],material_tracks=primary['material_tracks'],seconds=time.monotonic()-t)
