"""Numerical kernel for reference-coordinate discontinuous DIC."""

import time
from unittest.mock import patch
import numpy as np
from motion import NARROW, SPLIT, Structure, StructuredFamily, WIDE
import infer_multi as previous_method
from infer_multi import local_curve_change
from model import Curve, OpticalIntegral
from profiles import emission, states_over_time
from forward_dic import radiometry, refine, sample
from fitting import Fit, fit_models, frame_risk, track_risk
from correlation import revise_tracks
from discovery import motion_curve

def anchored_fit(model, trace, y, hard, support):
    """Prefer the already supported conditional jump on active material."""
    model.fit(trace)
    active = np.asarray(model.structure.states[1:-1])==SPLIT
    if not active.any():
        return
    l,r = model.geometry.edges(y[active])
    B = model.basis(r,1)-model.basis(l,-1)
    target = hard.displacement(r,1)-hard.displacement(l,-1)
    x = model.basis(trace.reference)
    d = trace.target-trace.reference
    q = np.asarray(support)[active]
    q = np.clip(q,.22,1.)
    weight = .38*max(1.,trace.quality.sum())/max(1,len(q))*q
    pen = model.penalty*max(12.,len(x))
    start = model.parameters.copy()
    for _ in range(4):
        e = np.linalg.norm(x@model.parameters-d,axis=1)
        w = trace.quality/np.maximum(1.,e/.56)
        model.parameters = np.linalg.solve(
            x.T@(w[:,None]*x)+B.T@(weight[:,None]*B)+pen,
            x.T@(w[:,None]*d)+B.T@(weight[:,None]*target)+pen@start)

def globalization(model, data):
    clearance = model.enforce_order(data)
    if not clearance['order_pass']:
        return False,clearance
    determinant = model.legality()
    return determinant>.075,dict(clearance,det_min=determinant)

def preferred_refit(obs,curve,y,states,width,broad,hard,profs,traces,steps=1):
    modes, coefs, logs, risks = [],[],[],[]
    photo = OpticalIntegral(obs.train[:480],obs.texture,nodes=3)
    pv = OpticalIntegral(obs.select[:420],obs.texture,nodes=3)
    for i,(image,data,check) in enumerate(zip(obs.targets,traces,obs.validation)):
        q = states[i]
        model = StructuredFamily(obs.reference.shape,curve,
            Structure(tuple([0.,*y,obs.reference.shape[0]-1.]),tuple([q[0],*q,q[-1]])),width,broad)
        support = np.maximum(profs[i]['opening_support'],profs[i]['probe_support'])
        anchored_fit(model,data,y,hard.models[i],support)
        unprojected = model.parameters.copy()
        # Repair crossing without reducing tangential signal whenever possible.
        feasible,geometry = globalization(model,data)
        scale = 1.
        if not feasible:
            model.parameters = unprojected.copy()
            scale = model.make_legal()
            feasible,geometry = globalization(model,data)
        if not feasible:
            start = 16 if model.q4 else 6
            model.parameters[:start] = model.initial_shift() if model.q4 else 0.
            if not model.q4:
                model.parameters[0] = unprojected[0]
            model.parameters[start:] = 0.
            feasible,geometry = globalization(model,data)
        if not feasible:
            raise ValueError('Structured fallback failed motion legality')
        train = sample(image,photo.xy)
        c0 = radiometry(photo.design(model)[0],train)
        start_policy = 'conditioned_material'
        if np.mean(q==SPLIT)>=.67:
            # The full-split estimate is an admissible start on exactly the
            # same chart. Test its transfer through the chosen support.
            carried = StructuredFamily(model.shape,curve,model.structure,width,broad,hard.models[i].parameters)
            keep_carried,g0 = globalization(carried,data)
            if keep_carried:
                c_carried = radiometry(photo.design(carried)[0],train)
                _,v0 = frame_risk(carried,check,pv,image,c_carried,obs.real)
                _,v1 = frame_risk(model,check,pv,image,c0,obs.real)
                t0,t1=v0['trace'],v1['trace']
                if v0['risk']<=v1['risk']+.017 and (t0 is None or t0<=t1+.025):
                    model,geometry,c0 = carried,g0,c_carried
                    scale=1.
                    start_policy = 'transferred_conditional_split' 
        # Check material on a distinct spatial partition before choosing whether
        # to keep a photometric update. The structural chart and q stay fixed.
        _, r0 = frame_risk(model,check,pv,image,c0,obs.real)
        before = model.parameters.copy()
        update = None
        c1,r1 = c0,r0
        accept = False
        if steps:
            update = refine(model,data,photo,train,steps,.83 if obs.real else .63)
            good,g1 = globalization(model,data)
            if good:
                c1 = radiometry(photo.design(model)[0],train)
                _,r1 = frame_risk(model,check,pv,image,c1,obs.real)
                tc, t1 = r0['trace'],r1['trace']
                pass_track = tc is None or t1<=tc+(.014 if obs.real else .028)
                preserve = np.zeros(len(y))
                if (q==SPLIT).any():
                    jump = model.mapped_boundary(y)[2]
                    l,r = curve.edges(y)
                    preserve = np.linalg.norm((model.basis(r,1)-model.basis(l,-1))@before-jump,axis=1)
                accept = pass_track and r1['risk']<r0['risk'] and np.max(preserve)<.31
                if accept:
                    geometry=g1
        if not accept:
            c1,r1 = c0,r0
            model.parameters = before
        coefs.append(c1)
        modes.append(model)
        risks.append(r1)
        change = np.linalg.norm(model.parameters-unprojected)
        logs.append(dict(update_accepted=bool(accept),initialization=start_policy,trace_before=r0,after=r1,
                         original_refit_log=update,repair_scale=scale,
                         net_parameter_adjustment=float(change), **geometry))
    return Fit(modes,coefs,logs,float(np.mean([row['risk'] for row in risks])),risks)

def model_edge_error(model,y,records):
    if not records:
        return None
    l,r = model.geometry.edges(y)
    p,q = model.map(l,-1),model.map(r,1)
    if np.any(np.diff(p[:,1])<=0) or np.any(np.diff(q[:,1])<=0):
        return 6.
    rows = []
    for rec in records:
        yy = np.asarray(rec['target_y'])
        x = np.asarray(rec['target_x'])
        gap = np.asarray(rec['target_gap'])
        ok = (yy>=max(p[0,1],q[0,1]))&(yy<=min(p[-1,1],q[-1,1]))
        if not ok.any():
            rows.append(6.)
            continue
        l0 = np.interp(yy[ok],p[:,1],p[:,0])
        r0 = np.interp(yy[ok],q[:,1],q[:,0])
        midpoint = .5*(r0+l0)
        error = abs(midpoint-x[ok])+.32*abs((r0-l0)-gap[ok])
        rows.append(float(np.mean(np.minimum(error,9.))))
    return float(np.mean(rows))

def assess(fit,obs,records):
    h,w = obs.reference.shape
    y = np.linspace(0,h-1,193)
    rows = []
    for i,(m,checks,sub) in enumerate(zip(fit.models,obs.validation,fit.frame_risk)):
        edge = model_edge_error(m,y,[r for r in records if r['frame']==i])
        tr = track_risk(m,checks)
        error = (tr or 0.)/.78 + .25*sub['image'] + .10*min(6.,edge or 0.)
        rows.append(dict(value=float(error), edge=edge, trace=tr, image=sub['image']))
    return float(np.mean([x['value'] for x in rows])),rows

def compare_geometry(current,prior,obs):
    h,w = obs.reference.shape
    y = np.linspace(8,h-9,27)
    z = current.sample(y)[0]
    candidates = sorted(prior['geo_bank'],key=lambda q:q['rank'])
    best_rank = candidates[0]['rank']
    for item in candidates:
        curve = Curve(**item['curve'])
        distance = float(np.mean(abs(curve.sample(y)[0]-z)))
        # Retain one distinct geometry already in the inherited bank.
        if distance>1.35 and distance<max(10.,.035*w) and item['rank']<=best_rank+.26:
            if current.gap>.9 and curve.gap<.7:
                continue
            return curve
    return None

def continuity_guard(obs,curve,states,continuous,y):
    key_width = continuous.models[0].continuous_width
    mode = NARROW if key_width<=.25 else WIDE
    profile = Structure(tuple([0.,*y,obs.reference.shape[0]-1.]),tuple([mode]*(len(y)+2)))
    models,logs=[],[]
    for m,tr in zip(continuous.models,obs.tracks):
        cm = StructuredFamily(m.shape,curve,profile,key_width,max(key_width,1.6),m.parameters)
        if mode==WIDE:
            cm.broad=key_width
        good,log=globalization(cm,tr)
        if not good:
            return None
        models.append(cm)
        logs.append(dict(initialization='retained_continuity_profile',**log))
    return Fit(models,continuous.radiometry,logs,continuous.risk_u,continuous.frame_risk),np.full_like(states,mode)

def retained_real_split(obs,curve,y,hard):
    """A material-supported conditional field under real image mismatch."""
    nodes=tuple([0.,*y,obs.reference.shape[0]-1.])
    structure=Structure(nodes,(SPLIT,)*len(nodes))
    train=OpticalIntegral(obs.train[:480],obs.texture,nodes=3)
    validation=OpticalIntegral(obs.select[:420],obs.texture,nodes=3)
    models,rads,logs,rows=[],[],[],[]
    for m,b,data,check in zip(hard.models,obs.targets,obs.tracks,obs.validation):
        model=StructuredFamily(m.shape,curve,structure,.25,4.5,m.parameters)
        good,log=globalization(model,data)
        if not good:
            return None
        c=radiometry(train.design(model)[0],sample(b,train.xy))
        _,row=frame_risk(model,check,validation,b,c,True)
        models.append(model)
        rads.append(c)
        logs.append(log)
        rows.append(row)
    return Fit(models,rads,logs,float(np.mean([q['risk'] for q in rows])),rows)

def solve(reference,targets,block=32,budget=100,real=False,steps=2,ablate=False,
          prior=None,partitioned=True,use_target=True):
    start = time.monotonic()
    if prior is None:
        disable = [patch.object(previous_method,'pull_target',return_value=(None,[])),
                   patch.object(previous_method,'warped_guide',side_effect=lambda a,b,s,h,m:(h,0.))]
        if use_target:
            prior = previous_method.solve(reference,targets,block,budget,real,steps,ablate=ablate)
        else:
            with disable[0],disable[1]:
                prior = previous_method.solve(reference,targets,block,budget,real,steps,ablate=ablate)
    obs = prior['observations']
    curve = prior['theory_curve']
    hyp = prior['hypotheses']
    hard = hyp['global_split']
    wide_key = min([key for key in hyp if key.startswith('continuous_') and float(key.split('_')[-1])>=1.6],
                   key=lambda key:hyp[key].risk_u)
    narrow_key = prior['thin_continuous']
    wd,nd = float(wide_key.split('_')[-1]),float(narrow_key.split('_')[-1])
    wide,narrow = hyp[wide_key],hyp[narrow_key]
    y,unary,notes,cache,single = emission(obs,curve,hard,wide,narrow,prior,obs.tracks,partitioned)
    coupling = .26
    track = prior['updated_tracks']
    result = {}
    if ablate:
        result['spatial_only'] = preferred_refit(obs,curve,y,states_over_time(single,0.),nd,wd,hard,notes,obs.tracks)
        result['fixed_material'] = preferred_refit(obs,curve,y,states_over_time(unary,coupling),nd,wd,hard,notes,obs.tracks)
    _,unary,notes,_,_ = emission(obs,curve,hard,wide,narrow,prior,track,partitioned,cache)
    states = states_over_time(unary,coupling)
    current = preferred_refit(obs,curve,y,states,nd,wd,hard,notes,track)
    result['boundary_material'] = current
    keep = 'boundary_material'
    fixed_q,fixed_notes,fixed_y = states,notes,y
    risk,rows = assess(current,obs,prior['pulled'])
    geometry = [dict(curve=curve.to_dict(),risk=risk,heldout=rows)]
    alt = compare_geometry(curve,prior,obs)
    trace_alt = motion_curve(track,curve,reference.shape)
    if alt is None and trace_alt is not None:
        alternative = local_curve_change(curve,trace_alt,reference.shape)
        if np.mean(abs(alternative.sample(y)[0]-curve.sample(y)[0]))>.34:
            alt = alternative
    if alt is not None:
        other_h = fit_models(obs,alt,0.,obs.tracks,steps=steps)
        other_w = fit_models(obs,alt,wd,obs.tracks,steps=steps)
        other_n = fit_models(obs,alt,nd,obs.tracks,steps=steps)
        # Compare with the same additional refit budget on the fixed geometry.
        # The inherited three fixed-chart fits are the same optimizer calls
        # (same tracks, widths, initialization and steps), so reuse them.
        result['fixed_geometry_equal_budget'] = current
        fixed_risk = risk
        geometry[0].update(equal_budget_risk=fixed_risk, equal_budget_heldout=rows,
                           continuous_wide_and_narrow_risk=[wide.risk_u,narrow.risk_u])
        alt_tracks = [revise_tracks(reference,b,z,m)[0] for b,z,m in zip(targets,obs.tracks,other_h.models)]
        ya,ua,na,_,_ = emission(obs,alt,other_h,other_w,other_n,prior,alt_tracks,partitioned)
        qa = states_over_time(ua,coupling)
        fa = preferred_refit(obs,alt,ya,qa,nd,wd,other_h,na,alt_tracks)
        result['geometry_refit'] = fa
        cv,rc = assess(fa,obs,prior['pulled'])
        geometry.append(dict(curve=alt.to_dict(),risk=cv,heldout=rc))
        if cv+(.055 if obs.real else .052)<fixed_risk:
            keep = 'geometry_refit'
            curve,y,states,notes = alt,ya,qa,na
    main = result[keep]
    # Keep an already fitted, equal-capacity continuity alternative when
    # the local structure offers little affirmative split evidence and
    # materially degrades prediction on the shared validation partition.
    open_mass = np.mean([np.mean(np.asarray(note['opening_support'])>.78) for note in notes])
    if np.mean(states==SPLIT)<.16 and open_mass<.08:
        candidate=hyp[prior['best_continuous']]
        cc=continuity_guard(obs,prior['theory_curve'],fixed_q,candidate,fixed_y)
        if cc is not None:
            continuous_fit,continuous_states=cc
            result['retained_continuity']=continuous_fit
            cg,rg=assess(continuous_fit,obs,prior['pulled'])
            cv,_=assess(main,obs,prior['pulled'])
            if cg+(.025 if obs.real else .07)<cv:
                keep='retained_continuity'
                main=continuous_fit
                curve,y,states,notes=prior['theory_curve'],fixed_y,continuous_states,fixed_notes
    if obs.real and keep!='geometry_refit':
        full=retained_real_split(obs,curve,y,hard)
        if full is not None:
            result['retained_real_split']=full
            current_trace=np.mean([v['trace'] if v['trace'] is not None else 0. for v in main.frame_risk])
            split_trace=np.mean([v['trace'] if v['trace'] is not None else 0. for v in full.frame_risk])
            cc,rr=assess(main,obs,prior['pulled'])
            ss,sr=assess(full,obs,prior['pulled'])
            split_ok=all(a['edge'] is None or b['edge'] is None or b['edge']<=a['edge']+.45
                         for a,b in zip(rr,sr))
            if split_trace+.035<current_trace and ss+.035<cc and split_ok:
                keep='retained_real_split'
                main=full
                states=np.full_like(states,SPLIT)
    # Physical declarations have a different meaning from conditional fields.
    labels, ends = [],[]
    for q,note,m in zip(states,notes,main.models):
        opens = np.asarray(note['opening_support'])
        normal = np.asarray(note['normal'])
        tangent = np.asarray(note['tangent'])
        certainty = np.asarray(note['optical_split_margin'])
        count = np.asarray(note['heldout_pixels'])
        declare = np.full(len(q),'unresolved',dtype='<U28')
        declare[(q==NARROW)&(count>=6)]='narrow_continuous_explanation'
        declare[(q<SPLIT)&(q!=NARROW)&(count>=6)]='continuous_explanation'
        declare[q==SPLIT]='conditional_slip'
        declare[(q==SPLIT)&(certainty>.10)&(count>=6)]='resolved_split_evidence'
        g = (q==SPLIT)&((opens>.90)&(normal>.35)|(curve.sample(y)[2]>.85))
        declare[g]='opening_evidence'
        declare[g&(abs(tangent)>.65)]='mixed_opening_evidence'
        labels.append(declare.tolist())
        switches = np.flatnonzero(np.diff(q==SPLIT))
        left = float(y[0]) if q[0]==SPLIT else None
        intervals=[]
        for k in switches:
            location=float(.5*(y[k]+y[k+1]))
            if q[k+1]==SPLIT:
                left=location
            else:
                intervals.append(dict(start_y=left,end_y=location,start_censored=left==y[0],end_censored=False))
        if q[-1]==SPLIT:
            intervals.append(dict(start_y=left,end_y=float(y[-1]),start_censored=left==y[0],end_censored=True))
        ends.append(intervals)
    return dict(observations=obs, previous=prior, hypotheses=result, main=keep,
                curve=curve, y=y, states=states, evidence=notes, physical_labels=labels,
                active_intervals=ends, geometry_candidates=geometry, target_projection_enabled=use_target,
                seconds=time.monotonic()-start)
