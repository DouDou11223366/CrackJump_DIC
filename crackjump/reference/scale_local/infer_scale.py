"""Numerical kernel for reference-coordinate discontinuous DIC."""

from time import monotonic
import numpy as np
from graph_tracks import optimize, selected_tracks
from infer_global import absorb, score_with_ops, shared_pixels, solve as global_solve
from fitting import Fit
from forward_dic import radiometry, sample
from joint_optics import JointOptics
from joint_motion import Curve
from graph_scale import graph_tracks_at, material_graph
from lip_scale import acquire, axes, fit_joint, intervals_from_jets

DISTANCES=(0.,.15,.35,.7,1.4,2.8,4.,8.)

ACTIVATION_THRESHOLD=np.array([.35,.43])

CANDIDATE_WIDTHS=(0.,.05,.10,.18,.25,4.5)

BASE_NAMES={'global_hard':'full_chart_width_0.00','global_narrow':'full_chart_continuous',
            'global_auto':'deployed','prior_identity':'identity','strong_visible':'previous_visible'}

def jumps(model,curve,y,distances=DISTANCES):
    n,t=axes(curve,y)
    l,r=curve.edges(y)
    J=[]
    for d in distances:
        if d==0.:
            j=model.displacement(r,1)-model.displacement(l,-1)
        else:
            j=model.displacement(r+d*n)-model.displacement(l-d*n)
        J.append(np.c_[np.sum(n*j,axis=1),np.sum(t*j,axis=1)])
    return np.asarray(J)

def activity_strength(model,curve,y):
    q=jumps(model,curve,y,(2.,8.))
    return abs(q[0]-.25*q[1])

def activity_smoothing(curve):
    return max(1.,(curve.ordinates[-1]-curve.ordinates[0])/190.)

def domain_rows(models,curve,y):
    from scipy.ndimage import gaussian_filter1d
    answer=[]
    for m in models:
        signal=gaussian_filter1d(activity_strength(m,curve,y),activity_smoothing(curve),axis=0)
        bounds={}
        for k,name in enumerate(('normal','tangent')):
            yes=signal[:,k]>=ACTIVATION_THRESHOLD[k]
            flip=np.flatnonzero(np.diff(np.r_[False,yes,False]))
            lengths=[]
            for a,b in flip.reshape(-1,2):
                if b-a>=3:
                    lengths.append([float(y[a]),float(y[b-1])])
            bounds[name]=lengths
        if m.width==0:
            category='conditional_split'
        elif m.continuous_width<=.25:
            category='narrow_continuous'
        else:
            category='continuous'
        answer.append(dict(y=y.tolist(),amplitude=signal.tolist(),intervals=bounds,
                           kinematic_family=category,reference_gap=float(curve.gap),
                           independent_opening_or_slip_confirmation=None))
    return answer

def normal_step(curve,step):
    y=np.array(curve.ordinates)
    _,s,_,_=curve.sample(y)
    v=np.asarray(curve.centers)+step*np.sqrt(1+s*s)
    return Curve(tuple(y),tuple(v),curve.openings,curve.source+'_scale_profile')

def candidate_fit(obs,curve,ints,hard,tracks,jets,queries,hold,width):
    models=[]
    cf=[]
    audit=[]
    for frame,(iv,m,mat,js,((xy,near),_)) in enumerate(zip(ints,hard.models,tracks,jets,queries)):
        f,note=fit_joint(obs.reference.shape,curve,iv,width,m,mat,obs.tracks[frame],js)
        ph=JointOptics(xy,obs.texture,near,order=3,partition=False)
        P,_=ph.design(f)
        coef=radiometry(P,sample(obs.targets[frame],xy))
        cf.append(coef)
        models.append(f)
        audit.append(dict(fit=note,operator=ph.counts()))
    base=Fit(models,cf,[],0.,[])
    rank,counts=score_with_ops(base,obs,queries,hold)
    return rank,dict(fit=audit,held=counts)

def prior_choices(parent):
    library=parent['alternatives']
    items={key:library[k] for key,k in BASE_NAMES.items() if k in library}
    items['global_auto']=parent['fit']
    narrow=[library[f'full_chart_width_{w:.2f}'] for w in (.05,.10,.18,.25)]
    items['global_narrow']=min(narrow,key=lambda f:f.risk_u)
    for w in CANDIDATE_WIDTHS:
        key=f'full_chart_width_{w:.2f}'
        if key in library:
            items[f'prior_width_{w:.2f}']=library[key]
    return items

def solve(reference,targets,block=32,budget=100,real=False,parent=None,controls=True):
    tick=monotonic()
    if parent is None:
        parent=global_solve(reference,targets,block,budget,real,controls=False)
    obs=parent['obs']
    inherited=prior_choices(parent)
    hard=inherited['global_hard']
    curve=hard.models[0].geometry
    intervals=[m.interval for m in hard.models]
    g=parent['graph']
    measured=material_graph(g,reference,targets,curve,intervals,local=True)
    axis=material_graph(g,reference,targets,curve,intervals,local=False) if controls else None
    z1,_=optimize(g,curve,intervals)
    graph_tracks=graph_tracks_at(g,measured,obs.train_mask.astype(float),curve)
    old_tracks=selected_tracks(g,z1,obs.train_mask,curve)
    held=selected_tracks(g,g.labels,obs.val_mask)
    alternate=list(zip(graph_tracks,obs.tracks))
    traces=[absorb(b,a,1.83 if not real else 1.30) for a,b in alternate]
    raw=[absorb(b,a,1.83 if not real else 1.30) for a,b in zip(old_tracks,obs.tracks)]
    train_lips=parent.get('acquisition')
    old_curve=parent.get('geometry_diagnostics',{}).get('conditional_geometry')
    if train_lips and old_curve==curve.to_dict():
        traces=[absorb(t,j.train,.58) if j is not None else t for t,j in zip(traces,train_lips)]
        raw=[absorb(t,j.train,.58) if j is not None else t for t,j in zip(raw,train_lips)]
    queries=shared_pixels(obs,g,[curve,inherited['global_auto'].models[0].geometry])
    jets=[]
    coarse=[]
    acquisition=[]
    matched=[]
    for i,m in enumerate(hard.models):
        p,k=acquire(obs,i,m,curve)
        jets.append(p)
        acquisition.append(k)
        if controls:
            p,k=acquire(obs,i,m,curve,axis_only=True)
            coarse.append(p)
            matched.append(k)
    ints=[intervals_from_jets(j,b,reference.shape) for j,b in zip(jets,intervals)]
    fields=dict(inherited)
    fit_log={}
    geometry_variants={}
    for w in CANDIDATE_WIDTHS:
        k=f'scale_width_{w:.2f}'
        fields[k],fit_log[k]=candidate_fit(obs,curve,ints,hard,traces,jets,queries,held,w)
    # All new hypotheses share geometry, track support, optical query budget
    # and coefficient capacity. The two nominal geometry profiles are actual
    # conditional refits and contribute uncertainty only.
    new={k:v for k,v in fields.items() if k.startswith('scale_width')}
    best=min(new,key=lambda k:new[k].risk_u)
    width=float(best.split('_')[-1])
    fields['new_conditional']=fields[best]
    validated={}
    for name,f in inherited.items():
        if name in BASE_NAMES:
            validated[name],fit_log['verified_'+name]=score_with_ops(f,obs,queries,held)
    if controls:
        fields['without_jets'],fit_log['without_jets']=candidate_fit(
            obs,curve,ints,hard,traces,[[] for _ in obs.targets],queries,held,width)
    # The same material-identity perturbation is used at calibration and deployment.
    fields['old_graph_jets'],fit_log['old_graph_jets']=candidate_fit(
        obs,curve,ints,hard,raw,jets,queries,held,width)
    if controls:
        fields['equal_budget_offset_only'],fit_log['equal_budget_offset_only']=candidate_fit(
            obs,curve,ints,hard,traces,coarse,queries,held,width)
        axis_track=graph_tracks_at(g,axis,obs.train_mask.astype(float),curve)
        comp=[absorb(b,a,1.83 if not real else 1.30) for a,b in zip(axis_track,obs.tracks)]
        if train_lips and old_curve==curve.to_dict():
            comp=[absorb(t,j.train,.58) if j is not None else t for t,j in zip(comp,train_lips)]
        fields['equal_budget_affine_graph'],fit_log['equal_budget_affine_graph']=candidate_fit(
            obs,curve,ints,hard,comp,jets,queries,held,width)
        fields['fixed_activity'],fit_log['fixed_activity']=candidate_fit(
            obs,curve,intervals,hard,traces,jets,queries,held,width)
    for shift in (-.40,.40):
        gc=normal_step(curve,shift)
        f,ledger=candidate_fit(obs,gc,ints,hard,traces,jets,queries,held,width)
        geometry_variants[f'{shift:+.2f}']=(gc,f)
        fit_log['profile_'+str(shift)]=ledger
    ranks={**{k:v.risk_u for k,v in validated.items()},**{k:v.risk_u for k,v in new.items()}}
    chosen=min(ranks,key=ranks.get)
    winner=new[chosen] if chosen in new else inherited[chosen]
    # Use the same raw-image radiometric coefficients used by the common
    # held-out scoring operator for inherited and new hypotheses.
    if chosen not in new:
        winner=validated[chosen]
    fields['deployed']=winner
    ym=np.linspace(13,reference.shape[0]-14,112 if not real else 90)
    main=np.array([jumps(m,curve,ym) for m in winner.models])
    parts=[main]
    for f in (fields['scale_width_0.00'],fields['scale_width_0.10'],fields['old_graph_jets']):
        parts.append(np.array([jumps(m,curve,ym) for m in f.models]))
    for chart,f in geometry_variants.values():
        parts.append(np.array([jumps(m,chart,ym) for m in f.models]))
        parts.append(np.array([jumps(m,chart,ym) for m in winner.models]))
    B=np.max(abs(np.array(parts)-main[None]),axis=0)
    floor=np.array([.20+.18/(d+.55) for d in DISTANCES])[None,:,None,None]
    B+=floor
    diag=dict(chosen=chosen,rank=ranks,reference_curve=curve.to_dict(),
              best_new=best,discovery=parent.get('geometry_diagnostics',{}),
              graph=measured.counts,affine_graph=(axis.counts if axis is not None else None),
              jet_measurements=acquisition,matched_offset_measurements=matched,
              fit=fit_log,profile_curves={k:c.to_dict() for k,(c,f) in geometry_variants.items()})
    return dict(scene_shape=reference.shape,obs=obs,fit=winner,selected=chosen,alternatives=fields,
                geometry_diagnostics=diag,geometries=parent['geometries'],curve=winner.models[0].geometry,
                budget=dict(jet_measurements=acquisition,graph=measured.counts,
                            total_seconds=monotonic()-tick),
                seconds=monotonic()-tick,z_conditioned=z1,g=g,graph_result=measured,axis_result=axis,
                station_jets=jets,kinematic_curve=curve,activity=domain_rows(winner.models,curve,ym),
                observability=dict(y=ym.tolist(),radii=list(DISTANCES),estimate=main,raw_radius=B),
                profile_fields=geometry_variants)
