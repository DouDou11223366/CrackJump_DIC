"""Numerical kernel for reference-coordinate discontinuous DIC."""

import time
import numpy as np
from model import Curve
from correlation import revise_tracks
from discovery import from_history, motion_curve, pull_target, reference_curve, warped_guide
from evidence import local_profiles, structural_risk
from fitting import WIDTHS, collect, fit_models, history_fit

def proposal_score(fit,curve,anchors,h,w):
    yy = np.linspace(.06*h,.94*h,25)
    cc = curve.sample(yy)[0]
    return fit.risk_u+sum(weight*np.mean(np.minimum(abs(cc-g.sample(yy)[0])/(.035*w),2.))
                          for g,weight in anchors)

def local_curve_change(curve,alternative,shape):
    if alternative is None:
        return curve
    h,w = shape
    y = np.array(curve.ordinates)
    center = np.array(curve.centers)
    offset = alternative.sample(y)[0]-center
    allowed = np.clip(offset,-max(2.,.006*w),max(2.,.006*w))
    certainty = np.exp(-abs(offset)/max(12.,w*.027))
    return Curve(curve.ordinates,tuple(center+.80*certainty*allowed),curve.openings,'local_trace_geometry')

def solve(reference,targets,block=32,budget=100,real=False,steps=2,ablate=True,prepared=None):
    start = time.monotonic()
    if reference.ndim!=2 or min(reference.shape)<55 or not len(targets) or any(b.shape!=reference.shape for b in targets):
        raise ValueError('Supply one reference and at least one equally sized grayscale image')
    if not np.all(np.isfinite(reference)) or any(not np.all(np.isfinite(b)) for b in targets):
        raise ValueError('Grayscale inputs must contain finite values')
    obs = collect(reference,targets,block,budget,real,prepared)
    h,w = reference.shape
    seed = obs.stronger_seed
    history = from_history(dict(c=seed.c),reference.shape)
    refcurve,rs = reference_curve(reference,history,None)
    fusion,probe_strength = warped_guide(reference,targets,seed,history,obs.train_mask)
    guide = refcurve or fusion
    projected,pulled = pull_target(targets,seed,guide,obs.train_mask,guide is not history)
    if projected is None and refcurve is None and fusion is not history and probe_strength>=3.35:
        projected = fusion
    tracecurve = motion_curve(obs.tracks,history,reference.shape)
    options = [g for g in (history,refcurve,projected,tracecurve) if g is not None]
    anchors = []
    if refcurve is not None:
        anchors.append((refcurve,.28 if rs.reliable.mean()>.30 else .12))
    if projected is not None:
        support = np.mean([p['visible'].mean() for p in pulled]) if pulled else 0.
        anchors.append((projected,.21 if support>.42 else .08 if pulled else .045))
    bank = []
    for g in options:
        m = fit_models(obs,g,0.,obs.tracks,steps=0,optics=0)
        bank.append(dict(curve=g.to_dict(),trace_photo_risk=m.risk_u,rank=proposal_score(m,g,anchors,h,w)))
    best = int(np.argmin([v['rank'] for v in bank]))
    fixed = options[best]
    # A visible reference opening supplies paired source material boundaries.
    # A target-only center may refine those boundaries, but cannot erase them.
    if refcurve is not None and rs.reliable.mean()>.33 and fixed.gap==0:
        ri = options.index(refcurve)
        if bank[ri]['rank'] <= bank[best]['rank']+.13:
            fixed = refcurve

    trace = fit_models(obs,fixed,0.,obs.tracks,steps=0)
    base = fit_models(obs,fixed,0.,obs.tracks,steps=steps)
    update = [revise_tracks(reference,b,z,m) for b,z,m in zip(targets,obs.tracks,base.models)]
    updated = [q[0] for q in update]
    geom = local_curve_change(fixed,motion_curve(updated,fixed,reference.shape),reference.shape)
    geom_fit = fit_models(obs,geom,0.,obs.tracks,steps=steps)
    change = proposal_score(geom_fit,geom,anchors,h,w)<proposal_score(base,fixed,anchors,h,w)
    choice,hard = (geom,geom_fit) if change else (fixed,base)
    widths = {width:fit_models(obs,choice,width,obs.tracks,steps=steps) for width in WIDTHS}
    cm = min(widths,key=lambda z:widths[z].risk_u)
    narrow = min((z for z in WIDTHS if z<=.25),key=lambda z:widths[z].risk_u)
    active,states,notes = local_profiles(obs,choice,hard,widths[cm],widths[narrow],pulled)
    if change:
        update = [revise_tracks(reference,b,z,m) for b,z,m in zip(targets,obs.tracks,hard.models)]
    chosen_tracks = [q[0] for q in update]
    continuation = max(.25,cm)
    complete = fit_models(obs,choice,continuation,chosen_tracks,steps=steps,activation=active)
    local = fit_models(obs,choice,continuation,obs.tracks,steps=steps,activation=active)
    fits = dict(ordinary_fixed=base,trace_hard=trace,ordinary_geometry=geom_fit,global_split=hard,
                local_fixed_material=local,multi=complete,
                inherited_support=fit_models(obs,choice,cm,obs.inherited,steps=0),
                auto_trace=fit_models(obs,choice,cm,obs.tracks,steps=0))
    if ablate:
        fits['boundary_fixed'] = fit_models(obs,fixed,0.,updated,steps=steps)
        changed = chosen_tracks if change else [revise_tracks(reference,b,z,m)[0]
                      for b,z,m in zip(targets,obs.tracks,geom_fit.models)]
        fits['boundary_geometry'] = fit_models(obs,geom,0.,changed,steps=steps)
    if real and max(reference.shape)>=400:
        fits['historical_trace'] = history_fit(obs,False)
        fits['historical_photo'] = history_fit(obs,True)
    for width,obj in widths.items():
        fits[f'continuous_{width:.2f}'] = obj
    key = f'continuous_{cm:.2f}'
    choices = [key,'multi','local_fixed_material','trace_hard','global_split','auto_trace','inherited_support']
    choices.extend(k for k in ('historical_trace','historical_photo') if k in fits)
    selected = min(choices,key=lambda k:fits[k].risk_u)
    # Joint geometry is held common for the structural contest. Local and
    # global hypotheses must explain paired material and boundary observations.
    structural = [key,'multi','local_fixed_material','global_split']
    sr = {}
    for k in structural:
        risk,detail = structural_risk(obs,choice,fits[k],notes,states)
        sr[k] = dict(risk=risk,frames=detail)
    choice_j = min(structural,key=lambda k:sr[k]['risk']+.05*fits[k].risk_u)
    return dict(observations=obs,hypotheses=fits,choice_u=selected,choice_j=choice_j,
        structural_risk=sr,
        best_continuous=key,thin_continuous=f'continuous_{narrow:.2f}',theory_curve=choice,
        init_curve=fixed,geo_bank=bank,physical_states=states,profiles=notes,projected_valley_strength=probe_strength,
        raw_updates=[q[1] for q in update],updated_tracks=chosen_tracks,wall=time.monotonic()-start,
        pulled=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items()} for p in pulled])
