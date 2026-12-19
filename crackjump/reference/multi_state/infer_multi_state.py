"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import replace
from time import monotonic
import numpy as np
from graph_tracks import selected_tracks, transfer
from fitting import Fit
from forward_dic import huber
from graph_scale import graph_tracks_at
from infer_global import absorb, score_with_ops, shared_pixels
from infer_scale import DISTANCES, domain_rows, jumps, solve as scale_solve
from lip_scale import acquire, fit_joint, intervals_from_jets
from material_states import MODES, atlas
from chart_states import profiles

WIDTHS=(0.,.05,.10,.18,.25,4.5)

PRIOR={'scale_hard':'scale_width_0.00','scale_auto':'deployed','global_hard':'global_hard',
       'narrow':'global_narrow','global_auto':'global_auto','strong_visible':'strong_visible'}

def acquisition(obs,curve,models):
    data=[acquire(obs,i,m,curve) for i,m in enumerate(models)]
    return [v[0] for v in data],[v[1] for v in data]

def traces(parent,curve):
    o=parent['obs']
    if not parent.get('graph_result'):
        return o.tracks
    raw=graph_tracks_at(parent['g'],parent['graph_result'],o.train_mask.astype(float),curve)
    return [absorb(b,a,1.83 if not o.real else 1.3) for a,b in zip(raw,o.tracks)]

def intervals(obs,base,old,new):
    out=[]
    for previous,j,k in zip(base,old,new):
        unique={}
        for p in k:
            slot=(p.side,p.y)
            if slot not in unique or p.support>unique[slot].support:
                unique[slot]=p
        out.append(intervals_from_jets(j+list(unique.values()),previous,obs.reference.shape))
    return out

def fit_arm(obs,curve,initial,T,J,A,IV,width):
    models=[]; log=[]
    for m,t,p,j,a,iv in zip(initial,T,obs.tracks,J,A,IV):
        result,count=fit_joint(obs.reference.shape,curve,iv,width,m,t,p,j+a)
        models.append(result); log.append(count)
    return Fit(models,[],[],0.,[]),log

def native_queries(obs,g,curves):
    q=shared_pixels(obs,g,curves)
    y=np.linspace(6,obs.reference.shape[0]-7,106)
    result=[]
    for (train,_),flow in zip(q,g.flow):
        lines=[]
        for c in curves:
            for p in c.edges(y):
                pt=transfer(flow,p)[0]
                ix=np.argsort(pt[:,1])
                lines.append(np.interp(obs.select[:,1],pt[ix,1],pt[ix,0]))
        d=np.min(abs(np.asarray(lines)-obs.select[:,0]),axis=0)
        near=np.argsort(d,kind='stable')[:46]
        far=np.setdiff1d(np.arange(len(d)),near)[:96]
        result.append((train,(obs.select[np.r_[near,far]],np.arange(len(near)+len(far))<len(near))))
    return result

def held_material(obs,g,curve,hard):
    # Resample within the independent native validation blocks. The query set
    # is frozen in a single reference chart shared by all candidate families.
    return atlas(replace(obs,train_mask=obs.val_mask),g,curve,hard)

def held_discrepancy(field,validation,curve):
    depth=abs(validation.points[:,0]-curve.sample(validation.points[:,1])[0])
    depth-=.5*curve.sample(validation.points[:,1])[2]
    e=[]
    for m,J in zip(field.models,validation.jets['common_identity']):
        by_site={tuple(p):i for i,p in enumerate(validation.points)}
        p=np.array([j.anchor for j in J if depth[by_site[tuple(j.anchor)]]<3.])
        if not len(p):
            continue
        selected=[j for j in J if depth[by_site[tuple(j.anchor)]]<3.]
        q=np.array([j.estimate[0] for j in selected])
        w=np.array([j.support for j in selected])
        z=np.linalg.norm(m.displacement(p)-q,axis=1)
        e.append(float(np.average(huber(z/.56)[0],weights=w)))
    return float(np.mean(e)) if e else 0.

def infer(reference,targets,block=30,budget=82,real=False,parent=None,controls=False):
    start=monotonic()
    if parent is None:
        parent=scale_solve(reference,targets,block,budget,real,controls=False)
    obs,g=parent['obs'],parent['g']
    old={k:parent['alternatives'][v] for k,v in PRIOR.items() if v in parent['alternatives']}
    hard=old['scale_hard'].models
    curve=hard[0].geometry
    base=[m.interval for m in hard]
    A=atlas(obs,g,curve,hard)
    J=parent.get('station_jets')
    if J is None:
        J,_=acquisition(obs,curve,hard)
    T=traces(parent,curve)
    IV=intervals(obs,base,J,A.jets['common_identity'])
    initial,first_count=fit_arm(obs,curve,hard,T,J,A.jets['common_identity'],IV,0.)
    proposed,ledger=profiles(reference,targets,initial.models,curve,obs.train_mask.astype(float))
    C=proposed['all']
    B=atlas(obs,g,C,initial.models)
    K,cost=acquisition(obs,C,initial.models)
    U=traces(parent,C)
    IV2=intervals(obs,IV,K,B.jets['common_identity'])
    queries=native_queries(obs,g,[curve,C])
    held=selected_tracks(g,g.labels,obs.val_mask)
    fields={}
    logs={}
    def add(name,f,fit_log=None):
        fields[name],v=score_with_ops(f,obs,queries,held)
        logs[name]=dict(score=v)
        if fit_log is not None:
            logs[name]['fit']=fit_log
    for k,v in old.items():
        add(k,v)
    for w in WIDTHS:
        add(f'joint_{w:.2f}',*fit_arm(obs,C,initial.models,U,K,B.jets['common_identity'],IV2,w))
    eligible=tuple(fields)
    if controls:
        F=atlas(obs,g,curve,initial.models)
        J2,fixed_cost=acquisition(obs,curve,initial.models)
        III=intervals(obs,IV,J2,F.jets['common_identity'])
        for w in WIDTHS:
            add(f'fixed_{w:.2f}',*fit_arm(obs,curve,initial.models,T,J2,F.jets['common_identity'],III,w))
        for mode in MODES:
            add(mode,*fit_arm(obs,curve,hard,T,J,A.jets[mode],IV,0.))
        fields['fixed_budget']=min((fields[f'fixed_{w:.2f}'] for w in WIDTHS),key=lambda f:f.risk_u)
        S=proposed['single']
        Z=atlas(obs,g,S,initial.models)
        L,ls=acquisition(obs,S,initial.models)
        add('single_state',*fit_arm(obs,S,initial.models,traces(parent,S),L,Z.jets['key_state'],IV,0.))
        logs['fixed_budget']=dict(atlas=F.budget,old_patches=fixed_cost,scan=ledger)
        logs['single_state'].update(atlas=Z.budget,patches=ls,scan=ledger)
    fields['joint_best']=min((fields[f'joint_{w:.2f}'] for w in WIDTHS),key=lambda f:f.risk_u)
    validation=held_material(obs,g,curve,hard)
    plain={k:fields[k].risk_u for k in eligible}
    for k in eligible:
        logs[k]['near_material_risk']=held_discrepancy(fields[k],validation,curve)
    ranks={k:plain[k]+.21*logs[k]['near_material_risk'] for k in eligible}
    if controls:
        fields['global_rank_only']=fields[min(plain,key=plain.get)]
    selected=min(ranks,key=ranks.get)
    winner=fields[selected]
    fields['deployed']=winner
    y=np.linspace(13,reference.shape[0]-14,90 if real else 112)
    chart=winner.models[0].geometry
    def measures(f):
        return np.array([jumps(m,f.models[0].geometry,y) for m in f.models])
    estimate=measures(winner)
    widths=np.array([measures(fields[k]) for k in ('scale_hard','scale_auto','joint_0.00','joint_0.10','joint_0.25')])
    span=np.max(abs(widths-estimate),axis=0)+np.array([.12+.13/(d+.46) for d in DISTANCES])[None,:,None,None]
    elapsed=monotonic()-start
    overall=dict(initial=A.budget,moved=B.budget,scan=ledger,first_fit=first_count,new_patches=cost,
                 ranking=ranks,global_ranking=plain,held_atlas=validation.budget,arm_logs=logs,
                 input_frames=1+len(targets),seconds=elapsed)
    return dict(selected=selected,fit=winner,scene_shape=reference.shape,curve=chart,geometries=[curve,C],
                alternatives=fields,geometry_diagnostics=overall,budget=overall,seconds=elapsed,parent=parent,
                obs=obs,atlases={'fixed':A,'moved':B},activity=domain_rows(winner.models,chart,y),
                observability=dict(radii=list(DISTANCES),y=y.tolist(),estimate=estimate,raw_radius=span))
