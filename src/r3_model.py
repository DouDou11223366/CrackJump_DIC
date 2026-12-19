"""Observed-state conditioned response and reachable directed map-route mechanism.

No future truth imported. All features are recomputed from the current *simulated*
world (not replayed from observed or future trajectories). Training targets live in
r3_train.py only. R3 is an exploratory model, not a causal truth identification.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from s3s4_closedloop import VEHICLES, clamp, wrap
from r2_routes import route_candidates, route_heading, closest_s, along

STATE_FEATURES=('free_gap_times_desired_speed_error','closing_headway_brake',
                'curvature_signed_speed_response','yielding_speed_recovery')

def scene_features(s, agents, smap=None):
    """Signed, bounded control basis (m/s^2 when multiplied by gains).

    Separation and TTC are based exclusively on *current* simulated positions
    and velocity. Lead searching uses forward longitudinal projection and lateral
    displacements, so rear and crossing vehicles do not become a false leader.
    """
    if s.kind not in VEHICLES:return (0.,0.,0.,0.),{'front_gap_m':None,'closing_mps':0.,'route_yaw_gap':0.}
    ux,uy=math.cos(s.yaw),math.sin(s.yaw)
    front_gap=float('inf');closing=0.;lead_v=0.
    for aid,o in agents.items():
        if aid==s.aid or o.kind not in VEHICLES:continue
        dx=o.x-s.x;dy=o.y-s.y
        forward=dx*ux+dy*uy
        lateral=abs(-dx*uy+dy*ux)
        if forward<-.1 or lateral>.5*(s.width+o.width)+2.0:continue
        gap=forward-.5*(s.length+o.length)
        if gap<front_gap:
            front_gap=gap;lead_v=o.v*math.cos(wrap(o.yaw-s.yaw))
            closing=max(0.,s.v-lead_v)
    # Keep a physically meaningful positive desired-speed response when space is
    # available; gate it down continuously in congested conditions.
    gap_gate=1. if not math.isfinite(front_gap) else clamp((front_gap-2.)/(7.+max(0.,s.v)*1.1),0.,1.)
    des_err=clamp(s.v_des-s.v,-4.,4.)
    f_free=gap_gate*des_err
    f_brake=-min(4.,closing)* (0. if not math.isfinite(front_gap) else clamp((15.+s.v*.8-front_gap)/15.,0.,1.))
    # Slower recovery is allowed when a vehicle yields; no hard 'always accelerate'.
    yielding=(1.-gap_gate)*clamp(des_err,0.,2.)*clamp((front_gap if math.isfinite(front_gap) else 30.)/12.,0.,1.)
    aligned=smap.aligned_heading(s.x,s.y,s.yaw) if smap is not None else None
    turn_err=0. if aligned is None else clamp(wrap(aligned-s.yaw),-1.,1.)
    f_turn=-clamp(abs(turn_err)*s.v/8.,0.,2.)
    return (f_free,f_brake,f_turn,yielding),{'front_gap_m':front_gap if math.isfinite(front_gap) else None,'closing_mps':closing,'route_yaw_gap':turn_err,'gap_gate':gap_gate}

def conditional_control(s,agents,smap,weights):
    feats,details=scene_features(s,agents,smap)
    if len(weights)!=4:raise ValueError('STATE_COEFFICIENT_DIMENSION')
    delta=sum(float(w)*x for w,x in zip(weights,feats))
    return clamp(delta,-1.5,1.5),details

@dataclass(frozen=True)
class ReachableRoute:
    route: object
    split_distance_m:float
    split_eta_s:float
    divergence_at_6s_m:float
    available_by_horizon:bool
    reference_heading_at_split_rad:float


def route_reachability(obs,smap,horizon=6.,min_sep_m=2.,max_routes=3):
    """Retain actual directed map alternatives reachable under observed speed.

    A geometrically valid but temporally unreachable fork is *not* counted as
    informative multimodality. A zero-speed AV is never forced to branch.
    """
    routes,diag=route_candidates(obs,smap,max_routes=max_routes,min_divergence_m=1.5,lookahead=65.,dedup_at_m=(15.,25.,35.,45.,55.))
    av=next((x for x in obs.agents if x.aid=='AV'),None)
    if av is None or av.kind not in VEHICLES or not routes:
        return routes,{**diag,'reachable_multi':False,'reachable_count':len(routes),'split_eta_s':None}
    if len(routes)<2:
        return routes,{**diag,'reachable_multi':False,'reachable_count':len(routes),'split_eta_s':None}
    # Search earliest geometry divergence on common cumulative arclength; avoid
    # artificially counting alternative lane names as kinematically distinct.
    split=None
    for d in [2.+.5*k for k in range(120)]:
        if max(math.dist(along(a.points,d),along(b.points,d)) for a in routes for b in routes)>min_sep_m:
            split=d;break
    if split is None:
        return routes[:1],{**diag,'reachable_multi':False,'reachable_count':1,'split_eta_s':None,
                          'unreachable_reason':'NO_GEOMETRIC_DIVERGENCE'}
    # Nominal future reach does not use GT. Include bounded observed acceleration
    # for a conservative available-path criterion.
    dist_reach=max(0.,av.v*horizon+0.5*clamp(av.a_obs,-2.,1.)*horizon*horizon)
    time_est=split/max(av.v,1.)
    # Check each branch lane heading plausibility. A candidate requiring abrupt
    # >~1.3 rad heading change near the AV is not accepted merely for K coverage.
    valid=[]
    for r in routes:
        now=route_heading(r,av.x,av.y,max(1.,av.v),lookahead_min=3.)
        yaw_error=abs(wrap(now-av.yaw))
        if yaw_error>1.2:continue
        valid.append(r)
    reachable=dist_reach>=split+1.0 and time_est<=horizon and av.v>=1.5 and len(valid)>=2
    if not reachable:
        return valid[:1] if valid else [],{**diag,'reachable_multi':False,'reachable_count':int(bool(valid)),
            'split_eta_s':round(time_est,3),'split_distance_m':split,
            'nominal_reach_m':dist_reach,'unreachable_reason':'FORK_BEYOND_OBSERVED_KINEMATIC_REACH_OR_ILLEGAL_YAW'}
    return valid[:max_routes],{**diag,'reachable_multi':True,'reachable_count':min(max_routes,len(valid)),
        'split_eta_s':round(time_est,3),'split_distance_m':split,'nominal_reach_m':dist_reach,
        'branch_distance_at_reach_m':max(math.dist(along(a.points,min(dist_reach,65.)),along(b.points,min(dist_reach,65.))) for a in valid for b in valid)}


def route_yaw_correction(s,route,gain=.7,lookahead_s=.7):
    """Continuous reference-curve following, not a one-time label or symmetry average.

    Heading feedforward is estimated from the arclength tangent, plus a tracking
    feedback. The 6s state transition itself is still the existing kinematic
    integrator with hard yaw/lateral acceleration rate caps.
    """
    if route is None or s.kind not in VEHICLES:return 0.
    d,arc=closest_s(route.points,s.x,s.y)
    la=clamp(max(2.,s.v*lookahead_s),2.,13.)
    x1,y1=along(route.points,arc+la)
    x0,y0=along(route.points,arc+max(0.,la-2.))
    tx,ty=x1-s.x,y1-s.y
    heading=math.atan2(ty,tx) if math.hypot(tx,ty)>.2 else route_heading(route,s.x,s.y,s.v)
    h0=route_heading(route,s.x,s.y,max(1.,s.v),lookahead_min=max(2.,la*.6))
    curvature_proxy=clamp(wrap(heading-h0)/max(1.,la*.4),-.15,.15)
    feedforward=clamp(s.v*curvature_proxy,-.35,.35)
    feedback=clamp(wrap(heading-s.yaw)/max(.6,lookahead_s),-.55,.55)
    # Keep correction below combined yaw-rate hard constraints; do not teleport.
    return clamp(gain*(feedback+.35*feedforward),-.45,.45)
