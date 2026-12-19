"""S6/S7 model-internal light planner comparisons; no future GT.

V1 is imported unmodified from s6_planner. V2 corrects the direction of the
progress penalty: it penalizes *insufficient* travel relative to an observed-
state-conditioned feasible reference, not higher speed. MPC uses a bounded
2-stage action sequence; only the first action is executed before replanning.
These are proxies, not validated autonomous-driving planners.
"""
from dataclasses import dataclass
import math
from s3s4_closedloop import VEHICLES, clamp, wrap
from s6_planner import ProxyPlanner, _constant_peer
from s5s6_event_risk import pair_at, local_road_margin

VERSION='S7_PLANNER_PROXY_V2'

@dataclass(frozen=True)
class ProgressPlanner:
    name:str='S7_PROGRESS_CORRECTED'
    horizon_s:float=1.2
    risk_weight:float=14.
    road_weight:float=4.
    progress_weight:float=1.0
    tracking_weight:float=.30
    smooth_weight:float=.06
    gap_margin_m:float=1.2
    def decide(self,world,nominal):
        opts=[(da,dy,da,dy) for da in (-2.,-1.,0.,.7) for dy in (-.12,0.,.12)]
        return _choose(world,nominal,self,opts)

@dataclass(frozen=True)
class BoundedMPC:
    name:str='S7_BOUNDED_TWO_STAGE_MPC'
    horizon_s:float=1.2
    risk_weight:float=16.
    road_weight:float=5.
    progress_weight:float=1.2
    tracking_weight:float=.38
    smooth_weight:float=.14
    gap_margin_m:float=1.5
    def decide(self,world,nominal):
        # Sequence options are bounded and physically checked at each substep.
        first=[(-2.,0.),(-1.,0.),(0.,-.12),(0.,0.),(0.,.12),(.6,0.)]
        second=[(-1.5,0.),(0.,0.),(.5,0.)]
        return _choose(world,nominal,self,[(a,dy,b,dy2) for a,dy in first for b,dy2 in second])


def _integrate_proxy(p,a,omega,dt):
    v=clamp(p['v']+a*dt,0.,34.)
    w=clamp(omega,-.65,.65)
    w=clamp(w,-3.5/max(.5,p['v'],v),3.5/max(.5,p['v'],v))
    ds=(p['v']+v)*dt/2.
    q=dict(p)
    q['x']+=ds*math.cos(p['yaw']+.5*w*dt)
    q['y']+=ds*math.sin(p['yaw']+.5*w*dt)
    q['v']=v;q['yaw']=wrap(p['yaw']+w*dt)
    return q


def _choose(world,nominal,cfg,opts):
    ego_id='AV' if 'AV' in world.agents else next((a for a,s in sorted(world.agents.items()) if s.kind in VEHICLES),None)
    if ego_id is None:return None
    ego=world.agents[ego_id];a0,w0=nominal[ego_id][:2]
    peers=[s for j,s in world.agents.items() if j!=ego_id and s.kind in VEHICLES and math.hypot(s.x-ego.x,s.y-ego.y)<55.]
    H=cfg.horizon_s
    times=(.4,.8,H)
    projections={s.aid:[_constant_peer(s,t) for t in times] for s in peers}
    init={'x':ego.x,'y':ego.y,'v':ego.v,'yaw':ego.yaw,'length':ego.length,'width':ego.width,'kind':ego.kind}
    # Reference travels with legal observed-state desired speed, but does not
    # compel a stopped/yielding vehicle to move: a near-stationary state with
    # low desired speed has a zero reference. Progress is evaluated as PATH
    # LENGTH, not as squared high speed.
    vgoal=clamp(min(max(ego.v,0.),max(0.,ego.v_des)),0.,34.)
    desired_progress=H * min(ego.v+.5,max(ego.v,0.)) if ego.v_des>=ego.v else H*max(0.,ego.v_des)
    desired_progress=min(desired_progress,H*max(ego.v,vgoal))
    if ego.v<.5 and ego.v_des<1.:desired_progress=0.
    best=None
    for da1,dw1,da2,dw2 in opts:
        a1=clamp(a0+da1,-4.5,2.2);w1=clamp(w0+dw1,-.65,.65)
        a2=clamp(a0+da2,-4.5,2.2);w2=clamp(w0+dw2,-.65,.65)
        # Respect online jerk from current simulated acceleration in prediction.
        q=dict(init);travel=0.;gap_min=math.inf;overlap=0;road_unknown=0
        objective=cfg.tracking_weight*((a1-a0)**2+(a2-a0)**2)*.5
        objective+=4.*cfg.tracking_weight*((w1-w0)**2+(w2-w0)**2)*.5
        objective+=cfg.smooth_weight*(a2-a1)**2
        prev_a=ego.a; prev_w=ego.omega;last_t=0.
        for ix,t in enumerate(times):
            d=t-last_t;last_t=t
            desired_a=a1 if ix==0 else a2
            desired_w=w1 if ix==0 else w2
            actual_a=clamp(desired_a,prev_a-8.*d,prev_a+8.*d)
            actual_w=clamp(desired_w,-.65,.65)
            prev_w=actual_w;prev_a=actual_a
            old=q;q=_integrate_proxy(q,actual_a,actual_w,d)
            travel+=math.hypot(q['x']-old['x'],q['y']-old['y'])
            for s in peers:
                gap=pair_at(q,projections[s.aid][ix])['signed_gap_m']
                gap_min=min(gap_min,gap)
                overlap+=int(gap<=0.)
                objective+=cfg.risk_weight*max(0.,cfg.gap_margin_m-gap)**2/(1.+t)
            if world.static_map is not None:
                margin=local_road_margin(q['x'],q['y'],world.static_map)['margin_m']
                if margin is None:road_unknown+=1
                elif margin<.7:objective+=cfg.road_weight*(.7-margin)**2
        objective+=cfg.progress_weight*max(0.,desired_progress-travel)**2
        # Do not reward exceeding the progress target or stopping to reduce cost.
        rank=(objective,abs(a1-a0)+abs(w1-w0),a1,w1)
        if best is None or rank<best[0]:
            best=(rank,{'ego':ego_id,'a':a1,'omega':w1,'nominal_a':a0,'nominal_omega':w0,
                'cost_proxy':objective,'projected_min_gap_m':gap_min if math.isfinite(gap_min) else None,
                'projected_collisions':overlap,'road_unknown_samples':road_unknown,
                'n_candidates':len(opts),'planner_version':cfg.name,
                'planned_progress_m':travel,'progress_reference_m':desired_progress,
                'stage2_accel_mps2':a2,'stage2_yawrate_rps':w2})
    return best[1]


def planner_catalog():
    return {'S6_OLD':ProxyPlanner(),'S7_PROGRESS':ProgressPlanner(),'S7_MPC':BoundedMPC()}
