"""S6 reactive planner proxy, actually integrated into BOTH 6s autonomous worlds.

NOT a production planner. Nominal TW-J1 controls all non-ego agents;
closed-loop ego replans every simulation step using *current* state and
constant-velocity short-horizon peer projections. Never reads future GT.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import copy, math
from s3s4_closedloop import VEHICLES,clamp,wrap,_collision_count
from ocjid import _integrate
from jiicd import coordinated_actions
from twinworld import _actions,_record,_vehicle_near_count,exogenous_input
from s5s6_event_risk import pair_at,local_road_margin

VERSION='S6_PROXY_PLANNER_V1'

@dataclass(frozen=True)
class ProxyPlanner:
    horizon_s:float=1.2
    candidates_a:tuple=(-2.,-1.,0.,.7)
    candidates_yaw:tuple=(-.12,0.,.12)
    gap_margin_m:float=1.2
    risk_weight:float=14.
    map_weight:float=4.
    progress_weight:float=.35
    tracking_weight:float=.32
    yaw_weight:float=4.0


def _next_kinematics(s,a,o,dt):
    v=clamp(s.v+a*dt,0.,34.)
    w=clamp(o,-.65,.65)
    w=clamp(w,-3.5/max(.5,s.v,v),3.5/max(.5,s.v,v))
    yaw=wrap(s.yaw+w*dt)
    ds=(s.v+v)*dt/2
    return {'x':s.x+ds*math.cos(s.yaw+w*dt/2),
       'y':s.y+ds*math.sin(s.yaw+w*dt/2), 'v':v,'yaw':yaw,
       'length':s.length,'width':s.width, 'kind':s.kind}


def _constant_peer(s,t):
    return {'x':s.x+s.v*t*math.cos(s.yaw), 'y':s.y+s.v*t*math.sin(s.yaw),
            'v':s.v,'yaw':s.yaw,'length':s.length,'width':s.width, 'kind':s.kind}


def decide(world,nominal_actions,proxy:ProxyPlanner):
    """Choose non-degenerate ego acceleration and yaw-rate from a fixed bounded set."""
    aid='AV' if 'AV' in world.agents else next((a for a,s in sorted(world.agents.items()) if s.kind in VEHICLES),None)
    if aid is None:return None
    ego=world.agents[aid];a0,o0=nominal_actions[aid][:2]
    peers=[s for j,s in world.agents.items() if j!=aid and s.kind in VEHICLES and
           math.hypot(ego.x-s.x,ego.y-s.y)<55.]
    samples=(.4,.8,proxy.horizon_s)
    peerprojections={s.aid:[_constant_peer(s,t) for t in samples] for s in peers}
    candidate_results=[]
    for da in proxy.candidates_a:
        for do in proxy.candidates_yaw:
            a=clamp(a0+da,-4.5,2.2)
            o=clamp(o0+do,-.65,.65)
            o=clamp(o,-3.5/max(.5,ego.v),3.5/max(.5,ego.v))
            c=proxy.tracking_weight*(a-a0)**2+proxy.yaw_weight*(o-o0)**2
            if ego.v>2:
                c+=proxy.progress_weight*max(0.,ego.v+.5*a*proxy.horizon_s-0.6*ego.v)**2
            min_gap=float('inf');n_coll=0;n_map_unknown=0
            for ix,t in enumerate(samples):
                projected=_next_kinematics(ego,a,o,t)
                for peer in peers:
                    q=peerprojections[peer.aid][ix]
                    pair=pair_at(projected,q)
                    gap=pair['signed_gap_m'];min_gap=min(min_gap,gap)
                    n_coll+=int(gap<=0)
                    c+=proxy.risk_weight * max(0.,proxy.gap_margin_m-gap)**2/(1.+t)
                    if pair['ttc_s'] is not None:
                        c+=2.0*max(0.,1.8-pair['ttc_s'])**2/(1.+t)
                if world.static_map is not None:
                    road=local_road_margin(projected['x'],projected['y'],world.static_map)
                    m=road['margin_m']
                    if m is None:n_map_unknown+=1
                    elif m<.7:c+=proxy.map_weight*(.7-m)**2
            candidate_results.append((c,abs(a-a0)+abs(o-o0),a,o,min_gap,n_coll,n_map_unknown))
    c,_,a,o,min_gap,n_coll,n_unknown=min(candidate_results)
    return {'ego':aid,'a':a,'omega':o,'nominal_a':a0,'nominal_omega':o0,
        'cost_proxy':c,'projected_min_gap_m':min_gap if math.isfinite(min_gap) else None,
        'projected_collisions':n_coll,'road_unknown_samples':n_unknown,
        'n_candidates':len(candidate_results),'planner_version':VERSION}


def step_with_planner(world,planner:ProxyPlanner|None):
    if planner is None:
        from twinworld import step
        return step(world,exogenous_input(world))
    if world.step_index>=int(round(world.horizon/world.dt)):raise ValueError('HORIZON_EXCEEDED')
    old=world.agents
    exo=exogenous_input(world)
    actions=_actions(world,exo)
    if world.kind in ('JOINT','JOINT_MAP','R2_PROGRESS','R2_ROUTE','R3_STATE','R3_ROUTE'):
        actions,_=coordinated_actions(old,actions,
             world.static_map if world.kind=='JOINT_MAP' else None,
             risk_weight=.65,progress_weight=.24,map_weight=.20,iterations=1)
    # New S7 policies expose decide(world, nominal); frozen S6 policy unchanged.
    result=decide(world,actions,planner) if isinstance(planner,ProxyPlanner) else planner.decide(world,actions)
    if result is not None:
        aid=result['ego']
        actions[aid]=(result['a'],result['omega'],*actions[aid][2:])
    nxt={aid:_integrate(old[aid],actions[aid][0],actions[aid][1],world.dt) for aid in old}
    world.constraints['vehicle_overlap_frames']+=int(_collision_count({aid:s for aid,s in nxt.items() if s.kind in VEHICLES})>0)
    world.constraints['any_overlap_frames']+=int(_collision_count(nxt)>0)
    world.constraints['vehicle_overlap_pair_steps']+=_collision_count({aid:s for aid,s in nxt.items() if s.kind in VEHICLES})
    world.constraints['near_collision_frames']+=int(_vehicle_near_count(nxt)>0)
    for aid,s in nxt.items():
        was=old[aid]
        world.constraints['accel_violations']+=int(s.a<-4.50001 or s.a>2.20001)
        world.constraints['jerk_violations']+=int(abs(s.a-was.a)>8.*world.dt+1e-6)
        world.constraints['yaw_violations']+=int(abs(s.omega)>.65001)
        world.constraints['lateral_acc_violations']+=int(s.kind in VEHICLES and s.v*abs(s.omega)>3.50001)
        if s.kind in VEHICLES:
            if was.v>=2.:
                world.constraints['moving_vehicle_steps']+=1
                world.constraints['moving_vehicle_stop_steps']+=int(s.v<.35)
            if world.static_map is not None:
                drive=world.static_map.is_drivable(s.x,s.y)
                if drive is not None:
                    world.constraints['vehicle_map_steps']+=1
                    world.constraints['vehicle_offroad_steps']+=int(not drive)
    world.agents=nxt
    world.exo_log.append({'k':world.step_index,'values':{aid:list(exo[aid]) for aid in sorted(old)}})
    if not hasattr(world,'planner_log'):world.planner_log=[]
    world.planner_log.append({'k':world.step_index,**(result or {'ego':None})})
    world.step_index+=1;_record(world)
    return world


def rollout_planner(seed,planner=None,steps=None):
    w=copy.deepcopy(seed)
    n=int(round((w.horizon-w.step_index*w.dt)/w.dt)) if steps is None else int(steps)
    for _ in range(n):step_with_planner(w,planner)
    return w


def ego_proxy_summary(world):
    ego='AV' if 'AV' in world.history[0]['agents'] else next((a for a in world.history[0]['agents'] if world.history[0]['agents'][a]['kind'] in VEHICLES),None)
    if ego is None:return {'ego':None}
    ts=[fr['agents'][ego] for fr in world.history]
    disp=math.hypot(ts[-1]['x']-ts[0]['x'],ts[-1]['y']-ts[0]['y'])
    distance=sum(math.hypot(q['x']-p['x'],q['y']-p['y']) for p,q in zip(ts,ts[1:]))
    overlap=0;min_gap=float('inf');n=len(world.history)-1
    for fr in world.history[1:]:
        a=fr['agents'][ego]
        for bid,b in fr['agents'].items():
            if bid==ego or b['kind'] not in VEHICLES:continue
            g=pair_at(a,b)['signed_gap_m'];min_gap=min(min_gap,g)
            overlap+=int(g<=0)
    logs=getattr(world,'planner_log',[])
    return {'ego':ego,'ego_displacement_m':disp,'ego_path_length_m':distance,
        'ego_final_speed_mps':ts[-1]['v'],'ego_stop_frame_fraction':sum(s['v']<.35 for s in ts[1:])/max(1,n),
        'ego_obb_overlap_pair_steps':overlap,
        'min_ego_pair_signed_gap_m':min_gap if math.isfinite(min_gap) else None,
        'n_planner_steps':len(logs),
        'mean_planner_accel_deviation_mps2':sum(abs(x['a']-x['nominal_a']) for x in logs if x.get('ego'))/max(1,sum(bool(x.get('ego')) for x in logs)),
        'planner_proxy_not_production_planner':True}


def compare_planner_worlds(factual,counterfactual):
    from twinworld import compare
    paired=compare(factual,counterfactual)
    a=ego_proxy_summary(factual);b=ego_proxy_summary(counterfactual)
    logs0=getattr(factual,'planner_log',[]);logs1=getattr(counterfactual,'planner_log',[])
    if len(logs0)!=len(logs1):raise ValueError('PLANNER_LOG_LENGTH_MISMATCH')
    acts=[{'t_s':round(x['k']*factual.dt,6), 'delta_accel_mps2':y['a']-x['a'],
           'delta_yawrate_rps':y['omega']-x['omega']}
          for x,y in zip(logs0,logs1) if x.get('ego') and y.get('ego')]
    return {'paired':{k:paired[k] for k in ('zero_intervention_exact','pre_intervention_exact','exogenous_sequence_equal','target_response_max_m','max_downstream_delta_m')},
        'factual_ego':a,'counterfactual_ego':b,
        'max_ego_accel_decision_change_mps2':max((abs(r['delta_accel_mps2']) for r in acts),default=0.),
        'max_ego_yaw_decision_change_rps':max((abs(r['delta_yawrate_rps']) for r in acts),default=0.),
        'ego_path_length_change_m':b['ego_path_length_m']-a['ego_path_length_m'],
        'ego_overlap_delta_pair_steps':b['ego_obb_overlap_pair_steps']-a['ego_obb_overlap_pair_steps'],
        'planner_actions_first_changes':[r for r in acts if abs(r['delta_accel_mps2'])>1e-8 or abs(r['delta_yawrate_rps'])>1e-8][:12],
        'model_generated_planner_proxy_not_real_planner_failure':True}
