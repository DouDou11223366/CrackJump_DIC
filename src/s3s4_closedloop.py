"""CausalSensor++ S3/S4: observed-prefix, multi-agent recursive dynamics.

Independent exploratory implementation. Does not import/modify frozen E0N sources.
Strict API barrier: rollout(scene: Observation, ...) never accepts FutureTruth.
Historical B-Simple is adapted to terminal observed prefix, not byte-identical.
"""
from __future__ import annotations
from dataclasses import dataclass, replace, asdict
import csv, hashlib, json, math
from pathlib import Path
from typing import Dict, Tuple, List, Optional

DT = 0.1
MODES = ("FREE", "FOLLOW", "CROSS", "MERGE")
VEHICLES = {"VEHICLE", "BUS", "TRUCK", "MOTORCYCLIST", "MOTORCYCLE", "AV", "EGO"}
PEDESTRIANS = {"PEDESTRIAN"}


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0/(1.0+math.exp(-min(100.0,x)))
    y=math.exp(max(-100.0,x))
    return y/(1+y)


def unit(yaw: float) -> Tuple[float,float]:
    return (math.cos(yaw), math.sin(yaw))


@dataclass(frozen=True)
class InitialAgent:
    aid: str
    kind: str
    x: float
    y: float
    v: float
    yaw: float
    a_obs: float
    omega_obs: float
    v_des: float
    length: float
    width: float
    route_sigma: float


@dataclass(frozen=True)
class Observation:
    scene_id: str
    agents: Tuple[InitialAgent, ...]
    obs_step: int
    dt: float = DT
    provenance: str = "AV2_TRAIN_OBSERVED_PREFIX"


@dataclass(frozen=True)
class FutureTruth:
    scene_id: str
    # aid -> future absolute timestep -> (x,y,speed)
    states: dict[str,dict[int,Tuple[float,float,float]]]


@dataclass(frozen=True)
class LiveAgent:
    aid: str
    kind: str
    x: float
    y: float
    v: float
    yaw: float
    a: float
    omega: float
    v_des: float
    length: float
    width: float
    route_sigma: float
    omega_obs: float


@dataclass(frozen=True)
class ModelConfig:
    name: str
    follow_gain: float = 1.0
    cross_gain: float = 1.0
    interaction_range: float = 44.0
    lateral_scale: float = 2.0
    route_spread: float = 1.0
    mode_inertia: float = 0.60
    desired_gain: float = 0.65
    s0: float = 2.5
    headway: float = 1.35
    max_accel: float = 2.2
    max_brake: float = 4.5
    jerk_limit: float = 8.0
    yawrate_limit: float = 0.65
    yaw_relax: float = 0.7
    max_speed: float = 34.0


@dataclass
class Simulation:
    name: str
    cfg: dict
    steps: List[dict]
    constraint: dict
    mode_count: dict
    switch_count: int
    counterpart_switch_count: int
    interaction_mass: float
    route_response_variance: float
    mode_entropy: float
    leakage: dict


def _tofloat(x, default=0.0):
    try:
        y=float(x)
        return y if math.isfinite(y) else default
    except (ValueError, TypeError):
        return default


def _truth_bool(x):
    if isinstance(x, str): return x.strip().lower() in ('true','1','yes','t')
    return bool(x)


def _kind(s: str):
    return str(s).upper().split('.')[-1]


def _shape(kind: str):
    if kind in PEDESTRIANS: return 0.8,0.65
    if kind == 'BUS': return 12.0,2.5
    if kind == 'TRUCK': return 7.5,2.45
    if kind in {'MOTORCYCLIST','MOTORCYCLE'}: return 2.0,0.8
    if kind == 'BICYCLIST': return 1.8,0.65
    return 4.5,1.85


def scene_from_rows(rows: List[dict], scene_id: str, max_agents: int=12, dt: float=DT):
    """Read future into separate answer-key object; no future-dependent selection.

    Only rows with observed==True enter observation feature construction.
    Evaluation keys are returned separately. A future perturbation cannot change
    scene selection or state initialization (tested).
    """
    if not rows: raise ValueError('empty scene')
    required=('track_id','timestep','position_x','position_y','velocity_x','velocity_y','observed')
    missing=[k for k in required if k not in rows[0]]
    if missing: raise ValueError('missing required AV2 columns: '+','.join(missing))
    ob: dict[str,list[dict]]={}
    for r in rows:
        if _truth_bool(r['observed']):
            ob.setdefault(str(r['track_id']),[]).append(r)
    if not ob: raise ValueError('no observed tracks')
    candidates=[]
    end_steps=[int(_tofloat(r['timestep'],-1)) for rr in ob.values() for r in rr]
    obs_step=max(end_steps)
    for aid,rr in sorted(ob.items()):
        rr.sort(key=lambda r:int(_tofloat(r['timestep'],-1)))
        bystep={int(_tofloat(r['timestep'],-1)):r for r in rr}
        if not all(t in bystep for t in range(obs_step-3,obs_step+1)): continue
        r=bystep[obs_step]
        k=_kind(r.get('object_type', 'VEHICLE'))
        if k not in VEHICLES | PEDESTRIANS | {'BICYCLIST'}: continue
        x=_tofloat(r['position_x']); y=_tofloat(r['position_y'])
        vx=_tofloat(r['velocity_x']); vy=_tofloat(r['velocity_y'])
        v=math.hypot(vx,vy)
        prev=bystep[obs_step-3]
        pp=bystep[obs_step-1]
        vprev=math.hypot(_tofloat(prev['velocity_x']),_tofloat(prev['velocity_y']))
        vp=math.hypot(_tofloat(pp['velocity_x']),_tofloat(pp['velocity_y']))
        theta_raw = r.get('heading')
        yaw=math.atan2(vy,vx) if v>0.6 else _tofloat(theta_raw,0.0)
        if 'heading' in prev and theta_raw is not None:
            omega=wrap(_tofloat(theta_raw)-_tofloat(prev['heading']))/(3*dt)
        else:
            if v>0.6 and vprev>0.6:
                omega=wrap(math.atan2(vy,vx)-math.atan2(_tofloat(prev['velocity_y']),_tofloat(prev['velocity_x'])))/(3*dt)
            else: omega=0.0
        accel=clamp((v-vp)/dt,-2.0 if k in PEDESTRIANS else -4.5,2.0 if k in PEDESTRIANS else 2.2)
        length,width=_shape(k)
        # No speed prior from future; observed closing speed only.
        vdes=clamp(max(v, (v+vprev)*0.5,0.3)+1.0,0.2,2.5 if k in PEDESTRIANS else 30.0)
        sigma=clamp(abs(omega)*dt*5+math.radians(5),math.radians(5),math.radians(18))
        candidates.append(InitialAgent(aid,k,x,y,v,yaw,accel,clamp(omega,-.65,.65),vdes,length,width,sigma))
    ego=[a for a in candidates if a.aid=='AV' or a.kind in ('AV','EGO')]
    if not ego: raise ValueError('no AV observed at terminal timestep')
    anchor=ego[0]
    rest=sorted([a for a in candidates if a.aid!=anchor.aid],key=lambda a:((a.x-anchor.x)**2+(a.y-anchor.y)**2,a.aid))
    selected=[anchor]+rest[:max(0,max_agents-1)]
    if len(selected)<2: raise ValueError('fewer than two currently observed agents')
    obs=Observation(scene_id,tuple(selected),obs_step,dt)
    ids={a.aid for a in selected}
    truth={aid:{} for aid in ids}
    for r in rows:
        aid=str(r['track_id']); t=int(_tofloat(r['timestep'],-1))
        if aid not in ids or t<=obs_step or _truth_bool(r['observed']): continue
        x=_tofloat(r['position_x'],float('nan'));y=_tofloat(r['position_y'],float('nan'))
        v=math.hypot(_tofloat(r['velocity_x']),_tofloat(r['velocity_y']))
        if math.isfinite(x) and math.isfinite(y): truth[aid][t]=(x,y,v)
    return obs, FutureTruth(scene_id,truth)


def load_av2_parquet(path: Path, max_agents: int=12):
    try: import pandas as pd
    except ImportError as e: raise RuntimeError('pandas and pyarrow needed for parquet; install requirements.txt') from e
    df=pd.read_parquet(path)
    return scene_from_rows(df.to_dict('records'),path.parent.name,max_agents)


def initial_live(observation: Observation):
    return {a.aid: LiveAgent(a.aid,a.kind,a.x,a.y,a.v,a.yaw,a.a_obs,a.omega_obs,a.v_des,a.length,a.width,a.route_sigma,a.omega_obs) for a in observation.agents}


def _evidence_one(subject: LiveAgent, other: LiveAgent, heading: float, cfg: ModelConfig):
    ux,uy=unit(heading)
    dx,dy=other.x-subject.x,other.y-subject.y
    longitudinal=dx*ux+dy*uy
    lateral=abs(-dx*uy+dy*ux)
    dist=math.hypot(dx,dy)
    if dist>cfg.interaction_range or dist<1e-8: return None
    angle=abs(wrap(heading-other.yaw))
    is_front=longitudinal>0.0
    follower=is_front and lateral<3.0 and angle < math.radians(35)
    # Constant-velocity closest approach, computed from simulated X_t only.
    svx,svy=subject.v*ux,subject.v*uy
    ovx,ovy=other.v*unit(other.yaw)[0],other.v*unit(other.yaw)[1]
    rvx,rvy=ovx-svx,ovy-svy
    rv2=rvx*rvx+rvy*rvy
    tau=clamp(-((dx*rvx+dy*rvy)/rv2),0.,3.) if rv2>1e-8 else 0.
    cpa=math.hypot(dx+rvx*tau,dy+rvy*tau)
    conflict=(tau>0.01 and tau<2.9 and angle>math.radians(25) and cpa<max(2.6,0.55*(subject.width+other.width)))
    close=dist<12.0 and cpa<2.3
    if not follower and not conflict and not close: return None
    return {'aid':other.aid,'long':longitudinal,'lat':lateral,'dist':dist,'angle':angle,'tau':tau,'cpa':cpa,
            'follow':follower,'conflict':conflict,'close':close,'target_v':other.v, 'target_length':other.length, 'target_kind':other.kind}


def _idm_accel(s: LiveAgent, lead_v: float, long: float, cfg: ModelConfig, target_length:float=4.5):
    gap=max(0.2,long-.5*(s.length+target_length))
    dv=s.v-lead_v
    ss=cfg.s0+max(0.,s.v*cfg.headway+s.v*dv/(2*math.sqrt(max(.2,cfg.max_accel*cfg.max_brake))))
    return cfg.max_accel*(1.-(s.v/max(.4,s.v_des))**4-(ss/gap)**2)


def _free(s: LiveAgent,cfg:ModelConfig):
    return cfg.desired_gain*(s.v_des-s.v)


def _mode_and_accel(s:LiveAgent, states:Dict[str,LiveAgent], heading:float, cfg:ModelConfig, model:str):
    ev=[e for oid,o in states.items() if oid!=s.aid for e in [_evidence_one(s,o,heading,cfg)] if e is not None]
    follow=sorted([e for e in ev if e['follow']],key=lambda e:(e['long'],e['aid']))
    conflict=sorted([e for e in ev if e['conflict']],key=lambda e:(e['tau'],e['cpa'],e['aid']))
    f=_free(s,cfg)
    if model=='baseline':
        if follow:
            e=follow[0]
            return 'FOLLOW',e['aid'],_idm_accel(s,e['target_v'],e['long'],cfg,e['target_length']),1.0
        if conflict:
            e=conflict[0]
            # Conservative yielding if own arrival is later (never GT).
            yield_role = s.aid > e['aid']
            a=min(f,-cfg.cross_gain*1.5*(s.v/max(.5,e['tau']+1.5))) if yield_role else f
            kind='MERGE' if e['angle']<math.radians(60) else 'CROSS'
            return kind,e['aid'],a,1.0
        return 'FREE',None,f,0.0
    # Continuous full-neighborhood interaction. Each soft weight is bounded;
    # the normalized blend avoids unbounded sum as agent count rises.
    effects=[]
    for e in ev:
        wf=(sigmoid((e['long']-0.5)/2.0)*math.exp(-0.5*(e['lat']/max(.3,cfg.lateral_scale))**2)
            *sigmoid((cfg.interaction_range-e['dist'])/4.0)*math.exp(-e['angle']**2/(2*math.radians(30)**2))) if e['follow'] or e['long']>0 else 0.
        wc=(sigmoid((3.2-e['cpa'])/0.7)*sigmoid((2.6-e['tau'])/0.5)
            *sigmoid((e['angle']-math.radians(25))/0.15)) if e['conflict'] or e['close'] else 0.
        if wf>0.005:
            af=_idm_accel(s,e['target_v'],e['long'],cfg,e['target_length'])
            effects.append((wf*cfg.follow_gain,af,'FOLLOW',e['aid']))
        if wc>0.005:
            ac=min(f,-cfg.cross_gain*max(0.,s.v*0.5/(e['tau']+0.5))) if s.aid>e['aid'] else f
            effects.append((wc*cfg.cross_gain,ac,'MERGE' if e['angle']<math.radians(60) else 'CROSS',e['aid']))
    if not effects: return 'FREE',None,f,0.0
    effects.sort(key=lambda x:(-x[0],x[2],x[3]))
    mass=sum(w for w,_,_,_ in effects)
    # Convex blend of free and per-neighbor responses; no hard graph edge cutoff.
    a=(f+sum(w*a for w,a,_,_ in effects))/(1+mass)
    best=effects[0]
    mode=best[2] if best[0]>0.20 else 'FREE'
    return mode,(best[3] if mode!='FREE' else None),a,mass/(1+mass)


def _update(s:LiveAgent, acceleration:float, target_yaw:float,dt:float,cfg:ModelConfig):
    motor=s.kind in VEHICLES
    amin= -cfg.max_brake if motor else -2.0
    amax= cfg.max_accel if motor else 2.0
    a=clamp(acceleration, amin, amax)
    a=clamp(a,s.a-cfg.jerk_limit*dt,s.a+cfg.jerk_limit*dt)
    a=clamp(a,amin,amax)
    v1=clamp(s.v+a*dt,0.,3.0 if s.kind in PEDESTRIANS else cfg.max_speed)
    omega_target=wrap(target_yaw-s.yaw)*cfg.yaw_relax
    # Observed yaw-rate anchor decays without looking at actual future.
    omega_target += .35*s.omega_obs
    omega=clamp(omega_target, -cfg.yawrate_limit,cfg.yawrate_limit)
    if motor:
        max_lat_acc=3.5
        omega=clamp(omega,-max_lat_acc/max(.5,s.v,v1),max_lat_acc/max(.5,s.v,v1))
    yaw1=wrap(s.yaw+omega*dt)
    ym=s.yaw+.5*omega*dt
    ds=.5*(s.v+v1)*dt
    return replace(s,x=s.x+ds*math.cos(ym),y=s.y+ds*math.sin(ym),v=v1,yaw=yaw1,a=a,omega=omega,omega_obs=.98*s.omega_obs)


def _collision_count(states:Dict[str,LiveAgent]):
    # Oriented-rectangle SAT, counts pair overlaps; metric not repair operator.
    ids=sorted(states); n=0
    for ii in range(len(ids)):
        a=states[ids[ii]]
        for jj in range(ii+1,len(ids)):
            b=states[ids[jj]]
            if (a.x-b.x)**2+(a.y-b.y)**2>(a.length+b.length+a.width+b.width)**2: continue
            axes=[unit(a.yaw),unit(a.yaw+math.pi/2),unit(b.yaw),unit(b.yaw+math.pi/2)]
            dx,dy=b.x-a.x,b.y-a.y
            hit=True
            for ux,uy in axes:
                c=abs(dx*ux+dy*uy)
                ra=.5*a.length*abs(ux*math.cos(a.yaw)+uy*math.sin(a.yaw))+.5*a.width*abs(-ux*math.sin(a.yaw)+uy*math.cos(a.yaw))
                rb=.5*b.length*abs(ux*math.cos(b.yaw)+uy*math.sin(b.yaw))+.5*b.width*abs(-ux*math.sin(b.yaw)+uy*math.cos(b.yaw))
                if c>ra+rb: hit=False;break
            if hit: n+=1
    return n


def simulate(observation:Observation, cfg:ModelConfig, horizon_s:float=6.0) -> Simulation:
    """Allowed arguments do not include Truth. All agents commit synchronously."""
    if cfg.name not in ('baseline','continuous','hybrid'): raise ValueError('unknown model')
    dt=observation.dt; nstep=int(round(horizon_s/dt))
    if not (0<nstep<=60): raise ValueError('horizon must be 0..6 seconds')
    states=initial_live(observation)
    pprev={aid:{m:float(m=='FREE') for m in MODES} for aid in states}
    prev_mode={aid:'FREE' for aid in states}
    prev_counterpart={aid:None for aid in states}
    step_records=[]; counts={m:0 for m in MODES}
    switch=0; counter_switch=0; interaction_mass=0.0; overlap_frames=0
    route_var_sum=0.0; mode_entropy_sum=0.0
    constraint_acc=constraint_jerk=constraint_yaw=constraint_lat=0
    for t in range(nstep+1):
        row={aid:{'x':s.x,'y':s.y,'v':s.v,'yaw':s.yaw,'a':s.a,'omega':s.omega}
             for aid,s in sorted(states.items())}
        step_records.append({'k':t,'agents':row})
        if t==nstep: break
        acts={}; pnew={}
        for aid,s in sorted(states.items()):
            if cfg.name=='hybrid':
                theta=cfg.route_spread*s.route_sigma
                options=[(-theta,.2),(0.,.6),(theta,.2)]
                cand=[(_mode_and_accel(s,states,wrap(s.yaw+ang),cfg,'continuous'),pw,ang)
                      for ang,pw in options]
                branch_acc=sum(record[2]*pw for record,pw,ang in cand)
                mass=sum(record[3]*pw for record,pw,ang in cand)
                route_var_sum+=sum(pw*(record[2]-branch_acc)**2 for record,pw,ang in cand)
                # Route uncertainty coupled with HMM-like mode persistence.
                raw={m:0.02 for m in MODES}
                for (mode,counter,acc,weight),pw,ang in cand:
                    raw[mode]+=pw*(.2+weight)
                z=sum(raw.values()); raw={m:raw[m]/z for m in MODES}
                pm={m:cfg.mode_inertia*pprev[aid][m]+(1-cfg.mode_inertia)*raw[m] for m in MODES}
                # Mode-conditioned control, not merely post-hoc mode smoothing.
                free_acc=_free(s,cfg)
                mode_action={m:free_acc for m in MODES}
                for m in MODES:
                    if m=='FREE': continue
                    branches=[(rec[2],pw) for rec,pw,ang in cand if rec[0]==m]
                    if branches:
                        mode_action[m]=sum(acc*pw for acc,pw in branches)/sum(pw for acc,pw in branches)
                a=sum(pm[m]*mode_action[m] for m in MODES)
                mode=max(MODES,key=lambda m:(pm[m],m))
                # Read counterpart from most-weighted candidate of the chosen mode.
                opts=[(pw*record[3],record[1]) for record,pw,ang in cand if record[0]==mode and record[1] is not None]
                counterpart=max(opts)[1] if opts else None
                # Branch-averaged desired heading: no sampled test label.
                dx=sum(pw*math.cos(s.yaw+ang) for r,pw,ang in cand)
                dy=sum(pw*math.sin(s.yaw+ang) for r,pw,ang in cand)
                direction=math.atan2(dy,dx)
                pnew[aid]=pm
                mode_entropy_sum+=-sum(p*math.log(max(1e-12,p)) for p in pm.values())
            else:
                mode,counterpart,a,mass=_mode_and_accel(s,states,s.yaw,cfg,cfg.name)
                direction=s.yaw
                pnew[aid]={m:float(m==mode) for m in MODES}
            acts[aid]=(a,direction,mode,counterpart,mass)
            counts[mode]+=1
            interaction_mass+=mass
            if t>0 and mode!=prev_mode[aid]: switch+=1
            if t>0 and counterpart!=prev_counterpart[aid]: counter_switch+=1
        new={aid:_update(states[aid],act[0],act[1],dt,cfg) for aid,act in acts.items()}
        for aid,s1 in new.items():
            s0=states[aid]
            constraint_acc+=int(s1.a < (-cfg.max_brake if s1.kind in VEHICLES else -2.)-1e-8 or s1.a>(cfg.max_accel if s1.kind in VEHICLES else 2.)+1e-8)
            constraint_jerk+=int(abs(s1.a-s0.a)>cfg.jerk_limit*dt+1e-8)
            constraint_yaw+=int(abs(s1.omega)>cfg.yawrate_limit+1e-8)
            constraint_lat+=int(s1.kind in VEHICLES and s1.v*abs(s1.omega)>3.5+1e-8)
        overlap_frames+=int(_collision_count(new)>0)
        for aid,act in acts.items():
            prev_mode[aid]=act[2];prev_counterpart[aid]=act[3]
        pprev=pnew
        states=new
    ntrans=nstep*len(states)
    return Simulation(cfg.name,asdict(cfg),step_records,
        {'n_agent_transitions':ntrans,'acceleration_violations':constraint_acc,'jerk_violations':constraint_jerk,
         'yawrate_violations':constraint_yaw,'lateral_acc_violations':constraint_lat,
         'frames_with_agent_overlap':overlap_frames,'overlap_frame_rate':overlap_frames/max(1,nstep)},
        counts,switch,counter_switch,interaction_mass/max(1,ntrans),
        route_var_sum/max(1,ntrans),mode_entropy_sum/max(1,ntrans),
        {'future_truth_input_to_simulator':False,'future_predicted_graph_input':False,
         'all_agents_simulated_recursively':True,'synchronous_commit':True,'route_source':'OBSERVED_ONLY'})


def evaluate(sim: Simulation, truth: FutureTruth, obs_step:int, dt:float):
    """ONLY this function can access future truth; not used to update any rollout."""
    err_by_second={1:[],3:[],6:[]}; pos=[]; speeds=[]; per_agent={}; eval_count=0
    for k,rec in enumerate(sim.steps):
        if k==0: continue
        timestep=obs_step+k
        for aid,p in rec['agents'].items():
            label=truth.states.get(aid,{}).get(timestep)
            if label is None:continue
            pe=math.hypot(p['x']-label[0],p['y']-label[1])
            se=p['v']-label[2]
            pos.append(pe);speeds.append(se*se);eval_count+=1
            if abs(k*dt-1.)<dt/2:err_by_second[1].append(pe)
            if abs(k*dt-3.)<dt/2:err_by_second[3].append(pe)
            if abs(k*dt-6.)<dt/2:err_by_second[6].append(pe)
            per_agent.setdefault(aid,[]).append(pe)
    import statistics
    p95=sorted(pos)[int(.95*(len(pos)-1))] if pos else None
    nmode=sum(sim.mode_count.values())
    return {'scene_id':truth.scene_id,'model':sim.name,
            'ade_m':sum(pos)/len(pos) if pos else None,
            'pos_rmse_m':math.sqrt(sum(p*p for p in pos)/len(pos)) if pos else None,
            'speed_rmse_mps':math.sqrt(sum(speeds)/len(speeds)) if speeds else None,
            'p95_position_error_m':p95,
            **{f'fde_{k}s_m':sum(vals)/len(vals) if vals else None for k,vals in err_by_second.items()},
            'evaluated_agent_steps':eval_count,'evaluated_agents':len(per_agent),
            'mode_switches_per_agent_s':sim.switch_count/max(1,nmode*dt),
            'counterpart_switches_per_agent_s':sim.counterpart_switch_count/max(1,nmode*dt),
            'nonfree_fraction':1-sim.mode_count.get('FREE',0)/max(1,nmode),
            'interaction_mass_mean':sim.interaction_mass,
            'route_response_variance_mps4':sim.route_response_variance,
            'internal_mode_entropy_nats':sim.mode_entropy,
            'constraint':sim.constraint,'mode_count':sim.mode_count,
            'source_label':'REAL_AV2_TRAIN_POST_ROLLOUT_EVAL_ONLY'}


def demo_observation():
    a=InitialAgent('AV','AV',0.,0.,9.,0.,0.,0.,10.,4.5,1.85,.1)
    b=InitialAgent('lead','VEHICLE',18.,0.2,7.5,0.,0.,0.,8.,4.5,1.85,.1)
    c=InitialAgent('cross','PEDESTRIAN',15.,-8.,1.8,math.pi/2,0.,0.,2.,.8,.6,.14)
    return Observation('SYNTHETIC_SMOKE_NOT_REAL',(a,b,c),49)
