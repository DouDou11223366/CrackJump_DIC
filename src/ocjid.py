"""OC-JID R2: observed-conditioned joint interaction, intent and route dynamics.

Simulator inputs ONLY Observation and Fitted model. FutureTruth is deliberately
absent from all methods here; labels are handled by runner evaluation only.
C0 is exactly the previous observed-prefix Continuous dynamics (same source copied).
C1 is a ridge-learned joint longitudinal/yaw controller.
C2 executes 3 distinct joint-world route branches (no symmetric averaging).
C3 adds a coupled bounded safety action filter, reports infeasible overlaps.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
from typing import Dict, Tuple
import math, json
import numpy as np
from s3s4_closedloop import (Observation, InitialAgent, LiveAgent, ModelConfig,
    initial_live, simulate as simulate_c0, _mode_and_accel, _collision_count, clamp, wrap)

DT=.1
FEATURE_NAMES=['bias','v/12','a/4','omega*2','desired_delta/8',
               'lead_d/40','lead_relv/10','lead_side/4','nearest/30',
               'closing/10','cross_risk','signed_side/5','n_close/6',
               'sin_heading_delta','kind_ped','kind_cycle']
F=len(FEATURE_NAMES)
CONFIG_C0=ModelConfig('continuous',follow_gain=.6,cross_gain=.5,lateral_scale=1.5)


def vxy(s): return s.v*math.cos(s.yaw),s.v*math.sin(s.yaw)

def features(s:LiveAgent, states:Dict[str,LiveAgent]):
    # Whole function depends on simulated current state ONLY.
    ux,uy=math.cos(s.yaw),math.sin(s.yaw)
    leadd=70.; leadrel=0.; leadside=0.;nearest=70.;closing=0.;cross=0.;side=0.;nc=0.;sind=0.
    sx,sy=vxy(s)
    for j in states.values():
        if j.aid==s.aid: continue
        dx,dy=j.x-s.x,j.y-s.y; d=max(.1,math.hypot(dx,dy))
        if d>55:continue
        long=dx*ux+dy*uy; lateral=-dx*uy+dy*ux
        jx,jy=vxy(j); rvx,rvy=jx-sx,jy-sy
        closing=max(0.,-(dx*rvx+dy*rvy)/d)
        nearest=min(nearest,d);nc+= int(d<25)
        side+=math.copysign(min(5.,10./max(1.,d)),lateral) if abs(lateral)>.15 else 0.
        sind+=math.sin(wrap(j.yaw-s.yaw))*math.exp(-d/20)
        if long>0 and abs(lateral)<3.5 and d<leadd:
            leadd=d;leadrel=s.v-j.v;leadside=lateral
        vv=rvx*rvx+rvy*rvy
        tau=clamp(-(dx*rvx+dy*rvy)/vv,0.,3.) if vv>1e-5 else 3.
        dcpa=math.hypot(dx+rvx*tau,dy+rvy*tau)
        cross=max(cross, math.exp(-dcpa/3.)*max(0.,(3.-tau)/3.)*(1.-math.exp(-abs(wrap(j.yaw-s.yaw)))))
    # bounded input scales avoid ill-conditioning at small gaps
    return np.asarray([1.,clamp(s.v/12,0,4),clamp(s.a/4,-2,2),clamp(s.omega*2,-2,2),
                      clamp((s.v_des-s.v)/8,-3,3), min(1.75,leadd/40),
                      clamp(leadrel/10,-3,3),clamp(leadside/4,-2,2),min(2.3,nearest/30),
                      clamp(closing/10,0,3) if nearest<70 else 0.,clamp(cross,0,1),
                      clamp(side/5,-2,2),min(2.,nc/6),clamp(sind,-2,2),
                      float(s.kind=='PEDESTRIAN'),float(s.kind=='BICYCLIST')],dtype=float)


def sigmoid3(v):
    z=np.asarray(v,dtype=float);z=z-max(z)
    e=np.exp(np.clip(z,-50,50));return e/max(1e-12,e.sum())

@dataclass
class Fitted:
    wa:list
    wo:list
    wc:list  # F by 3 class score matrix
    ridge:float
    n_steps:int
    n_intent:int
    source:'str'='TRAIN_OBSERVED_HISTORY_ONLY'

    def pack(self):return asdict(self)

    @classmethod
    def from_dict(cls,d):return cls(**d)

    def control(self,s,states):
        x=features(s,states)
        a=float(x@np.asarray(self.wa));omega=float(x@np.asarray(self.wo))
        return clamp(a,-5.,3.),clamp(omega,-.85,.85),x

    def route_probs(self,s,states):
        x=features(s,states)
        q=x@np.asarray(self.wc)
        # observed turning trend prior keeps unlikely route choices low.
        bias=np.asarray([0.5*max(0.,-s.omega)*3.,.4,0.5*max(0.,s.omega)*3.])
        return sigmoid3(q+bias)


def fit_ridge(A,y,lam):
    x=np.asarray(A,float)
    try:return np.linalg.solve(x+lam*np.eye(x.shape[0]),np.asarray(y,float))
    except np.linalg.LinAlgError:return np.linalg.lstsq(x+lam*np.eye(x.shape[0]),np.asarray(y,float),rcond=1e-10)[0]


@dataclass
class TrainAccumulator:
    gram:np.ndarray
    ya:np.ndarray
    yo:np.ndarray
    yc:np.ndarray
    n:int=0
    nc:int=0

    @classmethod
    def new(cls):return cls(np.zeros((F,F)),np.zeros(F),np.zeros(F),np.zeros((F,3)))

    def add(self,x,a,o,cat=None):
        self.gram+=np.outer(x,x);self.ya+=x*a;self.yo+=x*o;self.n+=1
        if cat is not None:
            self.yc[:,int(cat)]+=x;self.nc+=1

    def fit(self,ridge=15.):
        if self.n<100:raise RuntimeError('NOT_ENOUGH_OBSERVED_TRAIN_STEPS')
        # relative ridge uses n, helping architecture scale with training count.
        lam=ridge*max(1.,self.n/1000)
        wa=fit_ridge(self.gram,self.ya,lam)
        wo=fit_ridge(self.gram,self.yo,lam)
        # Fit one-vs-rest ridge; scores used for categorical softmax at inference.
        wc=fit_ridge(self.gram,self.yc,lam)
        return Fitted(wa.tolist(),wo.tolist(),wc.tolist(),ridge,self.n,self.nc)


def states_from_observed_rows(rows,ts):
    """Build teacher-forcing snapshots of known observed history (never future)."""
    selected={}
    for aid,track in rows.items():
        r=track.get(ts);p=track.get(ts-1)
        if r is None or p is None:continue
        vx,vy=float(r['velocity_x']),float(r['velocity_y']);v=math.hypot(vx,vy)
        pv=math.hypot(float(p['velocity_x']),float(p['velocity_y']))
        kind=str(r.get('object_type','VEHICLE')).split('.')[-1].upper()
        if kind not in ('VEHICLE','BUS','TRUCK','MOTORCYCLIST','MOTORCYCLE','AV','PEDESTRIAN','BICYCLIST'):continue
        yaw=math.atan2(vy,vx) if v>.5 else float(r.get('heading',0) or 0)
        pyaw=math.atan2(float(p['velocity_y']),float(p['velocity_x'])) if pv>.5 else float(p.get('heading',0) or 0)
        omega=clamp(wrap(yaw-pyaw)/.1,-.65,.65)
        a=clamp((v-pv)/.1,-4.5,2.2)
        if kind=='BUS':length,width=12.,2.5
        elif kind=='TRUCK':length,width=7.5,2.45
        elif kind=='PEDESTRIAN':length,width=.8,.65
        elif kind=='BICYCLIST':length,width=1.8,.65
        else:length,width=4.5,1.85
        selected[aid]=LiveAgent(aid,kind,float(r['position_x']),float(r['position_y']),v,yaw,a,omega,
               clamp(max(.3,v,pv)+1.,.3,30.),length,width,.1,omega)
    return selected


def add_observed_training(acc,records,max_agents=12,stride=2):
    """Uses ONLY observed rows in TRAIN, targets t+1 <= observed boundary.
    Intent target t+8 <= observed boundary. Raw data converted one scene at a time.
    """
    tracks={}
    for r in records:
        if str(r.get('observed','')).lower() not in ('true','1'):continue
        aid=str(r['track_id']);t=int(r['timestep']);tracks.setdefault(aid,{})[t]=r
    av=tracks.get('AV',{})
    if not av:return 0
    last=max(av)
    count=0
    for t in range(5,last,stride):
        states=states_from_observed_rows(tracks,t)
        if 'AV' not in states:continue
        ego=states['AV']
        selected=dict(sorted(states.items(),key=lambda item: (0 if item[0]=='AV' else 1,
                             (item[1].x-ego.x)**2+(item[1].y-ego.y)**2,item[0]))[:max_agents])
        for aid,s in selected.items():
            cur=tracks.get(aid,{}).get(t); nxt=tracks.get(aid,{}).get(t+1)
            if cur is None or nxt is None:continue
            vx=float(nxt['velocity_x']);vy=float(nxt['velocity_y']);nv=math.hypot(vx,vy)
            ny=math.atan2(vy,vx) if nv>.5 else float(nxt.get('heading',s.yaw) or s.yaw)
            a=clamp((nv-s.v)/.1,-4.5,2.2)
            o=clamp(wrap(ny-s.yaw)/.1,-.65,.65)
            intent=None
            future=tracks.get(aid,{}).get(t+8)
            if future is not None and s.v>1:
                fv=math.hypot(float(future['velocity_x']),float(future['velocity_y']))
                fy=math.atan2(float(future['velocity_y']),float(future['velocity_x'])) if fv>.5 else s.yaw
                delta=wrap(fy-s.yaw)
                intent=0 if delta<-.15 else (2 if delta>.15 else 1)
            acc.add(features(s,selected),a,o,intent);count+=1
    return count


def _integrate(s:LiveAgent,a_des:float,omega_des:float,dt:float,cfg=CONFIG_C0):
    motor=s.kind not in ('PEDESTRIAN','BICYCLIST')
    amin=-cfg.max_brake if motor else -2.
    amax=cfg.max_accel if motor else 2.
    accel=clamp(a_des,amin,amax)
    accel=clamp(accel,s.a-cfg.jerk_limit*dt,s.a+cfg.jerk_limit*dt)
    accel=clamp(accel,amin,amax)
    v1=clamp(s.v+accel*dt,0.,cfg.max_speed if motor else 4.)
    omega=clamp(omega_des,-cfg.yawrate_limit,cfg.yawrate_limit)
    if motor: omega=clamp(omega,-3.5/max(.5,v1,s.v),3.5/max(.5,v1,s.v))
    yaw1=wrap(s.yaw+omega*dt)
    ds=(s.v+v1)/2*dt
    return replace(s,x=s.x+ds*math.cos(s.yaw+.5*omega*dt),
                   y=s.y+ds*math.sin(s.yaw+.5*omega*dt),
                   v=v1,yaw=yaw1,a=accel,omega=omega,omega_obs=.98*s.omega_obs)


def _controls(states,model:Fitted,model_family:str,branch:dict,t:float,learned_blend:float):
    ret={}
    for aid,s in states.items():
        a,omega,_=model.control(s,states)
        oldmode,cp,old_a,mass=_mode_and_accel(s,states,s.yaw,CONFIG_C0,'continuous')
        # learn response from observed trajectories, preserve analytical braking near interactions
        a=learned_blend*a+(1-learned_blend)*clamp(old_a,-4.5,2.2)
        # route choices DO affect control, hence position and subsequent graph
        mode=int(branch.get(aid,1))
        if model_family in ('C2','C3') and mode!=1:
            # persistent bounded curvature hypothesis; decays toward 6s to stay physical
            boost=(0.18 if mode==2 else -0.18)*math.exp(-t/6.)
            omega+=boost
        ret[aid]=(a,omega,oldmode,cp,mass)
    return ret


def safety_filter(states,raw,dt=DT,weight=1.0):
    """Small CPU bounded pairwise risk optimizer, no nonphysical translations.
    Uses local neighbors and caches peer projected positions for each coordinate
    step; soft pairwise risk may remain infeasible and must be reported.
    """
    out={k:list(v) for k,v in raw.items()}
    ids=sorted(states)
    near={aid:[other for other in ids if other!=aid and
               math.hypot(states[aid].x-states[other].x,states[aid].y-states[other].y)<28.]
          for aid in ids}
    looks=(.8,1.6)
    def projection(s,aa,oo,look):
        v=clamp(s.v+aa*look,0.,34.)
        distance=.5*(s.v+v)*look
        theta=s.yaw+oo*look/2
        return (s.x+distance*math.cos(theta),s.y+distance*math.sin(theta))
    for _ in range(2):
        for aid in ids:
            if not near[aid]:continue
            s=states[aid];aa,oo=out[aid][:2]
            neighbors=[]
            for other in near[aid]:
                q=states[other];pa,po=out[other][:2]
                pp=[projection(q,pa,po,look) for look in looks]
                margin=.38*(s.length+q.length)+.15*(s.width+q.width)
                neighbors.append((pp,margin))
            choices=[]
            for da in (0.,-1.4,-2.8,1.4):
                for do in (0.,-.14,.14):
                    ca=clamp(aa+da,-4.5,2.2)
                    co=clamp(oo+do,-.65,.65)
                    if s.kind not in ('PEDESTRIAN','BICYCLIST'):
                        co=clamp(co,-3.5/max(s.v,.5),3.5/max(s.v,.5))
                    projected=[projection(s,ca,co,look) for look in looks]
                    cost=.08*(ca-raw[aid][0])**2+2.*(co-raw[aid][1])**2
                    for coords,margin in neighbors:
                        for idx,xy in enumerate(projected):
                            dd=math.hypot(xy[0]-coords[idx][0],xy[1]-coords[idx][1])
                            cost+=weight*min(36.,max(0.,margin-dd)**2)*(.7 if idx else 1.)
                    choices.append((cost,ca,co))
            _,aa,oo=min(choices,key=lambda x:(x[0],abs(x[1]-raw[aid][0])+abs(x[2]-raw[aid][1])))
            out[aid][0]=aa;out[aid][1]=oo
    return {aid:tuple(x) for aid,x in out.items()}


def branch_plans(obs:Observation,model:Fitted,K=3):
    states=initial_live(obs)
    # MAP per agent. Only one uncertain target changed in alternate worlds.
    pr={aid:model.route_probs(s,states) for aid,s in states.items()}
    map_choice={aid:int(np.argmax(p)) for aid,p in pr.items()}
    target=min(pr,key=lambda aid:(float(np.max(pr[aid])-np.partition(pr[aid],-2)[-2]), aid))
    plans=[dict(map_choice)];weights=[]
    # If MAP is straight: left/right; if curved: first straight, then opposite.
    other=[k for k in (0,1,2) if k!=map_choice[target]]
    for k in other:plans.append({**map_choice,target:k})
    for b in plans:
        w=1.
        for aid,k in b.items():w*=max(.02,float(pr[aid][k]))
        weights.append(w)
    sm=sum(weights)
    return plans,[w/sm for w in weights],target


def rollout_single(obs:Observation,model:Fitted,family:str,branch:dict|None=None,
                   horizon=6.,learned_blend=.8,safety_weight=0.):
    if family not in ('C1','C2','C3'):raise ValueError(family)
    dt=obs.dt; n=int(round(horizon/dt))
    state=initial_live(obs);records=[];constraint={'acceleration_violations':0,'jerk_violations':0,
       'yawrate_violations':0,'lateral_acc_violations':0,'frames_with_agent_overlap':0,
       'overlap_pairs_total':0,'n_agent_transitions':n*len(state)}
    modes=[];prev={};pairs=0;interaction_sum=0.; control_lat=[];control_long=[];intent_switch=0
    for t in range(n+1):
        records.append({'k':t,'agents':{aid:{'x':s.x,'y':s.y,'v':s.v,'yaw':s.yaw,'a':s.a,'omega':s.omega}
                              for aid,s in sorted(state.items())}})
        if t==n:break
        acts=_controls(state,model,family,branch or {},t*dt,learned_blend)
        if family=='C3':acts=safety_filter(state,acts,dt,safety_weight)
        new={aid:_integrate(s,acts[aid][0],acts[aid][1],dt) for aid,s in state.items()}
        for aid,s in new.items():
            old=state[aid]
            constraint['acceleration_violations']+=int(not(-4.50001<=s.a<=2.20001))
            constraint['jerk_violations']+=int(abs(s.a-old.a)>CONFIG_C0.jerk_limit*dt+1e-6)
            constraint['yawrate_violations']+=int(abs(s.omega)>CONFIG_C0.yawrate_limit+1e-6)
            constraint['lateral_acc_violations']+=int(s.v*abs(s.omega)>3.50001 and s.kind not in ('PEDESTRIAN','BICYCLIST'))
            control_long.append(s.a);control_lat.append(s.v*s.omega)
            modes.append(acts[aid][2]); interaction_sum+=acts[aid][4]
            if aid in prev and prev[aid]!=acts[aid][2]:intent_switch+=1
            prev[aid]=acts[aid][2]
        # SAT counts predicted overlap; no correction by moving positions illegally
        n_pairs=_collision_count(new)
        constraint['frames_with_agent_overlap']+=int(n_pairs>0)
        pairs+=n_pairs
        state=new
    constraint['overlap_pairs_total']=pairs
    constraint['overlap_frame_rate']=constraint['frames_with_agent_overlap']/max(1,n)
    return {'name':family,'steps':records,'constraint':constraint,
            'mean_abs_longitudinal_accel':float(np.mean(np.abs(control_long))) if control_long else 0.,
            'mean_abs_lateral_accel':float(np.mean(np.abs(control_lat))) if control_lat else 0.,
            'mode_switches_per_agent_s':intent_switch/max(1,n*len(state)*dt),
            'interaction_mass_mean':interaction_sum/max(1,n*len(state)),
            'future_truth_input':False,'synchronous_all_agents':True,
            'route_plan':branch or {}}


def rollout(obs:Observation,model:Fitted,family:str,learned_blend=.8,safety_weight=1.):
    if family=='C0':
        return [{'name':'C0','steps':x.steps,'constraint':x.constraint,'mean_abs_longitudinal_accel':None,
                 'mean_abs_lateral_accel':None,'mode_switches_per_agent_s':x.switch_count/max(1,len(obs.agents)*60*obs.dt),
                 'interaction_mass_mean':x.interaction_mass,'route_plan':{},'future_truth_input':False} for x in [simulate_c0(obs,CONFIG_C0) ]],[1.0]
    if family=='C1':return [rollout_single(obs,model,'C1',learned_blend=learned_blend)],[1.0]
    plans,probs,target=branch_plans(obs,model)
    traces=[rollout_single(obs,model,family,branch=p,learned_blend=learned_blend,
                           safety_weight=safety_weight) for p in plans]
    for trace in traces:trace['branched_target']=target
    return traces,probs
