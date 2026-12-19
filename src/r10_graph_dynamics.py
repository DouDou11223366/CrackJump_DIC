"""R10 graph-conditioned action-sensitive multi-agent dynamics.

AV2 factual transitions (TRAIN only) provide proxy acceleration and yaw-rate
supervision. They cannot identify a true intervention response. Unlike R9's
zero-gain duplicate, R10 has its own fitted, nonlinear interaction graph law.
A graph model that is unsupported or empirically collapsed is reported as such.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import math,copy,json,hashlib
import numpy as np
from s3s4_closedloop import VEHICLES, LiveAgent,clamp,wrap
from ocjid import _integrate
from twinworld import exogenous_input,_record

FEAT=['bias','speed','own_accel','own_yawrate','desired_speed_gap','nearest_proximity',
      'nearest_closing','lead_proximity','lead_closing','lead_lateral',
      'cross_proximity','cross_eta_difference','interaction_count',
      'ego_proximity','ego_closing','ego_lateral','ego_requested_acceleration',
      'ego_requested_yawrate','ego_action_x_proximity','ego_action_yaw_x_proximity',
      'peer_accel_weighted','peer_yawrate_weighted','support_density']


def features(s,states,ego_action=(0.,0.)):
    """Current graph only; actions are commands and not unobserved CF truth."""
    ux,uy=math.cos(s.yaw),math.sin(s.yaw)
    svx,svy=s.v*ux,s.v*uy
    near=1e3; closing=0.;lead=1e3;leadclose=0.;leadlat=0.;cross=0.;eta=5.;count=0
    accelnum=0.;yawnum=0.;density=0.
    egop=0.;egoclose=0.;egolat=0.
    for j in states.values():
        if j.aid==s.aid or j.kind not in VEHICLES:continue
        dx,dy=j.x-s.x,j.y-s.y;d=max(.15,math.hypot(dx,dy))
        if d>65:continue
        count+=1;weight=math.exp(-d/15.);density+=weight
        accelnum+=weight*j.a;yawnum+=weight*j.omega
        rvx=j.v*math.cos(j.yaw)-svx;rvy=j.v*math.sin(j.yaw)-svy
        close=max(0.,-(rvx*dx+rvy*dy)/d)
        longitudinal=dx*ux+dy*uy;lateral=-dx*uy+dy*ux
        if d<near:near=d;closing=close
        if longitudinal>0. and abs(lateral)<3.6 and d<lead:
            lead=d;leadclose=close;leadlat=lateral
        if abs(wrap(j.yaw-s.yaw))>.45:
            cpa=abs(lateral)/max(.5,close+.5)
            value=weight*max(0.,(3.5-cpa)/3.5)
            if value>cross:cross=value;eta=cpa
        if j.aid=='AV':
            egop=weight;egoclose=close;egolat=lateral
    ea,ew=ego_action
    x=[1.,clamp(s.v/15,0,3),clamp(s.a/4,-2,2),clamp(s.omega/.5,-2,2),
       clamp((s.v_des-s.v)/10,-2,2),math.exp(-near/12),clamp(closing/12,0,3),
       math.exp(-lead/14),clamp(leadclose/12,0,3),clamp(leadlat/4,-2,2),
       clamp(cross,0,2),clamp((3.5-eta)/3.5,-1,1),min(count/8,2),
       egop,clamp(egoclose/12,0,3),clamp(egolat/6,-2,2),
       clamp(ea/4,-2,2)*egop,clamp(ew/.5,-2,2)*egop,
       clamp(ea/4,-2,2)*egop*egop,clamp(ew/.5,-2,2)*egop*egop,
       clamp(accelnum/4,-3,3),clamp(yawnum/.5,-2,2),min(density/4,2)]
    return np.asarray(x,float)


@dataclass
class GraphResponse:
    wa:list
    wo:list
    feature_mean:list
    feature_scale:list
    ridge:float
    n_transitions:int
    n_scenes:int
    model_family:str='R10_GRAPH_CONDITIONED_INTERACTION_RESPONSE'
    factual_observation_only:bool=True
    counterfactual_labels_available:bool=False
    cal_factual_descriptive_support:bool|None=None
    action_conditioning_tested_on_real_interventions:bool=False

    def predict(self,s,states,ego_action=(0.,0.)):
        x=(features(s,states,ego_action)-np.asarray(self.feature_mean))/np.asarray(self.feature_scale)
        return (clamp(float(x@np.asarray(self.wa)),-4.5,2.2),
                clamp(float(x@np.asarray(self.wo)),-.65,.65))
    def as_dict(self):return asdict(self)
    @classmethod
    def load(cls,path):return cls(**json.loads(open(path,encoding='utf8').read()))


def _ridge_irls(x,y,lam,rounds=3):
    scale=np.ones(len(y),float);w=np.zeros(x.shape[1])
    for _ in range(rounds):
        gram=x.T@(x*scale[:,None])+lam*np.eye(x.shape[1]);target=x.T@(y*scale)
        w=np.linalg.solve(gram,target)
        err=y-x@w;delta=max(.12,1.5*np.median(np.abs(err))+1e-6)
        scale=np.minimum(1.,delta/np.maximum(np.abs(err),1e-10))
    return w


def fit_graph(transition_rows,ridge=10.,source_scenes=None):
    """One-step supervised robust ridge with non-linear graph features.
    Regularization selection is TRAIN-only or an external CAL step, never DEV.
    """
    rows=list(transition_rows)
    if len(rows)<50:raise ValueError('R10_TOO_FEW_FACTUAL_TRAIN_TRANSITIONS')
    X=np.stack([np.asarray(r['x'],float) for r in rows]);Y=np.array([r['a'] for r in rows]);W=np.array([r['omega'] for r in rows])
    if X.shape[1]!=len(FEAT):raise ValueError('R10_FEATURE_DIM_MISMATCH')
    mean=X.mean(axis=0);scale=np.maximum(X.std(axis=0),.08);mean[0]=0.;scale[0]=1.
    Z=(X-mean)/scale;lam=float(ridge)*max(1.,len(rows)/1000.)
    a=_ridge_irls(Z,Y,lam);o=_ridge_irls(Z,W,lam)
    return GraphResponse(a.tolist(),o.tolist(),mean.tolist(),scale.tolist(),float(ridge),len(rows),len(set(source_scenes or [r.get('scene_id','NONE') for r in rows])))


def teacher_rows_from_av2_frame_rows(rows,scene_id,limit_agents=12):
    """Use factual raw AV2 TRAIN transitions; no counterfactual GT is asserted.
    TRAIN may include observed==False future for supervised training only.
    """
    bytime={}
    for r in rows:
        try:t=int(r['timestep'])
        except (ValueError,TypeError,KeyError):continue
        bytime.setdefault(t,{})[str(r['track_id'])]=r
    out=[]
    for t in sorted(bytime):
        pre=bytime.get(t-1);now=bytime.get(t);nxt=bytime.get(t+1)
        if not pre or not now or not nxt:continue
        current={};labels={}
        for aid,row in now.items():
            if aid not in pre or aid not in nxt:continue
            typ=str(row.get('object_type','VEHICLE')).upper().split('.')[-1]
            if typ not in VEHICLES:continue
            vx=float(row['velocity_x']);vy=float(row['velocity_y']);v=math.hypot(vx,vy)
            pv=math.hypot(float(pre[aid]['velocity_x']),float(pre[aid]['velocity_y']))
            nx=float(nxt[aid]['velocity_x']);ny=float(nxt[aid]['velocity_y']);nv=math.hypot(nx,ny)
            if not all(map(math.isfinite,(vx,vy,v,pv,nx,ny,nv))):continue
            yaw=math.atan2(vy,vx) if v>.5 else float(row.get('heading',0.) or 0.)
            pyaw=math.atan2(float(pre[aid]['velocity_y']),float(pre[aid]['velocity_x'])) if pv>.5 else yaw
            nyaw=math.atan2(ny,nx) if nv>.5 else yaw
            a=clamp((v-pv)/.1,-4.5,2.2);omega=clamp(wrap(yaw-pyaw)/.1,-.65,.65)
            try:x0=float(row['position_x']);y0=float(row['position_y'])
            except (ValueError,TypeError,KeyError):continue
            if not all(map(math.isfinite,(x0,y0,yaw,a,omega))):continue
            s=LiveAgent(aid,typ,x0,y0,v,yaw,a,omega,v+1.,4.5,1.85,.12,omega)
            current[aid]=s;labels[aid]=(clamp((nv-v)/.1,-4.5,2.2),clamp(wrap(nyaw-yaw)/.1,-.65,.65))
        if len(current)<2:continue
        if 'AV' in current:
            ego=current['AV'];order=['AV']+[aid for aid in sorted(current) if aid!='AV' and math.hypot(current[aid].x-ego.x,current[aid].y-ego.y)<70]
            current={aid:current[aid] for aid in order[:limit_agents]}
        ea=current.get('AV');ego_action=(ea.a,ea.omega) if ea else (0.,0.)
        for aid,s in current.items():
            if aid=='AV':continue
            out.append({'x':features(s,current,ego_action).tolist(),'a':labels[aid][0],
                        'omega':labels[aid][1],'scene_id':scene_id,'t':t,'aid':aid})
    return out


def load_av2_transitions(path,scene_id=None):
    import pandas as pd
    p=str(path);rows=pd.read_parquet(p).to_dict('records')
    return teacher_rows_from_av2_frame_rows(rows,scene_id or p)


@dataclass(frozen=True)
class ContinuousDo:
    target:str
    family:str
    magnitude:float
    start_s:float
    duration_s:float
    def validate(self,seed):
        if self.target=='AV' or self.target not in seed.agents or seed.agents[self.target].kind not in VEHICLES:raise ValueError('R10_TARGET_INVALID')
        if self.family not in ('YIELD_BRAKE','SPEED_INTENT','LATERAL_BIAS','ARRIVAL_SHIFT'):
            raise ValueError('R10_UNKNOWN_DO_FAMILY')
        bound=2.5 if self.family!='LATERAL_BIAS' else .18
        if abs(self.magnitude)>bound or self.duration_s<=0 or self.start_s<0 or self.start_s+self.duration_s>seed.horizon+1e-8:
            raise ValueError('R10_DO_OUT_OF_BOUNDS')


def _intervene_actions(a,o,t,ivs,aid):
    for iv in ivs:
        if iv.target!=aid or not (iv.start_s-1e-9<=t<iv.start_s+iv.duration_s-1e-9):continue
        if iv.family=='YIELD_BRAKE':a-=abs(iv.magnitude)
        elif iv.family=='SPEED_INTENT':a+=iv.magnitude
        elif iv.family=='ARRIVAL_SHIFT':a-=iv.magnitude*.5
        elif iv.family=='LATERAL_BIAS':o+=iv.magnitude
    return a,o


def rollout_graph(seed,model:GraphResponse,interventions=(),ego_planner=None,steps=None):
    """Actual original physical plant + sampled current-state graph recursion.
    Identical exogenous stream (hash-indexed by agent,t) for matched worlds.
    """
    for iv in interventions:iv.validate(seed)
    w=copy.deepcopy(seed)
    w.intervention=None;w.history=[];w.exo_log=[];w.step_index=0
    w.constraints={k:0 for k in w.constraints}
    _record(w)
    n=round(w.horizon/w.dt) if steps is None else int(steps)
    for k in range(n):
        old=w.agents;exo=exogenous_input(w);ego=old.get('AV')
        if ego is None:raise ValueError('R10_MISSING_EGO')
        # Same current-state ego controller in factual and intervened worlds.
        cmd=(ego.a,ego.omega)
        if ego_planner is not None:cmd=ego_planner(w)
        else:
            # Default shared ego continuation is original S17 active-set planner,
            # NOT previous-acceleration inertia. R9 baseline must be configured
            # to the same policy for cross-model causal agreement claims.
            from twinworld import _actions
            from s17_active_planner import ActiveSetPlanner
            nominal=_actions(w,exo)
            result=ActiveSetPlanner().decide(w,nominal)
            cmd=(result['a'],result['omega']) if result is not None else nominal['AV'][:2]
        ea=clamp(cmd[0],-4.5,2.2);ew=clamp(cmd[1],-.65,.65)
        tmp={'AV':_integrate(ego,ea,ew,w.dt)}
        # Agent-conditioned graph receives projected ego state, but original
        # dynamic neighbors at current step to avoid leaking future GT.
        peers={**old,**tmp};new={};t=k*w.dt
        for aid,s in old.items():
            if aid=='AV':a,o=ea,ew
            else:
                a,o=model.predict(s,peers,(ea,ew))
                a,o=_intervene_actions(a,o,t,interventions,aid)
            a+=exo[aid][0];o+=exo[aid][1]
            new[aid]=_integrate(s,a,o,w.dt)
            if aid!='AV':
                w.constraints['jerk_violations']+=int(abs(new[aid].a-s.a)>8*w.dt+1e-6)
        w.agents=new;w.exo_log.append({'k':k,'values':{aid:list(exo[aid]) for aid in sorted(old)}})
        w.step_index+=1;_record(w)
    return w


def compare_graph_physical(seed,model,interventions):
    from s15_events import paired_v2
    factual=rollout_graph(seed,model,())
    cf=rollout_graph(seed,model,interventions)
    paired=paired_v2(factual,cf)
    return {'model':model.model_family,'model_factual_grid_clean':paired['model_factual_grid_clean'],
         'new_clean_to_grid_supported_event':paired['new_clean_to_grid_supported_event'],
         'n_new_grid_supported_events':paired['n_new_grid_supported_events'],
         'event_witnesses':paired['event_witnesses'],
         'exo_equal':factual.exo_log==cf.exo_log,
         'no_counterfactual_ground_truth':True,'ego_policy':'S17_ACTIVE_SET_CV_DEFAULT'}
