"""R3 JIICD autonomous multiagent model.
Prediction API takes Observation + fitted TRAIN-observed models + STATIC map only.
Neither FutureTruth nor post-observation trajectories are imported or accepted.
R3-J1: learned coupled residual + bounded short-horizon predictive control.
R3-J2: J1 + scene-level intent energy, static-map candidate support and
three *independently evolved* joint worlds. Best-of-K uses labels in evaluator only.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from collections import defaultdict
import math
import numpy as np
from s3s4_closedloop import Observation,InitialAgent,LiveAgent,initial_live,_collision_count,VEHICLES,clamp,wrap
from ocjid import Fitted,features,_controls,_integrate,CONFIG_C0,states_from_observed_rows
from jiicd_map import StaticMap

RISK_FEATURES=('r_near','r_closing','r_cpa','r_lead','r_cross','r_side','r_nclose','r_speed','r_yawdiff')
RF=len(RISK_FEATURES)

def observed_tracks(records):
    tracks={}
    for row in records:
        if str(row.get('observed',False)).lower() not in ('true','1'):continue
        tracks.setdefault(str(row['track_id']),{})[int(row['timestep'])]=row
    return tracks

def _select_states(tracks,t,max_agents=12):
    s=states_from_observed_rows(tracks,t)
    if 'AV' not in s:return {}
    q=s['AV']
    return dict(sorted(s.items(),key=lambda p:(0 if p[0]=='AV' else 1,(p[1].x-q.x)**2+(p[1].y-q.y)**2,p[0]))[:max_agents])

def _pred_xy(s,a,o,h):
    v=max(0.,min(34.,s.v+a*h));distance=.5*(s.v+v)*h
    return (s.x+distance*math.cos(s.yaw+.5*o*h),s.y+distance*math.sin(s.yaw+.5*o*h),v)

def risk_features(s:LiveAgent,states):
    near=50.;closing=0.;risk=0.;lead=0.;cross=0.;side=0.;nclose=0.;dyaw=0.
    vx,vy=s.v*math.cos(s.yaw),s.v*math.sin(s.yaw)
    ux,uy=math.cos(s.yaw),math.sin(s.yaw)
    for q in states.values():
        if q.aid==s.aid:continue
        dx,dy=q.x-s.x,q.y-s.y;dist=max(.15,math.hypot(dx,dy))
        if dist>45.:continue
        nearest=min(dist,near);near=nearest
        qvx,qvy=q.v*math.cos(q.yaw),q.v*math.sin(q.yaw)
        dvx,dvy=qvx-vx,qvy-vy
        closing=max(closing,max(0.,-(dx*dvx+dy*dvy)/dist))
        vv=dvx*dvx+dvy*dvy
        t=clamp(-(dx*dvx+dy*dvy)/max(vv,1e-7),0.,2.) if vv>1e-7 else 0.
        closest=math.hypot(dx+t*dvx,dy+t*dvy)
        r=max(0.,1.-closest/max(3.,.35*(s.length+q.length)))*max(0.,1.-t/2.)
        risk=max(risk,r)
        forward=dx*ux+dy*uy;lateral=-dx*uy+dy*ux
        if forward>0 and abs(lateral)<3.:
            lead=max(lead,max(0.,1.-forward/25.)*max(0.,s.v-q.v)/10.)
        if abs(wrap(q.yaw-s.yaw))>.5:cross=max(cross,r)
        side+=math.copysign(min(1.,8./dist),lateral) if abs(lateral)>.2 else 0.
        dyaw+=math.sin(wrap(q.yaw-s.yaw))*math.exp(-dist/20.)
        nclose+=int(dist<20.)
    if near>=50:return np.zeros(RF)
    return np.asarray([min(2.,(30.-min(30.,near))/20.),min(3.,closing/10.),
        risk,min(2.,lead),cross,clamp(side/3.,-2.,2.),min(2.,nclose/5.),
        min(3.,s.v/12.),clamp(dyaw,-2.,2.)],dtype=float)

@dataclass
class JointFitted:
    base:dict
    ridge:float
    wr_a:list
    wr_o:list
    train_observed_targets:int
    training_scope:str='AV2_TRAIN_OBSERVED_HISTORY_ONLY'
    def base_fitted(self):return Fitted.from_dict(self.base)
    def pack(self):return asdict(self)
    @classmethod
    def from_dict(cls,d):return cls(**d)

class JointAccumulator:
    def __init__(self):
        self.G=np.zeros((RF,RF));self.y_a=np.zeros(RF);self.y_o=np.zeros(RF);self.n=0
    def ingest(self,records,base,max_agents=12,stride=3):
        tracks=observed_tracks(records)
        if 'AV' not in tracks:return 0
        last=max(tracks['AV'])
        for t in range(5,last,stride):
            state=_select_states(tracks,t,max_agents)
            if 'AV' not in state:continue
            for aid,s in state.items():
                nxt=tracks[aid].get(t+1)
                if nxt is None:continue
                nvx,nvy=float(nxt['velocity_x']),float(nxt['velocity_y'])
                v1=math.hypot(nvx,nvy)
                yaw1=math.atan2(nvy,nvx) if v1>.5 else float(nxt.get('heading',s.yaw))
                y_a=clamp((v1-s.v)/.1,-4.5,2.2)
                y_o=clamp(wrap(yaw1-s.yaw)/.1,-.65,.65)
                a0,o0,_=base.control(s,state)
                phi=risk_features(s,state)
                if not np.any(phi):continue
                self.G+=np.outer(phi,phi)
                self.y_a+=phi*clamp(y_a-a0,-3.,3.)
                self.y_o+=phi*clamp(y_o-o0,-.6,.6)
                self.n+=1
        return self.n
    def fitted(self,base,lam=80.):
        G=self.G+lam*max(1.,self.n/5000.)*np.eye(RF)
        wa=np.linalg.solve(G,self.y_a);wo=np.linalg.solve(G,self.y_o)
        return JointFitted(base.pack(),lam,wa.tolist(),wo.tolist(),self.n)

def learned_actions(states,fit,blend=.8,residual_gain=.4,route=None,t=0.,route_gain=.18,map_ctx=None,map_gain=.15):
    base=fit.base_fitted()
    raw=_controls(states,base,'C1',{},t,blend)
    result={}
    for aid,s in states.items():
        a,o,mode,cp,mass=raw[aid];phi=risk_features(s,states)
        a+=residual_gain*clamp(float(phi@np.asarray(fit.wr_a)),-2.,2.)
        o+=residual_gain*clamp(float(phi@np.asarray(fit.wr_o)),-.4,.4)
        if route:
            intent=route.get(aid,1)
            o+=(intent-1)*route_gain*math.exp(-t/5.)
            if map_ctx is not None and s.kind in VEHICLES:
                target_yaw=map_ctx.aligned_heading(s.x,s.y,s.yaw)
                if target_yaw is not None:
                    # Nonanticipatory lane-aligned steering, bounded. Route effects
                    # remain live and branches are not averaged.
                    o+=map_gain*clamp(wrap(target_yaw-s.yaw),-.65,.65)
        result[aid]=(clamp(a,-4.5,2.2),clamp(o,-.65,.65),mode,cp,mass)
    return result


def _risk_pair(p,q,sp,sq):
    # Center+oriented radii proxy: a *risk* objective, not true collision event.
    dx,dy=q[0]-p[0],q[1]-p[1]
    d=max(.05,math.hypot(dx,dy))
    # Safety radius only as optimization proxy; overlapping oriented boxes are
    # evaluated independently via SAT, not asserted from this distance.
    radius=.36*(sp.length+sq.length)+.25*(sp.width+sq.width)
    return max(0.,radius-d)**2, d


def coordinated_actions(states,raw,map_ctx=None,risk_weight=1.,progress_weight=.20,
                        map_weight=.2,lookaheads=(.8,1.6),iterations=1):
    ids=sorted(states)
    out={aid:list(v) for aid,v in raw.items()}
    near={aid:[bid for bid in ids if bid!=aid and
         (states[aid].x-states[bid].x)**2+(states[aid].y-states[bid].y)**2<37.**2]
          for aid in ids}
    risk_before=0.;risk_after=0.;map_penalty=0.;candidate_checked=0
    for _ in range(iterations):
        # Jacobi: evaluate against a fixed simultaneous peer control snapshot.
        prev={aid:(out[aid][0],out[aid][1]) for aid in ids}
        snapshot={bid:[_pred_xy(states[bid],*prev[bid],h) for h in lookaheads] for bid in ids}
        new={}
        for aid in ids:
            s=states[aid];a0,o0=raw[aid][:2]
            neighbors=near[aid]
            need=False
            for bid in neighbors:
                pp=snapshot[aid];pq=snapshot[bid]
                if any(_risk_pair(pp[k],pq[k],s,states[bid])[1]<.36*(s.length+states[bid].length)+3.
                       for k in range(len(lookaheads))):need=True;break
            if not need and (map_ctx is None or s.kind not in VEHICLES or
                             map_ctx.road_penalty(*snapshot[aid][-1][:2]) in (None,0.)):
                new[aid]=list(out[aid]);continue
            if not neighbors and (map_ctx is None or s.kind not in VEHICLES):
                new[aid]=list(out[aid]);continue
            best=(float('inf'),a0,o0)
            for da in (0.,-.9,-1.8,.9):
                for do in (0.,-.13,.13):
                    ca=clamp(a0+da,-4.5,2.2);co=clamp(o0+do,-.65,.65)
                    if s.kind in VEHICLES: co=clamp(co,-3.5/max(s.v,.5),3.5/max(s.v,.5))
                    positions=[_pred_xy(s,ca,co,h) for h in lookaheads]
                    cost=.06*(ca-a0)**2+1.9*(co-o0)**2
                    for bid in neighbors:
                        peer=states[bid]
                        for j,p in enumerate(positions):
                            risk,_=_risk_pair(p,snapshot[bid][j],s,peer)
                            cost+=risk_weight*risk*(.7 if j else 1.)
                    # Nondegenerate progress is encouraged but yielding is permitted.
                    if s.v>1.5:
                        for p in positions: cost+=progress_weight*max(0.,.45*s.v-p[2])**2
                    if map_ctx is not None and s.kind in VEHICLES:
                        for p in positions:
                            road=map_ctx.road_penalty(*p[:2])
                            if road is not None:cost+=map_weight*road
                    candidate_checked+=1
                    if (cost,abs(ca-a0)+abs(co-o0))<(best[0],abs(best[1]-a0)+abs(best[2]-o0)):
                        best=(cost,ca,co)
            new[aid]=[best[1],best[2],*out[aid][2:]]
        out=new
    return {aid:tuple(v) for aid,v in out.items()},candidate_checked


def _route_score(states,pr,assignment,map_ctx,conflict_gain=.25):
    # Joint assignment energy from observation, current estimated state and static map.
    E=0.;xy={}
    for aid,s in states.items():
        m=int(assignment[aid]);E+=math.log(max(1e-6,float(pr[aid][m])))
        oo=clamp(s.omega+(m-1)*.18,-.65,.65)
        xy[aid]=_pred_xy(s,s.a,oo,1.5)
        if map_ctx is not None and s.kind in VEHICLES:
            pp=map_ctx.road_penalty(*xy[aid][:2])
            if pp is not None:E-=min(5.,.13*pp)
    ids=sorted(states)
    for i in range(len(ids)):
        a=ids[i];s=states[a]
        for b in ids[i+1:]:
            q=states[b]
            if (s.x-q.x)**2+(s.y-q.y)**2>50**2:continue
            risk,_=_risk_pair(xy[a],xy[b],s,q)
            E-=conflict_gain*min(10.,risk)
    return E


def joint_branches(obs,fit,map_ctx,temperature=1.,K=3):
    states=initial_live(obs);base=fit.base_fitted()
    prob={}
    for aid,s in states.items():
        raw=np.maximum(1e-6,base.route_probs(s,states))
        raw=np.power(raw,1./temperature)
        if map_ctx is not None and map_ctx.available and s.kind in VEHICLES:
            for m in range(3):
                newpos=_pred_xy(s,s.a,clamp(s.omega+(m-1)*.18,-.65,.65),1.5)
                mapcost=map_ctx.road_penalty(*newpos[:2]);raw[m]*=math.exp(-.13*min(20.,mapcost)) if mapcost is not None else 1.
        prob[aid]=raw/max(1e-9,raw.sum())
    root={aid:int(np.argmax(p)) for aid,p in prob.items()}
    # Coordinate descent for a joint MAP, then beam-like one/two agent alternatives.
    for _ in range(2):
        for aid in sorted(states):
            options=[]
            for m in range(3):
                proposal={**root,aid:m}
                options.append((_route_score(states,prob,proposal,map_ctx),m))
            root[aid]=max(options,key=lambda p:(p[0],-p[1]))[1]
    uncertain=sorted(states,key=lambda aid:(-float(1.-np.max(prob[aid])),aid))[:min(4,len(states))]
    pool=[dict(root)]
    for aid in uncertain:
        for mode in range(3):
            if mode!=root[aid]:pool.append({**root,aid:mode})
    if len(uncertain)>=2:
        for aid in uncertain[:2]:
            for bid in uncertain[:2]:
                if aid>=bid:continue
                for am in range(3):
                    for bm in range(3):
                        if am!=root[aid] and bm!=root[bid]:pool.append({**root,aid:am,bid:bm})
    candidates=sorted([(_route_score(states,prob,p,map_ctx),p) for p in pool],key=lambda v:-v[0]);picked=[];keys=set()
    for E,p in candidates:
        code=tuple(sorted(p.items()))
        if code in keys:continue
        keys.add(code);picked.append((E,p))
        if len(picked)>=K:break
    if not picked:picked=[(0.,root)]
    logits=np.asarray([v[0] for v in picked]);w=np.exp(np.clip(logits-logits.max(),-35,0));w=w/w.sum()
    return [p for _,p in picked],[float(z) for z in w],{'joint_energy':[float(E) for E,_ in picked],
           'map_supported':bool(map_ctx and map_ctx.available),'route_uncertain_agents':uncertain,
           'per_agent_prior':{aid:pr.tolist() for aid,pr in prob.items()}}


def rollout_single(obs,fit,family,params,static_map=None,branch=None,horizon=6.):
    assert family in ('J1','J2')
    if branch is not None and family!='J2':raise ValueError('J1 does not take a branch')
    n=int(round(horizon/obs.dt));state=initial_live(obs);steps=[]
    constraints={k:0 for k in ('acceleration_violations','jerk_violations','yawrate_violations',
                               'lateral_acc_violations','frames_with_agent_overlap','overlap_pairs_total')}
    constraints['n_agent_transitions']=n*len(state)
    long=[];lat=[];mode_switches=0;mode_prev={};mass_sum=0.;optimized_candidates=0
    stopped=0;movers=0
    initially_moving={aid for aid,s in state.items() if s.v>=2.0}
    for k in range(n+1):
        steps.append({'k':k,'agents':{aid:{'x':s.x,'y':s.y,'v':s.v,'yaw':s.yaw,'a':s.a,'omega':s.omega}
                                     for aid,s in sorted(state.items())}})
        if k==n:break
        raw=learned_actions(state,fit,params.get('blend',.8),params.get('residual_gain',.4),
                branch,k*obs.dt,params.get('route_gain',.18),static_map,params.get('map_heading_gain',.12))
        actions,ct=coordinated_actions(state,raw,static_map,params.get('risk_weight',.7),
                params.get('progress_weight',.2),params.get('map_weight',.1),iterations=1)
        optimized_candidates+=ct
        nxt={aid:_integrate(s,actions[aid][0],actions[aid][1],obs.dt) for aid,s in state.items()}
        for aid,s in nxt.items():
            prev=state[aid]
            constraints['acceleration_violations']+=int(s.a<-4.50001 or s.a>2.20001)
            constraints['jerk_violations']+=int(abs(s.a-prev.a)>CONFIG_C0.jerk_limit*obs.dt+1e-6)
            constraints['yawrate_violations']+=int(abs(s.omega)>CONFIG_C0.yawrate_limit+1e-6)
            constraints['lateral_acc_violations']+=int(s.kind in VEHICLES and s.v*abs(s.omega)>3.50001)
            long.append(s.a);lat.append(s.v*s.omega)
            mass_sum+=actions[aid][4]
            current=actions[aid][2]
            if aid in mode_prev and current!=mode_prev[aid]:mode_switches+=1
            mode_prev[aid]=current
            if aid in initially_moving:
                movers+=1;stopped+=int(s.v<.35)
        count=_collision_count(nxt)
        constraints['overlap_pairs_total']+=count
        constraints['frames_with_agent_overlap']+=int(count>0)
        state=nxt
    constraints['overlap_frame_rate']=constraints['frames_with_agent_overlap']/max(1,n)
    return {'name':family,'steps':steps,'constraint':constraints,
        'mean_abs_longitudinal_accel':float(np.mean(np.abs(long))) if long else 0.,
        'mean_abs_lateral_accel':float(np.mean(np.abs(lat))) if lat else 0.,
        'mode_switches_per_agent_s':mode_switches/max(1,n*len(state)*obs.dt),
        'interaction_mass_mean':mass_sum/max(1,n*len(state)),
        'future_truth_input':False,'synchronous_all_agents':True,
        'route_plan':branch or {},'optimized_candidate_count':optimized_candidates,
        'moving_to_stop_fraction':stopped/max(1,movers)}


def rollout(obs,fit,family,params=None,static_map=None,horizon=6.):
    params=params or {}
    if family=='J1':return [rollout_single(obs,fit,'J1',params,static_map,None,horizon)],[1.],{'map':static_map.source_summary() if static_map else None}
    plans,weights,info=joint_branches(obs,fit,static_map,params.get('temperature',1.))
    traces=[rollout_single(obs,fit,'J2',params,static_map,plan,horizon) for plan in plans]
    return traces,weights,info


def observed_anchor_obs(tracks,t,max_agents=12,scene_id='OBSERVED_TRAIN_ANCHOR'):
    states=_select_states(tracks,t,max_agents)
    if len(states)<2:return None
    agents=tuple(InitialAgent(s.aid,s.kind,s.x,s.y,s.v,s.yaw,s.a,s.omega,
               s.v_des,s.length,s.width,s.route_sigma) for s in states.values())
    return Observation(scene_id,agents,t,.1,'AV2_TRAIN_OBSERVED_INTERNAL_ANCHOR')


def multitimestep_train_loss(records,fit,params,family='J1',max_agents=10,anchor_steps=(14,24,34,40),horizon_steps=8):
    """TRAIN-only multi-step closed-loop loss on strictly observed prefix windows.
    No post-boundary GT; labels exist only inside this training routine and are not
    passed to rollout or its model. Uses autonomous rollout, not teacher forcing.
    """
    tracks=observed_tracks(records)
    if 'AV' not in tracks:return None
    errs=[];se=[];overlap=[];progress=[]
    for t in anchor_steps:
        if t+horizon_steps>49:continue
        obs=observed_anchor_obs(tracks,t,max_agents)
        if obs is None:continue
        traces,_,_=rollout(obs,fit,family,params,None,horizon_steps*.1)
        tr=traces[0]
        for j,step in enumerate(tr['steps'][1:],1):
            for aid,q in step['agents'].items():
                r=tracks.get(aid,{}).get(t+j)
                if r is None:continue
                err=math.hypot(q['x']-float(r['position_x']),q['y']-float(r['position_y']))
                errs.append(err);se.append((q['v']-math.hypot(float(r['velocity_x']),float(r['velocity_y'])))**2)
        overlap.append(tr['constraint']['overlap_frame_rate'])
        progress.append(tr['moving_to_stop_fraction'])
    if not errs:return None
    return {'ade_m':float(np.mean(errs)),'speed_rmse_mps':float(math.sqrt(np.mean(se))),
      'overlap_frame_rate':float(np.mean(overlap)),'moving_to_stop_fraction':float(np.mean(progress)),
      'objective':float(np.mean(errs)+.07*math.sqrt(np.mean(se))+.35*np.mean(overlap)+.8*np.mean(progress)),
      'valid_steps':len(errs)}
