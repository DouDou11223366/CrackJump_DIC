"""S4/S5 model-defined paired worlds; NO FutureTruth import.

Structural assumptions: fixed agent membership across the 6s horizon, observed-prefix
initial state, scene/map as fixed context, structural control mechanism shared,
agent/time-indexed additive exogenous innovations shared between counterfactual worlds.
This is a model intervention semantics, not identification of real-world counterfactuals.
"""
from __future__ import annotations
from dataclasses import dataclass,field,replace
from typing import Optional
import hashlib, math, copy, json
import numpy as np
from s3s4_closedloop import Observation,LiveAgent,VEHICLES,initial_live,clamp,wrap,_collision_count
from ocjid import Fitted,_controls,_integrate
from jiicd import JointFitted,joint_branches,coordinated_actions,risk_features
from jiicd_map import StaticMap
from r2_routes import Route,route_heading
from r3_model import conditional_control,route_yaw_correction

# A small learned correction to existing R2-C1. Every coefficient is used in
# actual closed-loop control; no silently disabled residual gain.
N_THETA=10
THETA_NAMES=('a_near','a_closing','a_lead','a_cross','a_speed',
             'yaw_cross','yaw_side','yaw_heading','yaw_lane','intent_yaw')
DEFAULT_THETA=[0.]*N_THETA

@dataclass(frozen=True)
class Intervention:
    target:str
    delta_desired_mps:float
    start_s:float
    duration_s:float
    family:str='DESIRED_SPEED_SHIFT'
    def validate(self,world):
        if self.family!='DESIRED_SPEED_SHIFT':raise ValueError('UNSUPPORTED_INTERVENTION')
        if self.target not in world.agents:raise ValueError('UNKNOWN_TARGET_AGENT')
        if world.agents[self.target].kind not in VEHICLES:raise ValueError('TARGET_NOT_VEHICLE')
        if not (-4.0<=self.delta_desired_mps<=2.0):raise ValueError('DESIRED_SPEED_SHIFT_OUT_OF_BOUNDS_MPS')
        if not (0.<=self.start_s<=5.0 and 0.<self.duration_s<=2.0 and self.start_s+self.duration_s<=world.horizon+1e-8):
            raise ValueError('INTERVENTION_TIME_BOUNDS')
    @property
    def exposure_cost_m(self):return abs(self.delta_desired_mps)*self.duration_s

@dataclass
class World:
    scene_id:str
    agents:dict[str,LiveAgent]
    base_model:Fitted
    theta:list[float]
    static_map:Optional[StaticMap]
    plans:dict[str,int]
    intent_memory:dict[str,float]
    kind:str
    dt:float
    horizon:float
    exogenous_seed:str
    exogenous_scale_a:float
    exogenous_scale_omega:float
    step_index:int=0
    intervention:Optional[Intervention]=None
    history:list=field(default_factory=list)
    exo_log:list=field(default_factory=list)
    constraints:dict=field(default_factory=lambda:{'vehicle_overlap_frames':0,'any_overlap_frames':0,
       'vehicle_overlap_pair_steps':0,'vehicle_offroad_steps':0,'vehicle_map_steps':0,
       'near_collision_frames':0,'moving_vehicle_stop_steps':0,'moving_vehicle_steps':0,
       'accel_violations':0,'jerk_violations':0,'yaw_violations':0,'lateral_acc_violations':0})
    # R2 dynamics parameters + directed route, created from observed prefix and static map ONLY.
    r2_cfg:dict=field(default_factory=dict)
    r2_route:Optional[Route]=None
    r3_cfg:dict=field(default_factory=dict)
    r3_route:Optional[Route]=None
    # Do not infer anything from future labels: worlds receive Observation and static map only.

def _uniform01(scene,aid,k,ch,seed):
    dig=hashlib.sha256(f'{seed}|{scene}|{aid}|{k}|{ch}'.encode()).digest()
    return (int.from_bytes(dig[:8],'big')+.5)/(2**64)

def exogenous_input(world):
    """Indexed common noise: its keys/values are invariant under intervention.
    This is stronger than advancing two state-dependent PRNGs with same seed.
    """
    result={}
    for aid in sorted(world.agents):
        ka=2.*_uniform01(world.scene_id,aid,world.step_index,'a',world.exogenous_seed)-1.
        ko=2.*_uniform01(world.scene_id,aid,world.step_index,'omega',world.exogenous_seed)-1.
        result[aid]=(world.exogenous_scale_a*ka,world.exogenous_scale_omega*ko)
    return result

def initialize(observed_history:Observation,static_map:Optional[StaticMap],exogenous_state:dict,
               base_model:Fitted,theta:list[float],kind='JOINT',plan=None,horizon=6.0,
               r2_cfg=None,r2_route=None,r3_cfg=None,r3_route=None):
    if len(theta)!=N_THETA:raise ValueError('THETA_DIMENSION')
    if observed_history.dt<=0:raise ValueError('BAD_DT')
    st=initial_live(observed_history)
    local=static_map.corridor(observed_history) if static_map is not None else None
    plan=plan or {aid:1 for aid in st}
    world=World(observed_history.scene_id,st,base_model,list(map(float,theta)),local,
        dict(plan),{aid:float(plan.get(aid,1)-1) for aid in st},kind,
        observed_history.dt,float(horizon),str(exogenous_state['seed']),
        float(exogenous_state.get('scale_a',.025)),float(exogenous_state.get('scale_omega',.003)))
    world.r2_cfg=dict(r2_cfg or {})
    world.r2_route=r2_route
    world.r3_cfg=dict(r3_cfg or {})
    world.r3_route=r3_route
    _record(world)
    return world

def intervene(world:World,intervention:Intervention):
    intervention.validate(world)
    cf=copy.deepcopy(world);cf.intervention=intervention
    return cf

def _snapshot(world):
    return {aid:{'x':s.x,'y':s.y,'v':s.v,'yaw':s.yaw,'a':s.a,'omega':s.omega,
            'v_des':s.v_des,'kind':s.kind,'length':s.length,'width':s.width}
            for aid,s in sorted(world.agents.items())}

def _record(world):world.history.append({'k':world.step_index,'t_s':round(world.step_index*world.dt,6),'agents':_snapshot(world)})

def _vehicle_near_count(states):
    veh=[s for s in states.values() if s.kind in VEHICLES];cnt=0
    for i,a in enumerate(veh):
        for b in veh[i+1:]:
            if math.hypot(a.x-b.x,a.y-b.y)<.5*(a.length+b.length)+1.:cnt+=1
    return cnt

def _actions(world,exogenous):
    # Current simulated state, not observed future; endogeneity is recomputed each step.
    states=world.agents
    core=_controls(states,world.base_model,'C1',{},world.step_index*world.dt,.8)
    actions={}
    for aid,s in states.items():
        a,o,mode,cp,mass=core[aid]
        phi=risk_features(s,states)
        th=world.theta
        a+=sum(th[j]*float(phi[z]) for j,z in enumerate((0,1,3,4,7)))
        o+=th[5]*float(phi[4])+th[6]*float(phi[5])+th[7]*float(phi[8])
        if world.kind=='JOINT_MAP':
            aim=world.static_map.aligned_heading(s.x,s.y,s.yaw) if world.static_map is not None and s.kind in VEHICLES else None
            if aim is not None:o+=th[8]*clamp(wrap(aim-s.yaw),-.5,.5)
            # Persistent mode evolves from current simulated states and fixed joint hypothesis.
            current=float(world.intent_memory[aid]);target=world.plans.get(aid,1)-1
            interaction=float(phi[4]);new=.93*current+.07*target + .008*interaction*math.sin(s.yaw)
            world.intent_memory[aid]=clamp(new,-1.,1.)
            o+=th[9]*world.intent_memory[aid]
        if world.kind in ('R2_PROGRESS','R2_ROUTE','R2_FREE') and s.kind in VEHICLES:
            # No GT or future-derived desired speed: v_des was initialized from
            # the observed history and is propagated by the existing integrator.
            pg=float(world.r2_cfg.get('progress_gain',0.))
            a+=pg*clamp(s.v_des-s.v,-5.,5.)
            if world.kind=='R2_ROUTE' and world.r2_route is not None and aid=='AV':
                rg=float(world.r2_cfg.get('route_gain',0.))
                # Route geometry directly sets a yaw-rate control contribution,
                # unlike R1's collapsed latent route weights.
                target_yaw=route_heading(world.r2_route,s.x,s.y,s.v)
                o+=rg*clamp(wrap(target_yaw-s.yaw),-1.2,1.2)
        if world.kind in ('R3_STATE','R3_ROUTE','R3_FREE') and s.kind in VEHICLES:
            # All features depend on the *current* recursively simulated state.
            # We do not inject ground-truth relative speed, future route, or GT progress.
            a_change,_=conditional_control(s,states,world.static_map,world.r3_cfg.get('state_weights',(0.,0.,0.,0.)))
            a+=a_change
            if world.kind=='R3_ROUTE' and world.r3_route is not None and aid=='AV':
                o+=route_yaw_correction(s,world.r3_route,world.r3_cfg.get('route_gain',.7))
        na,no=exogenous[aid];a+=na;o+=no
        if world.intervention is not None and aid==world.intervention.target:
            iv=world.intervention;t=world.step_index*world.dt
            if iv.start_s-1e-9<=t<iv.start_s+iv.duration_s-1e-9:
                # Change desired-speed intent, NOT physical speed or position directly.
                # Existing C1 learner sees revised desired speed through its features,
                # plus an explicit bounded proportional response to the intent change.
                vcf=clamp(s.v_des+iv.delta_desired_mps,0.,34.)
                s_cf=replace(s,v_des=vcf)
                adjusted=_controls({**states,aid:s_cf},world.base_model,'C1',{},t,.8)[aid]
                a+=adjusted[0]-core[aid][0]+.42*(vcf-s.v_des)
        actions[aid]=(clamp(a,-4.5,2.2),clamp(o,-.65,.65),mode,cp,mass)
    return actions

def step(world_state:World,exogenous_input_values:dict):
    world=world_state
    if world.step_index>=int(round(world.horizon/world.dt)):raise ValueError('WORLD_HORIZON_EXCEEDED')
    if set(exogenous_input_values)!=set(world.agents):raise ValueError('EXOGENOUS_AGENT_KEYS_MISMATCH')
    old=world.agents
    actions=_actions(world,exogenous_input_values)
    # Predictive pairwise coordination (soft feasibility); integrated under hard kinematic constraints.
    if world.kind in ('JOINT','JOINT_MAP','R2_PROGRESS','R2_ROUTE','R3_STATE','R3_ROUTE'):
        actions,_=coordinated_actions(old,actions,
              world.static_map if world.kind=='JOINT_MAP' else None,
              risk_weight=.65,progress_weight=.24,map_weight=.20,iterations=1)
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
            if was.v>=2.:world.constraints['moving_vehicle_steps']+=1;world.constraints['moving_vehicle_stop_steps']+=int(s.v<.35)
            if world.static_map is not None:
                drive=world.static_map.is_drivable(s.x,s.y)
                if drive is not None:
                    world.constraints['vehicle_map_steps']+=1
                    world.constraints['vehicle_offroad_steps']+=int(not drive)
    world.agents=nxt
    world.exo_log.append({'k':world.step_index,'values':{aid:list(exogenous_input_values[aid]) for aid in sorted(old)}})
    world.step_index+=1
    _record(world)
    return world

def rollout(world:World,horizon=6.):
    w=copy.deepcopy(world);n=int(round(horizon/w.dt))
    if n>int(round(w.horizon/w.dt)):raise ValueError('REQUEST_OUTSIDE_HORIZON')
    for _ in range(n):step(w,exogenous_input(w))
    return w

def summary(world):
    n=max(1,world.step_index);c=world.constraints
    return {'scene_id':world.scene_id,'kind':world.kind,'n_steps':world.step_index,
       'vehicle_overlap_frame_rate':c['vehicle_overlap_frames']/n,
       'any_overlap_frame_rate':c['any_overlap_frames']/n,
       'vehicle_overlap_pair_steps':c['vehicle_overlap_pair_steps'],
       'near_collision_frame_rate':c['near_collision_frames']/n,
       'vehicle_offroad_rate':c['vehicle_offroad_steps']/c['vehicle_map_steps'] if c['vehicle_map_steps'] else None,
       'moving_vehicle_stop_fraction':c['moving_vehicle_stop_steps']/max(1,c['moving_vehicle_steps']),
       'accel_violations':c['accel_violations'],'jerk_violations':c['jerk_violations'],
       'yaw_violations':c['yaw_violations'],'lateral_acc_violations':c['lateral_acc_violations'],
       'map_available':c['vehicle_map_steps']>0}

def compare(world_0:World,world_delta:World,position_threshold_m=.05):
    if world_0.scene_id!=world_delta.scene_id or world_0.step_index!=world_delta.step_index:raise ValueError('UNPAIRED_WORLDS')
    if set(world_0.agents)!=set(world_delta.agents):raise ValueError('MISMATCHED_AGENT_MEMBERSHIP')
    # This compares the actual injected exogenous arrays, not just PRNG seed strings.
    exo_equal=world_0.exo_log==world_delta.exo_log
    per_agent={};time_first={};max_change=0.
    for aid in world_0.agents:
        vals=[math.hypot(a['agents'][aid]['x']-b['agents'][aid]['x'],a['agents'][aid]['y']-b['agents'][aid]['y'])
              for a,b in zip(world_0.history,world_delta.history)]
        per_agent[aid]={'final_position_delta_m':vals[-1],'max_position_delta_m':max(vals),
           'first_response_s':next((round(k*world_0.dt,6) for k,v in enumerate(vals) if v>position_threshold_m),None)}
        max_change=max(max_change,max(vals));time_first[aid]=per_agent[aid]['first_response_s']
    iv=world_delta.intervention
    prefix_end=round(iv.start_s/world_0.dt) if iv is not None else len(world_0.history)
    prefix_equal=all(world_0.history[k]==world_delta.history[k] for k in range(min(prefix_end+1,len(world_0.history))))
    targs=[] if iv is None else [aid for aid in per_agent if aid!=iv.target]
    return {'zero_intervention_exact':world_0.history==world_delta.history if iv is None or abs(iv.delta_desired_mps)<1e-12 else None,
      'pre_intervention_exact':prefix_equal,'exogenous_sequence_equal':exo_equal,
      'world_state_max_delta_m':max_change,
      'target_response_max_m':0. if iv is None else per_agent[iv.target]['max_position_delta_m'],
      'downstream_responding_agents':sum(per_agent[aid]['max_position_delta_m']>position_threshold_m for aid in targs),
      'max_downstream_delta_m':max([per_agent[aid]['max_position_delta_m'] for aid in targs],default=0.),
      'agent_responses':per_agent,'factual':summary(world_0),'counterfactual':summary(world_delta)}


def failure_indicator(factual:World,counterfactual:World):
    f=summary(factual);q=summary(counterfactual)
    d_overlap=q['vehicle_overlap_frame_rate']-f['vehicle_overlap_frame_rate']
    d_near=q['near_collision_frame_rate']-f['near_collision_frame_rate']
    d_map=(q['vehicle_offroad_rate']-f['vehicle_offroad_rate']) if q['vehicle_offroad_rate'] is not None and f['vehicle_offroad_rate'] is not None else None
    # Model-defined *worsening* event, not real accident or real planner failure.
    event=(d_overlap>=2./max(1,factual.step_index) or
           d_near>=3./max(1,factual.step_index) or
           (d_map is not None and d_map>=.02))
    sev=max(0.,d_overlap, .3*d_near, 0. if d_map is None else .5*d_map)
    return {'is_model_failure':bool(event),'severity':sev,'vehicle_overlap_rate_delta':d_overlap,
       'near_collision_rate_delta':d_near,'vehicle_offroad_rate_delta':d_map,
       'event_definition':'delta overlap >=2 frames or near >=3 frames or map offroad rate >=2pp',
       'not_real_accident_ground_truth':True}

def search_min_failure(factual:World,budget=12,starts=(.5,1.,2.),durations=(.5,1.,1.5),deltas=(-.5,-1.,-2.,-3.,-4.),target=None):
    if factual.step_index==0:factual=rollout(factual)
    base=factual
    veh=[aid for aid,s in factual.history[0]['agents'].items() if s['kind'] in VEHICLES]
    if not veh:return {'status':'INFEASIBLE_CERTIFIED','reason':'NO_MOTORIZED_AGENT','attempts':0,'frontier':[]}
    target=target or ('AV' if 'AV' in veh else veh[0])
    # Search on fixed finite and physically valid intent-shift intervention domain.
    seed_world=copy.deepcopy(base)
    seed_world.step_index=0;seed_world.history=base.history[:1];seed_world.exo_log=[]
    seed_world.agents={aid:replace(s,x=base.history[0]['agents'][aid]['x'],y=base.history[0]['agents'][aid]['y'],
       v=base.history[0]['agents'][aid]['v'],yaw=base.history[0]['agents'][aid]['yaw'],
       a=base.history[0]['agents'][aid]['a'],omega=base.history[0]['agents'][aid]['omega'],
       v_des=base.history[0]['agents'][aid]['v_des']) for aid,s in seed_world.agents.items()}
    seed_world.constraints={k:0 for k in seed_world.constraints}
    # Memory must be restored from initial hypothesis, not factual end state.
    seed_world.intent_memory={aid:float(seed_world.plans.get(aid,1)-1) for aid in seed_world.agents}
    cand=[]
    for st in starts:
        for dur in durations:
            for delta in deltas:
                iv=Intervention(target,float(delta),float(st),float(dur))
                try:iv.validate(seed_world)
                except ValueError:continue
                cand.append(iv)
    cand.sort(key=lambda z:(z.exposure_cost_m,z.start_s,z.duration_s,abs(z.delta_desired_mps)))
    grid_size=len(cand);frontier=[];attempts=[];found=None
    # Evaluate only first B candidates; right-censor unsearched cost range.
    for iv in cand[:max(0,int(budget))]:
        cf=rollout(intervene(seed_world,iv),seed_world.horizon)
        d=compare(base,cf)
        hazard=failure_indicator(base,cf)
        row={'target':iv.target,'start_s':iv.start_s,'duration_s':iv.duration_s,
          'delta_desired_mps':iv.delta_desired_mps,'cost_intent_exposure_m':iv.exposure_cost_m,
          'severity':hazard['severity'],'event':hazard['is_model_failure'],
          'world_max_position_delta_m':d['world_state_max_delta_m'],
          'downstream_responding_agents':d['downstream_responding_agents'],
          'exo_equal':d['exogenous_sequence_equal'],'pre_intervention_equal':d['pre_intervention_exact'],
          'vehicle_overlap_delta':hazard['vehicle_overlap_rate_delta'],
          'offroad_delta':hazard['vehicle_offroad_rate_delta']}
        attempts.append(row)
        # All evaluated candidates retained for frontier; don't stop after a found event.
        if row['event'] and (found is None or (row['cost_intent_exposure_m'],-row['severity']) < (found['cost_intent_exposure_m'],-found['severity'])):found=row
    for row in sorted(attempts,key=lambda z:z['cost_intent_exposure_m']):
        if not any(x['cost_intent_exposure_m']<=row['cost_intent_exposure_m'] and x['severity']>=row['severity'] and
                  (x['cost_intent_exposure_m']<row['cost_intent_exposure_m'] or x['severity']>row['severity']) for x in attempts):frontier.append(row)
    # Note: a found candidate is an upper bound ONLY within the finite searched grid,
    # and is an upper bound on continuous-domain min if the event semantics transfer.
    status='FOUND' if found is not None else 'NOT_FOUND_WITHIN_BUDGET'
    return {'status':status,'scene_id':base.scene_id,'target':target,'budget':int(budget),'attempts':len(attempts),
      'candidate_grid_size':grid_size,'grid_fully_searched':len(attempts)==grid_size,
      'best_found_cost_upper_bound_m':None if found is None else found['cost_intent_exposure_m'],
      'best_found_intervention':found,'frontier':frontier,'attempt_details':attempts,
      'censoring':'NONE_FOR_FINITE_GRID' if len(attempts)==grid_size else 'RIGHT_CENSORED_UNTESTED_CANDIDATES',
      'not_a_global_nonexistence_certificate':True}
