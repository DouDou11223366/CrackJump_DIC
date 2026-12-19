"""S17 action-level active-constraint planner. Genuine sampled closed-loop control.

Distinct from S16, every time step logs reference feasibility, *physical slack*,
active-constraint reasons and realized branch. Active projection is defined by
an infeasible S7 action and adoption of a distinct fully checked feasible action.
The bounded peer ensemble is deterministic sensitivity, NOT calibrated safety.
"""
from __future__ import annotations
import math
from collections import Counter
from dataclasses import dataclass
from s3s4_closedloop import VEHICLES, clamp
from s7_planners import ProgressPlanner, _integrate_proxy
from s6_planner import _constant_peer
from s5s6_event_risk import pair_at
from s12_road import footprint

VERSION='S17_ACTIVE_SET_PHYSICAL_CONSTRAINT_LOG_V1'
LIMITS={'accel_min_mps2':-4.5,'accel_max_mps2':2.2,'yaw_rate_max_rps':.65,
        'jerk_max_mps3':8.,'lateral_accel_max_mps2':3.5,'speed_max_mps':34.,
        'peer_min_obb_gap_m':.35}

@dataclass(frozen=True)
class ActiveSetPlanner:
    name:str='S17_ACTIVE_SET_CV'
    horizon_s:float=1.
    sample_dt:float=.1
    peer_accel_envelope_mps2:float=0.
    min_progress_fraction:float=.90
    max_peers:int=12

    def _evaluate(self,world,a,w,peers):
        ego=world.agents['AV'];m=world.static_map
        slacks={'ACCEL_MIN':a+4.5,'ACCEL_MAX':2.2-a,
                'YAW_RATE':.65-abs(w),'JERK':8.*world.dt-abs(a-ego.a),
                'LATERAL_ACCEL':math.inf,'SPEED':math.inf,'ROAD_FOOTPRINT':math.inf,
                'PEER_GAP_CV':math.inf}
        if self.peer_accel_envelope_mps2>0:slacks['PEER_GAP_BOUNDED']=math.inf
        reasons=[];unknown=[];tested_steps=0;progress=0.;max_lat=0.;min_gap=math.inf
        for k in ('ACCEL_MIN','ACCEL_MAX','YAW_RATE','JERK'):
            if slacks[k]<-1.e-8:reasons.append(k)
        if reasons:
            return self._result(slacks,reasons,unknown,tested_steps,progress,max_lat,min_gap)
        q={'x':ego.x,'y':ego.y,'yaw':ego.yaw,'v':ego.v,
           'length':ego.length,'width':ego.width,'kind':ego.kind}
        steps=round(self.horizon_s/self.sample_dt)
        if abs(steps*self.sample_dt-self.horizon_s)>1e-8:raise ValueError('S17_BAD_CONTROL_GRID')
        for k in range(1,steps+1):
            dt=self.sample_dt;t=k*dt
            lateral=max(.5,q['v'],q['v']+a*dt)*abs(w)
            slacks['LATERAL_ACCEL']=min(slacks['LATERAL_ACCEL'],3.5-lateral)
            if lateral>3.5+1e-8:reasons.append('LATERAL_ACCEL');break
            nxt=_integrate_proxy(q,a,w,dt)
            slacks['SPEED']=min(slacks['SPEED'],34.-nxt['v'],nxt['v'])
            if not (0<=nxt['v']<=34.+1e-8):reasons.append('SPEED');break
            progress+=math.hypot(nxt['x']-q['x'],nxt['y']-q['y']);q=nxt;max_lat=max(max_lat,lateral)
            road=footprint(q,m)
            if road['state'] is None:unknown.append('ROAD_FOOTPRINT');break
            margin=road.get('signed_footprint_margin_m')
            if margin is not None:slacks['ROAD_FOOTPRINT']=min(slacks['ROAD_FOOTPRINT'],margin)
            if road['state'] is True:reasons.append('ROAD_FOOTPRINT');break
            for p in peers:
                pv=_constant_peer(p,t)
                gap=pair_at(q,pv)['signed_gap_m'];min_gap=min(min_gap,gap)
                slacks['PEER_GAP_CV']=min(slacks['PEER_GAP_CV'],gap-.35)
                if gap<.35-1.e-8:reasons.append('PEER_GAP_CV');break
                if self.peer_accel_envelope_mps2>0:
                    # Exogenous scenarios share physical timestamps and bounded
                    # 1D longitudinal acceleration; no stochastic sampling.
                    for sign in (-1.,1.):
                        acc=sign*self.peer_accel_envelope_mps2
                        signed_dist=p.v*t+.5*acc*t*t
                        pj={**pv,'x':p.x+signed_dist*math.cos(p.yaw),
                            'y':p.y+signed_dist*math.sin(p.yaw),
                            'v':max(0.,p.v+acc*t)}
                        gp=pair_at(q,pj)['signed_gap_m']
                        slacks['PEER_GAP_BOUNDED']=min(slacks['PEER_GAP_BOUNDED'],gp-.35)
                        if gp<.35-1.e-8:reasons.append('PEER_GAP_BOUNDED');break
                    if reasons:break
            if reasons:break
            tested_steps=k
        return self._result(slacks,reasons,unknown,tested_steps,progress,max_lat,min_gap)

    @staticmethod
    def _result(slacks,reasons,unknown,steps,progress,max_lat,min_gap):
        def clean(x):return None if not math.isfinite(x) else round(float(x),8)
        return {'feasible':not reasons and not unknown,'violation_codes':sorted(set(reasons)),
            'unknown_codes':sorted(set(unknown)),'margins_physical_units':{k:clean(v) for k,v in slacks.items()},
            'checked_steps':steps,'projected_progress_m':progress,
            'max_lateral_accel_mps2':max_lat,
            'min_peer_obb_gap_m':clean(min_gap)}

    def decide(self,world,nominal):
        if 'AV' not in world.agents:return None
        ego=world.agents['AV'];a0,w0=map(float,nominal['AV'][:2]);
        ref=ProgressPlanner().decide(world,nominal)
        ar=float(ref['a']) if ref else a0;wr=float(ref['omega']) if ref else w0
        common={'ego':'AV','nominal_a':a0,'nominal_omega':w0,
            'reference_s7_a':ar,'reference_s7_omega':wr,
            'planner_version':VERSION,'peer_model':'CONSTANT_VELOCITY'+('_PLUS_ACCEL_ENVELOPE' if self.peer_accel_envelope_mps2 else ''),
            'future_GT_used':False,'not_production_ADS':True,
            'continuous_time_safety_certified':False}
        def unavailable(reason,branch='MAP_OR_STATE_UNKNOWN',ref_check=None):
            return {**common,'a':clamp(a0,-4.5,2.2),'omega':clamp(w0,-.65,.65),
                'decision_branch':branch,'reference_action_feasible':None,
                'reference_feasibility':ref_check,'active_constraints':[],
                'n_candidates':0,'n_feasible':0,'adopted_candidate':False,
                'no_feasible_candidate':True,'fallback_reason':reason,
                'fallback_control_not_certified_safe':True,'action_delta_a_mps2':None,
                'action_delta_omega_rps':None}
        if ref is None:return unavailable('S7_REFERENCE_UNAVAILABLE')
        if world.static_map is None:return unavailable('MAP_UNAVAILABLE')
        if not all(map(math.isfinite,(ego.x,ego.y,ego.yaw,ego.v,ego.a,ego.omega))) or not 0<=ego.v<=34.:
            return unavailable('INITIAL_KINEMATICS_INVALID')
        road0=footprint({'x':ego.x,'y':ego.y,'yaw':ego.yaw,'v':ego.v,
             'length':ego.length,'width':ego.width,'kind':ego.kind},world.static_map)
        if road0['state'] is None:return unavailable('INITIAL_ROAD_UNKNOWN')
        if road0['state'] is True:return unavailable('INITIAL_FOOTPRINT_OFFROAD','FALLBACK')
        peers=sorted((p for aid,p in world.agents.items() if aid!='AV' and p.kind in VEHICLES
            and math.hypot(p.x-ego.x,p.y-ego.y)<55.),
            key=lambda p:(math.hypot(p.x-ego.x,p.y-ego.y),p.aid))[:self.max_peers]
        check=self._evaluate(world,ar,wr,peers)
        if check['feasible'] and check['checked_steps']==round(self.horizon_s/self.sample_dt):
            return {**common,'a':ar,'omega':wr,'decision_branch':'DIRECT_ACCEPT',
                'reference_action_feasible':True,'reference_feasibility':check,'active_constraints':[],
                'adopted_candidate':True,'no_feasible_candidate':False,'fallback_reason':None,
                'n_candidates':1,'n_feasible':1,'reference_action_exact':True,
                'action_delta_a_mps2':0.,'action_delta_omega_rps':0.,
                'predicted_progress_m':check['projected_progress_m']}
        active=check['violation_codes']+check['unknown_codes']
        if check['unknown_codes']:
            return unavailable('REFERENCE_CONSTRAINT_UNKNOWN','MAP_OR_STATE_UNKNOWN',check)
        def bounded(vals,lo,hi):return sorted(set(round(clamp(v,lo,hi),6) for v in vals))
        # Work near actual reference and current observed acceleration. Structural
        # Pareto preference: hard constraints -> progress floor -> min action change.
        agrid=bounded([ar,ego.a,a0,ar-.2,ar+.2,ar-.4,ar+.4,ar-.8,ar+.8,ego.a-.4,ego.a+.4,-1.],-4.5,2.2)
        wgrid=bounded([wr,ego.omega,w0,wr-.03,wr+.03,wr-.08,wr+.08,0.],-.65,.65)
        feasible=[];rejected=Counter();tested=0
        for a in agrid:
            for w in wgrid:
                tested+=1;res=self._evaluate(world,a,w,peers)
                if not res['feasible'] or res['checked_steps']<round(self.horizon_s/self.sample_dt):
                    for c in res['violation_codes']+res['unknown_codes']:rejected[c]+=1
                    continue
                feasible.append((a,w,res))
        if not feasible:
            return {**unavailable('NO_FEASIBLE_TRAJECTORY','NO_FEASIBLE_CANDIDATE',check),
                'reference_action_feasible':False,'active_constraints':active,
                'n_candidates':tested,'n_feasible':0,'reject_causes':dict(rejected)}
        maxprog=max(x[2]['projected_progress_m'] for x in feasible)
        required=self.min_progress_fraction*min(maxprog, min(max(ego.v,0.),max(ego.v_des,0.))*self.horizon_s)
        selected=[x for x in feasible if x[2]['projected_progress_m']+1e-9>=required]
        if not selected:selected=feasible
        a,w,chosen=min(selected,key=lambda x:( (x[0]-ar)**2+4*(x[1]-wr)**2,
            -x[2]['projected_progress_m'],abs(x[0]-ar)+abs(x[1]-wr),x[0],x[1]))
        return {**common,'a':a,'omega':w,'decision_branch':'ACTIVE_PROJECTION',
            'reference_action_feasible':False,'reference_feasibility':check,
            'active_constraints':active,'adopted_candidate':True,
            'no_feasible_candidate':False,'fallback_reason':None,
            'n_candidates':tested,'n_feasible':len(feasible),'reject_causes':dict(rejected),
            'reference_action_exact':False,'adopted_action_feasibility':chosen,
            'progress_floor_m':required,'predicted_progress_m':chosen['projected_progress_m'],
            'action_delta_a_mps2':a-ar,'action_delta_omega_rps':w-wr,
            'action_modification_norm':math.hypot(a-ar,2*(w-wr))}
