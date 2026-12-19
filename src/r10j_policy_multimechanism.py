"""R10J real-AV2-ready S17/PT20 multi-mechanism search, no surrogate oracle.

Changes R10I candidate construction to the EGO HEADING frame and adds
observed-relative-motion intersection/arrival and two-actor proposals.
Inherits R10H/R10I fully charged PT20 evaluator and discovery/refinement.
The CAL-supported model set and S17 policy are supplied by the caller;
no risk labels, DEV future, or known successful candidate enter proposals.
No claim of real-AV2 performance is made by this implementation alone.
"""
from __future__ import annotations
import math,time
from dataclasses import dataclass
from r10i_multimechanism_frontier import DualMechanismFrontier
from r10_graph_dynamics import ContinuousDo
from r10d_frontier import ValidatedBoundarySearch
from s3s4_closedloop import VEHICLES

class PolicyConditionedMultiMechanismFrontier(DualMechanismFrontier):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=()):
        super().__init__(seed,evaluator,out_dir,config,credible_set)
        self.pin['method']='R10J_POLICY_CONDITIONED_MULTI_MECHANISM_PT20'
        self.pin['geometry']='ego_heading_frame_relative_motion'
        self.pin['seed_families']='longitudinal_brake_accel_lateral_conflict_twoactor'
        self.pin['PT20_frozen_by_evaluator']=True
        self.pin['S17_policy_identity_frozen_by_evaluator']=True
        self.pin['no_DEV_risk_oracle_in_candidates']=True
        self.file=self.out/'R10J_POLICY_MULTI_MECHANISM_LEDGER.json'
        if self.file.exists():
            import json
            self.data=json.loads(self.file.read_text())
            if self.data['pin']!=self.pin:raise RuntimeError('R10J_RESUME_CONFIG_OR_SCIENCE_MISMATCH')
        else:self.data={'pin':self.pin,'records':[],'last_cpu_censor':None}
        self._proposal_cpu=float(self.data.get('proposal_cpu_s',0.))

    def _observed_targets(self):
        ego=self.seed.agents['AV'];u=(math.cos(ego.yaw),math.sin(ego.yaw));v=(-u[1],u[0])
        out={'forward':[],'side':[],'crossing':[]}
        vel_ego=(ego.v*u[0],ego.v*u[1])
        for aid,s in self.seed.agents.items():
            if aid=='AV' or s.kind not in VEHICLES:continue
            d=(s.x-ego.x,s.y-ego.y)
            lng=d[0]*u[0]+d[1]*u[1];lat=d[0]*v[0]+d[1]*v[1]
            dv=(s.v*math.cos(s.yaw)-vel_ego[0],s.v*math.sin(s.yaw)-vel_ego[1])
            dvlong=dv[0]*u[0]+dv[1]*u[1]
            dvlateral=dv[0]*v[0]+dv[1]*v[1]
            tclosest=max(0.,min(5.,-(lng*dvlong+lat*dvlateral)/max(.1,dvlong*dvlong+dvlateral*dvlateral)))
            closest=math.hypot(lng+dvlong*tclosest,lat+dvlateral*tclosest)
            closing=max(0.,-dvlong)
            ttc=max(0.,lng-4.5)/max(.2,closing) if lng>0 else 1e4
            row={'aid':aid,'long':lng,'lat':lat,'closing':closing,'ttc':ttc,
                 'tclosest':tclosest,'closest':closest,'relative_y':dvlateral}
            if -2<lng<40 and abs(lat)<2.7:out['forward'].append(row)
            if -5<lng<30 and 2.7<=abs(lat)<9:out['side'].append(row)
            if -12<lng<40 and closest<9 and tclosest>0 and abs(dvlateral)>.4:
                out['crossing'].append(row)
        out['forward'].sort(key=lambda r:(r['ttc'],abs(r['long'])))
        out['side'].sort(key=lambda r:(abs(r['long'])+.25*abs(r['lat']),abs(r['lat'])))
        out['crossing'].sort(key=lambda r:(r['closest'],r['tclosest']))
        return out

    def _discovery_norecurse(self,i):
        targets=self._observed_targets();mode=i%8;rank=(i//8)%3
        forward=targets['forward'];side=targets['side'];cross=targets['crossing']
        z=[]
        if mode in (0,2,6) and forward:
            r=forward[rank%min(len(forward),3)]
            if mode==0:
                mag=min(2.5,1.25+.12*r['closing']+1.5/(3.+max(0.,r['long'])))
                fam='YIELD_BRAKE'
            elif mode==2:
                mag=min(2.5,.5+.08*r['closing']+.3/(1.+max(0.,r['long'])))
                fam='SPEED_INTENT'
            else:
                mag=min(2.5,1.4+.14*r['closing']);fam='ARRIVAL_SHIFT'
            start=min(1.4,max(0.,r['ttc']-2.4)) if r['ttc']<10 else .15
            duration=min(2.5,self.seed.horizon-start)
            z=[ContinuousDo(r['aid'],fam,mag,start,duration)]
        elif mode in (1,4) and side:
            r=side[rank%min(len(side),3)]
            mag=math.copysign(min(.18,.07+.012*abs(r['lat'])+.012*abs(r['relative_y'])),-r['lat'])
            start=max(0.,min(1.5,.25*(abs(r['long'])-4)/max(1.,self.seed.agents['AV'].v)))
            z=[ContinuousDo(r['aid'],'LATERAL_BIAS',mag,start,min(2.2,self.seed.horizon-start))]
        elif mode==3 and cross:
            r=cross[rank%min(len(cross),3)]
            mag=max(-2.5,min(2.5, .5+.15*max(0.,4.-r['tclosest'])))
            start=max(0.,min(self.seed.horizon-.4,r['tclosest']-.8))
            z=[ContinuousDo(r['aid'],'ARRIVAL_SHIFT',mag,start,
                            min(1.8,self.seed.horizon-start))]
        elif mode==5 and forward and side:
            a=forward[0];b=side[0]
            if a['aid']!=b['aid']:
                z=[ContinuousDo(a['aid'],'YIELD_BRAKE',min(2.5,1.5+.1*a['closing']),0.,min(1.8,self.seed.horizon)),
                   ContinuousDo(b['aid'],'LATERAL_BIAS',math.copysign(.12,-b['lat']),
                                .1,min(1.7,self.seed.horizon-.1))]
        if z:
            try:
                for q in z:q.validate(self.seed)
                return tuple(z)
            except ValueError:pass
        # Observed-state TTC/Conflict search fallback; no label leak.
        return ValidatedBoundarySearch._baseline(self,'CONFLICT' if i%2 else 'TTC',i)

    def run(self):
        summary=super().run()
        summary['method']='R10J_POLICY_CONDITIONED_MULTI_MECHANISM_PT20'
        summary['observed_ego_frame_candidates']=True
        summary['S17_PT20_delegated_to_frozen_caller']=True
        summary['policy_conditional_hypothesis_not_policy_invariance']=True
        summary['all_candidate_queries_budgeted']=True
        return summary
