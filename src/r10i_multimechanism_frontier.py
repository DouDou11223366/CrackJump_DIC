"""R10I dual-mechanism physically legal seeds + event-conditioned contraction.

Addresses R10H's single-mechanism (front-brake) prior. Every lateral/longitudinal
seed pays a complete model-set risk evaluation; no oracle event labels used by
proposal. Subsequent contraction is inherited from the R10H event-conditional
refinement. Designed for ORIGINAL S17/PT20 evaluator, but *this* benchmark
is a controlled simulator, and any AV2 gain remains unproven.
"""
from __future__ import annotations
from pathlib import Path
import json,math
from r10h_physics_seeded_frontier import PhysicsSeededEventFrontier
from r10d_frontier import ValidatedBoundarySearch
from r10_graph_dynamics import ContinuousDo
from s3s4_closedloop import VEHICLES

class DualMechanismFrontier(PhysicsSeededEventFrontier):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=()):
        super().__init__(seed,evaluator,out_dir,config,credible_set)
        self.pin['method']='R10I_MULTIMECHANISM_FRONTIER'
        self.pin['initialization']='observed_forward_brake_and_nearby_lateral_cut_in'
        self.pin['no_future_or_counterfactual_labels_in_proposal']=True
        self.file=self.out/'R10I_MULTIMECHANISM_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text())
            if self.data['pin']!=self.pin:raise RuntimeError('R10I_RESUME_PIN_MISMATCH')
        else:self.data={'pin':self.pin,'records':[],'last_cpu_censor':None}
        self._proposal_cpu=float(self.data.get('proposal_cpu_s',0.))

    def _target_sets(self):
        ego=self.seed.agents['AV']
        same=[];side=[]
        for aid,s in self.seed.agents.items():
            if aid=='AV' or s.kind not in VEHICLES:continue
            dx=s.x-ego.x;dy=s.y-ego.y
            if -2.<dx<36. and abs(dy)<2.6:
                same.append((max(.1,dx),aid))
            if -3.<dx<26. and 2.6<=abs(dy)<7.0:
                side.append((abs(dx)+.30*abs(dy),aid,dy))
        same.sort();side.sort()
        return same,side

    @staticmethod
    def event_signature(record):
        # Unlike R10F, explicitly preserve the triggering agent identity in
        # the mechanism signature. Reducing cost for an entirely different
        # agent's event must not count as contraction of one physical frontier.
        return tuple(sorted((name,tuple(sorted(v.get('new_event_types',()))),
                            v.get('first_event_actor'))
            for name,v in record['full']['model_records'].items()
            if v.get('considered_in_CAL_supported_set',True) and
               v.get('new_failure_indicator') is True))

    def _discovery_norecurse(self,i):
        same,side=self._target_sets()
        kind=i%6
        if kind in (0,2) and same:
            aid=same[(i//6)%min(2,len(same))][1]
            z=ContinuousDo(aid,'YIELD_BRAKE',2.5 if kind==0 else 1.8,
                           0. if kind==0 else .2,2.5 if kind==0 else 2.1)
        elif kind in (1,3) and side:
            _,aid,dy=side[(i//6)%min(2,len(side))]
            sign=-1. if dy>0 else 1.
            z=ContinuousDo(aid,'LATERAL_BIAS',sign*(.18 if kind==1 else .14),
                           0. if kind==1 else .15,1.5 if kind==1 else 2.0)
        else:
            # Only observed-state TTC/Conflict proposals. No preknown success.
            return ValidatedBoundarySearch._baseline(self, 'CONFLICT' if i%2 else 'TTC',i)
        z.validate(self.seed)
        return (z,)

    def _discovery(self,i):return self._discovery_norecurse(i)

    def run(self):
        result=super().run()
        result['method']='R10I_MULTIMECHANISM_FRONTIER'
        result['two_phenomenological_seed_families']=True
        result['all_model_set_queries_budgeted']=True
        return result
