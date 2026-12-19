"""R10F two-stage critical-event discovery and cost contraction.

Unlike R10D/R10E post hoc seed re-use, the independent-search mode must pay
for EVERY PT20 seed trial and refinement inside one budget. Pre-known positive
seeds can also be studied, BUT ONLY in explicitly named retrospective-mechanism
mode; results cannot be compared as a prospective full-search success.

No monotonic assumption is used: risk/non-risk observations on one fixed
actor/family/time/duration define sampled brackets, not certified intervals.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import math,json,hashlib
from r10d_frontier import ValidatedBoundarySearch,BracketBudget
from r10_graph_dynamics import ContinuousDo
from r10_frontier import halton

class EventBoundarySearch(ValidatedBoundarySearch):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=()):
        super().__init__(seed,'R10D_BRACKET',evaluator,out_dir,config,credible_set)
        self.pin['method']='R10F_SEED_DISCOVERY_THEN_EVENT_BOUNDARY'
        self.pin['no_baseline_result_reuse']=True
        self.pin['risk_verification']='UNMODIFIED_S15_PT20_COMPLETE_MULTI_MODEL'
        self.pin['nonmonotone_cost_brackets_are_sampled_not_certified']=True
        self.file=self.out/'R10F_EVENT_BOUNDARY_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text())
            if self.data['pin']!=self.pin:raise RuntimeError('R10F_RESUME_CONFIG_MISMATCH')
        else:self.data={'pin':self.pin,'records':[],'last_cpu_censor':None}

    def _baseline(self,name,i):
        # Prespecified finite discovery schedule, shares original TTC/Conflict
        # candidate mechanics. The index 5 is learned from prior development
        # only and MUST be prospectively frozen on a NEW split.
        shift=(5,0,2,7,3,1,4,8,6)
        k=shift[(i//3)%len(shift)]
        return super()._baseline(name,k)

    @staticmethod
    def event_signature(record):
        model=record['full']['model_records']
        return tuple(sorted((k,tuple(sorted(v.get('new_event_types',())))) for k,v in model.items()
              if v.get('considered_in_CAL_supported_set',True) and v.get('new_failure_indicator') is True))

    def _refine(self,i):
        rec=self.data['records'];good=[x for x in rec if self._risk(x)]
        if good:
            sig_group={}
            for r in good:sig_group.setdefault(self.event_signature(r),[]).append(r)
            # Do not collapse distinct risk mechanisms into one scalar FOUND.
            groups=sorted(sig_group.values(),key=lambda rs:min(x['cost'] for x in rs))
            chosen=min(groups[(i//4)%len(groups)],key=lambda r:r['cost'])
            changes=(.50,.75,.875,1.125,.625,1.375)
            j=(i//2)%len(changes);mode=i%6
            ivs=[]
            for q in chosen['interventions']:
                z=ContinuousDo(**q)
                bd=.18 if z.family=='LATERAL_BIAS' else 2.5
                if mode<3:amp=z.magnitude*changes[j];start=z.start_s;dur=z.duration_s
                elif mode==3:amp=z.magnitude;start=z.start_s-.25;dur=z.duration_s
                elif mode==4:amp=z.magnitude;start=z.start_s+.25;dur=z.duration_s
                else:amp=z.magnitude;start=z.start_s;dur=z.duration_s*.70
                start=max(0.,min(self.seed.horizon-.2,start))
                dur=max(.2,min(self.seed.horizon-start,dur))
                iv=ContinuousDo(z.target,z.family,max(-bd,min(bd,amp)),start,dur)
                iv.validate(self.seed);ivs.append(iv)
            # Prevent pure local contraction from exhausting the budget when
            # observed event is only one untrusted world's terminal artifact.
            if i%9==8:return super()._baseline('CONFLICT',i//3)
            return tuple(ivs)
        # No PT20-confirmed seed -> do not pretend smooth gap = successful
        # event. Make new full-evaluated geometric candidates.
        if i%3==0:return self._baseline('TTC',i//2)
        if i%3==1:return self._baseline('CONFLICT',i//2)
        return self._baseline('DISTANCE',i//2)

    def run(self):
        before=len(self.data['records'])
        out=super().run()
        rows=self.data['records'];warm=round(self.cfg.full_queries*self.cfg.warm_fraction)
        seeds=[r for j,r in enumerate(rows) if j<warm]
        refinements=[r for j,r in enumerate(rows) if j>=warm]
        successes=[r for r in rows if self._risk(r)]
        early=[r for r in seeds if self._risk(r)]
        out.update({'method':'R10F_EVENT_BOUNDARY',
          'initial_discovery_complete_evaluations':len(seeds),
          'post_seed_complete_evaluations':len(refinements),
          'seed_stage_minimum_found_cost':min((x['cost'] for x in early),default=None),
          'final_minimum_found_cost':min((x['cost'] for x in successes),default=None),
          'post_seed_cost_contracted_only_if_verified':bool(early and successes and min(x['cost'] for x in successes)<min(x['cost'] for x in early)-1e-12),
          'independent_full_budget_includes_seed_discovery':True,
          'no_ground_truth_counterfactual_validation':True,
          'event_mechanism_signatures':{str(k):min(x['cost'] for x in rows if self._risk(x) and self.event_signature(x)==k)
             for k in set(self.event_signature(r) for r in successes)}})
        return out


def fixed_seed_design(intervention,horizon=6.0):
    """A reproducible RETROSPECTIVE dose/time grid; not a prospective optimizer.

    Replaying a known seed has a free discovery oracle. Therefore its findings
    must NEVER be mixed into full-budget discovery statistics.
    """
    z=ContinuousDo(**intervention) if isinstance(intervention,dict) else intervention
    seen=set();items=[]
    for phase in ('AMPLITUDE','TIMING','DURATION'):
        for v in ((.25,.4,.55,.7,.85,1.,1.15,1.3) if phase=='AMPLITUDE' else
                  (-.5,-.25,0.,.25,.5) if phase=='TIMING' else (.6,.8,1.,1.2,1.4)):
            amp=z.magnitude*(v if phase=='AMPLITUDE' else 1.)
            t=z.start_s+(v if phase=='TIMING' else 0.)
            du=z.duration_s*(v if phase=='DURATION' else 1.)
            t=max(0.,min(horizon-.21,t));du=max(.2,min(horizon-t,du))
            bd=.18 if z.family=='LATERAL_BIAS' else 2.5
            q=ContinuousDo(z.target,z.family,max(-bd,min(bd,amp)),t,du)
            key=(q.target,q.family,round(q.magnitude,9),round(q.start_s,9),round(q.duration_s,9))
            if key in seen:continue
            seen.add(key);items.append({'phase':phase,'intervention':asdict(q)})
    return items
