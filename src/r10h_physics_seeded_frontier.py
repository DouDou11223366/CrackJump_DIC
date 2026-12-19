"""Physics-informed seed discovery and PT20-only verified local cost contraction.

Input: observed-state geometry, a frozen World, and evaluator returning FULL model
risk evidence. No known positive from historical DEV is ever supplied for free.
Every seed/refinement is one fully charged, independent model-set evaluation.

R10H controlled-simulator validation does NOT make it a proven AV2 method.
"""
from __future__ import annotations
import json,math,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from r10f_event_boundary import EventBoundarySearch
from r10d_frontier import fingerprint
from r10_graph_dynamics import ContinuousDo
from r10_frontier import halton,cost
from s3s4_closedloop import VEHICLES

class PhysicsSeededEventFrontier(EventBoundarySearch):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=()):
        super().__init__(seed,evaluator,out_dir,config,credible_set)
        self.pin['method']='R10H_PHYSICS_SEEDED_ACTIVE_BOUNDARY'
        self.pin['all_positive_seeds_budgeted']=True
        self.pin['no_monotone_boundary_certificate']=True
        self.file=self.out/'R10H_PHYSICS_SEEDED_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text())
            if self.data['pin']!=self.pin:raise RuntimeError('R10H_SCIENCE_PIN_MISMATCH')
        else:self.data={'pin':self.pin,'records':[],'last_cpu_censor':None}
        self._proposal_cpu=float(self.data.get('proposal_cpu_s',0.))

    def _geometry_targets(self):
        ego=self.seed.agents['AV'];ux,uy=math.cos(ego.yaw),math.sin(ego.yaw)
        rows=[]
        for aid,s in self.seed.agents.items():
            if aid=='AV' or s.kind not in VEHICLES:continue
            dx,dy=s.x-ego.x,s.y-ego.y
            lng=dx*ux+dy*uy;lat=-dx*uy+dy*ux
            rel_speed=max(0.,ego.v-s.v)
            ttc=(lng-4.5)/max(rel_speed,.5) if lng>0 else 1e5
            # Geometric urgency; closeness is a prior, NOT a risk certificate.
            urgency=max(0.,min(1.,35./max(7.,lng)))*max(0.,1.-abs(lat)/4.)
            rows.append((urgency,-ttc,-lng,aid,lat))
        return sorted(rows,reverse=True)

    def _discovery(self,i):
        targets=self._geometry_targets()
        if not targets:return self._baseline('TTC',i)
        # First seed: a physically legal, high-contrast braking experiment for
        # the nearest forward conflict vehicle; no success evidence is assumed.
        k=(i//4)%min(3,len(targets));aid=targets[k][3]
        if i%4==0:magnitude,start,duration,fam=(2.5,0.,2.5,'YIELD_BRAKE')
        elif i%4==1:magnitude,start,duration,fam=(2.,.25,2.2,'YIELD_BRAKE')
        elif i%4==2:magnitude,start,duration,fam=(1.5,.15,2.0,'YIELD_BRAKE')
        else:return self._baseline(('TTC','CONFLICT','DISTANCE')[(i//4)%3],i)
        z=ContinuousDo(aid,fam,magnitude,start,duration)
        try:z.validate(self.seed);return (z,)
        except ValueError:return self._baseline('TTC',i)

    @staticmethod
    def _same_control_axis(a,b):
        return (a.target,a.family,round(a.start_s,5),round(a.duration_s,5))==(b.target,b.family,round(b.start_s,5),round(b.duration_s,5))

    def _refine(self,i):
        begin=time.process_time();before=self._proposal_cpu
        try:return self._refine_impl(i)
        finally:
            elapsed=time.process_time()-begin
            nested=self._proposal_cpu-before
            self._proposal_cpu+=max(0.,elapsed-nested)

    def _refine_impl(self,i):
        good=[r for r in self.data['records'] if self._risk(r)]
        if not good:return self._discovery(i)
        # Separate risk mechanisms; this method never relabels changes in
        # mechanism signature as contraction of an earlier event.
        groups={}
        for r in good:groups.setdefault(self.event_signature(r),[]).append(r)
        chosen_group=sorted(groups.values(),key=lambda rows:min(r['cost'] for r in rows))[(i//7)%len(groups)]
        best=min(chosen_group,key=lambda r:r['cost'])
        if len(best['interventions'])!=1:return super()._refine(i)
        z=ContinuousDo(**best['interventions'][0]);abs_m=abs(z.magnitude)
        if abs_m<1e-8:return self._discovery(i)
        # Observed lower-cost negative, same timing + target + family, allows
        # a *sampled* local bracket. No global monotonicity is asserted.
        lower=[]
        for r in self.data['records']:
            if r['full']['status']!='NO_FOUND_WITHIN_BUDGET' or len(r['interventions'])!=1:continue
            a=ContinuousDo(**r['interventions'][0]);
            if self._same_control_axis(a,z) and abs(a.magnitude)<abs_m:lower.append(abs(a.magnitude))
        lo=max(lower) if lower else 0.
        amp_sign=1. if z.magnitude>=0 else -1.
        phase=i%7
        if phase==0:amp=amp_sign*(lo+abs_m)/2.;start=z.start_s;du=z.duration_s
        elif phase==1:amp=z.magnitude*.78;start=z.start_s;du=z.duration_s
        elif phase==2:amp=z.magnitude*.92;start=z.start_s;du=z.duration_s
        elif phase==3:amp=z.magnitude;start=z.start_s;du=z.duration_s*.78
        elif phase==4:amp=z.magnitude;start=min(self.seed.horizon-.21,z.start_s+.18);du=z.duration_s
        elif phase==5:amp=z.magnitude;start=max(0.,z.start_s-.18);du=z.duration_s
        else:
            # Avoid total local exploitation when risk support is model-specific.
            return self._discovery(i+2)
        bd=.18 if z.family=='LATERAL_BIAS' else 2.5
        start=max(0.,min(self.seed.horizon-.21,start))
        du=max(.21,min(self.seed.horizon-start,du))
        iv=ContinuousDo(z.target,z.family,float(np.clip(amp,-bd,bd)),start,du)
        iv.validate(self.seed)
        return (iv,)

    def run(self):
        # Parent EventBoundarySearch.run knows no R10H seed discovery; inherited
        # ValidatedBoundarySearch.run uses self._refine only after warm stage.
        # For this new algorithm, both stages must use our *own* discovery rule.
        from r10d_frontier import ValidatedBoundarySearch
        # Directly invoke base runner but all seeds it makes call _baseline,
        # which is overridden below to use observed physical geometry.
        result=ValidatedBoundarySearch.run(self)
        row=self.data['records']
        positives=[(i+1,r) for i,r in enumerate(row) if self._risk(r)]
        result.update({'method':'R10H_PHYSICS_SEEDED_EVENT_FRONTIER',
          'first_positive_full_query':positives[0][0] if positives else None,
          'first_positive_cpu_s':(sum(float(r['cpu_s']) for r in row[:positives[0][0]])+float(positives[0][1].get('proposal_cpu_cumulative_s',0.))) if positives else None,
          'complete_seed_and_refinement_cost_charged':True,
          'proposal_cpu_s':self._proposal_cpu,
          'actual_cpu_s_including_proposals':float(sum(r['cpu_s'] for r in row)+self._proposal_cpu),
          'no_free_external_positive_seed':True,'not_global_minimum':True})
        return result

    def _baseline(self,name,i):
        # ValidatedBoundarySearch.run invokes _baseline during its warm stage.
        # Disallow recursion: call the parent class's baseline for fallback.
        t=time.process_time()
        try:return self._discovery_norecurse(i)
        finally:self._proposal_cpu+=time.process_time()-t

    def _evaluate(self,ivs,remaining):
        if remaining-self._proposal_cpu<=.04:
            return None,'CPU_CENSORED_PHYSICAL_PROPOSAL_WORK'
        return super()._evaluate(ivs,remaining-self._proposal_cpu)

    def _save(self):
        self.data['proposal_cpu_s']=self._proposal_cpu
        if self.data['records']:
            self.data['records'][-1]['proposal_cpu_cumulative_s']=self._proposal_cpu
        super()._save()

    def _discovery_norecurse(self,i):
        targets=self._geometry_targets()
        if not targets:return super()._baseline('TTC',i)
        aid=targets[(i//4)%min(3,len(targets))][3]
        kind=i%4
        if kind==3:return super()._baseline(('TTC','CONFLICT','DISTANCE')[(i//4)%3],i)
        if kind==0:iv=ContinuousDo(aid,'YIELD_BRAKE',2.5,0.,min(2.5,self.seed.horizon))
        if kind==1:iv=ContinuousDo(aid,'YIELD_BRAKE',2.0,.25,min(2.2,self.seed.horizon-.25))
        if kind==2:iv=ContinuousDo(aid,'YIELD_BRAKE',1.5,.15,min(2.0,self.seed.horizon-.15))
        iv.validate(self.seed);return (iv,)
