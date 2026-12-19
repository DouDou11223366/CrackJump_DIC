"""Seed-preserving integration, with the unchanged CPEBO sampled local optimizer.
No historical outcome is passed into either seed stream. The source engines' old
refiners are not invoked. J retains original warm-phase index (n+attempts)//3; F
retains geometry-ranked cyclic mechanism and exploration-index parameterization.
"""
from dataclasses import asdict
import math,time,json
from cpebo import CPEBO,risk
from r10j_policy_multimechanism import PolicyConditionedMultiMechanismFrontier
from r11_budgeted_mechanism_frontier import physical_signature,signature,kinematic_diagnostic,supported_failures,bounded,MECHANISMS
from r10_graph_dynamics import ContinuousDo
from r10d_frontier import fingerprint
from r10_frontier import halton

VARIANTS=('M3_J','M3_F','M3_J_NO_REFINE','M3_F_NO_REFINE')
class M3(CPEBO):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=(),variant='M3_J'):
        if variant not in VARIANTS:raise ValueError(variant)
        super().__init__(seed,evaluator,out_dir,config,credible_set,variant='M2')
        self.variant=variant; self.ablation='fixed_seed_schedule' if variant.startswith('M3_F') else 'full'
        self.pin.update(method='M3_SEED_PRESERVING',variant=variant,algorithm_version='M3_20261130',seed_floor=8,first_seed_block=6,local_slots=[7,9,11])
        self.file=self.out/'M3_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text());assert self.data['pin']==self.pin
        else:self.data={'pin':self.pin,'records':[],'cpu_charged_s':0.,'censor_reason':None,'seed_attempts':0,'seed_duplicates':[],'seed_stream_keys':[]}
        self._cpu_charged=float(self.data['cpu_charged_s'])
    def _next_seed(self,seen):
        targets,available=self._available()
        # Pure deterministic stream, independent of local outcomes. Track seed
        # positions even when a local query already paid for the exact control.
        stream=self.data['seed_stream_keys']; stream_seen=set(stream)
        for _ in range(288):
            n=len(stream);a=self.data['seed_attempts'];self.data['seed_attempts']=a+1
            if self.variant.startswith('M3_J'):
                m='R10J_geometry_seed';z=PolicyConditionedMultiMechanismFrontier._discovery_norecurse(self,(n+a)//3)
            else:
                if not available:return None
                ordered=sorted(available,key=lambda m:(-self._prior(m,targets),MECHANISMS.index(m)))
                m=ordered[n%len(ordered)];z=self._candidate(m,n,targets)
            if not self._legal(z):continue
            k=fingerprint(z)
            if k in stream_seen and self.variant.startswith('M3_F'):
                fresh=[]
                for i,v in enumerate(z):
                    bd=.18 if v.family=='LATERAL_BIAS' else 2.5
                    mag=bounded(v.magnitude*(.88+.22*halton(a+8+i,2)),-bd,bd)
                    t=bounded(v.start_s+.09*(halton(a+12+i,3)-.5),0.,self.seed.horizon-.2)
                    fresh.append(ContinuousDo(v.target,v.family,mag,t,min(v.duration_s,self.seed.horizon-t)))
                z=tuple(fresh);k=fingerprint(z)
            if k in stream_seen or not self._legal(z):continue
            stream.append(k);stream_seen.add(k)
            if k in seen:
                self.data['seed_duplicates'].append(k);continue
            return m,k,z,self._cost(z)
        return None
    def run(self):
        rec=self.data['records'];seen={r['key'] for r in rec};cap=self.cfg.full_queries;begin=time.process_time();prior=self._cpu_charged
        while len(rec)<cap:
            q=len(rec);n=sum(r['mechanism']!='verified_local_refinement' for r in rec)
            remain=self.cfg.cpu_s-prior-(time.process_time()-begin)
            if remain<=.05:self.data['censor_reason']='CPU_EXHAUSTED';break
            # Fixed allocation: first half seeds, then three alternating local
            # opportunities in a 12-query run, only after a paid positive.
            local=None
            if not self.variant.endswith('NO_REFINE') and q>=math.ceil(cap/2) and q%2==0 and cap-q>max(0,math.ceil(2*cap/3)-n) and any(risk(r) for r in rec):
                local=self._local(seen)
            if local:
                _,k,z,anchor,c=local;m='verified_local_refinement'
            else:
                candidate=self._next_seed(seen);anchor=None
                if candidate is None:self.data['censor_reason']='SEED_EXHAUSTION';break
                m,k,z,c=candidate
            remain=self.cfg.cpu_s-prior-(time.process_time()-begin)
            if remain<=.05:self.data['censor_reason']='CPU_EXHAUSTED';break
            full,censor=self._evaluate(z,remain)
            if censor:self.data['censor_reason']=censor;break
            if not full['all_exogenous_matched'] or risk({'full':full})!=bool(supported_failures(full)):raise RuntimeError('PT20_CONTRACT')
            r={'key':k,'interventions':[asdict(v) for v in z],'cost':c,'full':full,'mechanism':m,'event_signature':str(signature(full)),'physical_diagnostic':kinematic_diagnostic(self.seed,z),'seed_attempts':self.data['seed_attempts'],'cpu_cumulative_s':prior+time.process_time()-begin}
            if anchor:
                r['anchor_reference']={'key':anchor['key'],'cost':anchor['cost'],'physical_signature':str(physical_signature(anchor))}
                r['verified_same_event_and_actor_cost_contraction']=risk(r) and physical_signature(r)==physical_signature(anchor) and c<anchor['cost']
            rec.append(r);seen.add(k);self._cpu_charged=prior+time.process_time()-begin;self._save()
        self._cpu_charged=prior+time.process_time()-begin;self._save()
        return {'full_completed':len(rec),'any_model_found':any(risk(r) for r in rec),'censor_reason':self.data['censor_reason']}
