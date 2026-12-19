"""Coverage-preserving sampled event-frontier search. No future or free PT20 labels."""
from __future__ import annotations
from dataclasses import asdict
import math
from r11_budgeted_mechanism_frontier import AdaptiveMechanismCostFrontier,physical_signature,SUCCESS,signature,supported_failures,kinematic_diagnostic
from r10d_frontier import fingerprint
from r10_frontier import cost
from r10_graph_dynamics import ContinuousDo

C_MAX=2.0
VARIANTS=('M1','M2','M1_NO_REFINE','M2_NO_REFINE','M1_NO_COVER','M2_NO_COVER')
def U(c):return max(0.,1.-c/C_MAX)
def pairs(ivs):return frozenset((z.target,z.family) for z in ivs)
def rp(r):return pairs([ContinuousDo(**z) for z in r['interventions']])
def risk(r):return r['full']['status'] in SUCCESS

class CPEBO(AdaptiveMechanismCostFrontier):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=(),variant='M1'):
        if variant not in VARIANTS:raise ValueError(variant)
        super().__init__(seed,evaluator,out_dir,config,credible_set,ablation='full')
        # This is a distinct experiment directory, never a continuation of R11.
        self.variant=variant; self.pin.update(method='CPEBO',variant=variant,algorithm_version='CPEBO_20261129_CANDIDATES',utility_cost_limit=C_MAX)
        self.file=self.out/'CPEBO_LEDGER.json'
        if self.file.exists():
            import json
            self.data=json.loads(self.file.read_text());assert self.data['pin']==self.pin
        else:self.data={'pin':self.pin,'records':[],'cpu_charged_s':0.,'proposal_failures':[],'censor_reason':None}
        self._cpu_charged=float(self.data['cpu_charged_s']);self._pool=None

    def _cost(self,z):return cost(z,max(2.,self.seed.agents['AV'].v))
    def _legal(self,z):
        if not z or len({q.target for q in z})!=len(z):return False
        try:
            for q in z:
                if not all(math.isfinite(v) for v in (q.magnitude,q.start_s,q.duration_s)):return False
                q.validate(self.seed)
            return True
        except (ValueError,KeyError):return False
    def _exploration_pool(self):
        if self._pool is not None:return self._pool
        targets,available=self._available(); pool={}
        for m in available:
            for i in range(24):
                try:z=self._candidate(m,i,targets)
                except (ValueError,IndexError,KeyError):continue
                if not self._legal(z):continue
                k=fingerprint(z); actual={q.target for q in z}
                conditioned={kind:sorted(rows,key=lambda r: r['aid'] not in actual) for kind,rows in targets.items()}
                g=self._prior(m,conditioned)
                # Prior only; preserve the side mechanism supported by old DEV.
                if m=='side_cutin':g+=.10
                p=(m,i,z,g,self._cost(z))
                if k not in pool or g>pool[k][3]:pool[k]=p
        self._pool=list(pool.values());return self._pool
    def _explore(self,seen):
        rec=self.data['records']; ex=[r for r in rec if r['mechanism']!='verified_local_refinement']; oldpairs=set().union(*(rp(r) for r in ex));oldtargets={a for a,f in oldpairs};oldmechs={r['mechanism'] for r in ex}
        pool=[p for p in self._exploration_pool() if fingerprint(p[2]) not in seen]
        if not pool:return None
        def score(p):
            m,i,z,g,c=p; pp=pairs(z); newm=int(m not in oldmechs); newp=len(pp-oldpairs)/len(pp); newt=len({a for a,f in pp}-oldtargets)/len(pp)
            coverage=.60*newm+.30*newp+.10*newt if not self.variant.endswith('NO_COVER') else 0.
            # Static priority by coverage and observed geometry; within-arm
            # alternatives ordered by geometry, low-cost preference and index.
            return (coverage+.35*g+.10*U(c),-i,-c,fingerprint(z))
        return max(pool,key=score)
    def _local(self,seen):
        rec=self.data['records']; groups={}
        for r in rec:
            if risk(r):groups.setdefault(physical_signature(r),[]).append(r)
        choices=[];global_best=min((r['cost'] for r in rec if risk(r)),default=math.inf)
        for sig,rs in groups.items():
            anchor=min(rs,key=lambda r:r['cost']); ivs=[ContinuousDo(**z) for z in anchor['interventions']]
            hist=[r for r in rec if r.get('anchor_reference',{}).get('physical_signature')==str(sig)]
            success=sum(bool(r.get('verified_same_event_and_actor_cost_contraction')) for r in hist); probability=(1+success)/(2+len(hist))
            for j,z in enumerate(ivs):
                options=[(z.magnitude*f,z.start_s,z.duration_s) for f in (.5,.75,.875)]
                options += [(z.magnitude,z.start_s,z.duration_s*f) for f in (.65,.85)]
                options += [(z.magnitude*.8,z.start_s+dt,z.duration_s*.9) for dt in (-.15,.15)]
                # Same-axis observed negative bracket. For joint actions all other axes must match.
                for r in rec:
                    if r['full']['status']!='NO_FOUND_WITHIN_BUDGET' or len(r['interventions'])!=len(ivs):continue
                    zz=[ContinuousDo(**q) for q in r['interventions']]
                    if any(zz[k]!=ivs[k] for k in range(len(ivs)) if k!=j):continue
                    q=zz[j]
                    if (q.target,q.family,q.start_s,q.duration_s)==(z.target,z.family,z.start_s,z.duration_s) and 0<abs(q.magnitude)<abs(z.magnitude) and q.magnitude*z.magnitude>0:options.append(((q.magnitude+z.magnitude)/2,z.start_s,z.duration_s))
                for mag,t,d in options:
                    t=max(0.,min(self.seed.horizon-.2,t));d=max(.2,min(self.seed.horizon-t,d))
                    v=list(ivs);v[j]=ContinuousDo(z.target,z.family,mag,t,d);v=tuple(v);k=fingerprint(v);c=self._cost(v)
                    if k in seen or not self._legal(v) or c>=anchor['cost']-1e-10:continue
                    gain=max(0.,U(c)-U(global_best));event_gain=(anchor['cost']-c)/max(anchor['cost'],1e-9)
                    # Local heuristic, not inferred success or monotonicity.
                    score=probability*(gain+.15*event_gain)
                    choices.append((score,k,v,anchor,c))
        return max(choices,key=lambda x:(x[0],x[1])) if choices else None
    def run(self):
        rec=self.data['records'];seen={r['key'] for r in rec}; cap=self.cfg.full_queries
        import time
        begin=time.process_time();prior=self._cpu_charged
        while len(rec)<cap:
            remaining=self.cfg.cpu_s-prior-(time.process_time()-begin)
            if remaining<=.05:self.data['censor_reason']='CPU_EXHAUSTED';break
            ex=self._explore(seen); loc=None if self.variant.endswith('NO_REFINE') else self._local(seen)
            ne=sum(r['mechanism']!='verified_local_refinement' for r in rec); nl=len(rec)-ne
            # Reserve at least 2/3 budget for discovery, unless exploration pool exhausted.
            floor=0 if self.variant.endswith('NO_COVER') else math.ceil(2*cap/3)
            can_local=loc is not None and (ex is None or cap-len(rec)>max(0,floor-ne))
            if self.variant.startswith('M1'):
                choose=can_local and (ex is None or (len(rec)>=math.ceil(cap/2) and len(rec)%2==0))
            else:
                # Compare conditional gain against exploration value, estimated
                # from *paid* seed outcomes and remaining diversity only.
                if ex:
                    m,i,z,g,c=ex; arm=[r for r in rec if r['mechanism']==m]; p=(1+sum(risk(r) for r in arm))/(2+len(arm))
                    current=min((r['cost'] for r in rec if risk(r)),default=math.inf)
                    novelty=float(m not in {r['mechanism'] for r in rec}) if not self.variant.endswith('NO_COVER') else 0.
                    ev=p*max(0.,U(c)-U(current))+.05/(1+len(arm))+.04*novelty+.02*g
                else:ev=0.
                choose=can_local and (ex is None or loc[0]>ev)
            if choose:
                _,k,z,a,c=loc;m='verified_local_refinement'
            elif ex:
                m,_,z,_,c=ex;k=fingerprint(z);a=None
            elif loc:
                _,k,z,a,c=loc;m='verified_local_refinement'
            else:self.data['censor_reason']='PROPOSAL_EXHAUSTION';break
            remaining=self.cfg.cpu_s-prior-(time.process_time()-begin)
            if remaining<=.05:self.data['censor_reason']='CPU_EXHAUSTED';break
            full,censor=self._evaluate(z,remaining)
            if censor:self.data['censor_reason']=censor;break
            if not full['all_exogenous_matched'] or (full['status'] in SUCCESS)!=bool(supported_failures(full)):raise RuntimeError('PT20_CONTRACT')
            r={'key':k,'interventions':[asdict(q) for q in z],'cost':c,'full':full,'mechanism':m,'event_signature':str(signature(full)),'physical_diagnostic':kinematic_diagnostic(self.seed,z),'cpu_cumulative_s':prior+time.process_time()-begin}
            if a is not None:
                r['anchor_reference']={'key':a['key'],'cost':a['cost'],'physical_signature':str(physical_signature(a))}
                r['verified_same_event_and_actor_cost_contraction']=risk(r) and physical_signature(r)==physical_signature(a) and c<a['cost']
            rec.append(r);seen.add(k);self._cpu_charged=prior+time.process_time()-begin;self._save()
        self._cpu_charged=prior+time.process_time()-begin;self._save()
        return {'full_completed':len(rec),'any_model_found':any(risk(r) for r in rec),'cpu_censored':bool(self.data['censor_reason']),'censor_reason':self.data['censor_reason']}
