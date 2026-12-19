"""R10 continuous, physically executable minimum-discovered-failure frontier.

Black-box optimizer (quasi-random warm starts + bounded coordinate trust-region
refinement) over non-ego start time, duration, acceleration and yaw-rate; paired
joint-actor variants; tri-state model set, CPU/candidate budgets and checkpoint.
No risk threshold changes, no global optimality or CF-GT assertion.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import json,hashlib,math,time,random,signal
from r10_graph_dynamics import ContinuousDo

FAMILIES=('YIELD_BRAKE','SPEED_INTENT','LATERAL_BIAS','ARRIVAL_SHIFT')


def cost(ivs,reference_speed_mps=10.):
    """Equivalent meters: 1-second velocity scale * integral |delta a| dt,
    yaw converted to lateral speed via vehicle speed * 1-second steering scale.
    Labels deliberately do not imply measured trajectory displacement.
    """
    a=0.
    for x in ivs:
        if x.family=='LATERAL_BIAS':a+=max(0.,reference_speed_mps)*abs(x.magnitude)*x.duration_s*1.
        elif x.family=='ARRIVAL_SHIFT':a+=.5*abs(x.magnitude)*x.duration_s*1.
        else:a+=abs(x.magnitude)*x.duration_s*1.
    return float(a)


def classify(indicators):
    """New clean-to-model-grid-risk, not post-treatment RISK alone."""
    if not indicators:return 'UNRESOLVED_COUNTERFACTUAL'
    if all(v is True for v in indicators.values()):return 'ROBUST_MODEL_INTERNAL_FAILURE'
    if any(v is True for v in indicators.values()):return 'MODEL_DEPENDENT_FAILURE'
    if any(v is None for v in indicators.values()):return 'UNRESOLVED_COUNTERFACTUAL'
    return 'NO_FOUND_WITHIN_BUDGET'


def halton(i,base):
    f=1./base;r=0.
    while i:
        r+=f*(i%base);i//=base;f/=base
    return r


def describe_candidate(variables,actors,seed,combination=False):
    """Compact continuous vector, intentionally actor identity remains discrete."""
    if not actors:raise ValueError('R10_EMPTY_ACTOR_SET')
    ivs=[]
    for k,aid in enumerate(actors[:(2 if combination else 1)]):
        fam=variables['family'] if k==0 else variables.get('family_2','YIELD_BRAKE')
        start=float(variables['start_s']);duration=float(variables['duration_s'])
        if k==1:start=float(variables.get('start_2_s',start));duration=float(variables.get('duration_2_s',duration))
        magnitude=float(variables['magnitude'] if k==0 else variables.get('magnitude_2',1.))
        iv=ContinuousDo(aid,fam,magnitude,start,duration);iv.validate(seed);ivs.append(iv)
    return tuple(ivs)


def _fingerprint(ivs):
    return hashlib.sha256(json.dumps([asdict(x) for x in ivs],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]


@dataclass
class FrontierConfig:
    max_queries:int=48
    cpu_budget_s:float=1000.
    warm_start_fraction:float=.50
    trust_start:float=.32
    trust_shrink:float=.65
    trust_min:float=.025
    seed:int=101
    max_joint_agents:int=2
    speed_mps_for_cost:float=10.


class ContinuousFrontier:
    def __init__(self,evaluator,seed_world,actors,out_dir=None,config=None):
        self.eval=evaluator;self.seed_world=seed_world
        self.actors=tuple(dict.fromkeys(a for a in actors if a!='AV' and a in seed_world.agents))
        if not self.actors:raise ValueError('R10_NO_LEGAL_TARGETS')
        self.cfg=config or FrontierConfig()
        self.cache={};self.records=[];self.cpu_budget_exhausted=False;self.out=Path(out_dir) if out_dir else None
        if self.out:
            self.out.mkdir(parents=True,exist_ok=True)
            path=self.out/'R10_CHECKPOINT.json'
            if path.exists():
                z=json.loads(path.read_text());self.records=z.get('records',[])
                self.cache={r['candidate_key']:r for r in self.records}

    def _checkpoint(self):
        if not self.out:return
        p=self.out/'R10_CHECKPOINT.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps({'records':self.records,'completed_queries':len(self.records),'budget':asdict(self.cfg),
         'not_global_optimum':True,'not_real_cf_truth':True},indent=2));tmp.replace(p)

    def _evaluate(self,ivs):
        key=_fingerprint(ivs)
        if key in self.cache:return self.cache[key]
        if len(self.records)>=self.cfg.max_queries:return None
        consumed=sum(float(r['cpu_s']) for r in self.records)
        remaining=self.cfg.cpu_budget_s-consumed
        if remaining<=.015:self.cpu_budget_exhausted=True;return None
        start=time.process_time()
        old_handler=None
        if hasattr(signal,'ITIMER_PROF'):
            def budget_alarm(signum,frame):raise TimeoutError('R10_CPU_BUDGET_HARD_STOP')
            old_handler=signal.signal(signal.SIGPROF,budget_alarm)
            signal.setitimer(signal.ITIMER_PROF,max(.001,remaining-.01))
        try:
            metrics=self.eval(ivs) # same config; interrupt when CPU budget expires
        except TimeoutError as exc:
            if str(exc)!='R10_CPU_BUDGET_HARD_STOP':raise
            self.cpu_budget_exhausted=True
            return None
        finally:
            if hasattr(signal,'ITIMER_PROF'):
                signal.setitimer(signal.ITIMER_PROF,0.)
                if old_handler is not None:signal.signal(signal.SIGPROF,old_handler)
        cpu=time.process_time()-start
        if isinstance(metrics,dict) and 'indicators' in metrics:indicators=metrics['indicators'];extra=metrics.get('extra',{})
        else:indicators=metrics;extra={}
        if any(x not in (None,True,False) for x in indicators.values()):raise ValueError('R10_NONTRISTATE_MODEL_EVIDENCE')
        verdict=classify(indicators)
        row={'candidate_key':key,'interventions':[asdict(x) for x in ivs],
          'cost_m_equivalent':cost(ivs,self.cfg.speed_mps_for_cost),
          'model_indicators':indicators,'verdict':verdict,'cpu_s':cpu,'extra':extra,
          'model_family_dependence_only':True}
        self.records.append(row);self.cache[key]=row
        if self.out:self._checkpoint()
        return row

    def _variable(self,i,actor_number=1):
        h=lambda b:halton(i+1,b)
        horizon=float(self.seed_world.horizon)
        start=min(horizon-.21,h(2)*min(3.,horizon-.4))
        dur=min(horizon-start,.25+h(3)*min(1.7,horizon-start-.1))
        fam=FAMILIES[(i//len(self.actors))%len(FAMILIES)]
        magnitude=(-2.5+5*h(5)) if fam=='SPEED_INTENT' else (2.5*h(5) if fam=='YIELD_BRAKE' else (-.18+.36*h(5) if fam=='LATERAL_BIAS' else 2.5*h(5)))
        z=dict(start_s=start,duration_s=dur,magnitude=magnitude,family=fam)
        if actor_number==2:
            z.update(start_2_s=min(horizon-.21,h(7)*min(3.,horizon-.4)),duration_2_s=min(.3+1.4*h(11),horizon-start),
             magnitude_2=2.5*h(13),family_2='YIELD_BRAKE')
        return z

    def _legal(self,z,aid1,aid2=None):
        horizon=float(self.seed_world.horizon)
        z=z.copy();z['start_s']=min(horizon-.2,max(0.,float(z['start_s'])))
        z['duration_s']=min(horizon-z['start_s'],max(.2,float(z['duration_s'])))
        fam=z['family'];bd=.18 if fam=='LATERAL_BIAS' else 2.5
        z['magnitude']=max(-bd,min(bd,float(z['magnitude'])))
        if aid2 is not None:
            z['start_2_s']=min(horizon-.2,max(0.,float(z.get('start_2_s',z['start_s']))))
            z['duration_2_s']=min(horizon-z['start_2_s'],max(.2,float(z.get('duration_2_s',z['duration_s']))))
            z['magnitude_2']=max(0.,min(2.5,float(z.get('magnitude_2',1.))))
        return describe_candidate(z,(aid1,aid2) if aid2 else (aid1,),self.seed_world,aid2 is not None)

    def run(self):
        start_cpu=time.process_time();rng=random.Random(self.cfg.seed)
        spent_prior=sum(float(r['cpu_s']) for r in self.records)
        k=len(self.records)
        warm=round(self.cfg.max_queries*self.cfg.warm_start_fraction)
        # Warm-start broad exploration across families, targets and dual-agent interventions.
        while len(self.records)<min(warm,self.cfg.max_queries) and spent_prior+time.process_time()-start_cpu<self.cfg.cpu_budget_s and not self.cpu_budget_exhausted:
            n=len(self.records);aid=self.actors[n%len(self.actors)]
            second=self.actors[(n+1)%len(self.actors)] if len(self.actors)>1 and n%4==3 else None
            ivs=self._legal(self._variable(n,2 if second else 1),aid,second)
            self._evaluate(ivs)
        best=sorted([r for r in self.records if r['verdict'] in ('ROBUST_MODEL_INTERNAL_FAILURE','MODEL_DEPENDENT_FAILURE')],
                    key=lambda r:(r['verdict']!='ROBUST_MODEL_INTERNAL_FAILURE',r['cost_m_equivalent']))
        trust=self.cfg.trust_start
        # Exploit the discovered boundary; do not use GT, only model outcomes.
        while len(self.records)<self.cfg.max_queries and spent_prior+time.process_time()-start_cpu<self.cfg.cpu_budget_s and not self.cpu_budget_exhausted:
            n=len(self.records)
            if best:
                anchor=best[n%min(len(best),4)];q=[ContinuousDo(**x) for x in anchor['interventions']]
                a=q[0];z={'family':a.family,'start_s':a.start_s+rng.uniform(-trust,trust)*1.5,
                   'duration_s':a.duration_s+rng.uniform(-trust,trust),
                   'magnitude':a.magnitude+rng.uniform(-trust,trust)*(.18 if a.family=='LATERAL_BIAS' else 2.5)}
                second=None
                if len(q)>1:
                    b=q[1];second=b.target;z.update(family_2=b.family,
                    start_2_s=b.start_s+rng.uniform(-trust,trust)*1.5,
                    duration_2_s=b.duration_s+rng.uniform(-trust,trust),
                    magnitude_2=b.magnitude+rng.uniform(-trust,trust)*2.5)
                ivs=self._legal(z,a.target,second)
            else:
                aid=self.actors[n%len(self.actors)]
                second=self.actors[(n+1)%len(self.actors)] if len(self.actors)>1 and n%5==4 else None
                ivs=self._legal(self._variable(n,2 if second else 1),aid,second)
            old=len(self.records);r=self._evaluate(ivs)
            if len(self.records)==old:trust=max(self.cfg.trust_min,trust*self.cfg.trust_shrink);continue
            if r and r['verdict'] in ('ROBUST_MODEL_INTERNAL_FAILURE','MODEL_DEPENDENT_FAILURE'):
                best=sorted([*best,r],key=lambda rr:(rr['verdict']!='ROBUST_MODEL_INTERNAL_FAILURE',rr['cost_m_equivalent']))[:8]
            if n%4==0:trust=max(self.cfg.trust_min,trust*self.cfg.trust_shrink)
        min_all=min((r['cost_m_equivalent'] for r in self.records if r['verdict']=='ROBUST_MODEL_INTERNAL_FAILURE'),default=None)
        min_any=min((r['cost_m_equivalent'] for r in self.records if r['verdict'] in ('ROBUST_MODEL_INTERNAL_FAILURE','MODEL_DEPENDENT_FAILURE')),default=None)
        summary={'n_queries':len(self.records),'n_robust':sum(r['verdict']=='ROBUST_MODEL_INTERNAL_FAILURE' for r in self.records),
          'n_model_dependent':sum(r['verdict']=='MODEL_DEPENDENT_FAILURE' for r in self.records),
          'n_unresolved':sum(r['verdict']=='UNRESOLVED_COUNTERFACTUAL' for r in self.records),
          'min_discovered_all_supported_cost_m_equivalent':min_all,
          'min_discovered_any_supported_cost_m_equivalent':min_any,
          'right_censored_no_found':min_any is None,'cpu_process_s':sum(r['cpu_s'] for r in self.records),
          'query_budget':self.cfg.max_queries,'actual_cpu_budget_s':self.cfg.cpu_budget_s,
          'cpu_budget_exhausted':self.cpu_budget_exhausted,
          'not_globally_minimal':True,'not_reality_collision_probability':True}
        if self.out:(self.out/'R10_FRONTIER_SUMMARY.json').write_text(json.dumps(summary,indent=2))
        return summary
