"""R10C exact full-evaluation + actual-CPU matched frontiers.

Every completed query makes a *full* unchanged 3-world S15/PT20 evaluation.
Low-fidelity geometry is a proposal feature, not a PT20 verdict. All methods
have the same predeclared n_full and CPU cap. CPU-censored methods are reported
as such, not compared as if identical evaluable counts.
"""
from __future__ import annotations
import collections,hashlib,json,math,random,signal,time
from dataclasses import dataclass,asdict
from pathlib import Path
from r10_frontier import ContinuousFrontier,FrontierConfig,cost,halton
from r10_graph_dynamics import ContinuousDo
from r10b_credibility import full_evidence,fast_physical_screen,credible_baseline_class
from s3s4_closedloop import VEHICLES

def _order_targets(seed,method):
    """Observed-only geometric sorting; does not depend on inaccessible R9 code."""
    e=seed.agents['AV'];vehicles={k:v for k,v in seed.agents.items() if k!='AV' and v.kind in VEHICLES}
    v_e=(e.v*math.cos(e.yaw),e.v*math.sin(e.yaw))
    scored=[]
    for aid,s in vehicles.items():
        dxy=(s.x-e.x,s.y-e.y);dist=max(1e-6,math.hypot(*dxy))
        vs=(s.v*math.cos(s.yaw)-v_e[0],s.v*math.sin(s.yaw)-v_e[1])
        closing=max(0.,-(dxy[0]*vs[0]+dxy[1]*vs[1])/dist)
        denom=vs[0]**2+vs[1]**2
        tc=max(0.,min(5.,-(dxy[0]*vs[0]+dxy[1]*vs[1])/max(denom,1e-6)))
        dc=math.hypot(dxy[0]+tc*vs[0],dxy[1]+tc*vs[1])
        score=closing*math.exp(-tc/5.)/max(.5,dc-.5*(e.length+s.length)+.5)
        if method=='RANDOM':key=(hashlib.sha256((seed.scene_id+'R10C'+aid).encode()).hexdigest(),aid)
        elif method=='DISTANCE':key=(dist,aid)
        elif method=='TTC':key=(tc if closing>.01 else 1e4,dist,aid)
        elif method=='CAUSAL_GUIDED':key=(-closing*max(0.,1.-dist/60.),aid)
        else:key=(-score,dist,aid)
        scored.append((key,aid))
    return [v for _,v in sorted(scored)]

BASELINES=('RANDOM','DISTANCE','TTC','CONFLICT','CAUSAL_GUIDED')
METHODS=BASELINES+('R10C_BOUNDARY',)

@dataclass
class EqualBudgetConfig:
    full_evaluations:int=12
    cpu_budget_s:float=180.
    seed:int=1401
    explore_fraction:float=.5
    allow_joint:bool=True


def _key(ivs):
    return hashlib.sha256(json.dumps([asdict(x) for x in ivs],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]

class EqualBudgetMethod:
    def __init__(self,world,graph,baselines,graph_alias,credible,method,out,config=None):
        self.world=world;self.graph=graph;self.baselines=baselines
        self.alias=graph_alias;self.credible=tuple(credible)
        if method not in METHODS:raise ValueError('R10C_UNKNOWN_METHOD')
        self.method=method;self.cfg=config or EqualBudgetConfig()
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.record_path=self.out/'R10C_SEARCH_LEDGER.json'
        self.pin={'task':'R10C_EQUAL_FULL_AND_CPU_BUDGET','scene_id':world.scene_id,
                  'method':method,'cfg':asdict(self.cfg),'models':list(self.credible),
                  'baseline_class':credible_baseline_class(baselines,credible)}
        if self.record_path.exists():
            self.ledger=json.loads(self.record_path.read_text())
            if self.ledger['pin']!=self.pin:raise ValueError('R10C_FROZEN_CONFIG_CHANGED')
        else:self.ledger={'pin':self.pin,'records':[], 'budget_exhausted':False}
        self.actors={sel:_order_targets(world,sel)[:4] for sel in BASELINES}
        self._engines={sel:ContinuousFrontier(lambda iv:None,world,self.actors[sel],config=FrontierConfig(
            max_queries=self.cfg.full_evaluations,cpu_budget_s=self.cfg.cpu_budget_s,
            seed=self.cfg.seed,speed_mps_for_cost=max(2.,world.agents['AV'].v)))
            for sel in BASELINES if self.actors[sel]}

    def _save(self):
        tmp=self.record_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.ledger,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(self.record_path)

    def _propose_baseline(self,selector,i):
        engine=self._engines.get(selector)
        if engine is None:return None
        actors=self.actors[selector];a=actors[i%len(actors)]
        b=actors[(i+1)%len(actors)] if len(actors)>1 and self.cfg.allow_joint and i%5==4 else None
        return engine._legal(engine._variable(i,2 if b else 1),a,b)

    def _propose_boundary(self,i):
        # First use *both* strong observed-only initialization rules.
        warm=round(self.cfg.full_evaluations*self.cfg.explore_fraction)
        if i<warm:
            selector=('TTC','CONFLICT','DISTANCE')[i%3]
            return self._propose_baseline(selector,i//3)
        previous=self.ledger['records']
        successes=[x for x in previous if x['full']['status'] in ('MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE')]
        if successes:
            anchor=min(successes,key=lambda x:(x['full']['status']!='ROBUST_MODEL_INTERNAL_FAILURE',x['cost']))
        else:
            valid=[x for x in previous if x.get('graph_signed_gap_cf_m') is not None]
            if not valid:return self._propose_baseline('TTC',i)
            # Geometry distance is a proposal metric, never a certified event.
            anchor=min(valid,key=lambda x:(abs(x['graph_signed_gap_cf_m']),x['cost']))
        ivs=[]
        for j,old in enumerate(anchor['interventions']):
            v=ContinuousDo(**old);k=i-warm+1
            # Quasi-random timing exploration; cost contraction near discovered
            # PT20 risk, expansion when only geometry boundary is available.
            if successes:
                factor=(.48+.48*halton(k+j+3,2))
            else:
                factor=(.72+.72*halton(k+j+3,2))
            mag=v.magnitude*factor
            time_shift=(halton(k+j+3,3)-.5)*(.16 if successes else .50)
            durfactor=(.8+.38*halton(k+j+3,5))
            st=max(0.,min(self.world.horizon-.2,v.start_s+time_shift))
            du=max(.2,min(self.world.horizon-st,v.duration_s*durfactor))
            bd=.18 if v.family=='LATERAL_BIAS' else 2.5
            ivs.append(ContinuousDo(v.target,v.family,max(-bd,min(bd,mag)),st,du))
        if i%5==4: # every fifth step explore a genuinely different target
            return self._propose_baseline('DISTANCE',i)
        for v in ivs:v.validate(self.world)
        return tuple(ivs)

    def _eval(self,ivs,remaining):
        # PROFILE timer measures process CPU for actual full 3-model PT20.
        class BudgetStop(Exception):pass
        prior=None;alarm=False
        if hasattr(signal,'ITIMER_PROF') and remaining>.04:
            prior=signal.getsignal(signal.SIGPROF)
            def stop(*args):raise BudgetStop()
            signal.signal(signal.SIGPROF,stop)
            signal.setitimer(signal.ITIMER_PROF,max(.001,remaining-.02));alarm=True
        try:
            full=full_evidence(self.world,ivs,self.baselines,self.graph,self.credible,self.alias,
                               save_event_witnesses=False)
            return full,None
        except BudgetStop:
            return None,'CPU_CENSORED_DURING_FULL_EVAL'
        finally:
            if alarm:
                signal.setitimer(signal.ITIMER_PROF,0)
                signal.signal(signal.SIGPROF,prior)

    def run(self):
        if credible_baseline_class(self.baselines,self.credible)!='FACTUAL_CLEAN_ALL_MODELS':
            return {'method':self.method,'state':'DIAGNOSTIC_ONLY_NONCOMMON_FACTUAL_CLEAN',
              'full_completed':0,'full_target':self.cfg.full_evaluations,'full_query_budget_met':False,
              'cpu_process_s':0.,'cpu_budget_s':self.cfg.cpu_budget_s,'cpu_censored':False,
              'new_failure_any_found':False,'new_failure_robust_found':False,
              'minimum_discovered_any_cost':None,'minimum_discovered_robust_cost':None,
              'right_censored_no_new_failure':True,
              'not_equivalent_to_clean_to_failure_search':True}
        records=self.ledger['records']
        spent=sum(x['cpu_s'] for x in records)
        seen={x['key'] for x in records};limit=self.cfg.full_evaluations
        tried=0
        while len(records)<limit and spent+0.05<self.cfg.cpu_budget_s and tried<limit*16:
            index=len(records)+tried
            ivs=self._propose_boundary(index) if self.method=='R10C_BOUNDARY' else self._propose_baseline(self.method,index)
            tried+=1
            if not ivs:break
            key=_key(ivs)
            if key in seen:continue
            begun=time.process_time()
            evidence,reason=self._eval(ivs,self.cfg.cpu_budget_s-spent)
            cpu=time.process_time()-begun;spent+=cpu
            if reason is not None:
                self.ledger['budget_exhausted']=True
                self.ledger['last_censor_reason']=reason
                self._save();break
            # Full evidence is the source of truth. Only after the full event,
            # get a cheap screening margin when optimization needs it.
            proxy=evidence['model_records'].get(self.alias,{})
            gap=proxy.get('counterfactual_min_gap_m')
            rec={'key':key,'interventions':[asdict(i) for i in ivs],
                 'cost':cost(ivs,max(2.,self.world.agents['AV'].v)),
                 'cpu_s':cpu,'full':evidence,'graph_signed_gap_cf_m':gap,
                 'model_internal_only':True,'not_global_minimum':True}
            records.append(rec);seen.add(key);self._save()
        found=[x for x in records if x['full']['status'] in ('MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE')]
        robust=[x for x in found if x['full']['status']=='ROBUST_MODEL_INTERNAL_FAILURE']
        return {'method':self.method,'scene_id':self.world.scene_id,
             'full_completed':len(records),'full_target':limit,
             'full_query_budget_met':len(records)==limit,
             'cpu_process_s':spent,'cpu_budget_s':self.cfg.cpu_budget_s,
             'cpu_censored':self.ledger['budget_exhausted'] or len(records)<limit,
             'new_failure_any_found':bool(found),'new_failure_robust_found':bool(robust),
             'minimum_discovered_any_cost':min((x['cost'] for x in found),default=None),
             'minimum_discovered_robust_cost':min((x['cost'] for x in robust),default=None),
             'right_censored_no_new_failure':not bool(found),
             'does_not_convert_UNKNOWN_to_CLEAN':True,
             'full_model_event_query_count_matches_requested_when_completed':len(records)==limit,
             'not_real_counterfactual_ground_truth':True}


def compare_one_scene(seed,model,alias,cal_members,output,full_target=12,cpu_cap=180,seed_number=1401):
    from r10b_credibility import factual_baselines
    from r10b_interaction_residual import StableGraphResidual
    b=factual_baselines(seed,model,alias)
    results=[]
    for name in METHODS:
        a=EqualBudgetMethod(seed,model,b,alias,cal_members,name,
           Path(output)/name,EqualBudgetConfig(full_target,cpu_cap,seed_number))
        result=a.run();results.append(result)
    target=Path(output)/'R10C_EQUAL_FULL_CPU_SUMMARY.json'
    target.write_text(json.dumps({'scene_id':seed.scene_id,'results':results,'no_new_AV2_factual_GT_used_for_CF':True},indent=2),encoding='utf8')
    return results
