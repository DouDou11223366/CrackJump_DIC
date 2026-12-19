"""R10D full-query-matched boundary contraction over a finite credible model set.

Candidate proposal uses TTC/Conflict geometry and a continuous response margin;
ALL NEW FAILURE certificates are solely unchanged S15/PT20 full evaluations.
New method has the same explicit full-query and CPU budget as its strong baselines.
No fake global optimum or unknown->clean conversion.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import math,time,hashlib,json,signal
from r10_frontier import cost,FrontierConfig,ContinuousFrontier,halton
from r10_graph_dynamics import ContinuousDo
from r10c_equal_budget_frontier import _order_targets,BASELINES


def fingerprint(ivs):
    return hashlib.sha256(json.dumps([asdict(x) for x in ivs],sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]

@dataclass(frozen=True)
class BracketBudget:
    full_queries:int=12
    cpu_s:float=180.
    warm_fraction:float=.45
    seed:int=1993
    min_cost_scale:float=.12

class ValidatedBoundarySearch:
    """Input evaluator(ivs) computes one *complete* factual/CF model PT20 set.

    `status` is ROBUST_MODEL_INTERNAL_FAILURE, MODEL_DEPENDENT_FAILURE,
    UNRESOLVED_COUNTERFACTUAL or NO_FOUND_WITHIN_BUDGET. The evaluator owns
    factual CAL model selection before this object is created.
    """
    def __init__(self,seed,method,evaluator,out_dir,config=None,credible_set=()):
        self.seed=seed;self.method=method;self.evaluate=evaluator
        self.cfg=config or BracketBudget()
        if method not in (*BASELINES,'R10D_BRACKET'):raise ValueError('R10D_BAD_SEARCH_METHOD')
        self.out=Path(out_dir);self.out.mkdir(parents=True,exist_ok=True)
        self.credible_set=tuple(credible_set)
        self.pin={'scene_id':seed.scene_id,'method':method,'cfg':asdict(self.cfg),'credible':list(self.credible_set),
                  'baseline_protocol':'FULL_COMPLETE_TRI_MODEL_PT20_NOT_PROPOSAL_COUNT',
                  'world_model_not_counterfactual_truth':True}
        self.file=self.out/'R10D_SEARCH_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text())
            if self.data['pin']!=self.pin:raise RuntimeError('R10D_CANNOT_RESUME_DIFFERENT_SCIENCE_CONFIG')
        else:self.data={'pin':self.pin,'records':[],'last_cpu_censor':None}
        self.proposers={}
        for name in BASELINES:
            t=_order_targets(seed,name)[:5]
            if t:
                self.proposers[name]=ContinuousFrontier(lambda iv:None,seed,t,
                   config=FrontierConfig(max_queries=self.cfg.full_queries,cpu_budget_s=self.cfg.cpu_s,
                   seed=self.cfg.seed,speed_mps_for_cost=max(2.,seed.agents['AV'].v)))

    def _save(self):
        tmp=self.file.with_suffix('.tmp');tmp.write_text(json.dumps(self.data,indent=2,allow_nan=False),encoding='utf8');tmp.replace(self.file)

    def _baseline(self,name,i):
        engine=self.proposers.get(name)
        if engine is None:return None
        tar=engine.actors
        a=tar[i%len(tar)]
        b=tar[(i+1)%len(tar)] if len(tar)>1 and i%7==6 else None
        z=engine._variable(i+17*(name=='TTC'),2 if b else 1)
        return engine._legal(z,a,b)

    def _risk(self,row):
        return row['full']['status'] in ('MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE')

    def _refine(self,i):
        hist=self.data['records'];risk=[x for x in hist if self._risk(x)]
        if risk:
            # Robust first, but never declare only-model dependent as robust.
            best=min(risk,key=lambda r:(r['full']['status']!='ROBUST_MODEL_INTERNAL_FAILURE',r['cost']))
        else:
            # Seek boundary by two-model current continuous signed gap, not the
            # number of dangerous votes. UNKNOWN cannot become a success.
            valid=[x for x in hist if x.get('min_abs_signed_gap') is not None]
            if not valid:return self._baseline('TTC',i)
            best=min(valid,key=lambda r:(r['min_abs_signed_gap'],r['cost']))
        ivs=[];epoch=max(1,i-round(self.cfg.full_queries*self.cfg.warm_fraction))
        for j,v in enumerate(best['interventions']):
            z=ContinuousDo(**v)
            bd=.18 if z.family=='LATERAL_BIAS' else 2.5
            if risk:
                # Hold actor and times fixed for 4 contraction steps, measuring
                # cost-risk only along one axis. Then explore timing so search
                # does not assume false global monotonicity.
                factors=(.75,.5,.875,.625)
                frac=factors[(epoch+j-1)%len(factors)]
                st=z.start_s;du=z.duration_s
                if epoch>4:
                    st=max(0.,min(self.seed.horizon-.2,st+.22*(halton(epoch+j,3)-.5)))
                    du=max(.2,min(self.seed.horizon-st,du*(.85+.3*halton(epoch+j,5))))
                mag=max(-bd,min(bd,z.magnitude*frac))
                iv=ContinuousDo(z.target,z.family,mag,st,du)
            else:
                st=max(0.,min(self.seed.horizon-.2,z.start_s+.6*(halton(epoch+j,3)-.5)))
                dur=max(.2,min(self.seed.horizon-st,z.duration_s*(.7+.7*halton(epoch+j,5))))
                # Boundary-seeking exploration in both directions, not always
                # cost shrinking before any failure has been discovered.
                amp=z.magnitude*(.7+.8*halton(epoch+j,7))
                iv=ContinuousDo(z.target,z.family,max(-bd,min(bd,amp)),st,dur)
            iv.validate(self.seed);ivs.append(iv)
        if i%8==7:return self._baseline('DISTANCE',i)
        return tuple(ivs)

    def _evaluate(self,ivs,remaining):
        class CpuTimeout(Exception):pass
        prior=None;armed=False
        if hasattr(signal,'ITIMER_PROF') and remaining>.04:
            prior=signal.getsignal(signal.SIGPROF)
            def stop(*args):raise CpuTimeout()
            signal.signal(signal.SIGPROF,stop)
            signal.setitimer(signal.ITIMER_PROF,max(.001,remaining-.02));armed=True
        try:
            out=self.evaluate(ivs)
            return out,None
        except CpuTimeout:return None,'CPU_CENSORED_DURING_FULL_EVALUATION'
        finally:
            if armed:
                signal.setitimer(signal.ITIMER_PROF,0)
                signal.signal(signal.SIGPROF,prior)

    def run(self):
        rec=self.data['records'];spent=sum(float(x['cpu_s']) for x in rec)
        seen={x['key'] for x in rec};tries=0;cap=self.cfg.full_queries
        while len(rec)<cap and tries<cap*24:
            remaining=self.cfg.cpu_s-spent
            if remaining<=.04:
                self.data['last_cpu_censor']='CPU_EXHAUSTED_BEFORE_NEXT_QUERY';break
            n=len(rec);proposal_idx=n+tries
            if self.method!='R10D_BRACKET':ivs=self._baseline(self.method,proposal_idx)
            else:
                warm=round(cap*self.cfg.warm_fraction)
                if n<warm:ivs=self._baseline(('TTC','CONFLICT','DISTANCE')[proposal_idx%3],proposal_idx//3)
                else:ivs=self._refine(proposal_idx)
            tries+=1
            if not ivs:break
            key=fingerprint(ivs)
            if key in seen:continue
            start=time.process_time();full,censor=self._evaluate(ivs,remaining)
            cpu=time.process_time()-start;spent+=cpu
            if censor:
                self.data['last_cpu_censor']=censor;self._save();break
            if not isinstance(full,dict) or 'status' not in full or 'model_records' not in full:
                raise ValueError('R10D_EVALUATOR_MUST_RETURN_FULL_PT20_EVIDENCE')
            if not full.get('all_exogenous_matched',False):raise RuntimeError('R10D_EXOGENOUS_MISMATCH')
            if full['status'] not in ('ROBUST_MODEL_INTERNAL_FAILURE','MODEL_DEPENDENT_FAILURE',
                'UNRESOLVED_COUNTERFACTUAL','NO_FOUND_WITHIN_BUDGET'):
                raise ValueError('R10D_BAD_PT20_STATUS')
            gaps=[q.get('counterfactual_min_gap_m') for q in full['model_records'].values()]
            gaps=[abs(float(g)) for g in gaps if isinstance(g,(float,int)) and math.isfinite(g)]
            record={'key':key,'interventions':[asdict(v) for v in ivs],
                'cost':cost(ivs,max(2.,self.seed.agents['AV'].v)),
                'cpu_s':cpu,'min_abs_signed_gap':min(gaps) if gaps else None,
                'full':full,'no_real_cf_GT':True}
            rec.append(record);seen.add(key);self._save()
        found=[x for x in rec if self._risk(x)]
        robust=[x for x in found if x['full']['status']=='ROBUST_MODEL_INTERNAL_FAILURE']
        return {'method':self.method,'full_completed':len(rec),'full_target':cap,
             'cpu_budget_s':self.cfg.cpu_s,'actual_cpu_s':spent,
             'complete_equal_query_budget':len(rec)==cap,'cpu_censored':self.data['last_cpu_censor'] is not None,
             'any_model_found':bool(found),'all_credible_models_found':bool(robust),
             'minimum_found_any_cost':min((z['cost'] for z in found),default=None),
             'minimum_found_robust_cost':min((z['cost'] for z in robust),default=None),
             'right_censored_no_found':not bool(found),'not_global_minimum':True,
             'unresolved_candidate_count':sum(x['full']['status']=='UNRESOLVED_COUNTERFACTUAL' for x in rec),
             'all_full_PT20_for_success':True}
