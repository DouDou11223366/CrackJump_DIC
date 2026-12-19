"""R11 candidate: observed-mechanism + feedback-allocated, fully charged PT20 search.

STRICT EVIDENCE BOUNDARY
- Proposals see only seed.observed agents and prior PT20 outputs in this run.
- Evaluator is the UNMODIFIED caller-provided frozen S17/PT20 three-model oracle.
- No future actual AV2 trajectories, historical positive seeds, or offline labels.
- UNKNOWN is never called a negative/positive success.
- All completed evaluations, candidate CPU, invalid proposals, censoring are charged.
- Matched CPU and matched full-query results must be reported separately.

A research CANDIDATE, not validated on new real AV2 until prospective runner completes.
"""
from __future__ import annotations
from dataclasses import asdict
import hashlib,json,math,time
from pathlib import Path
from r10d_frontier import BracketBudget,ValidatedBoundarySearch,fingerprint
from r10j_policy_multimechanism import PolicyConditionedMultiMechanismFrontier
from r10_frontier import cost,halton
from r10_graph_dynamics import ContinuousDo

METHOD='R11_ADAPTIVE_MECHANISM_COST_PT20'
SUCCESS=('MODEL_DEPENDENT_FAILURE','ROBUST_MODEL_INTERNAL_FAILURE')
STATUS=SUCCESS+('UNRESOLVED_COUNTERFACTUAL','NO_FOUND_WITHIN_BUDGET')
MECHANISMS=('lead_brake','speed_intent','arrival_shift','side_cutin',
            'crossing','joint','ttc','conflict','distance')


def bounded(x,lo,hi): return min(hi,max(lo,float(x)))


def supported_failures(full):
    return tuple(sorted(k for k,r in full['model_records'].items()
                        if r.get('considered_in_CAL_supported_set',True) and
                        r.get('new_failure_indicator') is True))


def signature(full):
    """Within-model event identity; not physical causal attribution."""
    return tuple(sorted((k,tuple(sorted(r.get('new_event_types',[]))),r.get('first_event_actor'))
            for k,r in full['model_records'].items()
            if r.get('considered_in_CAL_supported_set',True) and
               r.get('new_failure_indicator') is True))


def physical_signature(record):
    # Event identity AND edited actors/families must both match before cost
    # contraction can be described as on the same intervention mechanism.
    actors=tuple(sorted((z['target'],z['family']) for z in record['interventions']))
    return signature(record['full']),actors


def feedback(full):
    """Descriptive proxy only, never a substitute for PT20 failure verdict.

    Gap reduction by model is clipped to [0,1] to avoid proxy scale dominating
    a verified failure. Unknown labels contribute no verified success vote.
    """
    rs=[r for r in full['model_records'].values() if r.get('considered_in_CAL_supported_set',True)]
    if not rs:return 0.
    gm=[]
    for r in rs:
        a,b=r.get('factual_min_gap_m'),r.get('counterfactual_min_gap_m')
        if isinstance(a,(float,int)) and isinstance(b,(float,int)) and math.isfinite(a) and math.isfinite(b):
            gm.append(bounded((a-b)/max(1.,abs(a)),0.,1.))
    ntrue=sum(r.get('new_failure_indicator') is True for r in rs)
    # Reward cap 1.0; each positive adds 0.75/|model set|, all models retained.
    return min(1.,.75*ntrue/len(rs)+.25*(sum(gm)/len(gm) if gm else 0.))


def kinematic_diagnostic(seed,ivs):
    '''Non-gating diagnostics beyond original frozen intervention legality.

    Existing baselines and frozen PT20 are unchanged. These checks identify
    negative implied velocity under simplified constant acceleration and
    impossible time or magnitude values; road-lane feasibility is UNKNOWN
    without a lane geometry oracle and therefore never claimed as certified.
    '''
    flags=[]
    for q in ivs:
        agent=seed.agents.get(q.target)
        if agent is None:flags.append('TARGET_MISSING');continue
        values=(q.magnitude,q.start_s,q.duration_s)
        if not all(math.isfinite(float(x)) for x in values):flags.append('NONFINITE');continue
        if q.family=='YIELD_BRAKE' and agent.v-abs(q.magnitude)*q.duration_s < -1e-8:
            flags.append('POTENTIAL_STOP_OR_REVERSE')
        if q.family=='SPEED_INTENT' and agent.v+q.magnitude*q.duration_s< -1e-8:
            flags.append('POTENTIAL_NEGATIVE_SPEED')
    return {'flags':sorted(set(flags)),
            'lane_geometry_consistency':'NOT_CERTIFIED',
            'frozen_legacy_validate_unmodified':True}

ABLATIONS=('full','uniform_mechanism','no_feedback','no_refinement','no_side_cutin','no_joint',
           'no_mechanism_routing','fixed_seed_schedule','no_adaptive_allocation',
           'no_event_boundary_refinement')

class AdaptiveMechanismCostFrontier(PolicyConditionedMultiMechanismFrontier):
    def __init__(self,seed,evaluator,out_dir,config=None,credible_set=(),ablation='full'):
        if ablation not in ABLATIONS:raise ValueError('R11_BAD_ABLATION')
        super().__init__(seed,evaluator,out_dir,config,credible_set)
        self.ablation=ablation
        self.pin.update({'ablation':ablation,'method':METHOD,'algorithm_version':'R11_V2_ABLATION_DISENTANGLED_20261123',
          'all_completed_PT20_charged':True,'unknown_not_negative':True,
          'reward_is_proxy_not_truth':True,'cpu_includes_all_proposals':True,
          'fresh_dev_seed_oracle_absent':True})
        self.file=self.out/'R11_ADAPTIVE_MECHANISM_LEDGER.json'
        if self.file.exists():
            self.data=json.loads(self.file.read_text())
            if self.data.get('pin')!=self.pin:raise RuntimeError('R11_RESUME_PIN_MISMATCH')
        else:
            self.data={'pin':self.pin,'records':[],'cpu_charged_s':0.,
                       'proposal_failures':[],'censor_reason':None}
        self._cpu_charged=float(self.data.get('cpu_charged_s',0.))

    def _save(self):
        self.data['cpu_charged_s']=self._cpu_charged
        tmp=self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(self.file)

    def _available(self):
        targets=self._observed_targets()
        present=[]
        if targets['forward']:present+=['lead_brake','speed_intent','arrival_shift']
        if targets['side']:present+=['side_cutin']
        if targets['crossing']:present+=['crossing']
        if targets['forward'] and targets['side']:present+=['joint']
        for m in ('ttc','conflict','distance'):
            if self.proposers.get(m.upper()) is not None:present.append(m)
        if self.ablation=='no_side_cutin':
            present=[m for m in present if m not in ('side_cutin','joint')]
        elif self.ablation=='no_joint':
            present=[m for m in present if m!='joint']
        return targets,present

    def _prior(self,m,targets):
        f=targets['forward'];s=targets['side'];c=targets['crossing']
        if m in ('lead_brake','speed_intent','arrival_shift') and f:
            z=f[0];return .20+.4/(1.+min(10.,z['ttc']))+.2*min(1.,z['closing']/8.)
        if m in ('side_cutin','joint') and s:
            z=s[0];return .17+.35/(1.+abs(z['lat'])/3.)+.15/(1.+abs(z['long'])/12.)
        if m=='crossing' and c:
            z=c[0];return .22+.3/(1.+z['closest']/4.)+.15/(1.+z['tclosest'])
        return {'ttc':.12,'conflict':.13,'distance':.1}.get(m,0.)

    def _choose(self,i,targets,available):
        # Mandatory coverage of plausible distinct mechanisms before feedback exploitation.
        # With a 12-query budget, this occupies no more than six successful queries.
        queried={m:[] for m in available}
        for r in self.data['records']:
            if r.get('mechanism') in queried:queried[r['mechanism']].append(r)
        if self.ablation in ('uniform_mechanism','no_mechanism_routing'):
            return min(available,key=lambda m:(len(queried[m]),MECHANISMS.index(m)))
        if self.ablation in ('fixed_seed_schedule','no_adaptive_allocation'):
            # Freeze *mechanism allocation* from observed geometry only. A
            # verified positive may still trigger the event refiner in the
            # fixed-seed-schedule ablation; it cannot alter this seed order.
            ordered=sorted(available,key=lambda m:(-self._prior(m,targets),MECHANISMS.index(m)))
            exploration_index=sum(r.get('mechanism')!='verified_local_refinement'
                                  for r in self.data['records'])
            return ordered[exploration_index%len(ordered)]
        unused=[m for m in available if not queried[m]]
        if unused and i<max(4,math.ceil(.5*self.cfg.full_queries)):
            return max(unused,key=lambda m:(self._prior(m,targets),-MECHANISMS.index(m)))
        total=sum(len(x) for x in queried.values())
        def value(m):
            rs=queried[m];n=len(rs)
            avg=(sum(r.get('feedback_reward',0.) for r in rs)/n) if (n and self.ablation!='no_feedback') else 0.
            confidence=.12*math.sqrt(2.*math.log(max(2,total+2))/(n+1))
            return avg+.15*self._prior(m,targets)+confidence
        return max(available,key=lambda m:(value(m),-MECHANISMS.index(m)))

    def _candidate(self,m,i,targets):
        f,s,c=(targets['forward'],targets['side'],targets['crossing'])
        if m in ('ttc','conflict','distance'):
            return ValidatedBoundarySearch._baseline(self,m.upper(),i)
        if m=='joint':
            a=f[(i//3)%min(3,len(f))];b=s[(i//2)%min(3,len(s))]
            if a['aid']==b['aid']:return None
            start=.10 if self.seed.horizon>.3 else 0.
            return (ContinuousDo(a['aid'],'YIELD_BRAKE',min(2.5,1.5+.15*a['closing']),0.,min(2.0,self.seed.horizon)),
                    ContinuousDo(b['aid'],'LATERAL_BIAS',math.copysign(.15,-b['lat']),start,min(1.9,self.seed.horizon-start)))
        if m=='side_cutin':
            z=s[(i//2)%min(3,len(s))]
            v=(.18,.14,.10)[i%3]*(-1. if z['lat']>0 else 1.)
            t=bounded(.3*max(0,z['long']-4)/max(1.,self.seed.agents['AV'].v),0.,1.3)
            return (ContinuousDo(z['aid'],'LATERAL_BIAS',v,t,min(2.2,self.seed.horizon-t)),)
        if m=='crossing':
            z=c[(i//3)%min(3,len(c))]
            t=bounded(z['tclosest']-.8,0.,self.seed.horizon-.4)
            return (ContinuousDo(z['aid'],'ARRIVAL_SHIFT',(1.5,2.2,1.0)[i%3],t,min(1.8,self.seed.horizon-t)),)
        z=f[(i//3)%min(3,len(f))]; t=bounded(z['ttc']-2.4,0.,1.4) if z['ttc']<10 else .15
        t=bounded(t,0,self.seed.horizon-.2)
        magnitude=(2.4,1.65,1.1)[i%3]
        family={'lead_brake':'YIELD_BRAKE','speed_intent':'SPEED_INTENT','arrival_shift':'ARRIVAL_SHIFT'}[m]
        if family=='SPEED_INTENT':magnitude=(.6,1.1,1.8)[i%3]
        if family=='ARRIVAL_SHIFT':magnitude=(1.8,1.2,2.4)[i%3]
        return (ContinuousDo(z['aid'],family,magnitude,t,min(2.4,self.seed.horizon-t)),)

    def _refinement_priority(self,query_index):
        '''Predeclared exploration/exploitation rule; no risk oracle other than paid PT20.
        The no_adaptive_allocation variant retains a fixed scheduling decision,
        while mechanism selection and the event-aware refiner remain unchanged.
        '''
        if self.ablation in ('no_refinement','no_event_boundary_refinement'):
            return False
        records=self.data['records']
        if query_index<math.ceil(.5*self.cfg.full_queries):return False
        positives=[r for r in records if r['full']['status'] in SUCCESS]
        if not positives:return False
        if self.ablation=='no_adaptive_allocation':return (query_index%3)!=2
        nlocal=sum(r.get('mechanism')=='verified_local_refinement' for r in records)
        if nlocal>=max(1,math.ceil(self.cfg.full_queries/3)):return False
        # A late Gated-only event is still valid as an any-model finding, but
        # prioritizing it for local improvement can crowd out mechanism search.
        if query_index%4==3:return False
        recent=[r for r in records if r.get('mechanism')=='verified_local_refinement'][-2:]
        if len(recent)==2 and not any(r.get('verified_same_event_and_actor_cost_contraction') for r in recent):
            return False
        return True

    def _local_candidate(self,i):
        pos=[r for r in self.data['records'] if r['full']['status'] in SUCCESS]
        if not pos:return None
        # Physical signatures can differ even for equal scalar risk. Preserve group.
        groups={}
        for r in pos:groups.setdefault(physical_signature(r),[]).append(r)
        def group_score(key):
            rows=groups[key];minimum=min(r['cost'] for r in rows)
            best=min(rows,key=lambda r:r['cost'])
            onsets=[v.get('earliest_new_onset_interval_s') for v in best['full']['model_records'].values()
                if v.get('new_failure_indicator') is True]
            late=bool(onsets) and all(isinstance(o,list) and o[0]>=self.seed.horizon-.5 for o in onsets)
            return (late,minimum)
        keys=sorted(groups,key=group_score)
        best=min(groups[keys[(i//5)%len(keys)]],key=lambda r:r['cost'])
        self._anchor_reference={'cost':best['cost'],
             'key':best['key'],'physical_signature':str(physical_signature(best)),
             'positive_supported_models':list(supported_failures(best['full']))}
        ivs=[ContinuousDo(**q) for q in best['interventions']]
        axis=i%5
        new=[]
        for j,z in enumerate(ivs):
            if len(ivs)>1 and j != (i//5)%len(ivs):new.append(z);continue
            if axis<3:
                # A negative sample at this SAME (actor, family, onset, duration)
                # can suggest a *sampled* local bracket. This is not a
                # monotonicity assumption: the midpoint is itself charged to
                # the frozen evaluator, and no untested interval is certified.
                low=[]
                for r in self.data['records']:
                    if r['full']['status']!='NO_FOUND_WITHIN_BUDGET':continue
                    if len(r['interventions'])!=len(ivs):continue
                    q=r['interventions'][j]
                    if (q['target'],q['family'])!=(z.target,z.family):continue
                    if abs(q['start_s']-z.start_s)>1e-7 or abs(q['duration_s']-z.duration_s)>1e-7:continue
                    if 0<abs(q['magnitude'])<abs(z.magnitude) and q['magnitude']*z.magnitude>0:
                        low.append(abs(q['magnitude']))
                if low and axis==0:
                    proposed=.5*(max(low)+abs(z.magnitude))*(1 if z.magnitude>=0 else -1)
                else: proposed=z.magnitude*(.65,.80,.92)[axis]
                new.append(ContinuousDo(z.target,z.family,proposed,z.start_s,z.duration_s))
            elif axis==3:
                new.append(ContinuousDo(z.target,z.family,z.magnitude,z.start_s,max(.20,z.duration_s*.78)))
            else:
                start=bounded(z.start_s+.15,0.,self.seed.horizon-.2)
                new.append(ContinuousDo(z.target,z.family,z.magnitude,start,min(z.duration_s,self.seed.horizon-start)))
        return tuple(new)

    def run(self):
        records=self.data['records'];seen={r['key'] for r in records}
        if records and any('mechanism' not in r for r in records):raise RuntimeError('R11_NOT_OWN_LEDGER')
        attempts=0;begin=time.process_time();prior=self._cpu_charged
        self._anchor_reference=None
        while len(records)<self.cfg.full_queries and attempts<self.cfg.full_queries*30:
            elapsed=time.process_time()-begin
            remaining=self.cfg.cpu_s-prior-elapsed
            if remaining<=.05:
                self.data['censor_reason']='CPU_EXHAUSTED_BEFORE_NEXT_QUERY';break
            targets,available=self._available()
            if not available:
                self.data['censor_reason']='NO_VALID_OBSERVED_MECHANISMS';break
            query_i=len(records); j=query_i+attempts
            self._anchor_reference=None
            if self._refinement_priority(query_i):
                mechanism='verified_local_refinement';ivs=self._local_candidate(j)
            else:
                mechanism=self._choose(query_i,targets,available)
                # In fixed-schedule controls, the proposal template index is
                # independent of how many charged local refinements occurred.
                proposal_index=(sum(r.get('mechanism')!='verified_local_refinement'
                    for r in self.data['records']) if self.ablation in
                    ('fixed_seed_schedule','no_adaptive_allocation') else j)
                ivs=self._candidate(mechanism,proposal_index,targets)
            attempts+=1
            if ivs is None:continue
            try:
                for q in ivs:q.validate(self.seed)
            except ValueError as e:
                if len(self.data['proposal_failures'])<50:
                    self.data['proposal_failures'].append({'attempt':attempts,'reason':str(e),'mechanism':mechanism})
                continue
            key=fingerprint(ivs)
            if key in seen:
                # Deterministic, fully evaluated novelty perturbation; no free
                # risk knowledge is queried. A duplicate never uses a PT20 slot.
                fresh=[]
                for k,v in enumerate(ivs):
                    bd=.18 if v.family=='LATERAL_BIAS' else 2.5
                    mag=bounded(v.magnitude*(.88+.22*halton(attempts+7+k,2)),-bd,bd)
                    start=bounded(v.start_s+.09*(halton(attempts+11+k,3)-.5),0.,self.seed.horizon-.2)
                    duration=min(v.duration_s,self.seed.horizon-start)
                    fresh.append(ContinuousDo(v.target,v.family,mag,start,duration))
                ivs=tuple(fresh)
                if any(q.duration_s<=0 for q in ivs):continue
                key=fingerprint(ivs)
                if key in seen:continue
            elapsed=time.process_time()-begin
            remaining=self.cfg.cpu_s-prior-elapsed
            if remaining<=.05:
                self.data['censor_reason']='CPU_EXHAUSTED_BEFORE_PT20';break
            # The parent evaluator arms a CPU timer, but NO model-set outcome is
            # accepted unless the whole unchanged PT20 call returns cleanly.
            full,censor=ValidatedBoundarySearch._evaluate(self,ivs,remaining)
            if censor:
                self.data['censor_reason']=censor;break
            if not isinstance(full,dict) or full.get('status') not in STATUS or not isinstance(full.get('model_records'),dict):
                raise RuntimeError('R11_INVALID_FROZEN_PT20_RETURN')
            if not full.get('all_exogenous_matched',False):raise RuntimeError('R11_EXOGENOUS_UNMATCHED')
            # Sanity: success implies at least one explicitly supported new event.
            positive=supported_failures(full)
            if (full['status'] in SUCCESS) != bool(positive):raise RuntimeError('R11_PT20_STATUS_VOTE_MISMATCH')
            record={'key':key,'interventions':[asdict(x) for x in ivs],
                    'cost':cost(ivs,max(2.,self.seed.agents['AV'].v)),
                    'full':full,'mechanism':mechanism,
                    'feedback_reward':feedback(full),
                    'positive_model_count':len(positive),
                    'event_signature':str(signature(full)),
                    'legacy_legality_checked':True,
                    'physical_diagnostic':kinematic_diagnostic(self.seed,ivs),
                    'cpu_cumulative_s':prior+(time.process_time()-begin),
                    'no_real_cf_GT':True}
            if mechanism=='verified_local_refinement' and self._anchor_reference is not None:
                record['anchor_reference']=self._anchor_reference
                record['verified_same_event_and_actor_cost_contraction']=(
                    full['status'] in SUCCESS and
                    str(physical_signature(record))==self._anchor_reference['physical_signature'] and
                    record['cost'] < self._anchor_reference['cost']-1e-12)
                record['verified_cost_reduction_ratio']=(1.-record['cost']/self._anchor_reference['cost']) if record['verified_same_event_and_actor_cost_contraction'] and self._anchor_reference['cost']>0 else None
            records.append(record);seen.add(key)
            self._cpu_charged=prior+(time.process_time()-begin)
            self._save()
        self._cpu_charged=prior+(time.process_time()-begin)
        if len(records)<self.cfg.full_queries and self.data.get('censor_reason') is None:
            self.data['censor_reason']='PROPOSAL_EXHAUSTION_BEFORE_FULL_BUDGET'
        if self._cpu_charged>self.cfg.cpu_s+.005 and not self.data.get('censor_reason'):
            self.data['censor_reason']='CPU_OVERRUN_ON_COMPLETED_PT20'
        self._save()
        pos=[(k+1,r) for k,r in enumerate(records) if r['full']['status'] in SUCCESS]
        robust=[r for _,r in pos if r['full']['status']=='ROBUST_MODEL_INTERNAL_FAILURE']
        local=[r for _,r in pos if r['mechanism']=='verified_local_refinement']
        return {'method':METHOD,'ablation':self.ablation,'full_completed':len(records),'full_target':self.cfg.full_queries,
                'cpu_budget_s':self.cfg.cpu_s,'cpu_including_proposals_s':self._cpu_charged,
                'cpu_censored':bool(self.data['censor_reason']),'censor_reason':self.data['censor_reason'],
                'any_model_found':bool(pos),'all_credible_models_found':bool(robust),
                'minimum_found_any_cost':min((r['cost'] for _,r in pos),default=None),
                'minimum_found_robust_cost':min((r['cost'] for r in robust),default=None),
                'first_positive_full_query':pos[0][0] if pos else None,
                'positive_model_counts':[r['positive_model_count'] for _,r in pos],
                'n_positive_refinements':len(local),
                'n_mechanism_exploration_queries':sum(r['mechanism']!='verified_local_refinement' for r in records),
                'n_local_refinement_queries':sum(r['mechanism']=='verified_local_refinement' for r in records),
                'n_diagnostic_kinematic_flags':sum(bool(r.get('physical_diagnostic',{}).get('flags')) for r in records),
                'n_verified_same_event_and_actor_cost_contractions':sum(bool(r.get('verified_same_event_and_actor_cost_contraction')) for r in records),
                'mechanisms_tested':sorted({r['mechanism'] for r in records}),
                'right_censored_no_found':not bool(pos),
                'complete_equal_query_budget':len(records)==self.cfg.full_queries,
                'no_free_historical_success_seeds':True,
                'only_observed_selection_and_prior_PT20_feedback':True,
                'not_global_minimum':True}
