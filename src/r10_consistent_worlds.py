"""R10 matched-control 3-dynamics finite model family.

All families run exactly the same S17 ActiveSetPlanner ego continuation, same
observed seed, index-matched exogenous noise, original ocjid plant and unchanged
S15/PT20 event evaluator. Only non-ego dynamics differ. Compared to R9 legacy,
TWJ1 here is its S4 _actions CORE without JOINT coordinated_actions; labels
must not imply numerical identity to R9's entire TWJ1 wrapper.
"""
from __future__ import annotations
import copy,math
from s3s4_closedloop import VEHICLES
from twinworld import _actions,exogenous_input,_record
from s17_active_planner import ActiveSetPlanner
from ocjid import _integrate
from s15_events import paired_v2
from r10_graph_dynamics import ContinuousDo,GraphResponse,_intervene_actions
from r10_frontier import cost,classify

MODEL_FAMILIES=('TWJ1_CORE_COMMON_S17','INERTIAL_PEERS_COMMON_S17','R10_GRAPH_COMMON_S17')


def rollout_common(seed,mode,graph=None,interventions=(),steps=None):
    for iv in interventions:iv.validate(seed)
    if mode not in MODEL_FAMILIES:raise ValueError('R10_INVALID_FAMILY')
    if mode=='R10_GRAPH_COMMON_S17' and graph is None:raise ValueError('R10_NO_FITTED_GRAPH_MODEL')
    w=copy.deepcopy(seed);w.step_index=0;w.intervention=None;w.history=[];w.exo_log=[]
    w.constraints={k:0 for k in w.constraints};w.r10_action_log=[]
    _record(w)
    n=round(w.horizon/w.dt) if steps is None else int(steps)
    planner=ActiveSetPlanner()
    for k in range(n):
        old=w.agents;exo=exogenous_input(w)
        nominal=_actions(w,exo) # ego nominal held constant across model families
        selected=planner.decide(w,nominal)
        ego_cmd=(float(selected['a']),float(selected['omega'])) if selected else nominal['AV'][:2]
        controls={};t=k*w.dt
        for aid,s in old.items():
            if aid=='AV':a,o=ego_cmd
            elif s.kind not in VEHICLES:a,o=nominal[aid][:2]
            elif mode=='TWJ1_CORE_COMMON_S17':a,o=nominal[aid][:2]
            elif mode=='INERTIAL_PEERS_COMMON_S17':a,o=exo[aid] # 0 acceleration/yaw-rate plus common perturbation
            else:
                a,o=graph.predict(s,old,ego_cmd)
                a+=exo[aid][0];o+=exo[aid][1]
            if aid!='AV':a,o=_intervene_actions(a,o,t,interventions,aid)
            controls[aid]=(a,o)
        new={aid:_integrate(s,controls[aid][0],controls[aid][1],w.dt) for aid,s in old.items()}
        for aid,s in new.items():
            before=old[aid]
            w.constraints['jerk_violations']+=int(abs(s.a-before.a)>8.*w.dt+1e-7)
            w.constraints['accel_violations']+=int(s.a<-4.50001 or s.a>2.20001)
            w.constraints['yaw_violations']+=int(abs(s.omega)>.65001)
            w.constraints['lateral_acc_violations']+=int(s.kind in VEHICLES and s.v*abs(s.omega)>3.50001)
        w.r10_action_log.append({'t_s':t,'commands':{aid:controls[aid] for aid in sorted(controls)},
           'plant':{aid:(new[aid].a,new[aid].omega) for aid in sorted(new)},
           'ego_branch':selected.get('decision_branch','UNINSTRUMENTED') if selected else 'MISSING'})
        w.agents=new;w.step_index+=1;_record(w)
        w.exo_log.append({'k':k,'values':{aid:list(exo[aid]) for aid in sorted(old)}})
    return w


def observed_dynamic_difference(a,b):
    # Factual world model diversity, not independent real-CF identification.
    diffs=[]
    for fa,fb in zip(a.history,b.history):
        for aid,sa in fa['agents'].items():
            if aid=='AV' or aid not in fb['agents']:continue
            sb=fb['agents'][aid]
            diffs.append(math.hypot(sa['x']-sb['x'],sa['y']-sb['y']))
    return max(diffs,default=0.)


def _actual_dose(fact,cf,ivs):
    tgs={iv.target for iv in ivs};value=0.;dt=fact.dt
    for i,(a,b) in enumerate(zip(fact.r10_action_log,cf.r10_action_log)):
        for aid in tgs:
            pa=a['plant'][aid];pb=b['plant'][aid]
            v=fact.history[i]['agents'][aid]['v'] if aid in fact.history[i]['agents'] else 10.
            value+=(abs(pa[0]-pb[0])+v*abs(pa[1]-pb[1]))*dt*1.
    return value


def evaluate_consistent_set(seed,graph:GraphResponse,interventions=(),cached_factual=None,include_event_witnesses=False):
    factuals={} if cached_factual is None else cached_factual
    indicators={};models={}
    base_worlds={}
    for mode in MODEL_FAMILIES:
        if mode not in factuals:factuals[mode]=rollout_common(seed,mode,graph,())
        f=factuals[mode]
        cf=rollout_common(seed,mode,graph,interventions)
        event=paired_v2(f,cf)
        indicators[mode]=event['new_clean_to_grid_supported_event']
        if mode=='R10_GRAPH_COMMON_S17' and graph.cal_factual_descriptive_support is False:
            indicators[mode]=None # CAL facts reject support; still inspect CF diagnostics, but cannot claim robustness
        base_worlds[mode]=f
        models[mode]={'factual_clean_grid':event['model_factual_grid_clean'],
         'new_clean_to_grid_event':event['new_clean_to_grid_supported_event'],
         'grid_new_events':event['n_new_grid_supported_events'],
         'earliest_new_event_time_interval_s':min((e['counterfactual']['first_onset_interval_s']
             for e in event['event_witnesses'] if e['is_new_grid_event'] and e['counterfactual']['first_onset_interval_s'] is not None),default=None),
         'realized_non_ego_action_dose_m_equivalent':_actual_dose(f,cf,interventions),
         'jerk_violations_factual':f.constraints['jerk_violations'],
         'jerk_violations_cf':cf.constraints['jerk_violations'],
         'exogenous_equal':f.exo_log==cf.exo_log,
         'event_witnesses':event['event_witnesses'] if include_event_witnesses else None}
    max_difference={f'{k}_vs_GRAPH':observed_dynamic_difference(f,base_worlds['R10_GRAPH_COMMON_S17'])
        for k,f in base_worlds.items() if k!='R10_GRAPH_COMMON_S17'}
    return {'indicators':indicators,'extra':{'model_records':models,
       'factual_intermodel_max_peer_position_diff_m':max_difference,
       'requested_control_cost_m_equivalent':cost(interventions,max(2.,seed.agents['AV'].v)),
       'same_ego_policy':'S17_ACTIVE_SET_CV',
       'same_exogenous_indexed_by_agent_step':True,
       'legacy_r9_tw_j1_wrapper_numerically_identical':False,
       'not_real_counterfactual_truth':True,
       'graph_cal_factual_support_only_not_cf_coverage':graph.cal_factual_descriptive_support},'verdict':classify(indicators)}
