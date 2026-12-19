"""R10E CAL-locked finite model set, paired risk and non-vote event evidence.

A model in the finite set is a *hypothesis*, not a statistically calibrated
confidence draw. PT20 remains frozen. Model filtering must be performed only
using factual CAL data before unseen DEV counterfactual search.
"""
from __future__ import annotations
import math,time
from r10_consistent_worlds import rollout_common
from r10b_credibility import credible_baseline_class,min_signed_gap
from r10_frontier import cost
from s15_events import paired_v2

TW='TWJ1_CORE_COMMON_S17';IN='INERTIAL_PEERS_COMMON_S17'

def _roll(seed,name,model,ivs=()):
    if name in (TW,IN):return rollout_common(seed,name,None,ivs)
    return rollout_common(seed,'R10_GRAPH_COMMON_S17',model,ivs)

def factual_model_set(seed,catalog):
    rows={};worlds={}
    for name,mdl in catalog.items():
        w=_roll(seed,name,mdl)
        e=paired_v2(w,w)
        rows[name]={'factual_grid_clean':e['model_factual_grid_clean'],
          'n_duration_uncertain':e['n_duration_uncertain_factual_events'],
          'road_unknown_reasons':e['road_unknown_reasons'],
          'not_real_counterfactual_GT':True}
        worlds[name]=w
    return {'factual_states':rows,'factual_worlds':worlds,
      'factual_before_any_intervention':True,
      'only_model_internal_factual_classification':True}

def full_evidence(seed,ivs,catalog,baselines,credible_models,save_event_witnesses=False):
    t=time.process_time();selected=set(credible_models)
    if selected-set(catalog):raise ValueError('R10E_CREDIBLE_SET_UNKNOWN_MODEL')
    cls=credible_baseline_class(baselines,selected)
    votes={};records={}
    for name,model in catalog.items():
        f=baselines['factual_worlds'][name]
        cf=_roll(seed,name,model,ivs)
        event=paired_v2(f,cf)
        raw_vote=event['new_clean_to_grid_supported_event']
        if event['model_factual_grid_clean'] is not True:
            raw_vote=None if event['model_factual_grid_clean'] is None else False
        votes[name]=raw_vote if name in selected else None
        episodes=event['event_witnesses']
        records[name]={'considered_in_CAL_supported_set':name in selected,
          'factual_clean_grid':event['model_factual_grid_clean'],
          'new_failure_indicator':raw_vote,
          'n_new_grid_events':event['n_new_grid_supported_events'],
          'n_duration_uncertain':event['n_duration_uncertain_counterfactual_events'],
          'earliest_new_onset_interval_s':min((x['counterfactual']['first_onset_interval_s'] for x in episodes
                     if x['is_new_grid_event'] and x['counterfactual']['first_onset_interval_s'] is not None),default=None),
          'new_event_types':sorted({x['type'] for x in episodes if x['is_new_grid_event']}),
          'max_severity_worsening':max((x['max_same_time_severity_worsening'] for x in episodes
                     if x['max_same_time_severity_worsening'] is not None),default=None),
          'factual_min_gap_m':min_signed_gap(f),
          'counterfactual_min_gap_m':min_signed_gap(cf),
          'exo_matched':f.exo_log==cf.exo_log,
          'jerk_factual':f.constraints['jerk_violations'],'jerk_cf':cf.constraints['jerk_violations'],
          'event_witnesses':episodes if save_event_witnesses else None}
    included=[votes[n] for n in catalog if n in selected]
    if not included or cls!='FACTUAL_CLEAN_ALL_MODELS':status='UNRESOLVED_COUNTERFACTUAL'
    elif all(v is True for v in included):status='ROBUST_MODEL_INTERNAL_FAILURE'
    elif any(v is True for v in included):status='MODEL_DEPENDENT_FAILURE'
    elif any(v is None for v in included):status='UNRESOLVED_COUNTERFACTUAL'
    else:status='NO_FOUND_WITHIN_BUDGET'
    return {'baseline_class':cls,'cal_supported_baseline_class':cls,
      'status':status,'model_records':records,'cal_supported_models':sorted(selected),
      'requested_do_cost_m_equivalent':cost(ivs,max(2.,seed.agents['AV'].v)),
      'cpu_s':time.process_time()-t,
      'all_exogenous_matched':all(x['exo_matched'] for x in records.values()),
      'n_unknown_models':sum(v is None for v in included),
      'model_set_credible_only_relative_to_assumptions':True,
      'no_real_counterfactual_GT':True,'fixed_PT20_evaluator':True}
