"""R10 continuation: factual-gated finite-model causal evidence.

No model ensemble automatically yields a confidence interval. A factual model
that is UNKNOWN or RISK cannot certify a clean-to-risk counterfactual effect.
"""
from __future__ import annotations
import math,time,collections
from r10_consistent_worlds import rollout_common,MODEL_FAMILIES
from r10_frontier import cost
from s15_events import paired_v2,_risk_flags
from s12_road import footprint

ALIASES={'TWJ1_CORE_COMMON_S17':'TWJ1_CORE_COMMON_S17',
         'INERTIAL_PEERS_COMMON_S17':'INERTIAL_PEERS_COMMON_S17',
         'R10B_PHYSICS_GRAPH_RESIDUAL':'R10_GRAPH_COMMON_S17',
         'R10_GRAPH_FULL':'R10_GRAPH_COMMON_S17'}


def factual_baselines(seed,model,model_alias='R10B_PHYSICS_GRAPH_RESIDUAL'):
    models={'TWJ1_CORE_COMMON_S17':None,'INERTIAL_PEERS_COMMON_S17':None,
            model_alias:model}
    rows={};worlds={}
    for name,mdl in models.items():
        mode=ALIASES[name]
        w=rollout_common(seed,mode,mdl)
        ev=paired_v2(w,w)
        rows[name]={'factual_grid_clean':ev['model_factual_grid_clean'],
                    'n_duration_uncertain':ev['n_duration_uncertain_factual_events'],
                    'road_unknown_reasons':ev['road_unknown_reasons'],
                    'not_real_GT_calibration':True}
        worlds[name]=w
    values=[v['factual_grid_clean'] for v in rows.values()]
    if all(v is True for v in values):klass='FACTUAL_CLEAN_ALL_MODELS'
    elif all(v is False for v in values):klass='FACTUAL_ALREADY_RISK'
    elif all(v is None for v in values):klass='FACTUAL_UNKNOWN'
    elif len(set(map(str,values)))>1:klass='FACTUAL_BASELINE_DISAGREEMENT'
    elif any(v is None for v in values):klass='FACTUAL_UNKNOWN'
    else:klass='FACTUAL_ALREADY_RISK'
    return {'factual_states':rows,'factual_worlds':worlds,
            'baseline_class':klass,'model_family_is_finite_assumptions':True,
            'not_counterfactual_identification':True}


def credible_baseline_class(baselines,model_names):
    values=[baselines['factual_states'][m]['factual_grid_clean'] for m in model_names]
    if not values:return 'FACTUAL_UNKNOWN'
    if all(v is True for v in values):return 'FACTUAL_CLEAN_ALL_MODELS'
    if all(v is False for v in values):return 'FACTUAL_ALREADY_RISK'
    if all(v is None for v in values):return 'FACTUAL_UNKNOWN'
    if len(set(map(str,values)))>1:return 'FACTUAL_BASELINE_DISAGREEMENT'
    return 'FACTUAL_UNKNOWN' if any(v is None for v in values) else 'FACTUAL_ALREADY_RISK'


def min_signed_gap(w):
    low=None
    for fr in w.history:
        a=fr['agents'].get('AV')
        if a is None:continue
        for aid,b in fr['agents'].items():
            if aid=='AV':continue
            _,_,d,_=_risk_flags(a,b)
            if d is not None and math.isfinite(d):
                low=d if low is None else min(low,d)
    return low


def fast_physical_screen(seed,ivs,factual,graph_model,alias='R10B_PHYSICS_GRAPH_RESIDUAL'):
    """Low fidelity: one dynamics hypothesis, continuous OBB + ROAD proxy.

    A screen is NOT a valid PT20 certificate; passed candidates must be
    evaluated with unchanged original paired_v2 before declaring failure.
    """
    begin=time.process_time()
    mode=ALIASES[alias]
    c=rollout_common(seed,mode,graph_model,ivs)
    f=factual
    gf=min_signed_gap(f);gc=min_signed_gap(c)
    road_unknown=False;road_area_max=0.
    for fr in c.history[::4]:
        road=footprint(fr['agents']['AV'],c.static_map)
        if road['state'] is None:road_unknown=True
        elif road['uncovered_area_m2'] is not None:road_area_max=max(road_area_max,float(road['uncovered_area_m2']))
    delta=None if gf is None or gc is None else gf-gc
    return {'model':alias,'factual_min_gap_m':gf,'counterfactual_min_gap_m':gc,
       'gap_closing_effect_m':delta,'max_sampled_ego_offroad_area_m2':road_area_max,
       'road_unknown':road_unknown,'cpu_s':time.process_time()-begin,
       'not_PT20_event_certificate':True}


def full_evidence(seed,ivs,baselines,graph_model,credible_models=None,
                  graph_alias='R10B_PHYSICS_GRAPH_RESIDUAL',save_event_witnesses=False):
    begin=time.process_time()
    names=['TWJ1_CORE_COMMON_S17','INERTIAL_PEERS_COMMON_S17',graph_alias]
    selected=set(names if credible_models is None else credible_models)
    records={};votes={}
    for name in names:
        f=baselines['factual_worlds'][name]
        cf=rollout_common(seed,ALIASES[name],graph_model if name==graph_alias else None,ivs)
        ev=paired_v2(f,cf)
        vote=ev['new_clean_to_grid_supported_event']
        if ev['model_factual_grid_clean'] is not True:
            # If factual already RISK, model cannot supply a *new* failure vote.
            # None if factual UNKNOWN; false if factual known RISK.
            vote=None if ev['model_factual_grid_clean'] is None else False
        # CAL unsupported graph is still descriptive but not in credible voting.
        votes[name]=vote if name in selected else None
        episodes=ev['event_witnesses']
        records[name]={
          'considered_in_CAL_supported_set':name in selected,
          'factual_clean_grid':ev['model_factual_grid_clean'],
          'new_failure_indicator':vote,
          'n_new_grid_events':ev['n_new_grid_supported_events'],
          'n_duration_uncertain':ev['n_duration_uncertain_counterfactual_events'],
          'earliest_new_onset_interval_s':min((x['counterfactual']['first_onset_interval_s'] for x in episodes
                  if x['is_new_grid_event'] and x['counterfactual']['first_onset_interval_s'] is not None),default=None),
          'new_event_types':sorted({x['type'] for x in episodes if x['is_new_grid_event']}),
          'max_severity_worsening':max((x['max_same_time_severity_worsening'] for x in episodes
                  if x['max_same_time_severity_worsening'] is not None),default=None),
          'factual_min_gap_m':min_signed_gap(f),
          'counterfactual_min_gap_m':min_signed_gap(cf),
          'exo_matched':f.exo_log==cf.exo_log,
          'jerk_factual':f.constraints['jerk_violations'],
          'jerk_cf':cf.constraints['jerk_violations'],
          'event_witnesses':episodes if save_event_witnesses else None}
    included=[votes[n] for n in names if n in selected]
    accepted_baseline=credible_baseline_class(baselines,selected)
    if not included:status='UNRESOLVED_COUNTERFACTUAL'
    elif accepted_baseline=='FACTUAL_CLEAN_ALL_MODELS' and all(x is True for x in included):
        status='ROBUST_MODEL_INTERNAL_FAILURE'
    elif any(x is True for x in included):status='MODEL_DEPENDENT_FAILURE'
    elif any(x is None for x in included):status='UNRESOLVED_COUNTERFACTUAL'
    else:status='NO_FOUND_WITHIN_BUDGET'
    if accepted_baseline!='FACTUAL_CLEAN_ALL_MODELS':
        # Keep true within-model effects as a descriptive mechanism, never as
        # an unqualified common-clean robust failure.
        if status=='ROBUST_MODEL_INTERNAL_FAILURE':status='FACTUAL_BASELINE_NOT_COMMON_CLEAN'
    return {'baseline_class':baselines['baseline_class'],
      'cal_supported_baseline_class':accepted_baseline,
      'status':status,'model_records':records,'cal_supported_models':sorted(selected),
      'requested_do_cost_m_equivalent':cost(ivs,max(2.,seed.agents['AV'].v)),
      'cpu_s':time.process_time()-begin,
      'all_exogenous_matched':all(r['exo_matched'] for r in records.values()),
      'n_unknown_models':sum(x is None for x in included),
      'model_set_credible_only_relative_to_assumptions':True,
      'no_real_counterfactual_GT':True}
