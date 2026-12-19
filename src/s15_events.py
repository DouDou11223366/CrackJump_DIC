"""S15 PHYSICAL_TIME_EVENT_V2: paired sample-grid event duration in *seconds*.

V2 is independent of S13/S14's two-TRUE-frames rule.  It deliberately
separates: (i) sample-grid support, (ii) bounded onset interval, and
(iii) continuous-time certification.  Linear state interpolation supplies
new evaluation knots, NOT physically re-integrated states; accordingly a
positive span is GRID_SUPPORTED and never a continuous-time safety proof.

This module consumes predicted factual/counterfactual World histories only;
no AV2 future labels or held-out confirmation outcomes are used.
"""
from __future__ import annotations
import math
from collections import Counter
from s3s4_closedloop import VEHICLES,wrap
from s5s6_event_risk import pair_at
from s10_events import GAP_CRITICAL_M,TTC_CRITICAL_S,CONTACT_TOLERANCE_M
from s12_road import footprint,MIN_UNCOVERED_AREA

VERSION='PHYSICAL_TIME_EVENT_V2_GRID_SUPPORTED_NOT_CONTINUOUS_CERTIFICATE'
DURATION_S=0.20
EVENT_DT_S=0.05


def _tri_any(values):
    if any(x is True for x in values):return True
    if any(x is None for x in values):return None
    return False


def _state(history,t):
    """Interpolate same agent state at absolute time, preserving yaw wrap."""
    if not history or t < history[0]['t_s']-1e-8 or t > history[-1]['t_s']+1e-8:
        return None,False
    first=history[0];dt=history[1]['t_s']-first['t_s']
    if dt<=0:return None,False
    u=(t-first['t_s'])/dt;lo=max(0,min(len(history)-1,int(math.floor(u+1e-8))))
    if abs(history[lo]['t_s']-t)<1e-7:return history[lo]['agents'],False
    hi=min(len(history)-1,lo+1)
    if hi==lo:return None,False
    alpha=max(0.,min(1.,(t-history[lo]['t_s'])/(history[hi]['t_s']-history[lo]['t_s'])))
    left=history[lo]['agents'];right=history[hi]['agents'];ans={}
    for aid,x in left.items():
        if aid not in right:continue
        y=right[aid]
        if x.get('kind')!=y.get('kind'):continue
        s=dict(x)
        for k in ('x','y','v','a','omega','length','width'):
            if k in x and k in y and isinstance(x[k],(int,float)) and isinstance(y[k],(int,float)):
                s[k]=float(x[k]+alpha*(y[k]-x[k]))
        if 'yaw' in x and 'yaw' in y:s['yaw']=float(wrap(x['yaw']+alpha*wrap(y['yaw']-x['yaw'])))
        ans[aid]=s
    return ans,True


def _risk_flags(ego,peer):
    if ego is None or peer is None:return (None,None,None,None)
    try:
        pair=pair_at(ego,peer)
        gap=float(pair['signed_gap_m']);ttc=pair['ttc_s']
        if not math.isfinite(gap):return (None,None,None,None)
        contact=gap<=-CONTACT_TOLERANCE_M
        if contact:critical=True
        elif gap>GAP_CRITICAL_M:critical=False
        elif ttc is None:critical=None
        else:critical=bool(float(ttc)<=TTC_CRITICAL_S)
        return (bool(contact),critical,gap,ttc)
    except (ValueError,TypeError,KeyError,ArithmeticError):return (None,None,None,None)


def episode(values,times,duration_s=DURATION_S):
    """Conservative sample-span support; boundary uncertainty kept explicit.

    A run with n TRUE samples spaced delta has a *verified-sample span*
    delta*(n-1), not n*delta.  Any values between samples remain unobserved.
    DURATION_UNCERTAIN is returned when sparse TRUE evidence is not long
    enough to establish the declared time-span, including right-censoring.
    """
    if len(values)!=len(times):raise ValueError('S15_EVENT_LENGTH_MISMATCH')
    if not (duration_s>0):raise ValueError('S15_DURATION_POSITIVE')
    if not values:return {'status':'UNKNOWN','reason':'NO_SAMPLES','duration_s':duration_s}
    runs=[];start=None
    for i in range(len(values)+1):
        x=values[i] if i<len(values) else False
        if x is True and start is None:start=i
        elif x is not True and start is not None:
            a=start;b=i-1;start=None
            support=max(0.,times[b]-times[a])
            dtleft=times[a]-times[a-1] if a else (times[1]-times[0] if len(times)>1 else 0.)
            dtright=(times[b+1]-times[b]) if b+1<len(times) else 0.
            runs.append({'first_s':round(times[a],6),'last_s':round(times[b],6),
                'sample_span_s':round(support,6),
                'onset_interval_s':[round(times[a]-dtleft,6),round(times[a],6)],
                'end_right_censored':b==len(values)-1,
                'left_censored':a==0,
                'sample_count':b-a+1,'min_duration_grid_supported':support>=duration_s-1e-8,
                'unobserved_inter_sample_continuity':True,
                'duration_upper_bound_not_certified_s':round(support+dtleft+dtright,6)})
    supported=[r for r in runs if r['min_duration_grid_supported']]
    any_true=any(x is True for x in values)
    any_unknown=any(x is None for x in values)
    if supported:status='GRID_SUPPORTED'
    elif any_true:status='DURATION_UNCERTAIN'
    elif any_unknown:status='UNKNOWN'
    else:status='ABSENT_ON_GRID'
    return {'status':status,'required_duration_s':duration_s,'runs':runs,
        'first_onset_interval_s':(supported[0]['onset_interval_s'] if supported else None),
        'observed_true_sample_count':sum(x is True for x in values),
        'unknown_sample_count':sum(x is None for x in values),
        'right_censored_supported':any(r['end_right_censored'] for r in supported),
        'continuous_time_proven':False,
        'status_is_sampled_model_evidence_only':True}


def paired_v2(factual,cf,duration_s=DURATION_S,event_dt=EVENT_DT_S):
    """Evaluate actual twin rollouts on one independent physical-time grid."""
    if factual.scene_id!=cf.scene_id:raise ValueError('S15_MISMATCH_SCENE')
    if abs(factual.history[-1]['t_s']-cf.history[-1]['t_s'])>1e-7:
        raise ValueError('S15_MISMATCH_HORIZON')
    if duration_s<=0 or event_dt<=0 or event_dt>.2:raise ValueError('S15_EVENT_DT_OR_DURATION')
    horizon=factual.history[-1]['t_s'];n=round(horizon/event_dt)
    if abs(n*event_dt-horizon)>1e-7:raise ValueError('S15_EVENT_GRID_NOT_DIVIDING_HORIZON')
    times=[round(i*event_dt,6) for i in range(1,n+1)]
    peers=sorted({aid for w in (factual,cf) for fr in w.history for aid,a in fr['agents'].items()
                  if aid!='AV' and a.get('kind') in VEHICLES})
    stream={aid:{'OBB':([],[]),'CRITICAL':([],[]),'gap_f':[],'gap_c':[],
                  'ttc_f':[],'ttc_c':[]} for aid in peers}
    roadf=[];roadc=[];area_f=[];area_c=[];interpolated=0;unknown_counter=Counter()
    for t in times:
        fa,fi=_state(factual.history,t);ca,ci=_state(cf.history,t)
        if fi or ci:interpolated+=1
        if fa is None or ca is None:raise RuntimeError('S15_HISTORY_TIME_SUPPORT_MISSING')
        a=fa.get('AV');b=ca.get('AV')
        for aid in peers:
            x,y,g,ttc=_risk_flags(a,fa.get(aid));u,v,h,ttcd=_risk_flags(b,ca.get(aid))
            sr=stream[aid];sr['OBB'][0].append(x);sr['OBB'][1].append(u)
            sr['CRITICAL'][0].append(y);sr['CRITICAL'][1].append(v)
            sr['gap_f'].append(g);sr['gap_c'].append(h)
            sr['ttc_f'].append(ttc);sr['ttc_c'].append(ttcd)
        for agent,world,flags,areas in ((a,factual,roadf,area_f),(b,cf,roadc,area_c)):
            if agent is None:flags.append(None);areas.append(None);continue
            p=footprint(agent,world.static_map)
            flags.append(p['state']);areas.append(p['uncovered_area_m2'])
            if p['state'] is None:unknown_counter['ROAD_'+p.get('unknown_reason','UNKNOWN')]+=1
    episodes=[];f_status=[];c_status=[]
    def add(typ,aid,ff,cc,sevf=None,sevc=None):
        e=episode(ff,times,duration_s);v=episode(cc,times,duration_s)
        f_status.append(e['status']);c_status.append(v['status'])
        # Only order intervals with strictly non-overlapping bounds; overlapping
        # onset intervals mean the amount of advance is not point-identifiable.
        early=None
        if e['status']=='GRID_SUPPORTED' and v['status']=='GRID_SUPPORTED':
            f_on=e['first_onset_interval_s'];c_on=v['first_onset_interval_s']
            if c_on[1]<f_on[0]-1e-8:early=round(f_on[0]-c_on[1],6)
        increase=None
        if e['status']=='GRID_SUPPORTED' and v['status']=='GRID_SUPPORTED':
            sf=sum(r['sample_span_s'] for r in e['runs'] if r['min_duration_grid_supported'])
            sc=sum(r['sample_span_s'] for r in v['runs'] if r['min_duration_grid_supported'])
            increase=round(sc-sf,6) if sc>sf+1e-8 else 0.
        worsen=None
        if sevf is not None and sevc is not None:
            diffs=[c-f for f,c in zip(sevf,sevc) if f is not None and c is not None and math.isfinite(f) and math.isfinite(c)]
            worsen=max(diffs,default=None)
        if e['status']!='ABSENT_ON_GRID' or v['status']!='ABSENT_ON_GRID' or (worsen is not None and worsen>0):
            episodes.append({'type':typ,'peer':aid,'factual':e,'counterfactual':v,
             'onset_advance_strict_lower_s':early,'duration_span_increase_s':increase,
             'max_same_time_severity_worsening':worsen,
             'is_new_grid_event':e['status']=='ABSENT_ON_GRID' and v['status']=='GRID_SUPPORTED',
             'cannot_certify_real_world_counterfactual_event':True})
    for aid,s in stream.items():
        gf=s['gap_f'];gc=s['gap_c']
        add('OBB',aid,*s['OBB'],[-x if x is not None else None for x in gf],[-x if x is not None else None for x in gc])
        add('CRITICAL',aid,*s['CRITICAL'],[-x if x is not None else None for x in gf],[-x if x is not None else None for x in gc])
    add('ROAD','AV',roadf,roadc,area_f,area_c)
    # All factual risk channels must be grid-ABSENT, never DURATION_UNCERTAIN
    # or UNKNOWN, before a model-factual-clean statement is supported.
    clean=all(x=='ABSENT_ON_GRID' for x in f_status)
    uncertain=any(x in ('UNKNOWN','DURATION_UNCERTAIN') for x in f_status)
    factual_clean=(None if uncertain else clean)
    new=[x for x in episodes if x['is_new_grid_event']]
    new_clean=(None if factual_clean is None else bool(factual_clean and new))
    return {'version':VERSION,'duration_threshold_s':duration_s,'event_grid_step_s':event_dt,
       'dynamics_dt_factual_s':factual.dt,'dynamics_dt_counterfactual_s':cf.dt,
       'n_event_times':len(times),'n_interpolated_time_knots':interpolated,
       'interpolation_is_posthoc_state_not_new_dynamics_rollout':True,
       'model_factual_grid_clean':factual_clean,
       'new_clean_to_grid_supported_event':new_clean,
       'n_new_grid_supported_events':len(new),
       'n_duration_uncertain_factual_events':sum(x=='DURATION_UNCERTAIN' for x in f_status),
       'n_duration_uncertain_counterfactual_events':sum(x=='DURATION_UNCERTAIN' for x in c_status),
       'event_witnesses':episodes,'road_unknown_reasons':dict(unknown_counter),
       'map_validity_only_relative_to_provided_map':True,
       'not_a_continuous_time_certificate':True,
       'not_real_world_counterfactual_truth':True}
