"""S10 same-agent/same-time ego event attribution; separate v2 from S9 endpoints.

Absolute risk is NOT intervention-induced risk. All status predicates are
research proxies, not measured traffic accidents. Map UNKNOWN remains null.
"""
from __future__ import annotations
import math
from collections import defaultdict
from s3s4_closedloop import VEHICLES
from s5s6_event_risk import pair_at,local_road_margin

VERSION='S10_MATCHED_INDUCED_EGO_RISK_V1'
GAP_CRITICAL_M=1.5
TTC_CRITICAL_S=2.
CONTACT_TOLERANCE_M=.05
PERSIST_STEPS=2
WORSEN_MIN_M=.15


def _runs(rows,n=PERSIST_STEPS):
    by=defaultdict(list)
    for oid,k in rows:by[oid].append(k)
    result={}
    for oid,indices in by.items():
        intervals=[];l=r=None
        for k in sorted(set(indices)):
            if l is None or k!=r+1:
                if l is not None and r-l+1>=n:intervals.append([l,r])
                l=k
            r=k
        if l is not None and r-l+1>=n:intervals.append([l,r])
        if intervals:result[oid]=intervals
    return result


def _footprint_road(agent,map_):
    if map_ is None:return {'center_m':None,'footprint_m':None,'map_status':'UNKNOWN'}
    theta=agent['yaw'];c=math.cos(theta);s=math.sin(theta)
    x=agent['x'];y=agent['y'];L=agent['length']/2.;W=agent['width']/2.
    center=local_road_margin(x,y,map_)['margin_m']
    corners=[]
    for dx in (-L,L):
        for dy in (-W,W):
            corners.append(local_road_margin(x+dx*c-dy*s,y+dx*s+dy*c,map_)['margin_m'])
    # A single unknown corner does not imply road-safe footprint.
    footprint=min(corners) if all(v is not None for v in corners) else None
    return {'center_m':center,'footprint_m':footprint,
        'map_status':'UNKNOWN' if center is None or footprint is None else 'KNOWN'}


def matched_risk(factual,counterfactual,target):
    if factual.scene_id!=counterfactual.scene_id or len(factual.history)!=len(counterfactual.history):
        raise ValueError('S10_UNPAIRED_WORLD')
    dt=factual.dt
    factual_pre=[];absolute=[];induced=[];aggravated=[];existing_contact=[]
    induced_contact=[];aggravated_contact=[];road_new=[];road_worse=[]
    unknown_map=0;undef_ttc=0;event_rows=[];max_witness=None
    for f,c in zip(factual.history[1:],counterfactual.history[1:]):
        if f['k']!=c['k']:raise RuntimeError('TIMESTEP_MISMATCH')
        k=f['k'];t=round(k*dt,4);af=f['agents'];ac=c['agents']
        if 'AV' not in af or 'AV' not in ac:raise RuntimeError('EGO_NOT_IN_BOTH_WORLDS')
        rf=_footprint_road(af['AV'],factual.static_map)
        rc=_footprint_road(ac['AV'],counterfactual.static_map)
        if rf['map_status']=='UNKNOWN' or rc['map_status']=='UNKNOWN':unknown_map+=1
        else:
            if rf['footprint_m']>=0 and rc['footprint_m']<-.05:road_new.append(('AV',k))
            if rf['footprint_m']<0 and rc['footprint_m']<rf['footprint_m']-.15:road_worse.append(('AV',k))
        for aid in sorted(set(af)&set(ac)):
            if aid=='AV' or af[aid]['kind'] not in VEHICLES or ac[aid]['kind'] not in VEHICLES:continue
            ff=pair_at(af['AV'],af[aid]);cc=pair_at(ac['AV'],ac[aid])
            g0=ff['signed_gap_m'];g1=cc['signed_gap_m'];d=g0-g1
            # TTC is valid for the pair only in the respective world's closing regime.
            ttc_f=ff['ttc_s'];ttc_c=cc['ttc_s']
            if ttc_f is None or ttc_c is None:undef_ttc+=1
            critical_f=(g0<=GAP_CRITICAL_M and ttc_f is not None and ttc_f<=TTC_CRITICAL_S)
            critical_c=(g1<=GAP_CRITICAL_M and ttc_c is not None and ttc_c<=TTC_CRITICAL_S)
            contact_f=g0<=-CONTACT_TOLERANCE_M
            contact_c=g1<=-CONTACT_TOLERANCE_M
            if critical_f or contact_f:factual_pre.append((aid,k))
            if critical_c or contact_c:absolute.append((aid,k))
            # Safe -> hazard crossing requires factual not already critical,
            # real paired physical deterioration and persistence.
            new_critical=not(critical_f or contact_f) and (critical_c or contact_c) and d>=WORSEN_MIN_M
            if new_critical:induced.append((aid,k))
            if (critical_f or contact_f) and (critical_c or contact_c) and d>=WORSEN_MIN_M:
                aggravated.append((aid,k))
            if contact_f:existing_contact.append((aid,k))
            if not contact_f and contact_c and d>=WORSEN_MIN_M:induced_contact.append((aid,k))
            if contact_f and contact_c and d>=WORSEN_MIN_M:aggravated_contact.append((aid,k))
            # Only within 3m CF gap is deterioration a local ego risk proxy.
            sev=max(0.,d) if g1<=3. else 0.
            entry={'peer':aid,'k':k,'t_s':t,'factual_gap_m':g0,'counterfactual_gap_m':g1,
                'matched_gap_change_m':d,'factual_ttc_s':ttc_f,'counterfactual_ttc_s':ttc_c,
                'factual_ttc_status':ff['ttc_status'],'counterfactual_ttc_status':cc['ttc_status'],
                'factual_critical':critical_f,'counterfactual_critical':critical_c,
                'factual_contact':contact_f,'counterfactual_contact':contact_c,
                'new_hazard_step':new_critical,'local_risk_increase_m':sev,
                'ego_factual_xy_m':[af['AV']['x'],af['AV']['y']],
                'ego_counterfactual_xy_m':[ac['AV']['x'],ac['AV']['y']],
                'peer_counterfactual_xy_m':[ac[aid]['x'],ac[aid]['y']],
                'source':'MODEL_TW_J1_MATCHED_EVENT'}
            event_rows.append(entry)
            if max_witness is None or (sev, -k)>(max_witness['local_risk_increase_m'],-max_witness['k']):max_witness=entry
    facts=_runs(factual_pre);absr=_runs(absolute);indr=_runs(induced);aggr=_runs(aggravated)
    ic=_runs(induced_contact);ac=_runs(aggravated_contact)
    newroad=_runs(road_new);worsroad=_runs(road_worse)
    # Reproducible budget-search targets. Do NOT count absolute baseline risk.
    induced_flag=bool(indr or ic or newroad)
    aggravated_flag=bool(aggr or ac or worsroad)
    # PERSISTENT delta severity is diagnostic; never substitutes for binary failure.
    pair2=defaultdict(list)
    for e in event_rows:pair2[e['peer']].append(e)
    sustained=0.
    for aid,v in pair2.items():
        for a,b in zip(v,v[1:]):
            if b['k']==a['k']+1 and max(a['counterfactual_gap_m'],b['counterfactual_gap_m'])<=3.:
                sustained=max(sustained,min(a['local_risk_increase_m'],b['local_risk_increase_m']))
    return {'definition':VERSION,'ego':'AV','intervention_target':target,
       'FACTUAL_EXISTING_RISK':{'absolute_critical_pair_runs':facts,'preexisting_contact_runs':_runs(existing_contact)},
       'COUNTERFACTUAL_ABSOLUTE_RISK':{'critical_pair_runs':absr,'absolute_hazard_found':bool(absr)},
       'INTERVENTION_INDUCED_NEW_RISK':{'matched_new_hazard_runs':indr,
            'matched_new_contact_runs':ic,'new_road_footprint_offroad_runs':newroad,
            'FOUND':induced_flag},
       'INTERVENTION_AGGRAVATED_RISK':{'matched_aggravated_hazard_runs':aggr,
            'matched_aggravated_contact_runs':ac,'road_footprint_worsened_runs':worsroad,
            'FOUND':aggravated_flag},
       'proxy_failure_found':induced_flag or aggravated_flag,
       'max_matched_local_deterioration_m':max((e['local_risk_increase_m'] for e in event_rows),default=0.),
       'max_persistent_matched_deterioration_m':sustained,
       'worst_event':max_witness,'all_event_rows':event_rows,
       'map_unknown_pair_steps':unknown_map,'TTC_undefined_pairs_or_worlds':undef_ttc,
       'new_ego_road_footprint_status':'UNKNOWN' if unknown_map else bool(newroad),
       'new_center_offroad_is_distinct_from_footprint':True,
       'not_true_traffic_failure':True,'never_promote_S9_absolute_critical_to_induced':True}
