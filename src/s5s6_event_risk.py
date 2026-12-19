"""S5/S6 V1 event-aligned model-proxy risk; no future-truth dependency.

A risk event is (metric, stable agent IDs, absolute simulated step k).  The
counterfactual is compared with the *same* event in the factual world.  We
never subtract two independently chosen global minima.  No fake -40m map
margin is inserted when local map coverage is missing.

All quantities are synthetic-world/model-generated, not true collision GT.
"""
from __future__ import annotations
import math
from dataclasses import dataclass,asdict
from collections import Counter
from s3s4_closedloop import VEHICLES
from r3_risk import obb_signed_gap,smooth_hinge
from jiicd_map import point_segment_dist,inside

VERSION='S5S6_EVENT_ALIGNED_V1'


def finite(x):return x is not None and isinstance(x,(int,float)) and math.isfinite(x)


def local_road_margin(x,y,smap,coverage_buffer=25.):
    """Signed center-to-drivable-polygon-boundary distance.

    Missing local coverage => None, never a giant artificial negative margin.
    The local polygon bounds are an *operational* coverage proxy, not an
    authoritative global map boundary. Report coverage separately.
    """
    if smap is None or not getattr(smap,'polygons',()):
        return {'status':'MAP_UNAVAILABLE','margin_m':None,'source':getattr(smap,'source',None)}
    nearest=float('inf');covered=False;inside_any=False
    for lo,hi,ly,hy,pts in smap.polygons:
        if x<lo-coverage_buffer or x>hi+coverage_buffer or y<ly-coverage_buffer or y>hy+coverage_buffer:
            continue
        covered=True
        inside_any |= inside(x,y,pts)
        for a,b in zip(pts,pts[1:]+pts[:1]):
            nearest=min(nearest,point_segment_dist(x,y,a,b))
    if not covered or not math.isfinite(nearest):
        return {'status':'OUTSIDE_LOCAL_COVERAGE_UNKNOWN','margin_m':None,'source':smap.source}
    return {'status':'COVERED_INSIDE' if inside_any else 'COVERED_OUTSIDE',
            'margin_m':nearest if inside_any else -nearest,'source':smap.source}


def pair_at(a,b):
    dx=b['x']-a['x'];dy=b['y']-a['y'];dist=math.hypot(dx,dy)
    if dist<1e-12:closing=0.
    else:
        vx=a['v']*math.cos(a['yaw'])-b['v']*math.cos(b['yaw'])
        vy=a['v']*math.sin(a['yaw'])-b['v']*math.sin(b['yaw'])
        closing=(vx*dx+vy*dy)/dist
    gap=obb_signed_gap(a,b)
    ttc=(gap/closing if closing>.2 and gap>0 else None)
    return {'signed_gap_m':gap,'ttc_s':ttc,'closing_speed_mps':closing,
            'center_distance_m':dist,'ttc_status':'DEFINED_APPROACHING' if ttc is not None else ('ALREADY_OVERLAP' if gap<=0 else 'UNDEFINED_NOT_CLOSING'),
            'locations_xy':[[a['x'],a['y']],[b['x'],b['y']]],
            'vehicle_dimensions_m':[[a['length'],a['width']],[b['length'],b['width']]]}


def risk_for(kind,measurement):
    if kind=='GAP': return .30*smooth_hinge(1.5-measurement['signed_gap_m'],.75)
    if kind=='TTC': return .25*smooth_hinge(2.-measurement['ttc_s'],.6)
    if kind=='ROAD': return .25*smooth_hinge(1.-measurement['margin_m'],.65)
    raise ValueError(kind)


def make_catalog(world,max_pair_distance=60.):
    """Return event dict; do not impute events missing in a world.

    Pair prefilter uses center-distance <=60m in THIS world. Union pairing of
    catalogs is reconciled in compare_catalogs by explicitly recalculating
    keys missing because of this screen if they occur in the other world.
    """
    result={};map_ctx=getattr(world,'static_map',None)
    for fr in world.history[1:]:
        k=int(fr['k']);states=fr['agents']
        vehicles=[(aid,s) for aid,s in sorted(states.items()) if s['kind'] in VEHICLES]
        for idx,(a,sa) in enumerate(vehicles):
            rd=local_road_margin(sa['x'],sa['y'],map_ctx)
            key=('ROAD',a,'',k)
            result[key]={'id':key,'source':'AV2_STATIC_LOCAL_MAP_V1','status':rd['status'],
                         'measurement':{'margin_m':rd['margin_m'],'map_source':rd['source'],
                         'location_xy':[sa['x'],sa['y']]},
                         'value':(risk_for('ROAD',{'margin_m':rd['margin_m']}) if finite(rd['margin_m']) else None)}
            for b,sb in vehicles[idx+1:]:
                if math.hypot(sa['x']-sb['x'],sa['y']-sb['y'])>max_pair_distance:continue
                m=pair_at(sa,sb)
                for kind in ('GAP','TTC'):
                    key=(kind,a,b,k)
                    if kind=='TTC' and m['ttc_s'] is None:
                        result[key]={'id':key,'source':'MODEL_CV_TTC_PROXY',
                          'status':m['ttc_status'],'measurement':m,'value':None}
                    else:
                        result[key]={'id':key,'source':'MODEL_OBB_SAT_PROXY' if kind=='GAP' else 'MODEL_CV_TTC_PROXY',
                          'status':'DEFINED','measurement':m,'value':risk_for(kind,m)}
    return result


def _pair_missing_catalog_event(kind,a,b,k,frame_map):
    frame=frame_map.get(k)
    if frame is None:return None
    agents=frame.get('agents',{})
    if a not in agents or b not in agents:return None
    sa,sb=agents[a],agents[b]
    if sa['kind'] not in VEHICLES or sb['kind'] not in VEHICLES:return None
    m=pair_at(sa,sb)
    return {'id':(kind,a,b,k),'source':'MODEL_OBB_SAT_PROXY' if kind=='GAP' else 'MODEL_CV_TTC_PROXY',
            'status':'DEFINED' if kind=='GAP' or m['ttc_s'] is not None else m['ttc_status'],
            'measurement':m,'value':risk_for(kind,m) if kind=='GAP' or m['ttc_s'] is not None else None}


def _stable_softmax_delta(deltas,temperature=.15):
    # logmeanexp = max when temperature->0, stable and event-count normalized.
    if not deltas:return None
    peak=max(deltas)
    return peak+temperature*math.log(sum(math.exp((v-peak)/temperature) for v in deltas)/len(deltas))


def compare_event_worlds(factual,counterfactual,thresholds=(.10,.25,.5),store_all=False,top_n=10):
    if factual.scene_id!=counterfactual.scene_id:raise ValueError('SCENE_ID_NOT_MATCHED')
    fa=make_catalog(factual);cf=make_catalog(counterfactual)
    fframes={int(f['k']):f for f in factual.history[1:]}
    cframes={int(f['k']):f for f in counterfactual.history[1:]}
    # Union of identity, kind, timestamp. Unscreeen pair in whichever world
    # screened it out, preserving valid cross-world identity matching.
    keys=sorted(set(fa)|set(cf))
    matches=[];count=Counter();valid=[];qualitative=[]
    for key in keys:
        kind,a,b,k=key
        x=fa.get(key);y=cf.get(key)
        if x is None and kind!='ROAD':x=_pair_missing_catalog_event(kind,a,b,k,fframes)
        if y is None and kind!='ROAD':y=_pair_missing_catalog_event(kind,a,b,k,cframes)
        if x is None or y is None:
            count['IDENTITY_OR_TIME_MISSING']+=1;continue
        if not (finite(x.get('value')) and finite(y.get('value'))):
            count['UNCOMPARABLE_'+kind]+=1
            if x['status']!=y['status']:
                count['STATUS_CHANGED_'+kind]+=1
                if kind=='ROAD' and finite(x['measurement'].get('margin_m')) and not finite(y['measurement'].get('margin_m')):
                    count['ROAD_COVERAGE_LOST_IN_CF']+=1
                qualitative.append({'kind':kind,'agents':[a] if kind=='ROAD' else [a,b],
                    'k':k,'factual_status':x['status'],'cf_status':y['status'],
                    'factual_measurement':x['measurement'],'cf_measurement':y['measurement']})
            continue
        d=y['value']-x['value'];valid.append(d)
        rec={'kind':kind,'agents':[a] if kind=='ROAD' else [a,b],
             'step':k,'t_s':float(k)*factual.dt,
             'factual':x['measurement'],'counterfactual':y['measurement'],
             'factual_risk':x['value'],'counterfactual_risk':y['value'],
             'delta_risk':d,'factual_status':x['status'],'counterfactual_status':y['status'],
             'measurement_source':x['source'], 'definition_version':VERSION}
        matches.append(rec);count['COMPARABLE_'+kind]+=1
    sorted_worst=sorted(matches,key=lambda e:(-e['delta_risk'],e['kind'],e['step'],e['agents']))
    best=sorted_worst[0] if sorted_worst else None
    worst=max(valid,default=None)
    best_risk=min(valid,default=None)
    continuous={'max_same_event_risk_increase':max(0.,worst) if worst is not None else None,
       'hard_max_signed_delta':worst,
       'stable_logmeanexp_delta_T015':_stable_softmax_delta(valid),
       'max_risk_reduction':-min(0.,best_risk) if best_risk is not None else None,
       'defined_comparable_events':len(valid),'not_comparable_counts':dict(count),
       'best_increase_event':best,'worst_decrease_event':min(matches,key=lambda e:e['delta_risk'],default=None),
       'event_thresholds':{str(t):{'found':bool(worst is not None and worst>=t),'version':VERSION} for t in thresholds},
       'qualitative_status_transitions':qualitative[:top_n],
       'cf_road_coverage_lost':count['ROAD_COVERAGE_LOST_IN_CF'],
       'unresolved_coverage_or_ttc_transitions':len(qualitative),
       'top_increase_events':sorted_worst[:top_n],
       'top_decrease_events':sorted(matches,key=lambda e:e['delta_risk'])[:top_n],
       'risk_change_definition':'SAME_METRIC_SAME_OBJECT_SAME_ABSOLUTE_TIME; NOT DIFFERENCE_OF_WORLD_GLOBAL_EXTREMA',
       'missing_risk_is_not_zero':True,'proxy_not_real_failure':True}
    if store_all:continuous['aligned_events']=matches
    return continuous
