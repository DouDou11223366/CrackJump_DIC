"""Continuous model-proxy vulnerability diagnostics, independent of historical FOUND.

All inputs are generated model states and the static *observation-time* map.
Vehicle OBB signed gap: positive boundary separation, negative minimum SAT
penetration. TTC is constant-velocity centerline closing proxy, NOT ground-truth
collision imminence. A zero or missing drivable polygon is recorded as unavailable.
"""
from __future__ import annotations
import math
from s3s4_closedloop import VEHICLES
from jiicd_map import point_segment_dist,inside

def corners(a):
    cy,sy=math.cos(a['yaw']),math.sin(a['yaw'])
    hx,hy=.5*a['length'],.5*a['width']
    return [(a['x']+i*hx*cy-j*hy*sy,a['y']+i*hx*sy+j*hy*cy)
            for i,j in ((1,1),(1,-1),(-1,-1),(-1,1))]

def obb_signed_gap(a,b):
    ca,cb=corners(a),corners(b)
    axes=[]
    for rect in (ca,cb):
        for idx in (0,1):
            u,v=rect[idx],rect[(idx+1)%4]
            dx,dy=v[0]-u[0],v[1]-u[1];n=max(1e-12,math.hypot(dx,dy))
            axes.append((-dy/n,dx/n))
    max_sep=-float('inf')
    for nx,ny in axes:
        p=[x*nx+y*ny for x,y in ca];q=[x*nx+y*ny for x,y in cb]
        sep=max(min(q)-max(p),min(p)-max(q))
        max_sep=max(max_sep,sep)
    if max_sep<=0:return max_sep  # negative penetration proxy (SAT)
    # Actual closest polygon-boundary distance when separated, not simply max SAT
    # projected separation (which is only a lower bound for diagonal separation).
    seg_a=list(zip(ca,ca[1:]+ca[:1]));seg_b=list(zip(cb,cb[1:]+cb[:1]))
    return min([point_segment_dist(x,y,u,v) for x,y in ca for u,v in seg_b]+
               [point_segment_dist(x,y,u,v) for x,y in cb for u,v in seg_a])

def signed_road_margin(x,y,smap):
    if smap is None or not smap.polygons:return None
    best=float('inf');inside_any=False
    for lowx,highx,lowy,highy,points in smap.polygons:
        if (x<lowx-40 or x>highx+40 or y<lowy-40 or y>highy+40):continue
        poly=list(points)
        inside_any |= inside(x,y,poly)
        for a,b in zip(poly,poly[1:]+poly[:1]):
            best=min(best,point_segment_dist(x,y,a,b))
    if not math.isfinite(best):return -40.  # coarse map outside corridor
    return best if inside_any else -best

def one_frame(frame,smap=None):
    states=frame['agents'];vehicles=[s for s in states.values() if s['kind'] in VEHICLES]
    mingap=None;minttc=None;closest_pair=None;approaching=0
    for i,a in enumerate(vehicles):
        for b in vehicles[i+1:]:
            dx=b['x']-a['x'];dy=b['y']-a['y'];dist=math.hypot(dx,dy)
            if dist>45.:continue
            gap=obb_signed_gap(a,b)
            if mingap is None or gap<mingap:mingap=gap;closest_pair=(a.get('aid'),b.get('aid'))
            if dist<.05:continue
            ux,uy=dx/dist,dy/dist
            relv=(a['v']*math.cos(a['yaw'])-b['v']*math.cos(b['yaw']))*ux + (a['v']*math.sin(a['yaw'])-b['v']*math.sin(b['yaw']))*uy
            if relv>.2:
                approaching+=1
                ttc=max(0.,gap)/relv
                minttc=ttc if minttc is None else min(minttc,ttc)
    margins=[signed_road_margin(s['x'],s['y'],smap) for s in vehicles]
    margins=[v for v in margins if v is not None]
    return {'min_vehicle_obb_signed_gap_m':mingap,'min_approaching_ttc_s':minttc,
      'min_vehicle_center_road_margin_m':min(margins) if margins else None,
      'approaching_vehicle_pairs':approaching,'evaluated_vehicles':len(vehicles)}

def smooth_hinge(x,scale=1.):
    z=x/scale
    if z>30:return x
    if z< -30:return 0.
    return scale*math.log1p(math.exp(z))

def world_risk(world):
    # Separate continuous risk and historical discrete failure semantics.
    vals=[one_frame(h,world.static_map) for h in world.history[1:]]
    min_gap=min((v['min_vehicle_obb_signed_gap_m'] for v in vals if v['min_vehicle_obb_signed_gap_m'] is not None),default=None)
    min_ttc=min((v['min_approaching_ttc_s'] for v in vals if v['min_approaching_ttc_s'] is not None),default=None)
    min_road=min((v['min_vehicle_center_road_margin_m'] for v in vals if v['min_vehicle_center_road_margin_m'] is not None),default=None)
    def risk(g,t,m):
        components=[]
        if g is not None:components.append(.30*smooth_hinge(1.5-g,.75))
        if t is not None:components.append(.25*smooth_hinge(2.-t,.6))
        if m is not None:components.append(.25*smooth_hinge(1.-m,.65))
        return sum(components)
    score=risk(min_gap,min_ttc,min_road)
    return {'risk_score':score,'min_obb_signed_gap_m':min_gap,
      'min_approaching_ttc_s':min_ttc,'min_vehicle_road_margin_m':min_road,
      'map_margin_available':min_road is not None,'time_steps':len(vals),
      'risk_definition':'continuous soft-hinge proxies at worst-horizon gap/TTC/center-map-margin',
      'model_proxy_not_real_collision':True}

def risk_change(factual,counterfactual):
    a,b=world_risk(factual),world_risk(counterfactual)
    def diff(k):return None if a[k] is None or b[k] is None else b[k]-a[k]
    delta=b['risk_score']-a['risk_score']
    return {'factual':a,'counterfactual':b,'delta_continuous_risk_score':delta,
      'delta_min_signed_gap_m':diff('min_obb_signed_gap_m'),
      'delta_min_ttc_s':diff('min_approaching_ttc_s'),
      'delta_min_road_margin_m':diff('min_vehicle_road_margin_m'),
      'research_proxy_threshold_event':delta>=.25,
      'research_proxy_event_threshold':.25,
      'does_not_modify_historical_discrete_failure':True}
