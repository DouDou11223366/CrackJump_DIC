"""Observed-prefix and static-map-only lane route hypotheses.

This module intentionally has NO FutureTruth dependency. A branch is considered
valid only if actual alternative directed lane polylines are present; unlike a
symmetric angular perturbation, branches correspond to static map geometry.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import math,json
from jiicd_map import coords,point_segment_dist
from s3s4_closedloop import wrap,VEHICLES,clamp

@dataclass(frozen=True)
class Route:
    route_id:str
    points:tuple[tuple[float,float],...]
    source_lane:str
    length_m:float
    start_distance_m:float
    heading_gap_rad:float
    curvature_proxy:float
    map_supported:bool=True

def length(points):
    return sum(math.dist(a,b) for a,b in zip(points,points[1:]))

def along(points,s):
    if not points:return (0.,0.)
    s=max(0.,s)
    for a,b in zip(points,points[1:]):
        d=math.dist(a,b)
        if s<=d:return (a[0]+(b[0]-a[0])*s/max(d,1e-9),a[1]+(b[1]-a[1])*s/max(d,1e-9))
        s-=d
    return points[-1]

def closest_s(points,x,y):
    acc=0.;best=(float('inf'),0.)
    for a,b in zip(points,points[1:]):
        dx=b[0]-a[0];dy=b[1]-a[1];d2=dx*dx+dy*dy
        t=clamp(((x-a[0])*dx+(y-a[1])*dy)/max(d2,1e-12),0.,1.)
        dist=math.hypot(x-(a[0]+t*dx),y-(a[1]+t*dy))
        if dist<best[0]:best=(dist,acc+t*math.sqrt(d2))
        acc+=math.sqrt(d2)
    return best

def route_heading(route:Route,x,y,speed,lookahead_min=3.0):
    d,progress=closest_s(route.points,x,y)
    tgt=along(route.points,progress+clamp(speed*.85,lookahead_min,15.))
    if math.hypot(tgt[0]-x,tgt[1]-y)<.2:
        a,b=route.points[-2:]
        return math.atan2(b[1]-a[1],b[0]-a[0])
    return math.atan2(tgt[1]-y,tgt[0]-x)

@lru_cache(maxsize=12)
def lane_collection(map_file):
    if not map_file or not Path(map_file).is_file():return {}
    try:d=json.loads(Path(map_file).read_text(encoding='utf8'))
    except (ValueError,OSError):return {}
    lanes=d.get('lane_segments',{})
    items=lanes.items() if isinstance(lanes,dict) else [(str(i),v) for i,v in enumerate(lanes)]
    out={}
    for key,l in items:
        if not isinstance(l,dict):continue
        pts=coords(l.get('centerline',[]))
        if len(pts)<2:
            L,R=coords(l.get('left_lane_boundary',[])),coords(l.get('right_lane_boundary',[]))
            pts=[((a[0]+b[0])*.5,(a[1]+b[1])*.5) for a,b in zip(L,R)]
        if len(pts)<2 or length(pts)<1.:continue
        succ=l.get('successors',l.get('successor_ids',[]))
        if succ is None:succ=[]
        out[str(key)]={'points':tuple(pts),'successors':[str(k) for k in succ]}
    return out

def route_candidates(obs,static_map,max_routes=3,min_divergence_m=3.0,lookahead=35.,dedup_at_m=25.):
    """Only actual directed, map-supported lane routes. No synthetic turn branches.

    Returns (routes, diagnostic). A route carries a directed lane geometry, not
    GT-dependent route identity. All candidate counts and availability are exposed.
    """
    av=next((x for x in obs.agents if x.aid=='AV'),None)
    if av is None or av.kind not in VEHICLES:return [],{'reason':'NO_AV_VEHICLE','multi_eligible':False}
    graph=lane_collection(getattr(static_map,'source',''))
    if not graph:return [],{'reason':'NO_DIRECTED_LANE_GRAPH','multi_eligible':False}
    seeds=[]
    for lid,v in graph.items():
        pts=v['points'];dd,ss=closest_s(pts,av.x,av.y)
        # Evaluate local forward segment tangent. If AV is near centerline, start from
        # its projected arc length rather than accidentally jumping behind AV.
        u=along(pts,min(length(pts),ss+2.))
        ang=math.atan2(u[1]-av.y,u[0]-av.x) if math.hypot(u[0]-av.x,u[1]-av.y)>.3 else math.atan2(pts[1][1]-pts[0][1],pts[1][0]-pts[0][0])
        yaw=abs(wrap(ang-av.yaw))
        if dd<=5. and yaw<=.95:seeds.append((dd+2*yaw,lid,ss,dd,yaw))
    seeds.sort()
    # Avoid treating a different nearby parallel lane as an instantaneously
    # available branch: all alternatives must emanate from the same local lane
    # (or a near-identical projected entry) and follow directed successors.
    seeds=[q for q in seeds if q[0]<=seeds[0][0]+1.25][:5] if seeds else []
    pool=[]
    def expand(lid,prefix,visited,remaining,depth,origin):
        if remaining<=0 or depth>=9 or not graph[lid]['successors']:
            pts=tuple(prefix)
            if len(pts)>=2 and length(pts)>=12.:
                pool.append((origin,pts))
            return
        opts=[sid for sid in graph[lid]['successors'] if sid in graph and sid not in visited]
        if not opts:
            if len(prefix)>=2 and length(prefix)>=12.:pool.append((origin,tuple(prefix)))
            return
        for sid in opts[:4]:
            p2=graph[sid]['points'];new=list(prefix)
            if math.dist(new[-1],p2[0])>6.:continue  # no teleport between disconnected lanes
            new.extend(p2[1:] if math.dist(new[-1],p2[0])<1. else p2)
            expand(sid,new,visited|{sid},remaining-length(p2),depth+1,origin)
    for _,lid,s,dd,yaw in seeds:
        pts=graph[lid]['points'];tail=[along(pts,s)]+[p for j,p in enumerate(pts[1:]) if length(pts[:j+2])>s]
        if len(tail)<2:continue
        expand(lid,tail,{lid},lookahead-length(tail),0,(lid,dd,yaw))
    # Keep distinct _future positions_, not arbitrary lane IDs.
    pool.sort(key=lambda x:(x[0][1]+2*x[0][2],-length(x[1])))
    kept=[]
    for (lid,dd,yaw),pts in pool:
        # Map support is a prerequisite; an off-road line is not a legal route.
        if static_map is not None and getattr(static_map,'polygons',()):
            checks=[static_map.is_drivable(*along(pts,t)) for t in (5.,15.,25.,min(35.,length(pts)))]
            if any(z is False for z in checks):continue
        stations=(dedup_at_m,) if isinstance(dedup_at_m,(int,float)) else tuple(dedup_at_m)
        if any(max(math.dist(along(pts,s0),along(r.points,s0)) for s0 in stations)<min_divergence_m for r in kept):continue
        initial=math.atan2(pts[1][1]-pts[0][1],pts[1][0]-pts[0][0]);final=math.atan2(pts[-1][1]-pts[-2][1],pts[-1][0]-pts[-2][0])
        kept.append(Route(lid+'_'+str(len(kept)),tuple(pts),lid,length(pts),dd,yaw,abs(wrap(final-initial))))
        if len(kept)>=max_routes:break
    return kept,{'reason':'OK' if kept else 'NO_FEASIBLE_DIRECTED_ROUTE','multi_eligible':len(kept)>=2,'route_count':len(kept),'seed_count':len(seeds),'candidate_paths':len(pool)}

def route_prior_features(route:Route):
    return (1.,route.start_distance_m,route.heading_gap_rad,route.curvature_proxy)

def probabilities(routes,weights=None):
    import numpy as np
    if not routes:return []
    weights=np.asarray(weights if weights is not None else (0.,-.3,-1.,-.15),float)
    feat=np.array([route_prior_features(r) for r in routes])
    a=feat@weights;a-=max(a);p=np.exp(a);p/=p.sum()
    return p.tolist()

def gt_route_target(routes,truth,aid,obs_step):
    """TRAIN-only supervision side. Never called by world dynamics/route retrieval."""
    gt=truth.states.get(aid,{})
    pts=[(x,y) for k,(x,y,v) in sorted(gt.items()) if k>obs_step and k<=obs_step+60 and (k-obs_step)%5==0]
    if not pts:return None
    errs=[]
    for r in routes:
        err=sum(min(point_segment_dist(x,y,a,b) for a,b in zip(r.points,r.points[1:])) for x,y in pts)/len(pts)
        errs.append(err)
    return min(range(len(routes)),key=lambda i:errs[i])

def fit_route_prior(episodes,epochs=60,lr=.025):
    import numpy as np
    X=[];Y=[];n_routes=[]
    for ep in episodes:
        rr,_=route_candidates(ep.obs,ep.smap)
        if len(rr)<2:continue
        target=gt_route_target(rr,ep.truth,'AV',ep.obs.obs_step)
        if target is None:continue
        X.append(np.asarray([route_prior_features(r) for r in rr]));Y.append(target);n_routes.append(len(rr))
    theta=np.array([0.,-.3,-1.,-.15],dtype=float)
    for _ in range(epochs):
        grad=np.zeros(4)
        for arr,t in zip(X,Y):
            v=arr@theta;v-=max(v);p=np.exp(v);p/=p.sum()
            grad+=arr.T@(p-np.eye(len(p))[t])
        if X:theta-=lr*(grad/len(X)+.015*theta)
    return {'weights':theta.tolist(),'train_multiroute_episodes':len(X),'route_label_source':'TRAIN_FUTURE_GEOMETRIC_SUPERVISION_ONLY','train_route_counts':n_routes,'no_train_available':not bool(X)}
