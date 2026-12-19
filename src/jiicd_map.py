"""AV2 *static map only* support. No trajectory labels are read here.
Supports AV2 lane_segments with centerline or left/right lane boundaries and drivable_areas.
Missing maps are explicitly represented as unavailable, never as zero off-road.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json, math
from functools import lru_cache
from s3s4_closedloop import wrap


def xy(p):
    if isinstance(p,dict):
        if 'x' in p and 'y' in p:return (float(p['x']),float(p['y']))
        if 'xyz' in p: return xy(p['xyz'])
    if isinstance(p,(list,tuple)) and len(p)>=2:return (float(p[0]),float(p[1]))
    return None


def coords(arr):
    if isinstance(arr,dict):arr=arr.get('xyz',arr.get('points',arr.get('polyline',[])))
    return [pt for p in (arr if isinstance(arr,list) else []) if (pt:=xy(p)) is not None]


def point_segment_dist(x,y,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1]; denom=dx*dx+dy*dy
    u=max(0.,min(1.,((x-a[0])*dx+(y-a[1])*dy)/denom)) if denom>1e-10 else 0.
    return math.hypot(x-a[0]-u*dx,y-a[1]-u*dy)


def inside(x,y,p):
    odd=False
    for idx in range(len(p)):
        a=p[idx-1];b=p[idx]
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1]+1e-12)+a[0]:odd=not odd
    return odd

@dataclass(frozen=True)
class StaticMap:
    source:str
    polygons:tuple
    lanes:tuple
    available:bool

    @classmethod
    def read(cls,parquet):
        folder=Path(parquet).parent
        jp=next(iter(sorted(folder.glob('log_map_archive_*.json'))),None)
        if jp is None:return cls('',(),(),False)
        try: d=json.loads(jp.read_text(encoding='utf-8'))
        except (OSError,ValueError):return cls(str(jp),(),(),False)
        polys=[];lanes=[]
        ars=d.get('drivable_areas',{})
        for v in (ars.values() if isinstance(ars,dict) else ars):
            if not isinstance(v,dict):continue
            p=coords(v.get('area_boundary',[]))
            if len(p)>2:
                xs=[z[0] for z in p];ys=[z[1] for z in p]
                polys.append((min(xs),max(xs),min(ys),max(ys),tuple(p)))
        segs=d.get('lane_segments',{})
        for lane in (segs.values() if isinstance(segs,dict) else segs):
            if not isinstance(lane,dict):continue
            pts=coords(lane.get('centerline',[]))
            if len(pts)<2:
                L=coords(lane.get('left_lane_boundary',[]))
                R=coords(lane.get('right_lane_boundary',[]))
                n=min(len(L),len(R))
                if n>=2:pts=[((L[i][0]+R[i][0])*.5,(L[i][1]+R[i][1])*.5) for i in range(n)]
            for a,b in zip(pts,pts[1:]):
                length=math.hypot(b[0]-a[0],b[1]-a[1])
                if length<.2:continue
                lanes.append((a,b,math.atan2(b[1]-a[1],b[0]-a[0]),length))
        return cls(str(jp),tuple(polys),tuple(lanes),bool(polys or lanes))

    def corridor(self,obs,radius=90.,limit=128):
        if not self.available:return self
        agents=obs.agents
        lane_entries=[]
        for lane in self.lanes:
            a,b,angle,length=lane
            dist=min(point_segment_dist(q.x,q.y,a,b) for q in agents)
            if dist<radius:lane_entries.append((dist,lane))
        lane_entries.sort(key=lambda z:z[0])
        polys=[]
        for poly in self.polygons:
            lo,hi,low,high,_=poly
            if any(lo-radius<=q.x<=hi+radius and low-radius<=q.y<=high+radius for q in agents):polys.append(poly)
        return StaticMap(self.source,tuple(polys),tuple(lane for _,lane in lane_entries[:limit]),self.available)

    def is_drivable(self,x,y):
        if not self.polygons:return None
        return any(lo<=x<=hi and low<=y<=high and inside(x,y,p) for lo,hi,low,high,p in self.polygons)

    def road_penalty(self,x,y):
        b=self.is_drivable(x,y)
        if b is None:return None
        if b:return 0.
        # A bounded signed-distance proxy for optimization (0 for inside).
        near=100.
        for lo,hi,low,high,p in self.polygons:
            if not(lo-10<=x<=hi+10 and low-10<=y<=high+10):continue
            for a,c in zip(p,p[1:]+p[:1]):near=min(near,point_segment_dist(x,y,a,c))
        return min(25.,max(.2,near)**2)

    def aligned_heading(self,x,y,current_yaw,search_dist=8.):
        best=None
        for a,b,theta,_ in self.lanes:
            dd=point_segment_dist(x,y,a,b)
            dtheta=abs(wrap(theta-current_yaw))
            if dd>search_dist or dtheta>1.3:continue
            cost=dd+3.*dtheta
            if best is None or cost<best[0]:best=(cost,theta,dd)
        return None if best is None else best[1]

    def source_summary(self):return {'source':self.source,'has_drivable_polygons':bool(self.polygons),'lane_line_segments':len(self.lanes)}
