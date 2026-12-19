"""Auditable ego OBB/drivable-polygon geometry, independent of center-only proxy.

When Shapely exists: true OBB minus local drivable-polygon union area, with
map coverage provenance and a zero-area numerical tolerance. When Shapely is
not installed: report UNKNOWN_EXACT_FOOTPRINT with corners/center proxies;
never claim an exact footprint off-road or inside from sparse samples.
The supplied AV2 corridor is a LOCAL map subset, so finite local coverage
is NOT a certification of global drivable-area completeness.
"""
from __future__ import annotations
import math
from s5s6_event_risk import local_road_margin
VERSION='S11_OBB_POLYGON_INTERSECTION_V1'
try:
    from shapely.geometry import Polygon as SP
    from shapely.ops import unary_union
    HAS_SHAPELY=True
except ImportError:
    HAS_SHAPELY=False


def corners(agent):
    x,y=agent['x'],agent['y'];c=math.cos(agent['yaw']);s=math.sin(agent['yaw']);
    L=agent['length']/2.;W=agent['width']/2.
    return [[x+dx*c-dy*s,y+dx*s+dy*c] for dx,dy in ((L,W),(L,-W),(-L,-W),(-L,W))]


def footprint_evidence(agent,static_map,coverage_pad=25.):
    box=corners(agent);center=[agent['x'],agent['y']]
    m0=local_road_margin(*center,static_map)
    cm=[local_road_margin(*p,static_map) for p in box]
    out={'version':VERSION,'center_xy_m':center,'ego_obb_corners_xy_m':box,
      'length_m':agent['length'],'width_m':agent['width'],
      'center_signed_margin_m':m0['margin_m'],
      'corner_signed_margins_m':[m['margin_m'] for m in cm],
      'center_map_status':m0['status'],'corner_map_status':[m['status'] for m in cm],
      'map_source':getattr(static_map,'source',None),
      'map_has_polygons':bool(getattr(static_map,'polygons',None)),
      'map_local_corridor_not_global_certificate':True,
      'geometry_engine':'SHAPELY_POLYGON_UNION' if HAS_SHAPELY else 'UNAVAILABLE_EXACT_UNION',
      'uncovered_area_m2':None,'area_fraction_uncovered':None,
      'footprint_state':'UNKNOWN','map_coverage_unknown':True}
    if static_map is None or not getattr(static_map,'polygons',None) or not HAS_SHAPELY:return out
    # Select local polygons by bbox, but lack of a polygon near a vehicle is
    # coverage UNKNOWN, NOT evidence that all geometry is outside the road.
    xs=[p[0] for p in box];ys=[p[1] for p in box];xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    polys=[];omitted_invalid=0
    for lo,hi,low,high,verts in static_map.polygons:
        if hi<xmin-coverage_pad or lo>xmax+coverage_pad or high<ymin-coverage_pad or low>ymax+coverage_pad:continue
        try:
            p=SP(verts)
            if not p.is_valid or p.is_empty:
                omitted_invalid+=1;continue
            polys.append(p)
        except Exception:omitted_invalid+=1
    out['local_polygons_considered']=len(polys)
    out['invalid_local_polygons_omitted']=omitted_invalid
    if not polys or omitted_invalid:
        out['footprint_state']='UNKNOWN_LOCAL_MAP_COVERAGE_OR_GEOMETRY';return out
    try:
        obb=SP(box);drv=unary_union(polys)
        if obb.is_empty or not obb.is_valid or obb.area<1e-10:return out
        uncovered=obb.difference(drv)
        area=float(uncovered.area);fraction=area/obb.area
        out.update({'footprint_state':'COVERED' if area<=1e-4 else 'PARTIALLY_OUTSIDE_LOCAL_DRIVABLE',
          'map_coverage_unknown':False,'uncovered_area_m2':area,
          'area_fraction_uncovered':fraction,
          'covered_area_m2':float(obb.area-area),'total_obb_area_m2':float(obb.area),
          'geometry_exact_for_supplied_polygons':True,
          'road_boundary_distance_m':float(obb.boundary.distance(drv.boundary))})
    except Exception as exc:
        out['footprint_state']='UNKNOWN_GEOMETRY_EXCEPTION'
        out['geometry_error_type']=type(exc).__name__
    return out
