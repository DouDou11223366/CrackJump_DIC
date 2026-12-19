"""S12 exact supplied-AV2-drivable-area footprint evidence, tri-state, cached.

Requires Shapely >=2 in the actual run. Uses the full original AV2 map archive
rather than a truncated seed.corridor polygon set when possible. Exactness is
relative to the supplied map polygons, NOT a global road-completeness proof.
Missing map/invalid data/places far beyond mapped drivable geometry are UNKNOWN,
never inferred safe. Does not modify historical S11 endpoints.
"""
from __future__ import annotations
import hashlib,json,math,os
from functools import lru_cache
from pathlib import Path
from s11_road import corners
from jiicd_map import coords
VERSION='S12_FULL_MAP_FOOTPRINT_TRI_STATE_V1'
TOL_AREA=1e-4
MIN_UNCOVERED_AREA=.05  # preserved S11 scientific definition
try:
 from shapely.geometry import Polygon, Point
 from shapely.ops import unary_union
 from shapely.validation import make_valid
 from shapely import __version__ as SHAPELY_VERSION
 HAS_SHAPELY=True
except ImportError:
 HAS_SHAPELY=False;SHAPELY_VERSION=None


def _geometry(polygons,source,source_sha=None):
 invalid=0;fixed=0;valid=[]
 for xy in polygons:
  try:
   p=Polygon(xy)
   if p.is_empty or p.area<=1e-8:invalid+=1;continue
   if not p.is_valid:
    fixed+=1;p=make_valid(p)
   if p.is_empty or not p.is_valid:invalid+=1;continue
   valid.append(p)
  except Exception:invalid+=1
 if not valid:return {'valid':False,'source':source,'source_sha256':source_sha,'count':0,'invalid':invalid}
 union=unary_union(valid)
 if union.is_empty or not union.is_valid:return {'valid':False,'source':source,'source_sha256':source_sha,'count':len(valid),'invalid':invalid}
 return {'valid':True,'source':source,'source_sha256':source_sha,
         'union':union,'boundary':union.boundary,'bounds':union.bounds,
         'count':len(valid),'invalid':invalid,'repaired':fixed}


@lru_cache(maxsize=3)
def _load_archive(path,expected_size,expected_mtime_ns):
 blob=Path(path).read_bytes()
 d=json.loads(blob)
 ars=d.get('drivable_areas',{})
 polygons=[]
 for item in (ars.values() if isinstance(ars,dict) else ars):
  if not isinstance(item,dict):continue
  pp=coords(item.get('area_boundary',[]))
  if len(pp)>=3:polygons.append(pp)
 return _geometry(polygons,path,hashlib.sha256(blob).hexdigest())


def _from_static_map(map_):
 if not HAS_SHAPELY:return {'valid':False,'reason':'SHAPELY_MISSING','source':getattr(map_,'source',None)}
 if map_ is None:return {'valid':False,'reason':'NO_MAP','source':None}
 path=getattr(map_,'source','')
 if path and Path(path).is_file() and Path(path).name.startswith('log_map_archive_'):
  st=Path(path).stat()
  try:return _load_archive(path,st.st_size,st.st_mtime_ns)
  except (OSError,ValueError,TypeError):pass
 polys=[p[-1] for p in getattr(map_,'polygons',())]
 if not polys:return {'valid':False,'reason':'MAP_HAS_NO_VALID_POLYGONS','source':path}
 return _geometry(polys,path)


def footprint(agent,static_map):
 """Every returned vehicle event has map digest, full vehicle footprint and area.

    `map_region_evaluable` is a LOCAL evidence condition based on the source
    polygon geometry; absent proof of global map coverage is never hidden.
    """
 box=corners(agent);area_nominal=float(agent['length']*agent['width'])
 rec={'definition':VERSION,'geometry_engine':'SHAPELY_'+str(SHAPELY_VERSION) if HAS_SHAPELY else 'UNAVAILABLE_SHAPELY',
      'ego_center_xy_m':[float(agent['x']),float(agent['y'])],
      'ego_footprint_corners_xy_m':box,'ego_footprint_nominal_area_m2':area_nominal,
      'map_source':getattr(static_map,'source',None),'map_source_sha256':None,
      'map_polygon_count':None,'map_invalid_polygon_count':None,
      'uncovered_area_m2':None,'uncovered_fraction':None,'signed_footprint_margin_m':None,
      'map_region_evaluable':False,'state':None,'status':'UNKNOWN',
      'full_source_archive_used':False,'global_map_completeness_proven':False,
      'exact_for_supplied_polygon_union':False}
 if not HAS_SHAPELY:
  rec['unknown_reason']='SHAPELY_MISSING';return rec
 g=_from_static_map(static_map)
 if not g.get('valid'):
  rec['unknown_reason']=g.get('reason','INVALID_POLYGON_ARCHIVE');return rec
 rec['map_source_sha256']=g.get('source_sha256')
 rec['map_polygon_count']=g.get('count')
 rec['map_invalid_polygon_count']=g.get('invalid')
 rec['full_source_archive_used']=bool(g.get('source_sha256'))
 if g.get('invalid'):
  # Do not silently use a union with missing malformed road polygons.
  rec['unknown_reason']='INVALID_POLYGONS_OMITTED';return rec
 try:
  obb=Polygon(box)
  if not obb.is_valid or obb.area<=0:rec['unknown_reason']='INVALID_EGO_OBB';return rec
  drv=g['union'];missing=float(obb.difference(drv).area);total=float(obb.area)
  dist=float(obb.distance(drv))
  # We can assert local knowledge where the ego is in or immediately next to
  # mapped road geometry; far outside the supplied map is unknown coverage.
  if dist>7.5:
   rec['unknown_reason']='BEYOND_LOCAL_DRIVABLE_MAP_SUPPORT'
   rec['distance_to_known_drivable_m']=dist;return rec
  if not g.get('source_sha256'):
   rec['coverage_basis']='PROVIDED_POLYGON_SET_ONLY'
  else:
   rec['coverage_basis']='FULL_AV2_DRIVABLE_ARCHIVE_LOCAL_NEIGHBORHOOD'
  rec['map_region_evaluable']=True
  signed=(float(obb.boundary.distance(g['boundary'])) if missing<=TOL_AREA
          else -max(dist,math.sqrt(max(0.,missing))/max(1.,math.sqrt(total))))
  rec.update({'uncovered_area_m2':missing,'uncovered_fraction':missing/total,
   'signed_footprint_margin_m':signed,'exact_for_supplied_polygon_union':True,
   'state':missing>=MIN_UNCOVERED_AREA,
   'status':'OUTSIDE_DRIVABLE' if missing>=MIN_UNCOVERED_AREA else 'WITHIN_TOLERANCE'})
 except Exception as e:
  rec['unknown_reason']='SHAPELY_EXCEPTION_'+type(e).__name__
 return rec


def clear_cache():_load_archive.cache_clear()
