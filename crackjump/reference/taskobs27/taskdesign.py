"""Numerical kernel for reference-coordinate discontinuous DIC."""

from run_v2 import BETA, augment_tracks, curve, cv2, encode_old, global_search, importlib, make, np, reverse, setup, states, time, weight
from sampling_v2 import R, masks, match, measure, merge, pool
from scipy.ndimage import distance_transform_edt

def set_real():
 def held0(x,y,b):return ((np.asarray(x).astype(int)//b+2*(np.asarray(y).astype(int)//b))%5==0)
 for mod in ('curved','identity','multipeak','confidence','run_identity','run_confidence','run_subspace','bias_solver','decouple','replay','reverse_checks'):setattr(importlib.import_module(mod),'held',held0)

def geom_candidates(a,bs,raw,ww,c,w,tip,block,real):
 m=make(a,bs,raw,c,w,tip,'curve',block,real);gc=global_search(m,raw,ww)['candidates'];H,W=a.shape;ys=np.linspace(25,H-25,80);unique=[]
 for v in sorted(gc,key=lambda r:r['score']):
  if all(np.mean(abs(curve(v['c'],ys,H)-curve(u['c'],ys,H)))>max(2,W*.012) or abs(v['tip']-u['tip'])>max(5,H*.045) for u in unique):unique.append(v)
 return unique

def utility(B,V,M):
 Z=B@V;return np.einsum('ij,jk,ik->i',Z,M,Z)/(1+np.einsum('ij,ij->i',Z,B))
