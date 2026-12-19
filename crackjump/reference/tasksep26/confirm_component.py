"""Numerical kernel for reference-coordinate discontinuous DIC."""

from augmented import BETA, D, augment_tracks, base, curve, global_search, importlib, np, oldmake, reverse, setup, states, weight

_orig_base=base

def empty_safe_base(x,y,W,H,nx=4,ny=4):
 if len(x)==0:return np.empty((0,nx*ny))
 return _orig_base(x,y,W,H,nx,ny)
