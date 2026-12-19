"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from forward_dic import grid

REF_PSF = (.58,.66)

def legacy():
    """Load the exact previous image-only acquisition and motion baselines."""
    import forward_task
    return forward_task

def positions(shape, train, selection, test, geometry, wide, seed=484):
    """Sampling is fixed for every branch, including after geometry updates."""
    rng = np.random.default_rng(seed)
    p = grid(shape,3 if min(shape)<230 else 5,10)
    x,y = p.astype(int).T
    dist = abs(geometry.fields(p,shape[0])[0])
    tr = distance_transform_edt(train)[y,x]>3
    vl = distance_transform_edt(selection)[y,x]>3
    te = distance_transform_edt(test)[y,x]>3
    near = dist < (31 if wide else 22)
    def take(mask, n):
        values = np.flatnonzero(mask)
        return rng.choice(values, min(n,len(values)), replace=False)
    def picks(mask,n):
        return p[np.r_[take(mask&near,n//2),take(mask&~near,n//2)]]
    return picks(tr,720 if wide else 490),picks(vl,500 if wide else 370),picks(te,780 if wide else 480)
