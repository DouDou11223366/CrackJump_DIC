"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.special import ndtr

def aperture_weight(x,sigma):
    return ndtr((x+.5)/sigma)-ndtr((x-.5)/sigma)

def legendre_quadrature(cuts,order):
    left,right = cuts[...,:-1],cuts[...,1:]
    node,w = np.polynomial.legendre.leggauss(order)
    mid,half = .5*(left+right),.5*(right-left)
    return mid[...,None]+half[...,None]*node,half[...,None]*w

def contours(model,raster):
    y = np.linspace(-5.,model.shape[0]+4.,4*model.shape[0]+1)
    c,_,gap,_ = model.geometry.sample(y)
    charts = []
    def append(x,side):
        p = model.map(np.c_[x,y],side)
        if np.all(np.diff(p[:,1])>0):
            charts.append((p[:,1],p[:,0]))
    if model.width==0 or model.geometry.gap>0:
        for s in (-1,1):
            for d in (-raster,0.,raster):
                append(c+s*gap/2+d,s)
    if model.continuous_width:
        for d in (-5.,-1.5,-.5,0.,.5,1.5,5.):
            append(c+d*model.continuous_width,None)
    return charts
