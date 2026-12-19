"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from forward_dic import Forward

class ArchivedGeometry:
    gap = 0.

    def __init__(self,height,center,tip):
        self.y = np.linspace(0,height-1,len(center))
        self.c = np.array(center)
        self.tip = tip

    def fields(self,xy,height):
        y = xy[:,1]
        slope = np.diff(self.c)/np.diff(self.y)
        interval = np.clip(np.searchsorted(self.y,y)-1,0,len(slope)-1)
        phi = xy[:,0]-np.interp(y,self.y,self.c)
        t = (y-self.tip)/max(4,.06*height)
        return phi,slope[interval]*(y>=0)*(y<=height-1),np.clip(t,0,1),(
            (t>0)&(t<1))/max(4,.06*height)

class ArchivedBasis(Forward):
    def __init__(self,model,geometry,parameters):
        super().__init__((model.H,model.W),geometry,0,parameters)
        self.old = model

    def basis(self,xy,side=None,derivative=False):
        base = self.old.B(xy,side)
        if not derivative:
            return base
        eps = .012
        step = eps*np.eye(2)
        deriv = [(self.old.B(xy+v,side)-self.old.B(xy-v,side))/(2*eps) for v in step]
        return base,np.stack(deriv,axis=2)
