"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from motion import Curve, Family, StructuredFamily
from forward_dic import grid

def cubic_step(x):
    z=np.clip(x,0.,1.)
    return z*z*(3-2*z),6*z*(1-z)

@dataclass(frozen=True)
class Intervals:
    bounds: tuple
    taper: float

    def at(self,y):
        a=np.zeros(len(y))
        da=np.zeros(len(y))
        for left,right in self.bounds:
            l,dl=cubic_step((y-left)/self.taper+.5)
            r,dr=cubic_step((right-y)/self.taper+.5)
            v=l*r
            better=v>a
            da[better]=((dl*r-l*dr)/self.taper)[better]
            a[better]=v[better]
        return a,da

    @property
    def y(self):
        return tuple(x for pair in self.bounds for x in pair)

    def to_dict(self):
        return dict(bounds=[list(map(float,p)) for p in self.bounds],taper=float(self.taper))

class JointFamily(Family):
    """Subtract the smooth transverse bridge from the local enrichment.

    A full-ROI smooth background preserves independent far-field motion.
    Changing interval endpoints does not alter the smooth background basis.
    The continuous alternative uses exactly the same longitudinal capacity
    and reference material support as the split model.
    """
    def __init__(self,shape,curve,intervals,width=0.,background=7.6,parameters=None):
        split=width==0 and bool(intervals.bounds)
        super().__init__(shape,curve,0. if split else max(.05,width))
        self.background=float(background)
        self.continuous_width=float(width) if intervals.bounds else float(background)
        self.background_model=Family(shape,curve,background)
        self.base=self.size
        self.extra=8 if self.q4 else 6
        self.size=self.base+self.extra
        self.interval=intervals
        self.structure=intervals
        self.activation=intervals if split else None
        self.width=0. if split else max(width,.05)
        penalty=np.zeros((self.size,self.size))
        penalty[:self.base,:self.base]=self.background_model.penalty
        second=np.diff(np.eye(self.extra),n=2,axis=0)
        penalty[self.base:,self.base:]=.00053*np.eye(self.extra)+.0019*second.T@second
        self.penalty=penalty
        self.parameters=np.zeros((self.size,2)) if parameters is None else np.array(parameters,copy=True)

    def ordinates(self,y):
        s=(self.extra-1)/(self.shape[0]-1)
        d=y[:,None]*s-np.arange(self.extra)
        r=abs(d)
        w=np.where(r<1.,2./3.-r*r+.5*r**3,np.maximum(0.,2.-r)**3/6.)
        dw=np.sign(d)*s*np.where(r<1.,-2*r+1.5*r*r,-.5*np.maximum(0.,2.-r)**2)
        total=w.sum(axis=1,keepdims=True)
        total=np.maximum(total,1e-12)
        return w/total,(dw-w*dw.sum(axis=1,keepdims=True)/total)/total

    def basis(self,xy,side=None,derivative=False):
        base=self.background_model.basis(xy,None,derivative)
        phi,s,_,_=self.geometry.fields(xy,self.shape[0])
        w=self.continuous_width
        broad=np.tanh(phi/self.background)
        step=np.where(phi>=0,1.,-1.) if side is None else np.broadcast_to(side,len(phi))
        if self.width>0:
            step=np.tanh(phi/w)
        value=.5*(step-broad)
        a,da=self.interval.at(xy[:,1])
        by,dby=self.ordinates(xy[:,1])
        b=by*(a*value)[:,None]
        if not derivative:
            return np.c_[base,b]
        step_grad=(1-step*step)/w if self.width>0 else np.zeros(len(phi))
        dx=.5*(step_grad-(1-broad*broad)/self.background)
        bx=by*(a*dx)[:,None]
        gy=(da*value-s*a*dx)[:,None]*by+(a*value)[:,None]*dby
        v,dv=base
        return np.c_[v,b],np.concatenate((dv,np.stack((bx,gy),axis=-1)),axis=1)

    def legality(self):
        h,w=self.shape
        y=np.unique(np.clip(np.r_[np.linspace(1,h-2,35),self.interval.y,
                  np.array(self.interval.y)-.4*self.interval.taper,
                  np.array(self.interval.y)+.4*self.interval.taper],0,h-1))
        c,_,gap,_=self.geometry.sample(y)
        radius=max(.05,self.continuous_width)
        offsets=np.unique(np.r_[0.,-.02,.02,np.array([-6,-2,-.5,.5,2,6])*radius,
                                -self.background,self.background])
        p=np.r_[np.c_[(c[:,None]+offsets).ravel(),np.repeat(y,len(offsets))],
                grid(self.shape,max(7,min(self.shape)//17),5),
                np.c_[c-gap/2,y],np.c_[c+gap/2,y]]
        return float(np.min(np.linalg.det(np.eye(2)+np.einsum('nki,kj->nji',
                                 self.basis(p,None,True)[1],self.parameters))))

    edge_order=StructuredFamily.edge_order
    enforce_order=StructuredFamily.enforce_order

    def describe(self):
        return dict(curve=self.geometry.to_dict(), interval=self.interval.to_dict(),
                    width=0. if self.width==0 else self.continuous_width,background=self.background,
                    active_split=self.width==0,parameters=self.parameters.tolist(),det_min=self.legality())
