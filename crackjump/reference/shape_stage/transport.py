"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from forward_dic import grid
from joint_motion import Curve
from sided_fit import project_update, x_constraints
from sided_motion import SidedFamily

def clone(model, curve=None, coefficients=None, interval=None, width=None):
    return SidedFamily(model.shape, model.geometry if curve is None else curve,
                       model.interval if interval is None else interval,
                       (0. if model.width==0 else model.continuous_width) if width is None else width,
                       model.radius, model.parameters if coefficients is None else coefficients)

class RelabelOnly(SidedFamily):
    """Use the original two analytic extensions with a new material partition."""
    def __init__(self, model, partition):
        super().__init__(model.shape, partition, model.interval,
                         0. if model.width==0 else model.continuous_width, model.radius, model.parameters)
        self.original = model

    def basis(self, xy, side=None, derivative=False):
        if side is None and self.width==0:
            side = np.where(xy[:,0]>=self.geometry.sample(xy[:,1])[0],1,-1)
        return self.original.basis(xy, side, derivative)

    def inverse(self, p, side=None, jacobian=False):
        return self.original.inverse(p, side, jacobian)

    def describe(self):
        raise TypeError('The label-only intervention is a diagnostic with two distinct charts.')

def branch_anchors(model):
    h,w = model.shape
    g = model.geometry
    y = np.linspace(8.,h-9.,30)
    c,s,_,_ = g.sample(y)
    n = np.c_[np.ones(len(y)),-s]/np.sqrt(1.+s*s)[:,None]
    radius=np.array([-.30,.10,.35,.75,1.4,2.8,5.6,.53*model.radius,.85*model.radius])
    l,r=g.edges(y)
    pieces=[(z[:,None,:]+k*radius[None,:,None]*n[:,None,:]).reshape(-1,2)
            for k,z in ((-1,l),(1,r))]
    P=grid(model.shape,max(9,min(model.shape)//12),7)
    s0=P[:,0]-g.sample(P[:,1])[0]
    far=abs(s0)>.7*model.radius
    F=P[far]
    coords=np.concatenate((*pieces,F))
    tags=np.r_[np.full(len(pieces[0]),-1),np.full(len(pieces[1]),1),np.where(s0[far]<0,-1,1)]
    weights=np.broadcast_to(np.r_[1.5,1.5,1.35,1.2,1.05,1.,.95,.82,.75],(len(y),len(radius))).ravel()
    weights=np.r_[weights,weights,np.full(len(F),2.)]
    ok=(coords>=1.).all(axis=1)&(coords<np.asarray([w-1,h-1])).all(axis=1)
    return coords[ok],tags[ok],weights[ok]

def gram_matrix(model, anchors):
    p,s,w=anchors
    A=model.basis(p,s)
    n=max(len(A),1)
    return A.T@(w[:,None]*A)/n + .004*model.penalty + .000003*np.eye(model.size)

def violations(model):
    D=model.basis(model.check_points(),None,True)[1]
    condition=x_constraints(model,D,model.parameters[:,1])
    if condition is None:
        return D,None
    A,b=condition
    return D,float(np.min(A@model.parameters[:,0]-b,initial=0.))

def feasible(model, origin, W):
    D, slack=violations(model)
    if slack is not None and slack>=-8.e-6:
        return model,dict(ok=True, projected=False, slack=slack, adjustment=0.)
    original=model.parameters.copy()
    result=project_update(model,original,W,D,origin.parameters)
    _, gap=violations(model)
    ok=bool(result['success'] and gap is not None and gap>=-1.1e-5)
    return model,dict(ok=ok,projected=True,slack=gap, adjustment=float(np.linalg.norm(model.parameters-original)))

def transport(model, curve, anchors=None, check=True):
    anchors = branch_anchors(model) if anchors is None else anchors
    p,s,w=anchors
    destination=clone(model,curve)
    B=destination.basis(p,s)
    normal=gram_matrix(destination,anchors)
    old=model.displacement(p,s)
    # Express the small change relative to the original coefficients. This
    # gives exact identity at a zero shape step, including weak columns.
    rhs=B.T@(w[:,None]*(old-B@model.parameters))/max(len(p),1)
    destination.parameters[:]=model.parameters+np.linalg.solve(normal,rhs)
    info=dict(ok=True,projected=False)
    if check:
        destination,info=feasible(destination,model,normal)
    err=np.linalg.norm(destination.displacement(p,s)-old,axis=1)
    info.update(transport_rms=float(np.sqrt(np.mean(err*err))),transport_p95=float(np.quantile(err,.95)))
    return destination,info

class ShapeChart:
    """Compact normal center and half-gap increments in physical reference px."""
    def __init__(self,curve,height,pitch=1.,nodes=6):
        self.curve=curve
        self.pitch=float(pitch)
        self.height=height
        self.knots=np.linspace(4.,height-5.,nodes)
        self.rows=np.asarray(curve.ordinates)
        c,d,w,_=curve.sample(self.rows)
        self.c=c
        self.w=w
        self.scale=np.sqrt(1.+d*d)/self.pitch
        self.support=np.column_stack([np.interp(self.rows,self.knots,q) for q in np.eye(nodes)])
        self.gap=bool(curve.gap>.24/self.pitch)
        self.size=nodes*(2 if self.gap else 1)

    def curve_at(self,z):
        v=self.support@z[:len(self.knots)]
        w=self.w
        if self.gap:
            w=np.maximum(0.,w+2.*self.scale*(self.support@z[len(self.knots):]))
        return Curve(tuple(self.rows),tuple(self.c+self.scale*v),tuple(w),'shape_displacement_joint')

def motion_modes(model, anchors, limit):
    """Area-weighted gauge, retaining inherited displacement coordinates."""
    p,s,w=anchors
    C=model.basis(p,s)
    norm=np.sqrt(np.sum(w[:,None]*C*C,axis=0)/len(C)).clip(.009)
    H=(C/norm).T@(w[:,None]*(C/norm))/len(C)
    v,Q=np.linalg.eigh(H)
    take=np.flatnonzero(v>max(v[-1]*.0004,.00005))[::-1][:limit]
    return (Q[:,take]/norm[:,None])/np.sqrt(v[take]+.05)
