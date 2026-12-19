"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from model import Activation, Curve, Family

PLAIN, WIDE, NARROW, SPLIT = range(4)

MOTIONS = ('inactive_background', 'resolved_continuous', 'narrow_continuous', 'conditional_split')

@dataclass(frozen=True)
class Structure:
    y: tuple
    states: tuple

    def fractions(self, y):
        nodes = np.asarray(self.y)
        eye = np.eye(len(MOTIONS))[np.asarray(self.states)]
        ix = np.clip(np.searchsorted(nodes, y)-1, 0, len(nodes)-2)
        span = nodes[ix+1]-nodes[ix]
        u = np.clip((y-nodes[ix])/span, 0., 1.)
        diff = eye[ix+1]-eye[ix]
        return eye[ix]+(u*u*(3-2*u))[:, None]*diff, (6*u*(1-u)/span)[:, None]*diff

    def to_dict(self):
        return dict(y=list(self.y), states=list(map(int, self.states)))

class StructuredFamily(Family):
    """Categorical station support with deterministic smooth transitions.

    The coefficients of the background and enrichment are shared by all
    stations. At a transition, the transverse basis functions are joined
    with a fixed C1 partition of unity. There is no fitted activation gain.
    """
    def __init__(self, shape, curve, structure, narrow, broad, parameters=None):
        activity = Activation(structure.y, tuple(float(s==SPLIT) for s in structure.states))
        super().__init__(shape, curve, narrow, activity, parameters)
        self.structure = structure
        self.broad = float(broad)
        if SPLIT not in structure.states:
            self.width = float(narrow)

    def basis(self, xy, side=None, derivative=False):
        raw = self.hard_model.basis(xy, side, derivative)
        a, da = self.structure.fractions(xy[:, 1])
        phi, slope, _, _ = self.geometry.fields(xy, self.shape[0])
        sign = np.where(phi>=0,1.,-1.) if side is None else np.broadcast_to(side,len(phi))
        widths = np.array([self.broad, self.continuous_width])
        ramp = np.tanh(phi[:,None]/widths)
        ratio = a[:, SPLIT]+sign*np.sum(a[:, WIDE:NARROW+1]*ramp, axis=1)
        start = 16 if self.q4 else 6
        if not derivative:
            raw[:, start:] *= ratio[:, None]
            return raw
        b, db = raw
        dx = sign*np.sum(a[:, WIDE:NARROW+1]*(1-ramp*ramp)/widths, axis=1)
        dy = da[:, SPLIT]+sign*np.sum(da[:, WIDE:NARROW+1]*ramp, axis=1)-slope*dx
        db[:, start:] = db[:, start:]*ratio[:,None,None]+b[:,start:,None]*np.c_[dx,dy][:,None,:]
        b[:,start:] *= ratio[:,None]
        return b, db

    def edge_order(self):
        """Boundary x ordering evaluated at common target ordinates."""
        y = np.unique(np.r_[np.linspace(0,self.shape[0]-1,193), self.structure.y])
        l,r = self.geometry.edges(y)
        yl,yr = self.map(l,-1)[:,1], self.map(r,1)[:,1]
        if np.min(np.diff(yl))<=0 or np.min(np.diff(yr))<=0:
            return None
        lo,hi = max(yl[0],yr[0]),min(yl[-1],yr[-1])
        if hi<=lo:
            return None
        u = np.linspace(lo,hi,193)
        l,_ = self.geometry.edges(np.interp(u,yl,y))
        _,r = self.geometry.edges(np.interp(u,yr,y))
        return r[:,0]-l[:,0], self.basis(r,1)-self.basis(l,-1)

    def enforce_order(self, traces, tolerance=.025):
        """Project onto sampled non-overlap inequalities with an x-only update."""
        pair = self.edge_order()
        if pair is None:
            return dict(order_pass=False,min_edge_clearance=None,x_correction=None)
        diff,design = pair
        px = self.parameters[:,0].copy()
        gap = diff+design@px
        if gap.min()>=-tolerance:
            return dict(order_pass=True,min_edge_clearance=float(gap.min()),x_correction=0.)
        a = self.basis(traces.reference)
        gram = a.T@(traces.quality[:,None]*a)/max(1.,traces.quality.sum())+self.penalty+np.eye(self.size)*.003
        bound = LinearConstraint(design, -diff-tolerance*.5, np.inf)
        fit = minimize(lambda x:.5*(x-px)@gram@(x-px), px, jac=lambda x:gram@(x-px),
                       constraints=[bound], method='SLSQP', options=dict(ftol=1e-10,maxiter=40))
        if not fit.success and np.min(diff+design@fit.x)<-tolerance:
            return dict(order_pass=False,min_edge_clearance=float(gap.min()),x_correction=None)
        self.parameters[:,0] = fit.x
        gap = diff+design@fit.x
        return dict(order_pass=bool(gap.min()>=-tolerance),min_edge_clearance=float(gap.min()),
                    x_correction=float(np.linalg.norm(fit.x-px)))

    def describe(self):
        return dict(super().describe(), structure=self.structure.to_dict(), broad_width=self.broad)
