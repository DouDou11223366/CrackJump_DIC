"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr
from forward_dic import Forward, Photometry, Tracks, grid

@dataclass(frozen=True)
class Curve:
    ordinates: tuple
    centers: tuple
    openings: tuple
    source: str

    def __post_init__(self):
        y = np.asarray(self.ordinates)
        if len(y)<2 or not np.all(np.diff(y)>0):
            raise ValueError('Each interface needs increasing reference ordinates')
        if len(y)!=len(self.centers) or len(y)!=len(self.openings):
            raise ValueError('Center and opening must share the ordinate controls')
        object.__setattr__(self,'midline',PchipInterpolator(y,self.centers,extrapolate=False))
        object.__setattr__(self,'opening',PchipInterpolator(y,self.openings,extrapolate=False))

    @property
    def gap(self):
        return float(max(self.openings))

    def sample(self,y):
        ymin,ymax = self.ordinates[0],self.ordinates[-1]
        yq = np.clip(y,ymin,ymax)
        interior = (y>ymin)&(y<ymax)
        return (self.midline(yq), self.midline(yq,1)*interior,
                np.maximum(0,self.opening(yq)), self.opening(yq,1)*interior)

    def fields(self,xy,height):
        c,s,w,dw = self.sample(xy[:,1])
        active = w/self.gap if self.gap>0 else np.ones(len(xy))
        derivative = dw/self.gap if self.gap>0 else np.zeros(len(xy))
        return xy[:,0]-c,s,active,derivative

    def edges(self,y):
        c,s,w,dw = self.sample(y)
        return np.c_[c-w*.5,y],np.c_[c+w*.5,y]

    def to_dict(self):
        return dict(ordinates=list(map(float,self.ordinates)),centers=list(map(float,self.centers)),
                    openings=list(map(float,self.openings)),source=self.source)

class MotionChart:
    """Keep reference-opening support separate from the motion enrichment."""
    def __init__(self,curve):
        self.curve = curve

    def fields(self,xy,height):
        phi,s,_,_ = self.curve.fields(xy,height)
        return phi,s,np.ones(len(xy)),np.zeros(len(xy))

@dataclass(frozen=True)
class Activation:
    y: tuple
    hard: tuple

    def at(self,coords):
        ys = np.asarray(self.y)
        values = np.asarray(self.hard)
        k = np.clip(np.searchsorted(ys,coords)-1,0,len(ys)-2)
        width = ys[k+1]-ys[k]
        t = np.clip((coords-ys[k])/width,0,1)
        span = values[k+1]-values[k]
        return values[k]+span*t*t*(3-2*t),span*6*t*(1-t)/width

    def to_dict(self):
        return dict(y=list(map(float,self.y)),hard=list(map(float,self.hard)))

class Family(Forward):
    """Continuous, hard and locally mixed modes share the motion capacity."""
    def __init__(self,shape,curve,width,activation=None,parameters=None):
        super().__init__(shape,curve,0. if activation is not None else width,parameters)
        self.continuous_width = float(width)
        self.activation = activation
        chart = MotionChart(curve)
        self.planar = Forward(shape,chart,width)
        self.hard_model = Forward(shape,chart,0.) if activation is not None else None

    def basis(self,xy,side=None,derivative=False):
        if self.activation is None:
            return self.planar.basis(xy,side,derivative)
        hard = self.hard_model.basis(xy,side,derivative)
        cont = self.planar.basis(xy,None,derivative)
        a,da = self.activation.at(xy[:,1])
        if not derivative:
            return cont+a[:,None]*(hard-cont)
        c,cg = cont
        j,jg = hard
        grad = cg+a[:,None,None]*(jg-cg)
        grad[:,:,1] += da[:,None]*(j-c)
        return c+a[:,None]*(j-c),grad

    def legality(self):
        h,w = self.shape
        ys = np.linspace(6,h-7,29)
        c = self.geometry.sample(ys)[0]
        if self.continuous_width>0:
            r = self.continuous_width*np.array([-6,-3,-1.5,-.7,-.25,0,.25,.7,1.5,3,6])
        else:
            r = np.array([-12.,-.02,.02,12.])
        p = np.c_[(c[:,None]+r).ravel(),np.broadcast_to(ys[:,None],(len(ys),len(r))).ravel()]
        p = np.r_[p,grid(self.shape,max(7,min(self.shape)//21),6)]
        det_values = []
        for side in (-1,1) if self.width==0 else (None,):
            q = p if side is None else p[self.geometry.fields(p,h)[0]*side>=0]
            _,db = self.basis(q,side,True)
            j = np.einsum('nki,kj->nji',db,self.parameters)+np.eye(2)
            det_values.append(np.linalg.det(j).min(initial=1.))
        return float(min(det_values))

    def make_legal(self):
        if self.legality()>.075:
            return 1.
        start = 16 if self.q4 else 6
        old = self.parameters.copy()
        scale = 1.
        for _ in range(10):
            scale *= .55
            self.parameters[start:] = scale*old[start:]
            if self.legality()>.075:
                return scale
        self.parameters[:start] = self.initial_shift() if self.q4 else 0
        if not self.q4:
            self.parameters[0] = old[0]
        self.parameters[start:] = 0
        return 0.

    @staticmethod
    def inverse_matrix(a):
        # A steep shear can be well oriented and invertible even when its
        # determinant divided by its Frobenius norm is small.
        det = a[:,0,0]*a[:,1,1]-a[:,0,1]*a[:,1,0]
        valid = np.isfinite(det)&(det>1e-6)
        numerator = np.column_stack((a[:,1,1],-a[:,0,1],-a[:,1,0],a[:,0,0]))
        inv = numerator.reshape(-1,2,2)/np.where(valid,det,1.)[:,None,None]
        return inv,valid

    def inverse(self,p,side=None,jacobian=False):
        if self.continuous_width>=5 or self.continuous_width==0:
            return super().inverse(p,side,jacobian)
        xy = p-self.initial_shift()
        # Work in the local reference chart (x minus the interface, y).
        yz = np.c_[xy[:,0]-self.geometry.sample(xy[:,1])[0],xy[:,1]]
        active = np.arange(len(p))
        for _ in range(23):
            if not len(active):
                break
            q = xy[active]
            b,db = self.basis(q,side,True)
            d = q+b@self.parameters-p[active]
            J = np.einsum('nki,kj->nji',db,self.parameters)+np.eye(2)
            inverse,legal = self.inverse_matrix(J)
            norm = np.max(abs(d),axis=1)
            keep = (norm>2e-7)&legal
            active = active[keep]
            if not len(active):
                break
            slope = self.geometry.sample(q[keep,1])[1]
            step = np.einsum('nij,nj->ni',inverse[keep],d[keep])
            step[:,0] -= slope*step[:,1]
            step = np.clip(step,-12,12)
            old = yz[active].copy()
            valid = np.zeros(len(active),bool)
            for _ in range(9):
                ii = np.flatnonzero(~valid)
                if not len(ii):
                    break
                trial = old[ii]-step[ii]
                pos = np.c_[trial[:,0]+self.geometry.sample(trial[:,1])[0],trial[:,1]]
                err = np.max(abs(self.map(pos,side)-p[active[ii]]),axis=1)
                improved = err<norm[keep][ii]
                good = ii[improved]
                yz[active[good]] = trial[improved]
                xy[active[good]] = pos[improved]
                valid[good] = True
                step[ii[~improved]] *= .5
            active = active[valid]
        basis,grad = self.basis(xy,side,True)
        inverse,valid = self.inverse_matrix(np.einsum('nki,kj->nji',grad,self.parameters)+np.eye(2))
        err = np.linalg.norm(xy+basis@self.parameters-p,axis=1)
        valid &= err<.025
        if jacobian:
            return xy,valid,err,basis,inverse
        return xy,valid,err

    def mapped_boundary(self,y):
        l,r = self.geometry.edges(y)
        ul,ur = self.displacement(l,-1),self.displacement(r,1)
        return l+ul,r+ur,ur-ul

    def describe(self):
        return dict(curve=self.geometry.to_dict(),continuous_width=self.continuous_width,
                    activation=None if self.activation is None else self.activation.to_dict(),
                    parameters=self.parameters.tolist(),det_min=self.legality())

class OpticalIntegral(Photometry):
    """Gaussian optics integrated against a one-pixel box along each axis."""
    def __init__(self,xy,texture,sigma=(.69,.81),nodes=5,raster=.52):
        if nodes==3:
            super().__init__(xy,texture,sigma,raster)
            return
        self.xy = xy
        self.texture = texture
        self.raster = raster
        span = 3.9*np.array(sigma)+.5
        norm,weights = np.polynomial.legendre.leggauss(nodes)
        axes = [norm*d for d in span]
        weight = [weights*(ndtr((v+.5)/s)-ndtr((v-.5)/s)) for v,s in zip(axes,sigma)]
        dy,dx = np.meshgrid(*axes,indexing='ij')
        offset = np.c_[dx.ravel(),dy.ravel()]
        self.points = (xy[:,None,:]+offset[None,:,:]).reshape(-1,2)
        self.weights = np.outer(*weight).ravel()
        self.weights /= self.weights.sum()
