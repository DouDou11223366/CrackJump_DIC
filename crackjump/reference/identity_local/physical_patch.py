"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from forward_dic import huber, sample, smoothstep

SCALE=6.

@lru_cache(maxsize=16)
def aperture(order, sigma_y, sigma_x):
    if order==1:
        return np.zeros((1,2)), np.ones(1)
    # Gaussian PSF convolved with the unit pixel box, sampled by panel quadrature.
    r=np.array([sigma_x,sigma_y])*3.8+.5
    x,w=np.polynomial.legendre.leggauss(order)
    s=np.array([sigma_x,sigma_y])
    nodes=x[:,None]*r
    weights=w[:,None]*(ndtr((nodes+.5)/s)-ndtr((nodes-.5)/s))
    weights/=weights.sum(axis=0,keepdims=True)
    xx,yy=np.meshgrid(nodes[:,0],nodes[:,1])
    return np.c_[xx.ravel(),yy.ravel()],np.outer(weights[:,1],weights[:,0]).ravel()

@lru_cache(maxsize=16)
def integrated_axis(sigma):
    x=np.linspace(-4.3*sigma-.5,4.3*sigma+.5,8193)
    def primitive(t):
        v=t/sigma
        return t*ndtr(v)+sigma*np.exp(-.5*v*v)/np.sqrt(2*np.pi)
    return x,primitive(x+.5)-primitive(x-.5)

def split_aperture(q,axes,pars,offset,gap,curv,sigma,order):
    """Integrate the source material-cut transitions in target pixel coordinates."""
    a,b=integrated_axis(sigma[0])
    c,d=integrated_axis(sigma[1])
    ny=max(5,order+2)
    z,v=np.polynomial.legendre.leggauss(ny)
    yc=np.interp(.5*(z+1.)*(b[-1]-b[0])+b[0],b,a)
    qy=q[:,None,:]+yc[None,:,None]*axes[1][None,None,:]
    cuts=[np.broadcast_to(np.array([c[0],c[-1]]),(*qy.shape[:2],2))]
    for i,sign in enumerate((-1,1)):
        inv=approximate_inverse(affine(pars[i]))
        if inv is None:
            return None
        ref=(qy-pars[i,0])@inv.T
        dx=axes[0]@inv.T
        targets=offset+sign*(.5*gap+np.array([-.36,0.,.36]))
        slope=dx[0]-2.*curv*ref[:,:,1]*dx[1]
        root=np.divide(targets-ref[:,:,0,None]+curv*ref[:,:,1,None]**2,
                       slope[:,:,None],out=np.full((*slope.shape,3),c[0]),where=abs(slope[:,:,None])>1e-6)
        root=np.clip(root,c[0],c[-1])
        for _ in range(2):
            v0=ref[:,:,1,None]+dx[1]*root
            f=ref[:,:,0,None]+dx[0]*root-offset-curv*v0**2
            gx=dx[0]-2.*curv*v0*dx[1]
            inc=np.divide(f-(targets-offset),gx,out=np.zeros_like(root),where=abs(gx)>1e-6)
            root=np.clip(root-inc,c[0],c[-1])
        cuts.append(root)
    edge=np.sort(np.concatenate(cuts,axis=-1),axis=-1)
    p=np.interp(edge,c,d)
    mass=np.diff(p,axis=-1)
    lo=p[:,:,:-1]
    x,w=np.polynomial.legendre.leggauss(order)
    xq=np.interp(lo[...,None]+.5*(1.+x)*mass[...,None],d,c)
    weights=(.25*mass[...,None]*w[None,None,None,:]*v[None,:,None,None])/(d[-1]-d[0])
    nodes=qy[:,:,None,None,:]+xq[...,None]*axes[0]
    allow=weights>1e-9
    idx=np.broadcast_to(np.arange(len(q))[:,None,None,None],weights.shape)[allow]
    return nodes[allow],weights[allow],idx

def reference_radiance(gray,curve,sigma=(.58,.66),steps=4):
    """Estimate band-limited surface textures with an explicit reference gap."""
    yy,xx=np.indices(gray.shape)
    c,sl,g,_=curve.sample(np.arange(gray.shape[0],dtype=float))
    distance=(xx-c[:,None])/np.sqrt(1+sl[:,None]**2)
    h=.5*g[:,None]/np.sqrt(1+sl[:,None]**2)
    masks=np.stack((np.clip(.5-distance-h,0.,1.),np.clip(.5+distance-h,0.,1.)))
    psf=np.sqrt(np.asarray(sigma)**2+1/12)
    interior=masks.sum(axis=0)<.45
    bg=float(np.median(gray[interior])) if interior.sum()>8 else .17
    bg=float(np.clip(bg,.035,.52))
    mix=bg*(1.-masks.sum(axis=0))
    a=np.repeat(gray[None,:,:],2,axis=0)
    for _ in range(steps):
        res=gray-gaussian_filter(mix+np.sum(a*masks,axis=0),psf)
        forcing=gaussian_filter(res,psf)
        a=np.clip(a+.85*forcing[None]*masks,0.01,.99)
    out=[]
    for tex, mask in zip(a,masks):
        mass=gaussian_filter(mask,(.78,.78))
        extension=gaussian_filter(tex*mask,(.78,.78))/np.maximum(mass,.025)
        # Evaluate near-boundary quadrature with a bounded material extension.
        out.append(np.where(mask>.66,tex,np.where(mass>.025,.80*extension+.20*tex,tex)))
    return out,bg

def approximate_inverse(a):
    det=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    if det<=.20:
        return None
    return np.array([[a[1,1],-a[0,1]],[-a[1,0],a[0,0]]])/det

def affine(theta):
    return np.eye(2)+theta[1:].T/SCALE

def map_local(theta,x):
    return x+theta[0]+x@theta[1:]/SCALE

@dataclass
class PatchState:
    pars: np.ndarray
    covariance: np.ndarray
    train_rms: float
    validation_rms: float
    cost: float
    family: str
    geometry_offset: float
    common_support: tuple
    aperture_order: int
    photo: np.ndarray
    spread: float
    pred: np.ndarray
    n_effective: float

class Patch:
    def __init__(self,origin,axes,gap,curv,texture,background,xy,y,tr,val,weights,sigma=(.69,.81)):
        self.origin=origin
        self.axes=axes
        self.texture=texture
        self.gap=float(gap)
        self.curv=float(curv)
        self.bg=background
        self.data=y
        self.train=tr
        self.val=val
        self.w=weights
        self.xy=xy
        self.q=(xy-origin)@axes
        self.sigma=sigma
        self.calls=0
        self.rays=0

    def draw(self,theta,offset,order,derivative):
        n=len(self.q)
        if order<0:
            s=split_aperture(self.q,self.axes,theta,offset,self.gap,self.curv,self.sigma,-order)
            if s is None:
                return None
            queries,w,idx=s
        else:
            d,w=aperture(order,*self.sigma)
            queries=(self.q[:,None,:]+(d@self.axes)[None,:,:]).reshape(-1,2)
        light=np.zeros(len(queries))
        mass=np.zeros(len(queries))
        optical=[]
        for i,sign in enumerate((-1,1)):
            par=theta[i]
            M=affine(par)
            inv=approximate_inverse(M)
            if inv is None:
                return None
            q=(queries-par[0])@inv.T
            location=self.origin+q@self.axes.T
            g=sign*(q[:,0]-offset-self.curv*q[:,1]**2)-.5*self.gap
            # Smooth transition is a finite quadrature regularizer in source pixels.
            occ,op=smoothstep(.5+g/.72)
            value,grad0=sample(self.texture[i],location,True)
            light+=occ*value
            mass+=occ
            if derivative:
                dz=np.c_[np.ones(len(q)),q/SCALE]
                dm=op[:,None]*np.c_[np.full(len(q),sign),-2*sign*self.curv*q[:,1]]/.72
                dt=grad0@self.axes
                ds=occ[:,None]*dt+value[:,None]*dm
                optical.append((dz,-ds@inv,-dm@inv))
        args=np.maximum(mass,1.)
        phot=light/args
        design=np.c_[phot,np.minimum(mass,1.),1.-np.minimum(mass,1.)]
        self.calls+=1
        self.rays+=len(queries)*2
        def reduce(values):
            if order<0:
                a=values.reshape(len(w),-1)
                b=np.column_stack([np.bincount(idx,weights=w*c,minlength=n) for c in a.T])
                return b.reshape((n,)+values.shape[1:])
            return np.tensordot(values.reshape(n,len(w),*values.shape[1:]),w,axes=(1,0))
        if derivative:
            full=[]
            opacity=[]
            over=(mass>1.)[:,None]
            for dz,ds,dm in optical:
                g=(ds-over*dm*phot[:,None])/args[:,None]
                full.append((dz[:,:,None]*g[:,None,:]).reshape(len(queries),6))
                opacity.append((dz[:,:,None]*dm[:,None,:]*(~over)[:,None,:]).reshape(len(queries),6))
            return reduce(design),reduce(np.column_stack(full)),reduce(np.column_stack(opacity))
        return reduce(design)

    def solve(self,seed,offset,order,maxsteps,family,locked=False):
        par=seed.copy()
        tr=self.train
        val=self.val
        wt=self.w
        if len(tr)<35 or len(val)<9:
            return None
        dp=(np.array([0.,0.,.0017,.0017,.0017,.0017]))
        reg=np.tile(dp,2)
        lift=np.r_[np.eye(6),np.eye(6)] if locked else np.eye(12)
        D=lift.T@(reg[:,None]*lift)
        pri=np.array([1.,0.,self.bg])
        opt=np.diag([.10,.065,.11])
        origin=seed if not locked else np.repeat(seed.mean(axis=0,keepdims=True),2,axis=0)
        par=origin.copy()

        def evaluate(par, grad):
            result=self.draw(par,offset,order,grad)
            if result is None:
                return None
            d=result[0] if grad else result
            a=d[tr]
            w=wt[tr].copy()
            for _ in range(2):
                gram=a.T@(w[:,None]*a)+opt
                coef=np.linalg.solve(gram,a.T@(w*self.data[tr])+opt@pri)
                res=(d@coef-self.data)
                _,wr=huber(res[tr]/.043)
                w=wt[tr]*wr
            delta=(par-origin).ravel()
            score=float(np.average(huber(res[tr]/.043)[0],weights=wt[tr]))+.35*np.dot(reg*delta,delta)
            if not grad:
                return score,res,coef,d
            g=(coef[0]*result[1]+(coef[1]-coef[2])*result[2])[tr]@lift
            projected=g-a@np.linalg.solve(gram,a.T@(w[:,None]*g))
            info=projected.T@(w[:,None]*projected)
            precision=info/(.043**2*w.sum())+.7*D+np.eye(len(info))*.008
            b=projected.T@(w*res[tr])/(.043**2*w.sum())+.7*lift.T@(reg*delta)
            step=(lift@np.linalg.solve(precision,-b)).reshape(2,3,2)
            return score,res,coef,d,step,info,w

        for _ in range(maxsteps):
            fit=evaluate(par,True)
            if fit is None:
                return None
            p=fit[4]
            p*=min(1.,.78/max(np.linalg.norm(p[:,0],axis=1).max(),1e-9))
            if np.linalg.norm(p)<.013:
                break
            for step in (1.,.45):
                q=par+step*p
                if np.max(np.linalg.norm(q[:,0]-origin[:,0],axis=1))>3.6 or np.max(abs(q[:,1:]))>3.15:
                    continue
                trial=evaluate(q,False)
                if trial is not None and trial[0]<fit[0]-1e-6:
                    par=q
                    break
            else:
                break
        fit=evaluate(par,True)
        if fit is None:
            return None
        score,res,co,d,_,info,w=fit
        var=max(.012**2,float(np.average(res[tr]**2,weights=w)))
        ne=float(w.sum()**2/np.dot(w,w))
        # Use a robust, regularized conditional covariance, retaining its full
        # translation/gradient correlations. Pixel correlation is inflated.
        info=info/var+np.eye(len(info))*.25+2.*D
        cov=2.5*lift@np.linalg.solve(info,np.eye(len(info)))@lift.T
        vr=float(np.sqrt(np.average(res[val]**2,weights=wt[val])))
        train=float(np.sqrt(np.average(res[tr]**2,weights=w)))
        gap=float(np.mean(np.linalg.norm(map_local(par[1],np.zeros((1,2)))-map_local(par[0],np.zeros((1,2))),axis=1)))
        cost=vr+.08*train+.002*min(6.,gap)+.0015*abs(offset)
        return PatchState(par,cov,train,vr,cost,family,offset,(len(tr),len(val)),order,co,gap,res+self.data,ne)

    def count(self):
        return dict(pixel_evaluations=self.calls*len(self.xy),aperture_samples=self.rays,operator_calls=self.calls)
