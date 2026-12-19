"""Robust least squares and spline derivatives for the compact DIC model."""
import numpy as np
from scipy.optimize import least_squares
from time import perf_counter
from .model import JointModel
class StableJoint(JointModel):
    def _sample(self, texture, x,y):
        # The original code uses a sampled central-difference gradient. Evaluate
        # the derivative of the actual bilinear interpolation instead.
        if texture is not self.gx and texture is not self.gy:
            return super()._sample(texture,x,y)
        H,W=self.texture.shape
        xx=np.clip(x,0,W-1-1e-10); yy=np.clip(y,0,H-1-1e-10)
        i=xx.astype(int);j=yy.astype(int);a=xx-i;b=yy-j
        A=self.texture[j,i]; B=self.texture[j,i+1]; C=self.texture[j+1,i];D=self.texture[j+1,i+1]
        if texture is self.gx:return ((1-b)*(B-A)+b*(D-C))*((x>=0)&(x<W-1))
        return ((1-a)*(C-A)+a*(D-B))*((y>=0)&(y<H-1))
    def optimize(self,p,obs,width_mode='hard',z=None,active='all',nfev=None,robust_iters=2):
        z=self.z if z is None else np.asarray(z)
        ids=np.arange(len(p));
        if active=='q4':ids=np.r_[np.arange(48),np.arange(71,len(p))]
        if active=='motion':ids=np.r_[np.arange(68),np.arange(71,len(p))]
        lo,hi=self._bounds(); prior=p.copy();t0=perf_counter();run=[]
        scales=np.ones(len(p));scales[:68]=.5;scales[68:71]=[2.,.08,3.];scales[71::2]=.1;scales[72::2]=.04
        for irls in range(robust_iters):
            weights=self.robust(p,obs,width_mode,z) if irls else np.ones(len(obs))
            def pack(x):
                q=prior.copy();q[ids]=x;return q
            def fun(x):return self.residual(pack(x),obs,width_mode,z,weights)
            def jac(x):return self.jac(pack(x),obs,width_mode,z,weights)[:,ids]
            ans=least_squares(fun,p[ids],jac=jac,bounds=(lo[ids],hi[ids]),x_scale=scales[ids],max_nfev=nfev or self.cfg.max_nfev_joint,method='trf',xtol=2e-5,ftol=2e-5,gtol=2e-5)
            p=pack(ans.x);prior=p.copy();run.append(dict(status=int(ans.status),nfev=int(ans.nfev),njev=int(ans.njev),success=bool(ans.success),optimality=float(ans.optimality)))
        return p,dict(wall_s=perf_counter()-t0,trace=run,rmse=float(np.sqrt(np.mean((self.predict(p,width_mode,z)-obs)**2))))

def robust_cost(m,p,obs,w,z):
    r=m.predict(p,w,z)-obs;s=m.cfg.robust_scale
    # All candidates use same robust image criterion + same continuous priors.
    v=m.residual(p,obs,w,z)[len(obs):]
    return float(np.sum(s*s*np.log1p((r/s)**2))+np.sum(v*v)+.002*np.count_nonzero(z))

class SplineJoint(StableJoint):
    """C1 cubic interpolation with its actual derivative, rather than a nonsmooth
    bilinear-cell Jacobian; scales and iteration rights identical to StableJoint."""
    def __init__(self,reference,cfg):
        super().__init__(reference,cfg)
        from scipy.interpolate import RectBivariateSpline
        h,w=self.texture.shape
        self.spline=RectBivariateSpline(np.arange(h),np.arange(w),self.texture,kx=3,ky=3,s=0)
    def _sample(self,texture,x,y):
        if texture is not self.texture and texture is not self.gx and texture is not self.gy:
            return super()._sample(texture,x,y)
        h,w=self.texture.shape;xx=np.clip(x,0,w-1);yy=np.clip(y,0,h-1)
        if texture is self.gx:return self.spline.ev(yy,xx,dx=0,dy=1)*((x>=0)&(x<=w-1))
        if texture is self.gy:return self.spline.ev(yy,xx,dx=1,dy=0)*((y>=0)&(y<=h-1))
        return self.spline.ev(yy,xx)
