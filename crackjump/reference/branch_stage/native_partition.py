"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from branch_observation import robust
from joint_motion import Curve
from joint_solver import solve_light
from material_chart import native_block, optical_design

@dataclass
class CameraBlock:
    block: object
    eta: np.ndarray
    source_y: np.ndarray
    tolerance: float
    targets: int

def raster_support(obs,base,proposal,m,mask,count,pitch):
    h,w=obs.reference.shape
    rows=np.arange(4,h-4,2)
    y=np.arange(h,dtype=float)
    all_x=[]
    for f in (base,proposal):
        for P,k in zip(f.edges(y),(-1,1)):
            a=m.map(P,k)
            order=np.argsort(a[:,1])
            all_x.append(np.interp(rows,a[order,1],a[order,0]))
    lo=np.min(all_x,axis=0)-5.5/pitch
    hi=np.max(all_x,axis=0)+5.5/pitch
    x=np.arange(w)
    region=(x>=lo[:,None])&(x<=hi[:,None])&(x>=3)&(x<w-3)&mask[rows]
    j,i=np.nonzero(region)
    Q=np.c_[i,rows[j]].astype(float)
    if len(Q)>count:
        Q=Q[np.linspace(0,len(Q)-1,count).round().astype(int)]
    return Q

def assemble(obs,models,camera,guide,maximum):
    g=models[0].geometry
    atlas=gaussian_filter(obs.reference,.22)
    zero=np.array([0.])
    noise=max(.035,2.9*camera.noise+.007*np.mean(camera.native_sigma))
    banks=[]
    for m,img in zip(models,obs.targets):
        Q=raster_support(obs,g,guide,m,obs.train_mask,maximum,camera.pitch)
        if not len(Q):
            continue
        b,_=native_block(img,Q,atlas,g,m,zero,camera,.30)
        coef,_=solve_light(optical_design(b,zero,zero),b.target,noise)
        y=np.sum(np.where(b.visible,b.x[:,:,1],0.),axis=0)/b.visible.sum(axis=0).clip(1)
        y=np.where(b.visible.any(axis=0),y,Q[:,1])
        banks.append(CameraBlock(b,coef,y,noise,len(Q)))
    return banks

def every_center(q,dx,dw):
    b=q.block
    d=np.array([1.,-1.])[:,None,None]*dx[None,None,:]-.5*dw[None,None,:]
    z=(b.prior_distance[:,:,None]+d)/b.sigma[:,:,None]
    m=ndtr(z)*b.visible[:,:,None]
    d=np.exp(-.5*z*z)*.3989422804014327*b.visible[:,:,None]
    s=m.sum(axis=0)
    frac=np.minimum(1.,s)
    ta=(m*b.radiance[:,:,None]+d*np.clip(b.gradient,-.16,.16)[:,:,None]).sum(axis=0)
    rad=ta/np.maximum(1.,s)
    eta=q.eta
    r=eta[0]*rad+(eta[1]-eta[2])*frac+eta[2]-b.target[:,None]
    return robust(r/q.tolerance)+.32*np.maximum(0.,s-1.)

def partition(obs,models,camera,guide,with_material=False,maximum=770,blocks=None):
    g=models[0].geometry
    h=obs.reference.shape[0]
    y=np.r_[0.,np.arange(5.,h-4.,max(5,int(h/29))),h-1.]
    c,_,gap,_=g.sample(y)
    target=guide.sample(y)[0]-c if with_material else np.zeros(len(y))
    pitch=camera.pitch
    native=assemble(obs,models,camera,guide,maximum) if blocks is None else blocks
    d=np.arange(-17,18)*(.19/pitch)
    widths=np.array([0.,-.45,.45])/pitch if g.gap>.22/pitch else np.array([0.])
    D,V=np.meshgrid(d,widths,indexing='ij')
    accum=np.zeros((len(y),D.size))
    weight=np.zeros(len(y))
    photo_counts=[]
    for blk in native:
        a=every_center(blk,D.ravel(),V.ravel())
        W=np.exp(-.5*((y[:,None]-blk.source_y[None,:])/4.2)**2)
        W[np.abs(y[:,None]-blk.source_y[None,:])>11.]=0.
        accum+=W@a
        weight+=W.sum(axis=1)
        photo_counts.append(blk.targets)
    if not native:
        return g,dict(native_fixed_queries=[],selected_offset_rms=0.,supported_rows=0,
                      search_centers=len(d),width_arms=len(widths))
    src=accum/weight[:,None].clip(1.)
    penalty=.034*(D.ravel()[None,:]*pitch)**2
    penalty=penalty+.10*((D.ravel()[None,:]-target[:,None])*pitch)**2
    penalty=penalty+.085*abs(V.ravel()[None,:])*pitch
    invalid=gap[:,None]+V.ravel()[None,:]<-.015
    E=(src-src.min(axis=1,keepdims=True))*np.minimum(1.,weight[:,None]/7.)+penalty
    E[invalid]=np.inf
    shape=(len(y),len(d),len(widths))
    widths_index=E.reshape(shape).argmin(axis=2)
    E=E.reshape(shape).min(axis=2)
    prev=E[0].copy()
    links=[]
    I=np.arange(len(d))
    rough=.34*pitch**2*(d[:,None]-d[None,:])**2
    for row in E[1:]:
        z=rough+prev[None,:]
        q=np.argmin(z,axis=1)
        prev=row+z[I,q]
        links.append(q)
    p=[int(np.argmin(prev))]
    for q in links[::-1]:
        p.append(int(q[p[-1]]))
    p=np.asarray(p[::-1])
    dw=widths[widths_index[np.arange(len(y)),p]]
    v=d[p].copy()
    for i,j in enumerate(p):
        if 0<j<len(d)-1 and np.isfinite(E[i,j-1:j+2]).all():
            a,b,z=E[i,j-1:j+2]
            if a-2*b+z>1.e-8:
                v[i]+=(d[1]-d[0])*np.clip(.5*(a-z)/(a-2*b+z),-.45,.45)
    v=gaussian_filter(v,.60)
    width=np.maximum(0.,gap+gaussian_filter(dw,.72))
    C=Curve(tuple(y),tuple(c+v),tuple(width),'native_material_competition')
    notes=dict(native_fixed_queries=photo_counts,continuous_roots_per_pixel=2,
               radiometric_gain_offset_background=[v.eta.tolist() for v in native],
               training_residual_tolerance=[v.tolerance for v in native],
               selected_offset_rms=float(np.sqrt(np.mean((v*pitch)**2))),
               supported_rows=int(np.sum(weight>=7.)),search_centers=len(d),width_arms=len(widths),
               fixed_pixel_fit='same two inverse extensions and fixed pixel support',
               trace_initialized=with_material)
    return C,notes
