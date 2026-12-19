"""Numerical kernel for reference-coordinate discontinuous DIC."""

from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from forward_dic import sample
from model import Curve

SHIFTS=np.array([-1.8,-1.38,-1.06,-.8,-.58,-.36,-.18,0.,.18,.36,.58,.8,1.06,1.38,1.8])

WIDTH=np.array([-.72,-.36,0.,.36,.72])

def trace_lines(model,curve,y_target,nshift,gshift):
    y=np.linspace(2,curve.ordinates[-1]-2,max(90,int(curve.ordinates[-1]*2)))
    c,s,w,_=curve.sample(y)
    f=np.sqrt(1+s*s)
    center=c+nshift[:,None]*f
    gap=np.maximum(0.,w+gshift[:,None]*f)
    out=[]
    for sign in (-1,1):
        z=np.stack([center+.5*sign*gap,np.broadcast_to(y,center.shape)],axis=-1)
        if model is not None:
            z=model.map(z.reshape(-1,2),sign).reshape(z.shape)
        q=[]
        for v in z:
            ix=np.argsort(v[:,1])
            q.append(np.interp(y_target,v[ix,1],v[ix,0]))
        out.append(np.asarray(q))
    return out

def state_score(ref,frame,model,curve,station,mask,offset,gap):
    h,w=ref.shape
    c=curve.sample(station)[0]
    anchor=np.c_[c,station]
    y0=station if model is None else .5*(model.map(anchor,-1)[:,1]+model.map(anchor,1)[:,1])
    y=y0[:,None]+np.arange(-4.,4.1,1.33)
    z=int(np.argmin(abs(offset)+abs(gap)))
    left,right=trace_lines(model,curve,y,offset,gap)
    L,R=left[z,:,:,None],right[z,:,:,None]
    x=.5*(L+R)+np.arange(-6.75,6.76,.75)
    Y=np.broadcast_to(y[:,:,None],x.shape)
    query=np.stack([x,Y],axis=-1).reshape(-1,2)
    a=sample(frame,query).reshape(x.shape)
    valid=(sample(mask,query).reshape(x.shape)>.93)&(x>2)&(x<w-3)&(Y>2)&(Y<h-3)
    depth=np.minimum(abs(x-L),abs(x-R))
    shoulder=(depth>2.)&valid
    B=np.full(len(station),.34)
    before=[]
    for sign in (-1,1):
        if model is None:
            good=shoulder&((x<L) if sign<0 else (x>R))
            avg=(a*good).sum(axis=(1,2))/good.sum(axis=(1,2)).clip(1)
            before.append(np.broadcast_to(np.where(avg>.08,avg,.55)[:,None,None],x.shape))
        else:
            P=query-model.displacement(query,sign)
            for _ in range(4):
                P+=np.clip(query-model.map(P,sign),-2.,2.)
            before.append(sample(ref,P).reshape(x.shape))
    implied=np.where(x<.5*(L+R),before[0],before[1])
    rad=np.ones(len(station)); add=np.zeros(len(station)); noise=np.full(len(station),.033)
    for j,row in enumerate(a):
        v=row[valid[j]&(x[j]>L[j])&(x[j]<R[j])]
        if len(v)>=4 and np.median(R[j]-L[j])>1.15:
            B[j]=np.mean(np.sort(v)[:max(1,2*len(v)//3)])
        good=shoulder[j]&((x[j]<L[j])|(x[j]>R[j]))
        b=implied[j][good]
        obs=row[good]
        if model is not None and len(b)>=10:
            b0=b-b.mean()
            rad[j]=np.clip((b0@(obs-obs.mean())+.022)/(b0@b0+.022),.68,1.46)
            add[j]=obs.mean()-rad[j]*b.mean()
            noise[j]=np.median(abs(rad[j]*b+add[j]-obs))
    a1,a2=[rad[:,None,None]*b+add[:,None,None] for b in before]
    mid=.5*(left+right)
    cross=np.minimum(0.,right-left)
    left,right=np.minimum(left,mid),np.maximum(right,mid)
    P=ndtr((left[:,:,:,None]-x[None])/.79)
    Q=ndtr((x[None]-right[:,:,:,None])/.79)
    residual=abs(P*a1+Q*a2+(1.-P-Q)*B[:,None,None]-a)
    W=np.exp(-.5*(depth/2.36)**2)*valid
    den=W.sum(axis=(1,2)).clip(.001)
    J=(np.minimum(residual*residual,.105*residual)*W).sum(axis=(2,3))/den
    J+=.0006*np.mean(cross*cross,axis=-1)
    contrast=(abs(a1-a2)*W).sum(axis=(1,2))/den
    q=np.clip(contrast/.065+.23*np.maximum(0.,(R-L).mean(axis=(1,2))),0.,1.)
    q*=np.minimum(1.,den/18.)*.051/(.038+noise)
    return J.T,q,int(a.size)

def smooth_path(data,grid,strength):
    penalty=strength*(grid[:,None]-grid[None,:])**2
    prev=[]; score=data[0]
    for row in data[1:]:
        step=score[:,None]+penalty
        prev.append(step.argmin(axis=0))
        score=row+step.min(axis=0)
    idx=[int(score.argmin())]
    for a in reversed(prev):
        idx.append(int(a[idx[-1]]))
    return grid[idx[::-1]]

def moved_curve(curve,y,dx,dw,source):
    t=np.unique(np.r_[curve.ordinates[0],y,curve.ordinates[-1]])
    c,s,g,_=curve.sample(t)
    head=np.sqrt(1.+s*s)
    return Curve(tuple(t),tuple(c+head*np.interp(t,y,dx)),
                 tuple(np.maximum(0.,g+head*np.interp(t,y,dw))),source)

def profiles(reference,frames,models,curve,mask):
    start=monotonic()
    y=np.linspace(7,reference.shape[0]-8,15)
    widths=WIDTH if curve.gap>.55 else np.array([0.])
    offset,gap=map(np.ravel,np.meshgrid(SHIFTS,widths,indexing='ij'))
    native=0
    r=gaussian_filter(reference,.3)
    evidence=[]; support=[]
    pairs=list(zip(frames,models))
    if curve.gap>.7:
        pairs=[(reference,None),*pairs]
    for im,model in pairs:
        c,w,n=state_score(r,gaussian_filter(im,.4),model,curve,y,mask,offset,gap)
        evidence.append(c); support.append(w); native+=n
    E=np.asarray(evidence); W=np.asarray(support)
    z=np.argmin(abs(offset)+abs(gap))
    dif=E-E[:,:,z,None]
    result={}; steps={}
    for name,w in [('all',W),('single',np.eye(len(W))[W.mean(axis=1).argmax()][:,None]*W)]:
        c=(w[:,:,None]*dif).sum(axis=0)/np.maximum(1.,w.sum(axis=0))[:,None]
        c=c.reshape(len(y),len(SHIFTS),len(widths))
        d=smooth_path(c.min(axis=-1)+.00018*SHIFTS**2,SHIFTS,.0035)
        chosen=c[np.arange(len(y)),np.searchsorted(SHIFTS,d)]
        g=smooth_path(chosen+.00036*widths**2,widths,.0030)
        result[name]=moved_curve(curve,y,d,g,'subpixel_reference_'+name)
        steps[name]=dict(center=d.tolist(),opening=g.tolist())
    return result,dict(station=y.tolist(),steps=steps,frame_support=W.tolist(),native_strip_samples=native,
                       ray_mixture_evaluations=native*len(offset),seconds=monotonic()-start)
