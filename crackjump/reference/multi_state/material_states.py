"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from itertools import combinations
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from forward_dic import sample
from graph_tracks import direction_image, transfer, u8
from lip_scale import Jet, axes, gradient_at

MODES=('independent','incremental','key_state','equal_direct','common_identity')

DEPTHS=np.array([.45,.86,1.48,2.65,4.45,7.2])

OFFSETS=np.array([(x,y) for x in (0.,.65,1.55,2.9) for y in (-4.,-2.55,-1.25,0.,1.25,2.55,4.)])

@dataclass
class Atlas:
    points: np.ndarray
    side: np.ndarray
    destinations: np.ndarray
    labels: dict
    support: dict
    jets: dict
    budget: dict

def sites(curve,shape):
    y=np.linspace(9,shape[0]-10,23)
    n,t=axes(curve,y)
    l,r=curve.edges(y)
    k=len(DEPTHS)
    side=np.repeat([-1,1],len(y)*k)
    radial=np.repeat(np.tile(n,(2,1)),k,axis=0)*side[:,None]
    tangent=np.repeat(np.tile(t,(2,1)),k,axis=0)
    d=np.tile(DEPTHS,2*len(y))
    p=np.repeat(np.r_[l,r],k,axis=0)+d[:,None]*radial
    return p,side,np.repeat(np.tile(y,2),k),radial,tangent,d

def standard(a,w):
    denom=w.sum(axis=-1,keepdims=True).clip(1.e-8)
    z=a-(a*w).sum(axis=-1,keepdims=True)/denom
    sd=np.sqrt((z*z*w).sum(axis=-1,keepdims=True)/denom)
    return z/sd.clip(.016),sd[...,0]

def difference(a,b,w):
    e=abs(a-b)
    return (w*np.minimum(e*e,1.5*e)).sum(axis=-1)/w.sum(axis=-1).clip(1.e-8)

def geometry_paths(graph,chain,origin,end,base):
    if origin==end:
        return chain.copy()
    if origin<end:
        for i in range(origin,end):
            chain,_=transfer(graph.temporal[i],chain)
    else:
        for i in range(origin-1,end-1,-1):
            root=base[i]+chain-base[i+1]
            for _ in range(3):
                root+=np.clip(chain-transfer(graph.temporal[i],root)[0],-6.,6.)
            chain=root
    step=chain-base[end]
    return base[end]+step*np.minimum(1.,8./np.linalg.norm(step,axis=1).clip(.001))[:,None]

def candidate_patches(img,seed,patch_delta,ref,wref,mask):
    target=seed[:,:,None,:]+patch_delta[:,None]
    shp=target.shape[:-1]
    lim=np.array(img.shape[::-1])
    def support(q):
        return (((q>=1.)&(q<lim-2.)).all(axis=-1)&
                (sample(mask,q.reshape(-1,2)).reshape(shp)>.91))
    w=wref[:,None]*support(target)
    a,j=sample(img,target.reshape(-1,2),gradient=True)
    a,j=a.reshape(shp),j.reshape(*shp,2)
    aa,s=standard(a,w)
    bb,s0=standard(ref[:,None],w)
    e=aa-bb
    v=w*np.minimum(1.,.7/abs(e).clip(.0001))
    jac=j/s[:,:,None,None].clip(.016)
    jac-=(v[...,None]*jac).sum(axis=2,keepdims=True)/v.sum(axis=2,keepdims=True)[...,None].clip(.0001)
    D=jac-aa[...,None]*((v*aa)[...,None]*jac).sum(axis=2,keepdims=True)/(
        (v*aa*aa).sum(axis=2,keepdims=True)[...,None].clip(.0001))
    H=np.einsum('nkpi,nkp,nkpj->nkij',D,v,D)
    b=-np.einsum('nkpi,nkp,nkp->nki',D,v,e)
    d=np.linalg.solve(H+.80*np.eye(2),b[...,None])[...,0]
    d*=np.minimum(1.,.62/np.linalg.norm(d,axis=-1).clip(.001))[...,None]
    proposed=target+d[:,:,None]
    good=w*support(proposed)
    update=sample(img,proposed.reshape(-1,2)).reshape(shp)
    cur,s1=standard(update,good)
    refit,s2=standard(ref[:,None],good)
    old=difference(aa,bb,w)
    new=difference(cur,refit,good)+.027*np.sum(d*d,axis=-1)
    improve=(new<old)&(good.sum(axis=-1)>=.90*w.sum(axis=-1))
    raw=np.where(improve,new,old)
    w=np.where(improve[...,None],good,w)
    sd=np.where(improve,np.minimum(s1,s2),np.minimum(s,s0))
    c=np.where((w.sum(axis=-1)>5.7)&(sd>.010),raw+.085*np.maximum(0.,.028-sd)/.028,3.)
    return seed+d*improve[...,None],np.where(improve[...,None],cur,aa),w,c,H,sd,4*int(np.prod(shp))

def choose(cost,indices,cut=.62):
    idx=np.take(np.asarray(indices),cost[...,indices].argmin(axis=-1))
    best=np.take_along_axis(cost,idx[...,None],axis=-1)[...,0]
    return np.where(best<cut,idx,cost.shape[-1])

def joint_labels(cost,descriptor,w,contrast,drift):
    """Discrete bounded consistency on all co-visible frames, including null."""
    t,n,k=cost.shape
    affinity={}
    for i,j in combinations(range(t),2):
        common=np.minimum(w[i,:,:,None],w[j,:,None,:])
        d=difference(descriptor[i,:,:,None],descriptor[j,:,None,:],common)
        q=np.sqrt(np.minimum(1.,contrast[i,:,:,None]/.040)*np.minimum(1.,contrast[j,:,None,:]/.040))
        pp=np.where(common.sum(axis=-1)>5.4,q*np.minimum(d,.85),.46)
        pp=np.pad(pp,((0,0),(0,1),(0,1)),constant_values=.54)
        pp[:,-1,-1]=.06
        affinity[i,j]=pp
    unary=cost+.051*np.minimum(drift,5.)
    null=np.full((t,n,1),.62)
    loss=np.concatenate((unary,null),axis=-1)
    starts=[choose(unary,g) for g in (list(range(k)),[0,1],[2,3],[1,4,5])]
    anchor=np.arange(n)
    best=np.full(n,np.inf)
    assignment=starts[0].copy()
    strength=.80/max(1,t-1)
    for start in starts:
        z=start.copy()
        for sweep in range(4):
            for i in range(t)[::1 if sweep%2==0 else -1]:
                c=loss[i].copy()
                for j in range(t):
                    if i!=j:
                        a=affinity[i,j] if i<j else affinity[j,i].transpose(0,2,1)
                        c+=strength*a[anchor,:,z[j]]
                z[i]=c.argmin(axis=-1)
        E=np.take_along_axis(loss,z[...,None],axis=-1)[...,0].sum(axis=0)
        for (i,j),a in affinity.items():
            E+=strength*a[anchor,z[i],z[j]]
        better=E<best
        assignment[:,better]=z[:,better]
        best[better]=E[better]
    return assignment

def atlas(obs,graph,curve,models):
    start=monotonic()
    p,side,y,n,t,depth=sites(curve,obs.reference.shape)
    rays=p[:,None]+OFFSETS[None,:,0,None]*n[:,None]+OFFSETS[None,:,1,None]*t[:,None]
    center,_,width,_=curve.sample(rays[:,:,1])
    wref=np.clip((side[:,None]*(rays[:,:,0]-center)-.5*width-.16)/.78,0,1)
    wref*=np.exp(-.5*(OFFSETS[:,0]/2.5)**2-.5*(OFFSETS[:,1]/4.1)**2)
    mask=obs.train_mask.astype(float)
    wref*=sample(mask,rays.reshape(-1,2)).reshape(rays.shape[:2])>.91
    ref=gaussian_filter(obs.reference,.35)
    images=[gaussian_filter(im,.35) for im in obs.targets]
    a=sample(ref,rays.reshape(-1,2)).reshape(wref.shape)
    base=np.array([m.map(p,side) for m in models])
    D=[np.einsum('nij,npj->npi',np.eye(2)+gradient_at(m,p,side),rays-p[:,None]) for m in models]
    direct=[]
    key_cost=[]
    for i,im in enumerate(images):
        coarse=transfer(graph.flow[i],p)[0]
        coarse=np.where((np.linalg.norm(coarse-base[i],axis=1)<7.)[:,None],coarse,base[i])
        q=direction_image(u8(ref),u8(im),p,coarse)
        direct.append(q)
        ab=sample(im,(q[:,None]+D[i]).reshape(-1,2)).reshape(a.shape)
        b,rad=standard(ab,wref)
        key_cost.append(difference(standard(a,wref)[0],b,wref)+.022/rad.clip(.02))
    key=np.argmin(key_cost,axis=0)
    films=[]
    advance=direct[0].copy()
    for i,im in enumerate(images):
        if i:
            nxt=geometry_paths(graph,advance,i-1,i,base)
            advance=direction_image(u8(images[i-1]),u8(im),advance,nxt)
        transport=direct[i].copy()
        for j,source in enumerate(direct):
            v=geometry_paths(graph,source,j,i,base)
            transport[key==j]=v[key==j]
        seeds=np.stack((base[i],direct[i],advance,transport,
                        base[i]+.72*t,base[i]-.72*t,base[i]+.61*n,base[i]-.61*n),axis=1)
        films.append(candidate_patches(im,seeds,D[i],a,wref,mask))
    x,descriptor,weights,cost,H,contrast,rays_count=map(np.asarray,zip(*films))
    drift=np.linalg.norm(x-base[:,:,None],axis=-1)
    rank=cost+.051*np.minimum(drift,5.)
    labels={key:choose(rank,i) for key,i in zip(MODES[:-1],([0,1],[2],[3],list(range(x.shape[2]))))}
    labels['common_identity']=joint_labels(cost,descriptor,weights,contrast,drift)
    parts={}; selected={}
    frame=np.stack([n,t],axis=1)
    ids=np.arange(len(p))
    null=x.shape[2]
    for mode,z in labels.items():
        js=[]; ss=[]
        for i,v in enumerate(z):
            k=np.minimum(v,null-1)
            cov=weights[i,ids,k].sum(axis=-1)
            residual=cost[i,ids,k]
            pred=np.exp(-residual/.48)*np.minimum(1.,cov/15.)*np.where(depth<2.,.60,.46)
            keep=(v<null)&(cov>5.7)&(pred>.07)
            items=[]
            for j in np.flatnonzero(keep):
                amp=np.zeros((3,2)); amp[0]=x[i,j,k[j]]-p[j]
                M=np.zeros((6,6)); G=H[i,j,k[j]]; M[:2,:2]=.92*G/max(.8,np.trace(G))
                items.append(Jet(p[j],frame[j],int(side[j]),5.,amp,M,float(pred[j]),float(residual[j]),float(y[j])))
            js.append(items); ss.append(keep)
        parts[mode]=js; selected[mode]=np.asarray(ss)
    return Atlas(p,side,x,labels,selected,parts,
                 dict(native_resampled_queries=int(rays_count.sum())+(len(models)+2)*a.size,
                      native_frames=len(models)+1,sites=len(p),candidate_labels=null,
                      lk_links=2*len(models)-1,seconds=monotonic()-start))
