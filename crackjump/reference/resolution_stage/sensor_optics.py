"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from functools import lru_cache
from time import monotonic
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.special import ndtr
from forward_dic import latent_texture, radiometry, signed_support

@dataclass(frozen=True)
class Camera:
    pitch: float=1.0
    sigma_x: float=.71
    sigma_y: float=.66
    noise: float=.010

    @property
    def native_sigma(self):
        if self.pitch<=0 or min(self.sigma_x,self.sigma_y)<=0:
            raise ValueError('Specify positive physical pixel pitch and PSF widths.')
        return self.sigma_y/self.pitch,self.sigma_x/self.pitch

@dataclass
class Map:
    matrix: sparse.csr_matrix
    material: np.ndarray
    mist: float
    rays: int

@lru_cache(maxsize=10)
def legendre(order):
    return leggauss(order)

def interval_nodes(cuts,order,sigma):
    q,w=legendre(order)
    L,R=cuts[...,:-1,None],cuts[...,1:,None]
    x=.5*(L+R)+.5*(R-L)*q
    mass=.5*(R-L)*w*(ndtr((x+.5)/sigma)-ndtr((x-.5)/sigma))
    shape=x.shape[:-2]
    return x.reshape(*shape,-1),mass.reshape(*shape,-1)

def target_curves(curve,model,shape):
    y=np.linspace(-2.,shape[0]+1.,max(96,shape[0]//2))
    a,b=curve.edges(y)
    sides=(-1,1)
    if model is None:
        return [(v[:,1],v[:,0]) for v in (a,b)] if curve.gap>.006 else []
    features=[]
    if model.width==0 or curve.gap>.006:
        features.extend(model.map(v,k) for v,k in zip((a,b),sides))
    if 0.<model.continuous_width<1.5:
        c=.5*(a+b)
        for d in (-2.,0.,2.):
            features.append(model.map(c+[d*model.continuous_width,0.]))
    contours=[]
    for v in features:
        q=np.argsort(v[:,1])
        contours.append((v[q,1],v[q,0]))
    return contours

def rays_for(p,shape,curve,model,camera,order):
    sy,sx=camera.native_sigma
    limits_x=.5+3.7*sx
    limits_y=.5+3.7*sy
    hy,wy=interval_nodes(limits_y*np.array([-1.,-.32,.32,1.]),order,sy)
    Y=p[:,1,None]+hy
    base=np.broadcast_to(limits_x*np.array([-1.,-.32,.32,1.]),(*Y.shape,4))
    cuts=[base]
    for y,x in target_curves(curve,model,shape):
        root=np.clip(np.interp(Y,y,x)-p[:,0,None],-limits_x,limits_x)
        cuts.append(root[...,None])
    X,wx=interval_nodes(np.sort(np.concatenate(cuts,axis=-1),axis=-1),order,sx)
    X+=p[:,0,None,None]
    weights=wx*wy[None,:,None]
    weights/=weights.sum(axis=(1,2),keepdims=True).clip(1.e-12)
    yy=np.broadcast_to(Y[...,None],X.shape)
    mask=weights>1.e-9
    idx=np.broadcast_to(np.arange(len(p))[:,None,None],X.shape)
    return np.c_[X[mask],yy[mask]],weights[mask],idx[mask]

def reference_points(p,curve,model,shape):
    if model is None:
        center,_,gap,_=curve.sample(p[:,1])
        return p,abs(p[:,0]-center)>=.5*gap-1.e-8,np.zeros(len(p),bool)
    if model.width==0 or model.geometry.gap>.006:
        l,ok_l,_=model.inverse(p,-1 if model.width==0 else None)
        r,ok_r,_=model.inverse(p,1 if model.width==0 else None)
        vs=(signed_support(model,l,-1)[0]>=0)&ok_l
        ws=(signed_support(model,r,1)[0]>=0)&ok_r
        out=np.where(vs[:,None],l,r)
        return out,vs^ws,vs&ws
    x,ok,_=model.inverse(p)
    return x,ok,~ok

def matrix(p,shape,curve,model,camera,order=2):
    point,w,ids=rays_for(p,shape,curve,model,camera,order)
    x,good,fail=reference_points(point,curve,model,shape)
    h,n=shape
    good&=((x>=0.)&(x<np.array([n-1,h-1]))).all(axis=1)
    failure=float(np.sum(w*fail)/max(1,len(p)))
    mat=np.bincount(ids[good],weights=w[good],minlength=len(p))
    x=x[good]; val=w[good]; ii=ids[good]
    q=np.floor(x).astype(int)
    f=x-q
    group=[]; values=[]
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        group.append((q[:,1]+b)*n+q[:,0]+a)
        values.append(val*(f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1]))
    op=sparse.coo_matrix((np.concatenate(values),(np.tile(ii,4),np.concatenate(group))),
                         shape=(len(p),h*n)).tocsr()
    return Map(op,mat,failure,len(w))

def photo(m,L,shift=None):
    d=np.c_[m.matrix@L,m.material,1.-m.material]
    return d if shift is None else d@shift

def latent_fit(reference,curve,models,frames,sites,camera,order=2,joint=True,cached=None):
    """Train radiometry and shared latent material on native training pixels."""
    start=monotonic()
    pictures=[reference,*frames]
    maps=cached if cached is not None else [matrix(p,reference.shape,curve,n,camera,order)
                                           for p,n in zip(sites,[None,*models])]
    def at(im,q):
        return im[q[:,1].astype(int),q[:,0].astype(int)]
    values=[at(im,q) for im,q in zip(pictures,sites)]
    hint=latent_texture(reference,camera.native_sigma,iterations=2).ravel()
    pure=maps[0].material<.36
    bgcolor=float(np.median(values[0][pure])) if pure.any() else .32
    hold=np.array([1.,0.,bgcolor])
    use=range(len(maps)) if joint else range(1)
    active=np.unique(np.concatenate([maps[i].matrix.indices for i in use]))
    L=hint.copy()
    et=[hold.copy()]+[radiometry(photo(m,L),v) for m,v in zip(maps[1:],values[1:])]
    if not len(active):
        return L,et,dict(optical_rays=sum(z.rays for z in maps),active_coefficients=0,seconds=monotonic()-start)
    lookup=np.full(L.size,-1,dtype=int)
    lookup[active]=np.arange(len(active))
    n=reference.shape[1]
    positions=np.c_[active%n,active//n]
    common=curve.sample(positions[:,1])
    ss=positions[:,0]>=common[0]
    rr=[]; cc=[]
    for step in (1,n):
        other=np.minimum(active+step,len(lookup)-1)
        match=(lookup[other]>=0)&(other!=active)
        if step==1:
            match&=(active%n<n-1)
        idx=np.flatnonzero(match)
        jj=lookup[other[idx]]
        legal=(ss[idx]==ss[jj]) if curve.gap>.006 else np.ones(len(idx),bool)
        rr.extend(idx[legal]); cc.extend(jj[legal])
    pairs=np.arange(len(rr))
    S=sparse.coo_matrix((np.r_[np.full(len(rr),.31),np.full(len(rr),-.31)],
                         (np.r_[pairs,pairs],np.r_[rr,cc])),shape=(len(rr),len(active))).tocsr()
    identity=.33*sparse.eye(len(active),format='csr')
    for _ in range(2):
        A=[]; b=[]
        for i in use:
            m=maps[i]
            g,c,z=et[i]
            loss=abs(photo(m,L,et[i])-values[i])
            weight=np.sqrt(np.minimum(1.,.073/loss.clip(1.e-8)))
            if i==0:
                weight*=1.48
            A.append(m.matrix[:,active].multiply((g*weight)[:,None]))
            b.append((values[i]-photo(m,hint,et[i]))*weight)
        A.extend([S,identity])
        b.extend([np.zeros(S.shape[0]),np.zeros(identity.shape[0])])
        step=lsqr(sparse.vstack(A,format='csr'),np.concatenate(b),atol=.00014,btol=.00014,iter_lim=32)[0]
        L[active]=np.clip(hint[active]+step,0.,1.)
        et=[hold.copy()]+[radiometry(photo(m,L),v) for m,v in zip(maps[1:],values[1:])]
    return L,et,dict(optical_rays=sum(z.rays for z in maps),active_coefficients=len(active),
                    seconds=monotonic()-start)

def score(maps,images,sites,L,eta):
    rss=[]; image_sse=[]; total=0
    for a,im,q,e in zip(maps,images,sites,eta):
        z=im[q[:,1].astype(int),q[:,0].astype(int)]-photo(a,L,e)
        n=len(z)
        rss.append(float(np.mean(np.minimum(z*z,.11*abs(z))))+.012*a.mist)
        image_sse.append(float(np.sum(z*z)))
        total+=n
    return dict(robust_mse=float(np.mean(rss)),held_RMSE=float(np.sqrt(sum(image_sse)/max(1,total))),
                held_queries=total,held_rays=sum(a.rays for a in maps),
                optical_invalid=float(np.mean([a.mist for a in maps])))
