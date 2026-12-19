"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from graph_tracks import transfer
from forward_dic import Tracks, sample

@dataclass
class GraphResult:
    labels: np.ndarray
    target: np.ndarray
    gradient: np.ndarray
    quality: np.ndarray
    counts: dict

def local_transport(points,candidates,raw,affine,curve,station,step):
    """Predict material transport at a node using its neighbors only."""
    near=cKDTree(points).query(points,k=min(17,len(points)))[1][:,1:]
    p=points[near]
    v=candidates[near]-p@affine[:,:2].T-affine[:,2]
    d=p-points[:,None,:]
    c,_,gap,_=curve.sample(points[:,1])
    phi=points[:,0]-c
    left=phi<0
    active=station.at(points[:,1])[0]
    cross=(left[near]!=left[:,None])
    vis=(abs(phi[near])>=np.maximum(0.,gap[near]*.5-.04))
    w=np.exp(-.5*np.sum(d*d,axis=-1)/(1.30*step)**2)
    w*=raw[near]*vis*(1.-.96*cross*np.maximum(active[:,None],active[near]))
    H=np.zeros((len(p),2,2))
    coeff=H.copy()
    for _ in range(2):
        s=np.maximum(1e-8,w.sum(axis=1))
        cp=np.einsum('nk,nki->ni',w,p)/s[:,None]
        cv=np.einsum('nk,nki->ni',w,v)/s[:,None]
        dx=p-cp[:,None,:]
        u=v-cv[:,None,:]
        H=np.einsum('nk,nki,nkj->nij',w,dx,dx)
        rhs=np.einsum('nk,nki,nkj->nij',w,dx,u)
        coeff=np.linalg.solve(H+(.51*step**2)*np.eye(2)[None],rhs)
        e=u-np.einsum('nki,nij->nkj',dx,coeff)
        w*=np.minimum(1.,.62/(np.linalg.norm(e,axis=-1)+1e-8))
    local=np.swapaxes(np.clip(coeff,-.26,.26),1,2)
    support=np.clip(np.linalg.eigvalsh(H)[:,0]/(2.2*step**2),0.,1.)
    return affine[:,:2][None]+local,support

def raw_patch(ref,image,p,Z,F,curve):
    side_axis=np.arange(-4.,5.,2.)
    d1,d2=np.meshgrid(side_axis,side_axis)
    offsets=np.c_[d1.ravel(),d2.ravel()]
    x=p[:,None,:]+offsets
    phi=x[:,:,0]-curve.sample(x[:,:,1].ravel())[0].reshape(x.shape[:2])
    ci,_,g,_=curve.sample(p[:,1])
    sgn=np.where(p[:,0]>=ci,1.,-1.)
    purity=np.clip((sgn[:,None]*phi-g[:,None]*.5-.20)/1.25,0.,1.)
    away=abs(p[:,0]-ci)>8.
    weight=np.where(away[:,None],1.,purity)*np.exp(-np.sum(offsets*offsets,axis=1)/(2*3.3**2))
    A=sample(ref,x.reshape(-1,2)).reshape(x.shape[:2])
    dx=np.einsum('nij,kj->nki',F,offsets)
    coords=Z[:,:,None,:]+dx[:,None,:,:]
    B=sample(image,coords.reshape(-1,2)).reshape(coords.shape[:-1])
    norm=np.maximum(.01,weight.sum(axis=-1))
    a=A-(A*weight).sum(axis=-1,keepdims=True)/norm[:,None]
    b=B-(B*weight[:,None,:]).sum(axis=-1,keepdims=True)/norm[:,None,None]
    num=np.einsum('nk,nk,nmk->nm',weight,a,b)
    den=np.sqrt((np.sum(weight*a*a,axis=-1,keepdims=True)+.0005)*(
                              np.sum(weight[:,None,:]*b*b,axis=-1)+.0005))
    return 1.-np.clip(num/den,-1.,1.),offsets,weight,A

def refine_centers(im,centers,F,off,weight,A):
    """One same-support subpixel update for the chosen identity only."""
    dx=np.einsum('nij,kj->nki',F,off)
    Q=centers[:,None,:]+dx
    shape=Q.shape[:-1]
    bs,j=sample(im,Q.reshape(-1,2),gradient=True)
    B=bs.reshape(shape)
    D=j.reshape(*shape,2)
    S=np.maximum(weight.sum(axis=-1,keepdims=True),1e-8)
    bm=np.sum(weight*B,axis=1,keepdims=True)/S
    am=np.sum(weight*A,axis=1,keepdims=True)/S
    z=B-bm
    x=A-am
    var=np.sum(weight*z*z,axis=1,keepdims=True)+.0008
    gain=np.clip(np.sum(weight*z*x,axis=1,keepdims=True)/var,.55,1.7)
    E=gain*z-x
    D-=np.sum(D*weight[:,:,None],axis=1,keepdims=True)/S[:,:,None]
    D*=gain[:,:,None]
    Qm=np.einsum('nki,nkj,nk->nij',D,D,weight)
    right=np.einsum('nki,nk,nk->ni',D,weight,E)
    step=np.linalg.solve(Qm+.017*np.eye(2),-right[:,:,None])[:,:,0]
    step*=np.minimum(1.,.38/np.maximum(1e-8,np.linalg.norm(step,axis=1)))[:,None]
    cand=centers+step
    sample_new=sample(im,(cand[:,None,:]+dx).reshape(-1,2)).reshape(shape)
    v=sample_new-np.sum(weight*sample_new,axis=1,keepdims=True)/S
    ga=np.clip(np.sum(weight*v*x,axis=1,keepdims=True)/(np.sum(weight*v*v,axis=1,keepdims=True)+.0008),.55,1.7)
    old=np.sum(weight*E*E,axis=1)
    new=np.sum(weight*(v*ga-x)**2,axis=1)
    h,w=im.shape
    safe=((cand>2.)&(cand<[w-3.,h-3.])).all(axis=1)
    ok=safe&(S[:,0]>5.)&(new<.996*old)
    return np.where(ok[:,None],cand,centers),int(ok.sum())

def material_graph(g,reference,frames,curve,intervals,local=True,steps=4):
    tick=monotonic()
    T,N,K=g.cost.shape
    p=g.points
    ids=np.arange(N)
    z=g.labels.copy()
    selected=g.bank[np.arange(T)[:,None],ids[None],z]
    F,fac,patch=[],[],[]
    samples=0
    ref=gaussian_filter(reference,.58)
    images=[gaussian_filter(i,.58) for i in frames]
    for t,img in enumerate(images):
        q=np.exp(-g.cost[t,ids,z[t]]/.45)*(z[t]<K-1)
        f,support=local_transport(p,selected[t],q,g.affine[t],curve,intervals[t],g.lattice[2])
        if not local:
            f=np.broadcast_to(g.affine[t][:,:2],f.shape).copy()
        cost,d,w,A=raw_patch(ref,img,p,g.bank[t],f,curve)
        optical=.59*(cost-np.min(cost[:,:-1],axis=1,keepdims=True))
        unary=.72*g.cost[t]+optical
        # Preserve the original missing-state model and refuse out-of-bounds candidates.
        unary[:,-1]=.61
        feasible=(g.bank[t]>=5).all(axis=-1)&(g.bank[t]<=np.array(img.shape[::-1])-6).all(axis=-1)
        unary[:,:-1]=np.where(feasible[:,:-1],unary[:,:-1],2.3)
        F.append(f)
        fac.append(support)
        patch.append((unary,d,w,A))
        samples+=A.size*(K+1)
    arcs=np.r_[g.pairs,g.pairs[:,::-1]]
    source,target=arcs.T
    delta=p[target]-p[source]
    xx,yy,spacing=g.lattice
    color=(np.indices((len(yy),len(xx))).sum(axis=0).ravel())%2
    v=p[:,0]-curve.sample(p[:,1])[0]
    cross=(v[source]>=0)!=(v[target]>=0)
    y=.5*(p[source,1]+p[target,1])
    temporal=[transfer(g.temporal[t],g.bank[t].reshape(-1,2))[0].reshape(N,K,2)
              for t in range(T-1)]
    expected=[np.einsum('nki,ni->nk',.5*(f[source]+f[target]),delta) for f in F]
    weight=[]
    for t,interval in enumerate(intervals):
        a=interval.at(y)[0]
        weight.append(.105*(.57+.43*np.minimum(fac[t][source],fac[t][target]))*(1.-.985*cross*a))
    for _ in range(steps):
        for parity in (0,1):
            for t,(base,*_) in enumerate(patch):
                U=base.copy()
                Q=g.bank[t,target,z[t,target]]
                residual=Q[:,None,:]-g.bank[t,source]-expected[t][:,None,:]
                C=np.minimum(np.linalg.norm(residual,axis=-1)/max(.85,.17*spacing),2.75)*weight[t][:,None]
                C[z[t,target]==K-1]=0.
                C[:,-1]=.07*weight[t]
                np.add.at(U,source,C)
                if t:
                    ref_t=temporal[t-1][ids,z[t-1]]
                    e=np.linalg.norm(g.bank[t]-ref_t[:,None],axis=-1)
                    v=.047*np.minimum(e/max(1.,spacing*.14),2.7)
                    v[z[t-1]==K-1]=0.
                    v[:,-1]=.013
                    U+=v
                if t<T-1:
                    nxt=g.bank[t+1,ids,z[t+1]]
                    e=np.linalg.norm(temporal[t]-nxt[:,None],axis=-1)
                    v=.047*np.minimum(e/max(1.,spacing*.14),2.7)
                    v[z[t+1]==K-1]=0.
                    v[:,-1]=.013
                    U+=v
                idx=(color+t)%2==parity
                z[t,idx]=np.argmin(U[idx],axis=1)
    picked=[]
    prob=[]
    updates=0
    for t,(base,d,w,A) in enumerate(patch):
        base_p=g.bank[t,ids,z[t]]
        dest,num=refine_centers(images[t],base_p,F[t],d,w,A)
        q=np.minimum(1.,np.exp(-g.cost[t,ids,z[t]]/.54))*(z[t]<K-1)
        picked.append(dest)
        prob.append(q)
        updates+=num
        samples+=2*A.size
    return GraphResult(z,np.array(picked),np.array(F),np.array(prob),
                       dict(seconds=monotonic()-tick,fixed_material_slots=T*N,identity_candidates=T*N*(K-1),
                            native_pixel_samples=samples,subpixel_updates=updates,graph_sweeps=steps))

def graph_tracks_at(g,result,mask,curve):
    out=[]
    x=g.points
    c,_,gap,_=curve.sample(x[:,1])
    for dest,w in zip(result.target,result.quality):
        support=(w>0)&(sample(mask,x)>.94)&(sample(mask,dest)>.94)&(abs(x[:,0]-c)>=gap*.5+.25)
        out.append(Tracks(x[support],dest[support],w[support]))
    return out
