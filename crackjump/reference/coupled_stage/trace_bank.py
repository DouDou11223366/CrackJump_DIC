"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from graph_tracks import direction_image, transfer, u8
from forward_dic import sample
from lip_scale import Jet, axes, gradient_at
from material_states import difference, joint_labels, sites, standard

D=np.asarray([(a,b) for a in (-2.5,-1.55,-.72,0.,.72,1.55,2.5)
                       for b in (-3.,-1.65,-.65,.65,1.65,3.)])

SPATIAL=np.exp(-.5*np.sum(np.square(D/[1.85,2.55]),axis=1))

NULL=.65

@dataclass
class Panel:
    points: np.ndarray
    rays: np.ndarray
    offsets: np.ndarray
    static: np.ndarray
    reference: np.ndarray
    images: list
    mask: np.ndarray
    seeds: np.ndarray
    neighbours: np.ndarray
    budget: dict

@dataclass
class Association:
    labels: np.ndarray
    targets: np.ndarray
    candidate: np.ndarray
    weight: np.ndarray
    side: np.ndarray
    information: np.ndarray
    local_loss: np.ndarray
    ambiguity: np.ndarray
    supported: np.ndarray
    objective: float
    budget: dict

def make_panel(obs,graph,curve,seeds,split):
    tick=monotonic()
    full,_,_,_,_,_=sites(curve,obs.reference.shape)
    mask=(obs.train_mask if split=='train' else obs.val_mask).astype(float)
    source=sample(mask,full)>.91
    border=np.r_[obs.reference.shape[::-1]]-3.0
    source&=(full>3.).all(axis=1)&(full<border).all(axis=1)
    p=full[source]
    n,t=axes(curve,p[:,1])
    offsets=D[None,:,0,None]*n[:,None]+D[None,:,1,None]*t[:,None]
    rays=p[:,None]+offsets
    inside=(rays>=1.0).all(axis=-1)&(rays<border).all(axis=-1)
    weight=SPATIAL[None]*inside*(sample(mask,rays.reshape(-1,2)).reshape(rays.shape[:2])>.91)
    ref=gaussian_filter(obs.reference,.31)
    frames=[gaussian_filter(a,.29) for a in obs.targets]
    reference=sample(ref,rays.reshape(-1,2)).reshape(weight.shape)
    native=[]
    if len(p):
        chain=None
        for frame,im in enumerate(frames):
            m=seeds['hard'][frame]
            s=np.sign(p[:,0]-curve.sample(p[:,1])[0])
            left=m.map(p,-1)
            right=m.map(p,1)
            base=np.where((s>=0)[:,None],right,left)
            flow=transfer(graph.flow[frame],p)[0]
            direct=direction_image(u8(ref),u8(im),p,flow)
            if frame:
                chain=transfer(graph.temporal[frame-1],chain)[0]
                incremental=direction_image(u8(frames[frame-1]),u8(im),native[-1][:,3],chain)
            else:
                incremental=direct.copy()
            chain=incremental
            soft=seeds['continuous'][frame].map(p)
            # These are distinct candidate centres in the same reference chart.
            # Candidate indices retain their meaning after each geometry update.
            native.append(np.stack((left,right,direct,incremental,soft,flow,base+.69*t,base-.69*t),axis=1))
    else:
        native=[np.zeros((0,8,2)) for _ in frames]
    if len(p)>1:
        n=min(5,len(p))
        neighbours=cKDTree(p/[1.8,3.6]).query(p/[1.8,3.6],k=n)[1][:,1:]
    else:
        neighbours=np.empty((len(p),0),int)
    return Panel(p,rays,offsets,weight,reference,frames,mask,np.asarray(native),neighbours,
                 dict(split=split,stations=len(p),eligible_station_pool=len(full),
                      pixels=2*int(reference.size)+len(full),LK_links=max(0,2*len(frames)-1),
                      seconds=monotonic()-tick))

def purity(q,model,side):
    y=np.linspace(-1,model.shape[0],81)
    lp,rp=model.geometry.edges(y)
    all_values=[]
    for sign,p in ((-1,lp),(1,rp)):
        b=model.map(p,sign)
        idx=np.argsort(b[:,1])
        edge=np.interp(q[...,1],b[idx,1],b[idx,0])
        all_values.append(np.clip((sign*(q[...,0]-edge)+.18)/.74,0.,1.))
    return np.where(side[:,None,None]<0,all_values[0],all_values[1])

def calculate(panel,curve,models,target_visibility=True):
    N=len(panel.points)
    K=panel.seeds.shape[2]
    R=len(D)
    p=panel.points
    centre,_,gap,_=curve.sample(p[:,1])
    side=np.where(p[:,0]>=centre,1,-1)
    depth=side*(p[:,0]-centre)-.5*gap
    c,_,g,_=curve.sample(panel.rays[:,:,1].reshape(-1))
    q=np.clip((side[:,None]*(panel.rays[:,:,0]-c.reshape(N,R))-
                 .5*g.reshape(N,R)+.13)/.79,0.,1.)
    material=panel.static*q
    ref=panel.reference
    target=[]; weights=[]; descriptor=[]; photos=[]; infos=[]; sd=[]; penalties=[]; motion=[]
    pixels=0
    for i,(model,img) in enumerate(zip(models,panel.images)):
        grad=np.eye(2)+gradient_at(model,p,side)
        # Avoid using a step crossing as a single affine patch gradient.
        magnitude=np.linalg.norm(grad-np.eye(2),axis=(1,2))
        grad=np.eye(2)+(grad-np.eye(2))*np.minimum(1.,.55/magnitude.clip(.001))[:,None,None]
        delta=np.einsum('nij,nrj->nri',grad,panel.offsets)
        coords=panel.seeds[i,:,:,None,:]+delta[:,None]
        shape=(N,K,R)
        raw,d=sample(img,coords.reshape(-1,2),True)
        raw=raw.reshape(shape)
        d=d.reshape(*shape,2)
        def support(P):
            ok=(P>=1.).all(axis=-1)&(P<=np.array(img.shape[::-1])-2.).all(axis=-1)
            ok&=sample(panel.mask,P.reshape(-1,2)).reshape(shape)>.91
            if target_visibility and (model.width==0 or curve.gap>.05):
                return material[:,None]*ok*purity(P,model,side)
            return material[:,None]*ok
        w=support(coords)
        a,sa=standard(raw,w)
        b,sb=standard(ref[:,None],w)
        E=a-b
        rw=w*np.minimum(1.,1.05/abs(E).clip(.01))
        J=d/sa[...,None,None].clip(.018)
        total=rw.sum(axis=-1)[...,None,None].clip(.001)
        J-=(rw[...,None]*J).sum(axis=-2,keepdims=True)/total
        J-=a[...,None]*(rw[...,None]*a[...,None]*J).sum(axis=-2,keepdims=True)/(
            (rw*a*a).sum(axis=-1)[...,None,None].clip(.01))
        H=np.einsum('nkpi,nkp,nkpj->nkij',J,rw,J)
        f=-np.einsum('nkpi,nkp,nkp->nki',J,rw,E)
        dxy=np.linalg.solve(H+.63*np.eye(2),f[...,None])[...,0]
        dxy*=np.minimum(1.,.76/np.linalg.norm(dxy,axis=-1).clip(.001))[...,None]
        u=coords+dxy[:,:,None]
        ww=support(u)
        aa,ss=standard(sample(img,u.reshape(-1,2)).reshape(shape),ww)
        bb,sz=standard(ref[:,None],ww)
        old=difference(a,b,w)
        new=difference(aa,bb,ww)+.015*np.einsum('nki,nki->nk',dxy,dxy)
        improve=(new<old)&(ww.sum(axis=-1)>=.84*w.sum(axis=-1))
        desc=np.where(improve[...,None],aa,a)
        W=np.where(improve[...,None],ww,w)
        z=panel.seeds[i]+dxy*improve[...,None]
        contrast=np.where(improve,np.minimum(ss,sz),np.minimum(sa,sb))
        overlap=W.sum(axis=-1)/panel.static.sum(axis=-1)[:,None].clip(.5)
        C=np.where(improve,new,old)+.125*np.maximum(0.,.66-overlap)
        cap=(W.sum(axis=-1)<3.25)|(contrast<.0105)|(depth[:,None]<-.03)
        C=np.where(cap,2.8,C)
        pose=model.map(p)
        mismatch=np.linalg.norm(z-pose[:,None],axis=-1)
        # The photo term dominates sufficiently separated alternatives.
        # Saturation permits correction of a poor inherited motion.
        C+=.065*np.minimum((mismatch/.75)**2,4.)
        target.append(z);weights.append(W);descriptor.append(desc);photos.append(C)
        infos.append(H);sd.append(contrast);penalties.append(overlap);motion.append(mismatch)
        pixels+=4*N*K*R
    return tuple(map(np.asarray,(target,weights,descriptor,photos,infos,sd,penalties,motion)))+(side,pixels)

def spatial_labels(panel,curve,models,labels,centres,loss,side):
    N,L=panel.neighbours.shape
    if L==0:
        return labels,0
    K=centres.shape[2]
    points=panel.points
    Q=panel.neighbours
    gap=curve.sample(points[:,1])[2]
    depths=side*(points[:,0]-curve.sample(points[:,1])[0])-.5*gap
    agree=side[:,None]==side[Q]
    step=points[:,None]-points[Q]
    influence=np.exp(-.5*np.sum((step/[3.9,7.5])**2,axis=-1))
    influence*=agree*(depths[:,None]>-.04)*(depths[Q]>-.04)
    rr=np.arange(N)
    z=labels.copy()
    for k,m in enumerate(models):
        fit=m.map(points)
        predicted=fit[:,None]-fit[Q]
        for _ in range(2):
            other=z[k,Q]
            s=centres[k,Q,np.minimum(other,K-1)]
            p=centres[k,:,:,None,:]-s[:,None,:,:]
            e=np.linalg.norm(p-predicted[:,None],axis=-1)
            u=influence*(other<K)
            Qcost=np.sum(np.minimum((e/.70)**2,1.8)*u[:,None],axis=-1)/u.sum(axis=-1).clip(1.)[:,None]
            observed=loss[k]+.13*Qcost
            null=np.full((N,1),NULL+.045*np.minimum(1.,u.sum(axis=-1))[:,None])
            proposal=np.argmin(np.c_[observed,null],axis=-1)
            # Keep the contact/occlusion hypothesis when the common patch
            # has no plausible visible material match.
            z[k]=np.where(loss[k,rr,np.minimum(proposal,K-1)]<NULL,proposal,K)
    return z,2*N*L*K*len(models)

def associate(panel,curve,models,mode='joint',fixed=None):
    tick=monotonic()
    T,N,K=panel.seeds.shape[:3]
    if N==0:
        shape=(T,0)
        return Association(np.zeros(shape,int),np.zeros((*shape,2)),panel.seeds,np.zeros(shape),
                           np.empty(0,int),np.zeros((*shape,2,2)),np.zeros(shape),
                           np.zeros(shape,bool),np.zeros(shape,bool),NULL,
                           dict(pixels=0,stations=N,frames=T,matched=0,seconds=monotonic()-tick))
    z,w,desc,score,H,sd,frac,motion,side,pixels=calculate(panel,curve,models,mode!='legacy')
    Nx=np.arange(N)[None]
    Ti=np.arange(T)[:,None]
    edge_queries=0
    if fixed is None:
        if mode=='joint':
            # Descriptor consistency links the same reference identity across
            # exposures. It is conditioned on present side and fitted motion.
            labels=joint_labels(score,desc,w,sd,np.zeros_like(motion))
            labels,edge_queries=spatial_labels(panel,curve,models,labels,z,score,side)
        elif mode in ('independent','legacy'):
            labels=np.argmin(score,axis=-1)
        else:
            raise ValueError('Unknown identity update')
        k=np.minimum(labels,K-1)
        proposed=score[Ti,Nx,k]
        labels=np.where((proposed<NULL)&(labels<K),labels,K)
        k=np.minimum(labels,K-1)
        actual=z[Ti,Nx,k]
        info=H[Ti,Nx,k]
        use=labels<K
        quality=np.exp(-np.minimum(1.6,proposed)/.55)*frac[Ti,Nx,k].clip(.0,1.)
    else:
        labels=fixed.labels.copy()
        k=np.minimum(labels,K-1)
        proposed=score[Ti,Nx,k]
        actual=fixed.targets
        info=fixed.information
        use=fixed.supported
        quality=fixed.weight
    distinguish=np.linalg.norm(z-actual[:,:,None],axis=-1)>.52
    rival=np.min(np.where(distinguish,score,3.),axis=-1)
    ambiguous=use&(rival<=proposed+.07)
    # Missing data keep their finite null cost on the same denominator.
    # A null is not another low-error match even if a geometry hides the ROI.
    val=np.where(use,np.minimum(1.2,proposed)+.08*ambiguous,NULL)
    fixed_side_conflict=0
    if fixed is not None:
        cross=side!=fixed.side
        val+=.33*use*cross[None,:]
        fixed_side_conflict=int((use*cross[None,:]).sum())
        side=fixed.side
    temporal=[]
    for i in range(1,T):
        support=np.minimum(w[i-1,Nx[0],k[i-1]],w[i,Nx[0],k[i]])
        r=difference(desc[i-1,Nx[0],k[i-1]],desc[i,Nx[0],k[i]],support)
        ok=use[i-1]&use[i]&(support.sum(axis=-1)>3.2)
        temporal.extend(np.where(ok,np.minimum(r,.65),.32).tolist())
    optical_time=float(np.mean(temporal)) if temporal else 0.
    quality=quality*np.where(ambiguous,.55,1.)*use if fixed is None else quality
    return Association(labels,actual,z,quality,side,info,val,ambiguous,use,float(val.mean()+.16*optical_time),
                       dict(pixels=pixels,stations=N,frames=T,matched=int(use.sum()),
                            ambiguous=int(ambiguous.sum()),temporal_risk=optical_time,edge_queries=edge_queries,
                            fixed_side_conflict=fixed_side_conflict,
                            seconds=monotonic()-tick))

def traces_as_jets(panel,state,curve):
    out=[]
    n,t=axes(curve,panel.points[:,1])
    for k,mask in enumerate(state.supported):
        J=[]
        for j in np.flatnonzero(mask):
            info=np.zeros((6,6))
            H=state.information[k,j]
            info[:2,:2]=H/max(.8,np.trace(H))
            a=np.zeros((3,2))
            a[0]=state.targets[k,j]-panel.points[j]
            # Position only. Spatial derivatives are determined by the full
            # motion field and a separate set of image measurements.
            J.append(Jet(panel.points[j],np.stack((n[j],t[j])),int(state.side[j]),5.,a,info,
                         float(state.weight[k,j]),float(state.local_loss[k,j]),float(panel.points[j,1])))
        out.append(J)
    return out
