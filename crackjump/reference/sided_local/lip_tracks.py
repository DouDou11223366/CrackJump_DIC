"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr
from forward_dic import Tracks, sample, signed_support
from correlation import local_match
from profiles import station_grid

DISTANCES=(.72,1.45,2.7,4.8,8.5,13.0)

@dataclass
class LipMeasurements:
    train: Tracks
    validation: Tracks
    rows: np.ndarray
    metadata: dict

def mapped_edge(model,y,side):
    l,r=model.geometry.edges(y)
    p=model.map(l if side<0 else r,side)
    order=np.argsort(p[:,1])
    return p[order]

def patch_sample(obs,frame,curve,seed,alternate,levels=DISTANCES):
    """Recognize each point by a fixed same-material subset in both images."""
    a=obs.reference
    b=obs.targets[frame]
    h,w=a.shape
    y=station_grid(curve,h,w)
    y=np.interp(np.linspace(0,len(y)-1,15 if not obs.real else 22),np.arange(len(y)),y)
    cy,dc,_,_=curve.sample(y)
    normal=np.c_[np.ones(len(y)),-dc]/np.sqrt(1+dc*dc)[:,None]
    tangent=np.c_[-normal[:,1],normal[:,0]]
    l,r=curve.edges(y)
    yy,xx=np.mgrid[-7:8,-5:6]
    dy,dx=yy.ravel(),xx.ravel()
    wt0=np.exp(-.5*((dx/3.0)**2+(dy/4.4)**2))
    edge_y=np.linspace(0,h-1,max(120,h//3))
    paths={sgn:mapped_edge(seed,edge_y,sgn) for sgn in (-1,1)}
    train_mask=obs.train_mask.astype(float)
    val_mask=obs.val_mask.astype(float)
    view=1.-obs.test_mask.astype(float)
    rows=[]
    attempted,passes,forward_search,reverse_search=0,0,0,0
    local_gradient_attempts=0
    local_gradient_updates=0
    for j,origin in enumerate((l,r)):
        sign=2*j-1
        edge=paths[sign]
        for i,location in enumerate(origin):
            for d in levels:
                x=location+d*sign*normal[i]
                offsets=dx[:,None]*normal[i]+dy[:,None]*tangent[i]
                X=x+offsets
                sd,_=signed_support(seed,X,sign)
                ref_ok=np.all((X>1)&(X<np.array([w-2,h-2])),axis=1)
                base=wt0*ndtr((sd-.47)/.66)**2*ref_ok*(sample(view,X)>.96)
                # Blur across a lip is handled by the aperture model. It
                # does not supply independent material identity here.
                u=seed.map(x[None,:],sign)[0]
                alternative=alternate.map(x[None,:])[0]
                _,grad=seed.basis(x[None,:],sign,True)
                J=np.eye(2)+np.einsum('ki,kj->ji',grad[0],seed.parameters)
                if np.linalg.det(J)<.35 or np.max(abs(J-np.eye(2)))>.47:
                    J=np.eye(2)
                Y=u+offsets@J.T
                td=sign*(Y[:,0]-np.interp(Y[:,1],edge[:,1],edge[:,0]))
                target_ok=np.all((Y>1)&(Y<np.array([w-2,h-2])),axis=1)
                weight=base*ndtr((td-.38)/.71)**2*target_ok*(sample(view,Y)>.96)
                attempted+=1
                if weight.sum()<18:
                    continue
                corr,info=local_match(a,b,x,u,J,weight,offsets,True,5,2.75)
                forward_search+=1
                if info['error'] is None:
                    continue
                delta=float(np.linalg.norm(u-alternative))
                if delta>.85:
                    # Validate a second initial material hypothesis with
                    # the same fixed pixels and geometric support mask.
                    other,alt=local_match(a,b,x,alternative,J,weight,offsets,True,5,2.75)
                    forward_search+=1
                    if alt['error'] is not None:
                        disagreement=np.linalg.norm(corr-other)
                        if disagreement>.85 and abs(alt['error']-info['error'])<.00044:
                            continue
                        if alt['error']<info['error']:
                            corr,info=other,alt
                if not np.all(corr>=2.) or not np.all(corr<=np.array([w-3,h-3])):
                    continue
                inv=np.linalg.inv(J)
                reverse_offsets=offsets@J.T
                back,rev=local_match(b,a,corr,x,inv,weight,reverse_offsets,False,4,1.25)
                reverse_search+=1
                loop=float(np.linalg.norm(x-back))
                if rev['error'] is None or loop>.59 or info['error']>.013:
                    continue
                if d<=2.7:
                    narrow=weight*np.exp(-.5*(dx/3.05)**2)
                    if narrow.sum()>=18:
                        # Re-estimate the local affine gradient with shorter
                        # transverse support. A reciprocal affine check must
                        # improve before the extrapolation point is changed.
                        local_gradient_attempts+=1
                        q,small=local_match(a,b,x,corr,J,narrow,offsets,True,5,1.05)
                        if small['error'] is not None and np.linalg.norm(q-corr)<.82:
                            uback,test=local_match(b,a,q,x,inv,narrow,reverse_offsets,True,4,1.2)
                            closure=float(np.linalg.norm(uback-x))
                            if test['error'] is not None and closure+.035<loop and small['error']<.010:
                                corr,info,loop=q,small,closure
                                local_gradient_updates+=1
                purity=min(1.,weight.sum()/42.)
                confidence=purity*np.exp(-info['error']/.006-.5*(loop/.42)**2)
                if confidence<.12:
                    continue
                if sample(train_mask,x[None,:])[0]>.92 and sample(train_mask,corr[None,:])[0]>.92:
                    subset=1
                elif sample(val_mask,x[None,:])[0]>.91 and sample(val_mask,corr[None,:])[0]>.91:
                    subset=2
                else:
                    subset=0
                passes+=1
                rows.append([*x,*corr,confidence,d,sign,subset,loop,info['error'],i])
    raw=np.asarray(rows,dtype=float).reshape(-1,11)
    def tracks(mask):
        v=raw[mask]
        # Short-distance observations are partially redundant. The station
        # group information uses their effective weight rather than a count.
        q=v[:,4].copy()
        if len(v):
            _,ids,count=np.unique(v[:,[6,10]],axis=0,return_inverse=True,return_counts=True)
            q/=np.sqrt(count[ids])
        return Tracks(v[:,:2],v[:,2:4],q)
    return LipMeasurements(tracks(raw[:,7]==1),tracks(raw[:,7]==2),raw,
                  dict(attempted=attempted,solved_forward=forward_search,solved_reverse=reverse_search,accepted=passes,
                       train=int(np.sum(raw[:,7]==1)),validation=int(np.sum(raw[:,7]==2)),
                       local_gradient_attempts=local_gradient_attempts,local_gradient_updates=local_gradient_updates,
                       accepted_by_distance={str(d):int(np.sum(raw[:,5]==d)) for d in levels}))
