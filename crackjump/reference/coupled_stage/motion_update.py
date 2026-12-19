"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from forward_dic import grid, huber, radiometry, sample
from joint_optics import JointOptics
from lip_scale import measurement_rows
from sided_fit import project_update
from sided_motion import SidedFamily

def optimize(seed,curve,interval,width,obs,track,side_jets,aux,image,sites,camera,use_image):
    h,w=seed.shape
    model=SidedFamily(seed.shape,curve,interval,width,radius=seed.radius)
    grad=model.basis(model.check_points(),None,True)[1]
    z0=np.zeros_like(seed.parameters)
    z0[:seed.base]=seed.parameters[:seed.base]
    project_update(model,seed.parameters,np.eye(seed.size),grad,z0)
    anchor=model.parameters.copy()
    B0=model.basis(track.reference)
    target=track.target-track.reference
    depth=abs(track.reference[:,0]-curve.sample(track.reference[:,1])[0])
    q=.34*track.quality*np.where(depth<7.5,.63,1.)
    P=grid(seed.shape,max(6,min(seed.shape)//14),4)
    distance=abs(P[:,0]-curve.sample(P[:,1])[0])
    far=distance>7.
    P=P[far]
    B=model.basis(P)
    F=seed.displacement(P)
    wn=2.2*max(22.,q.sum())/max(1,len(P))
    H0=wn*(B.T@B)+.028*np.eye(seed.size)+model.penalty*14.
    Z0=wn*(B.T@F)+(.028*np.eye(seed.size)+model.penalty*14.)@anchor
    rows=[(measurement_rows(model,j),j.estimate.reshape(-1),j.information*(j.support*s))
          for js,s in ((side_jets,2.80),(aux,1.38)) for j in js]
    op=None
    rays=0
    if use_image:
        op=JointOptics(sites,obs.texture,np.ones(len(sites),bool),
                       sigma=camera.native_sigma,order=2,partition=False)
    updates=[]
    rank=0
    for k in range(3):
        x=model.parameters.copy()
        e=B0@x-target
        weight=q/np.maximum(1.,np.linalg.norm(e,axis=1)/.47)
        normal=H0+B0.T@(weight[:,None]*B0)
        right=Z0+B0.T@(weight[:,None]*target)
        M=np.kron(normal,np.eye(2))
        r=right.ravel()
        evidence=np.zeros_like(M)
        for A,b,info in rows:
            res=A@x.ravel()-b
            v=1./max(1.,np.sqrt(max(0.,res@info@res))/.63)
            W=v*info
            z=A.T@W
            evidence+=z@A
            r+=z@b
        M+=evidence
        if op is not None and k==2:
            im=sample(image,sites)
            C,(dt,dv),bad=op.design(model,True)
            gain=radiometry(C,im)
            residual=C@gain-im
            _,weight=huber(residual/.059)
            J=(gain[0]*dt+(gain[1]-gain[2])*dv).reshape(len(C),-1)
            proj=J-C@np.linalg.solve(C.T@(weight[:,None]*C)+.11*np.eye(3),C.T@(weight[:,None]*J))
            a=.013*max(28.,q.sum())/(max(1,len(sites))*.055**2)
            info=a*(proj.T@(weight[:,None]*proj))
            M+=info
            r+=info@x.ravel()-a*(proj.T@(weight*residual))
        prediction=np.linalg.solve(M,r).reshape(seed.size,2)
        length=np.linalg.norm(model.basis(np.r_[P[:64],model.check_points()])@(prediction-x),axis=1)
        cap=.72/max(.6,camera.pitch)
        gain=min(1.,cap/max(.001,np.quantile(length,.90)))
        stat=project_update(model,x+gain*(prediction-x),M[::2,::2],grad,x)
        updates.append(dict(stat,trust_scale=float(gain)))
        rank=int(np.linalg.matrix_rank(evidence,tol=1.e-6))
    det=float(model.legality())
    return model,dict(updates=updates,near_identities=len(side_jets),aux_jets=len(aux),
                      min_sampled_det=det,hessian_rank=rank,far_pseudo_observations=len(P),
                      fit_frame_updates=3,image_native_pixels=len(sites) if op is not None else 0,
                      optical={} if op is None else op.counts())
