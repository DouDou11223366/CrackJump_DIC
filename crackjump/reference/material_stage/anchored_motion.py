"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from forward_dic import huber, radiometry, sample
from joint_optics import JointOptics
from lip_scale import measurement_rows
from sided_fit import project_update, project_x, x_constraints
from sided_motion import SidedFamily

def fit_step(model, target, gram, grad, start):
    base=model.base
    for step in (1.,.63,.36,.16,0.):
        model.parameters[:]=start
        y=start[:,1]+step*(target[:,1]-start[:,1])
        model.parameters[base:,1]=y[base:]
        rows=x_constraints(model,grad,model.parameters[:,1])
        if rows is None:
            continue
        a,lo=rows
        z,iterations=project_x(target[base:,0],gram[base:,base:],a[:,base:],
                               lo-a[:,:base]@start[:base,0],start[base:,0])
        if z is not None:
            model.parameters[base:,0]=z
            return dict(success=True,y_step=step,
                        adjustment=float(np.linalg.norm(z-target[base:,0])),steps=iterations)
    model.parameters[:]=start
    return dict(success=False,y_step=0.,adjustment=0.,steps=0)

def optimize(seed,curve,interval,width,obs,track,side_jets,aux,image,sites,camera,use_image,
             anchor_strength=.09):
    # Preserve the well-observed global component. Only the local enrichment
    # moves in this reduced Gauss-Newton solve. Legality is projected in the
    # same free block, so projection cannot silently modify the held gauge.
    model=SidedFamily(seed.shape,curve,interval,width,radius=seed.radius)
    grad=model.basis(model.check_points(),None,True)[1]
    p0=np.zeros_like(seed.parameters)
    p0[:model.base]=seed.parameters[:model.base]
    project_update(model,seed.parameters,np.eye(model.size),grad,p0)
    anchor=model.parameters.copy()
    B=model.basis(track.reference)
    displacement=track.target-track.reference
    depth=abs(track.reference[:,0]-curve.sample(track.reference[:,1])[0])
    weights=.45*track.quality*np.exp(-.5*(depth/(.80*model.radius))**2)
    prior=11.*model.penalty+anchor_strength*np.eye(model.size)
    r0=prior@anchor
    jet0=[]
    for item, factor in ((side_jets,2.50),(aux,.92)):
        jet0.extend((measurement_rows(model,j),j.estimate.ravel(),j.information*(j.support*factor)) for j in item)
    operator=None
    if use_image and len(sites):
        operator=JointOptics(sites,obs.texture,np.ones(len(sites),bool),
                            sigma=camera.native_sigma,order=2,partition=False)
    zslice=slice(2*model.base,None)
    fixed=anchor[:model.base].ravel()
    events=[]
    for i in range(3):
        current=model.parameters.copy()
        equiv=np.linalg.norm(B@current-displacement,axis=1)
        w=weights/np.maximum(1.,equiv/.52)
        W=B.T@(w[:,None]*B)+prior
        H=np.kron(W,np.eye(2))
        b=(B.T@(w[:,None]*displacement)+r0).ravel()
        for M,r,c in jet0:
            error=M@current.ravel()-r
            confidence=1./max(1.,np.sqrt(max(0.,error@c@error))/.63)
            D=confidence*M.T@c
            H+=D@M
            b+=D@r
        if operator is not None and i==2:
            G,(d0,d1),labels=operator.design(model,True)
            target=sample(image,sites)
            radiance=radiometry(G,target)
            error=G@radiance-target
            _,reliability=huber(error/.057)
            J=(radiance[0]*d0+(radiance[1]-radiance[2])*d1).reshape(len(G),-1)
            J-=G@np.linalg.solve(G.T@(reliability[:,None]*G)+.11*np.eye(3),G.T@(reliability[:,None]*J))
            scale=.013*max(28.,weights.sum())/(len(sites)*.055**2)
            h=scale*J.T@(reliability[:,None]*J)
            H+=h
            b+=h@current.ravel()-scale*J.T@(reliability*error)
        setp=current.copy()
        setp[model.base:]=np.linalg.solve(
            H[zslice,zslice],b[zslice]-H[zslice,:2*model.base]@fixed).reshape(-1,2)
        change=np.linalg.norm(model.basis(model.check_points())@(setp-current),axis=1)
        cap=.59/max(.60,camera.pitch)
        move=min(1.,cap/max(.0001,np.quantile(change,.91)))
        note=fit_step(model,current+move*(setp-current),H[::2,::2],grad,current)
        events.append(dict(note,trust_scale=float(move)))
    return model,dict(fit_frame_updates=3,updates=events,
                      min_sampled_det=float(model.legality()),near_identities=len(side_jets),aux_jets=len(aux),
                      free_motion_coefficients=2*(model.size-model.base),
                      optical={} if operator is None else operator.counts())
