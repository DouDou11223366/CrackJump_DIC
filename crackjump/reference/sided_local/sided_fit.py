"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from sided_motion import SidedFamily
from forward_dic import Tracks, grid, huber, radiometry, sample
from infer_joint import matched_edges

MARGIN=.071

@dataclass
class FitState:
    model: SidedFamily
    coef: np.ndarray
    validation: dict
    diagnostics: dict
    information: np.ndarray

def join_tracks(a,b):
    return Tracks(np.r_[a.reference,b.reference],np.r_[a.target,b.target],
                  np.r_[a.quality,b.quality])

def far_fit(model,track,seed):
    h,w=model.shape
    p=track.reference
    phi=model.geometry.fields(p,h)[0]
    ok=(abs(phi)>.48*model.radius)&(track.quality>.12)
    # Acquisition defines the background. The inherited field initializes
    # the unobserved directions and provides a check on excessive drift.
    if ok.sum()<22:
        ok=np.ones(len(p),dtype=bool)
    B=model.background_model.basis(p[ok])
    y=track.target[ok]-p[ok]
    q=track.quality[ok]
    ps=seed.parameters[:model.base].copy() if seed.parameters.shape[0]>=model.base else np.zeros((model.base,2))
    T=np.diag(np.r_[np.full(16 if model.q4 else 6,.00035),
                   np.full(model.base-(16 if model.q4 else 6),.00055)])
    normal=(T+.65*model.background_model.penalty)*max(18.,q.sum())
    x=ps
    for _ in range(4):
        d=np.linalg.norm(B@x-y,axis=1)
        r=q/np.maximum(1.,d/.58)
        x=np.linalg.solve(B.T@(r[:,None]*B)+normal,B.T@(r[:,None]*y)+normal@ps)
    reference=grid(model.shape,14 if model.q4 else 7,8)
    xp=model.geometry.fields(reference,h)[0]
    reference=reference[abs(xp)>.90*model.radius]
    return x,model.basis(reference),int(ok.sum())

def x_constraints(model, derivative, py):
    # With y fixed, determinant and cross-lip ordering are affine in x.
    dy=np.einsum('nki,k->ni',derivative,py)
    a=(1.+dy[:,1,None])*derivative[:,:,0]-dy[:,0,None]*derivative[:,:,1]
    lo=MARGIN-1.-dy[:,1]
    boundaries=model.edge_order()
    if boundaries is None:
        return None
    if model.width==0 or model.geometry.gap>0.:
        d,E=boundaries
        a=np.r_[a,E]
        lo=np.r_[lo,-d-.004]
    return a,lo

def project_x(x,gram,a,lo,origin):
    gap=a@x-lo
    if gap.min(initial=0.)>=-2e-6:
        return x,0
    # Only offending constraints enter the active projection, then the
    # whole sampling set is rechecked. Previous active rows are retained.
    selected=np.empty(0,dtype=int)
    p=origin.copy()
    for it in range(4):
        best=np.argsort(gap)[:min(24,len(gap))]
        selected=np.unique(np.r_[selected,best])
        L=LinearConstraint(a[selected],lo[selected],np.inf)
        opt=minimize(lambda z:.5*(z-x)@gram@(z-x),p,jac=lambda z:gram@(z-x),
                     constraints=[L],method='SLSQP',options={'ftol':1e-9,'maxiter':40})
        p=opt.x
        gap=a@p-lo
        if gap.min(initial=0.)>=-9e-6:
            return p,it+1
    return None,4

def project_update(model,desired,gram,derivative,start):
    """Constrain x directly and shorten the y step only if needed."""
    attempts=0
    for step in (1.,.63,.36,.16,0.):
        model.parameters[:]=start
        y=start[:,1]+step*(desired[:,1]-start[:,1])
        model.parameters[:,1]=y
        result=x_constraints(model,derivative,y)
        if result is None:
            continue
        projection,loops=project_x(desired[:,0],gram,*result,start[:,0])
        attempts+=loops
        if projection is None:
            continue
        model.parameters[:,0]=projection
        return dict(success=True,y_step=step,x_adjustment=float(np.linalg.norm(projection-desired[:,0])),
                    constraint_steps=attempts)
    model.parameters[:]=start
    return dict(success=False,y_step=0.,x_adjustment=0.,constraint_steps=attempts)

def material_terms(model,track,far,far_value):
    x=model.basis(track.reference)
    raw=track.target-track.reference
    q=track.quality
    e=np.linalg.norm(x@model.parameters-raw,axis=1)
    robust=np.clip(.21+1.27*np.median(e),.26,.75) if len(e) else .45
    w=q/np.maximum(1.,e/robust)
    # Close the partition into the far field with a trust penalty on measured
    # support. This penalty is reported separately from observational information.
    far_weight=.17*max(10.,q.sum())/max(1,len(far))
    a=x.T@(w[:,None]*x)
    h=a+far_weight*far.T@far+model.penalty*max(q.sum(),12.)
    y=x.T@(w[:,None]*raw)+far_weight*far.T@far_value
    return h,y,a

def fit_material(model,track,original,seed,edges,frame):
    ref,far,far_count=far_fit(model,original,seed)
    start=np.zeros_like(model.parameters)
    n=16 if model.q4 else 1
    start[:n]=model.initial_shift() if len(track.reference)==0 else np.median(track.target-track.reference,axis=0)
    model.parameters[:]=start
    grad=model.basis(model.check_points(),None,True)[1]
    desired=start.copy()
    desired[:model.base]=ref
    project_update(model,desired,np.eye(model.size),grad,start)
    target=far[:,:model.base]@ref
    # The actually measured target edge geometry is matched under the
    # current material map. Nominal dark-line width is never physical COD.
    edge=matched_edges(model,edges,frame)
    clean=model.parameters.copy()
    changes=[]
    Y=np.linspace(5,model.shape[0]-6,28)
    before,after=[],[]
    info=np.zeros((model.size,model.size))
    for _ in range(4):
        H,b,info=material_terms(model,track,far,target)
        delta=np.linalg.solve(H,b)
        if edge is not None:
            A,v,w=edge
            e=A@model.parameters[:,0]-v
            w=w/np.maximum(1.,abs(e)/.68)
            # Low weight reflects observed aperture rather than an independent
            # high-resolution displacement measurement.
            w*=.48
            hx=H+A.T@(w[:,None]*A)
            delta[:,0]=np.linalg.solve(hx,b[:,0]+A.T@(w*v))
        else:
            hx=H
        prior=model.parameters.copy()
        model.parameters[:]=delta
        before.append(model.mapped_boundary(Y)[2])
        model.parameters[:]=prior
        changes.append(project_update(model,delta,hx,grad,prior))
        after.append(model.mapped_boundary(Y)[2])
    jac=model.legality()
    if jac<MARGIN-.001:
        model.parameters[:]=clean
        jac=model.legality()
    edge_order=model.edge_order()
    min_edge=float(np.min(edge_order[0]+edge_order[1]@model.parameters[:,0])) if edge_order is not None else -1.e3
    aux=dict(far_track_count=far_count,edge_rows=0 if edge is None else len(edge[1]),
             direct_iterations=changes,min_sampled_det=jac,min_sampled_edge_clearance=min_edge,
             unconstrained_lip_last=np.asarray(before[-1]).tolist(),constrained_lip_last=np.asarray(after[-1]).tolist(),
             sample_ordinates=Y.tolist())
    return aux,grad,far,target,info

def validate(model,track,lip,image,operator,coef):
    data=sample(image,operator.xy)
    p,s=operator.design(model)
    im=p@coef-data
    dist=np.linalg.norm(model.map(track.reference)-track.target,axis=1)
    e=np.linalg.norm(model.map(lip.reference)-lip.target,axis=1)
    risk=lambda delta,q:float(np.average(huber(delta/.55)[0],weights=q)) if len(q) and q.sum()>0 else 0.
    ordinary=risk(dist,track.quality)
    local=risk(e,lip.quality)
    # Relative finite-distance validation is allowed to inform preference.
    # It cannot certify a singular interface.
    ip=float(np.mean(huber(im/.043)[0]))
    support=min(1.,len(lip.quality)/12.)
    total=(.49*ordinary+.24*support*local+.27*ip+1.15*float(s[:,0].mean()))
    return dict(value=total,track=ordinary,lip=local,held_lip_n=len(lip.quality),
                photometry=ip,rmse=float(np.sqrt(np.mean(im*im))),root_failure=float(s[:,0].mean()))

def photometric_update(model,track,validation,lip,image,train,val,coef,grad,far,far_value,scales=(1.,.5,.25)):
    """Eliminate the linear radiometry and constrain a projected GN step."""
    p,(ds,da),s=train.design(model,True)
    y=sample(image,train.xy)
    reg=np.eye(3)*.11
    residual=p@coef-y
    _,w=huber(residual/.043)
    gradient=(coef[0]*ds+(coef[1]-coef[2])*da).reshape(len(p),-1)
    projected=gradient-p@np.linalg.solve(p.T@(w[:,None]*p)+reg,p.T@(w[:,None]*gradient))
    weight=w/max(len(w),1)/(.043**2)
    im=projected.T@(weight[:,None]*projected)
    g=projected.T@(weight*residual)
    mat,tar,info=material_terms(model,track,far,far_value)
    matrix=np.kron(mat/max(track.quality.sum(),1.)/(.55**2),np.eye(2))
    normal=.30*im+.70*matrix+np.eye(im.shape[0])*.009
    rhs=.30*g+.70*(mat@model.parameters-tar).reshape(-1)/max(track.quality.sum(),1.)/(.55**2)
    step=np.linalg.solve(normal,-rhs).reshape(model.size,2)
    start=model.parameters.copy()
    pxy=grid(model.shape,12 if model.q4 else 9,5)
    d=np.linalg.norm(model.basis(pxy)@step,axis=1).max(initial=0.)
    if d>1.15:
        step*=1.15/d
    checked=validate(model,validation,lip,image,val,coef)
    xmat=normal[::2,::2]
    base_rmse=float(np.mean(huber(residual/.043)[0]))
    accept=False
    projection={}
    for scale in scales:
        desired=start+scale*step
        projection=project_update(model,desired,xmat,grad,start)
        design,flags=train.design(model)
        rad=radiometry(design,y)
        value=float(np.mean(huber((design@rad-y)/.043)[0]))
        # Positional checks are on a separate validation mask. No coefficient
        # or activation is fitted to final scored pixels.
        check=validate(model,validation,lip,image,val,rad)
        if projection['success'] and value<base_rmse+1e-7 and check['value']<checked['value']-.0001 \
             and check['track']<=checked['track']+.016 and check['lip']<=checked['lip']+.07:
            coef,checked=rad,check
            accept=True
            break
        model.parameters[:]=start
    if not accept:
        model.parameters[:]=start
    # Conditional information includes brightness after eliminating its
    # radiometric columns. It excludes the far gauge penalty and priors.
    observed=np.kron(info/(.55**2),np.eye(2))+(projected.T@(w[:,None]*projected))/(.043**2)
    return coef,checked,dict(accepted=accept,step_scale=scale,projection=projection),observed

def fit_candidate(shape,curve,interval,width,data,raw,validation,lip,image,seed,edges,frame,
                  train,val,use_photo=True,optical_scales=(1.,.5,.25)):
    m=SidedFamily(shape,curve,interval,width)
    d,g,far,fy,H=fit_material(m,data,raw,seed,edges,frame)
    a,_=train.design(m)
    coef=radiometry(a,sample(image,train.xy))
    score=validate(m,validation,lip,image,val,coef)
    history=dict(accepted=False)
    B=np.kron(H/(.55**2),np.eye(2))
    if use_photo:
        coef,score,history,B=photometric_update(m,data,validation,lip,image,train,val,coef,g,far,fy,optical_scales)
    return FitState(m,coef,score,dict(d,optical=history),B)

def uncertainty(model,information,levels=(0.,.35,1.45,4.,8.)):
    """Linearized conditional contrasts after profiling all nuisance modes."""
    h,w=model.shape
    y=np.linspace(8,h-9,23)
    l,r=model.geometry.edges(y)
    k=model.geometry.sample(y)[1]
    n=np.c_[np.ones(len(y)),-k]/np.sqrt(1+k*k)[:,None]
    t=np.c_[-n[:,1],n[:,0]]
    s,V=np.linalg.eigh((information+information.T)*.5)
    okay=s>max(max(s),1.)*1.e-7
    curves=[]
    for d in levels:
        diff=model.basis(r+d*n,1)-model.basis(l-d*n,-1)
        field=diff@model.parameters
        arrays=[]
        for c in (n,t):
            R=(diff[:,:,None]*c[:,None,:]).reshape(len(y),-1)@V
            eps=np.linalg.norm(R[:,~okay],axis=1)
            rank_ok=eps<=max(.00001,.014*np.max(np.linalg.norm(R,axis=1),initial=0.))
            variance=np.sum(R[:,okay]**2/np.maximum(s[okay],1.e-12),axis=1)
            error=np.sqrt(np.maximum(0.,variance))
            val=np.sum(field*c,axis=1)
            arrays.append(dict(estimate=val.tolist(),profile_std=[float(a) if z else None for a,z in zip(error,rank_ok)],
                               unidentified_null_weight=eps.tolist(),
                               observable_fraction=float(rank_ok.mean())))
        curves.append(dict(d=d,normal=arrays[0],tangent=arrays[1]))
    rcond=float(s[okay][0]/s[-1]) if np.any(okay) else 0.
    return dict(y=y.tolist(),contrast=curves,rank=int(okay.sum()),size=len(s),
                inverse_condition=rcond,minimum_identified_eigenvalue=float(s[okay][0]) if np.any(okay) else None,
                interpretation='conditional linearized likelihood, with fixed geometry and intervals')
