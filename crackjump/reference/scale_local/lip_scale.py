"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from forward_dic import sample
from sided_fit import far_fit, material_terms, project_update
from sided_motion import SidedFamily
from structure_global import interval_fit

@dataclass
class Jet:
    anchor: np.ndarray
    frame: np.ndarray
    side: int
    radius: float
    estimate: np.ndarray
    information: np.ndarray
    support: float
    loss: float
    y: float

def axes(curve,y):
    slope=curve.sample(y)[1]
    norm=np.c_[np.ones(len(slope)),-slope]/np.sqrt(1.+slope*slope)[:,None]
    return norm,np.c_[-norm[:,1],norm[:,0]]

def gradient_at(model,p,sgn=None):
    _,basis=model.basis(p,sgn,True)
    return np.einsum('nki,kj->nji',basis,model.parameters)

def native_residual(image,points,A,W,B):
    values,d=sample(image,points,True)
    Z=np.column_stack([values,np.ones(len(values))])
    regular=np.diag([.055,.016])
    coef=np.linalg.solve(Z.T@(W[:,None]*Z)+regular,Z.T@(W*A)+[.055,0.])
    e=Z@coef-A
    w=W*np.minimum(1.,.048/np.maximum(1.e-8,abs(e)))
    coef=np.linalg.solve(Z.T@(w[:,None]*Z)+regular,Z.T@(w*A)+[.055,0.])
    e=Z@coef-A
    v=(B[:,:,None]*(d*coef[0])[:,None,:]).reshape(len(B),-1)
    v-=Z@np.linalg.solve(Z.T@(w[:,None]*Z)+regular,Z.T@(w[:,None]*v))
    h=v.T@(w[:,None]*v)
    score=np.sum(W*np.minimum(e*e,.075*abs(e)))/max(1.,W.sum())
    return score,h,v.T@(w*e)

def panel(ref,image,mask,model,curve,loc,n,tau,side,y,axis_only=False):
    depth=np.array([1.25,1.9,2.8,3.9,5.2,6.9,8.6])
    arc=np.arange(-7.5,7.6,1.25)
    d,v=np.meshgrid(depth,arc)
    d,v=d.ravel(),v.ravel()
    p=loc+side*d[:,None]*n+v[:,None]*tau
    radius=5.0
    m=3.65
    x0=loc+m*side*n
    B=np.c_[np.ones(len(p)),(d-m)/radius,v/radius]
    a=sample(ref,p)

    q=model.map(p,side)
    center=model.displacement(x0[None],side)[0]
    grad=gradient_at(model,x0[None],side)[0]
    basis=np.stack([side*n,tau],axis=0)
    initial=np.r_[center[None],radius*basis@grad.T]
    phi=p[:,0]-curve.sample(p[:,1])[0]
    gap=curve.sample(p[:,1])[2]
    purity=np.clip((side*phi-.5*gap-.55)/1.15,0.,1.)**2
    spatial=np.exp(-.5*(v/4.35)**2-.5*((d-m)/3.65)**2)
    inside=(q>1.5).all(axis=1)&(q<np.array(image.shape[::-1])-2.).all(axis=1)
    valid=(sample(mask,p)>.94)&(sample(mask,q)>.94)&inside
    w=purity*spatial*valid
    baseline_target=q.copy()
    pcount=4*2*len(p)+2*len(p)+len(p)
    raw_quality=float(np.std(a[w>.13])) if (w>.13).sum()>3 else 0.
    coeff=np.zeros((3,2))
    regular=np.array([.0018,.0018,.0031,.0031,.0031,.0031])*max(1.,w.sum()*.28)
    enabled=np.array([1.,1.,0.,0.,0.,0.]) if axis_only else np.ones(6)
    for _ in range(4):
        value,H,g=native_residual(image,baseline_target+B@coeff,a,w,B)
        damp=H*enabled[:,None]*enabled[None]+np.diag(regular)
        step=np.linalg.solve(damp,-enabled*(g+regular*coeff.ravel())).reshape(3,2)
        step*=min(1.,.56/max(.001,np.linalg.norm(step)))
        trial=coeff+step
        cost,_,_=native_residual(image,baseline_target+B@trial,a,w,B)
        if cost+.000005*np.linalg.norm(trial)**2 < value+.000005*np.linalg.norm(coeff)**2:
            coeff=trial
    loss,H,_=native_residual(image,baseline_target+B@coeff,a,w,B)
    # Reciprocal texture test at the same corrected support. It is confidence,
    # not another independent displacement observation.
    shifted=sample(image,baseline_target+B@coeff)
    native=np.sqrt(np.maximum(1.e-8,(w*a*a).sum()/max(1.,w.sum())-(w@a/max(1.,w.sum()))**2))
    reverse=np.sqrt(np.maximum(1.e-8,(w*shifted*shifted).sum()/max(1.,w.sum())-
                                     (w@shifted/max(1.,w.sum()))**2))
    track_info=np.trace(H[:2,:2])
    support=min(1.,w.sum()/32.)*min(1.,track_info/.085)*np.exp(-loss/.0074)
    keep=(w.sum()>11.)&(raw_quality>.010)&(reverse>native*.26)&(support>.115)&(loss<.012)
    if keep:
        sym=(H+H.T)*.5
        # Preserve intercept-gradient cross-covariance instead of treating
        # multiple extrapolated points from this panel as observations.
        sym*=min(1.5,2./max(.0001,np.trace(sym[:2,:2])))
        if axis_only:
            sym*=enabled[:,None]*enabled[None]
        return Jet(x0,basis,side,radius,initial+coeff,sym,support,float(loss),float(y)),pcount
    return None,pcount

def acquire(obs,frame,model,curve,axis_only=False):
    h,w=obs.reference.shape
    ys=np.linspace(8,h-9,23 if not obs.real else 31)
    n,t=axes(curve,ys)
    L,R=curve.edges(ys)
    ref=gaussian_filter(obs.reference,.57)
    img=gaussian_filter(obs.targets[frame],.44)
    mask=obs.train_mask.astype(float)
    rays=0
    names=[]
    tick=monotonic()
    for side,edge in ((-1,L),(1,R)):
        for p,a,b,y in zip(edge,n,t,ys):
            j,ran=panel(ref,img,mask,model,curve,p,a,b,side,y,axis_only)
            rays+=ran
            if j is not None:
                names.append(j)
    return names,dict(panels=2*len(ys),kept=len(names),native_samples=rays,seconds=monotonic()-tick)

def measurement_rows(model,jet):
    values,grad=model.basis(jet.anchor[None],jet.side,True)
    derivative=(grad[0]@jet.frame.T).T*jet.radius
    return np.kron(np.r_[values,derivative],np.eye(2))

def jet_leverage(jets):
    keep={-1:{},1:{}}
    for j in jets:
        keep[j.side][j.y]=j
    for y in sorted(keep[-1].keys()&keep[1].keys()):
        yield y,keep[-1][y],keep[1][y]

def intervals_from_jets(jets,previous,shape):
    active=list(jet_leverage(jets))
    if len(active)<5:
        return previous
    y=np.array([p[0] for p in active])
    # Two sided estimates at about 3.65 px, with tangent and normal
    # components retained. Jets are associated by common reference ordinate.
    contrast=np.array([r.estimate[0]-l.estimate[0]-
                         (3.65/r.radius)*(r.estimate[1]-l.estimate[1]) for _,l,r in active])
    strengths=np.array([min(l.support,r.support) for _,l,r in active])
    Y=np.linspace(7.,shape[0]-8,54)
    magnitude=np.interp(Y,y,np.linalg.norm(contrast,axis=1))
    signal=np.clip((magnitude-.53)/.64,-1.,1.4)
    reliability=np.interp(Y,y,strengths)*((Y>=y.min()-3)&(Y<=y.max()+3))
    base=previous.at(Y)[0]-.51
    score=base*(1.-.60*reliability)+.52*signal*reliability
    return interval_fit(Y,score,shape)

def fit_joint(shape,curve,interval,width,baseline,track,prior,jets,strength=3.1):
    model=SidedFamily(shape,curve,interval,width,radius=baseline.radius)
    # The full old field is a warm solution on its own chart. Every proposal
    # is projected in the new chart before returning a field to the caller.
    model.parameters[:baseline.base]=baseline.parameters[:baseline.base]
    start=model.parameters.copy()
    d=model.basis(model.check_points(),None,True)[1]
    project_update(model,baseline.parameters.copy(),np.eye(model.size),d,start)
    ref,far,_=far_fit(model,prior,baseline)
    anchor=far[:,:model.base]@ref
    design=[measurement_rows(model,j) for j in jets]
    data=[j.estimate.ravel() for j in jets]
    joint_info=np.zeros((2*model.size,2*model.size))
    for _ in range(3):
        H,z,_=material_terms(model,track,far,anchor)
        C=np.kron(H,np.eye(2))
        b=z.ravel().copy()
        joint_info[:]=0.
        for M,V,j in zip(design,data,jets):
            e=M@model.parameters.ravel()-V
            amplitude=np.sqrt(max(0.,e@j.information@e))
            w=strength*j.support/(.085+np.trace(j.information[:2,:2]))
            w*=min(1.,.47/max(amplitude,1e-6))
            contribution=w*(M.T@j.information)
            joint_info+=contribution@M
            b+=contribution@V
        C+=joint_info
        target=np.linalg.solve(C,b).reshape(model.parameters.shape)
        before=model.parameters.copy()
        project_update(model,target,C[::2,::2],d,before)
    quality=float(model.legality())
    if quality<.067:
        model.parameters[:]=start
        quality=float(model.legality())
    return model,dict(jets=len(jets),hessian_rank=int(np.linalg.matrix_rank(joint_info,tol=1e-6)),
                      min_sampled_det=quality)
