"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import ndtr
from chart_fit import basis
from forward_dic import sample
from joint_motion import Curve
from trace_bank import standard

ROOT2PI=np.sqrt(2.*np.pi)

@dataclass
class NativeBlock:
    x: np.ndarray
    prior_distance: np.ndarray
    basis: np.ndarray
    sigma: np.ndarray
    radiance: np.ndarray
    gradient: np.ndarray
    visible: np.ndarray
    target: np.ndarray
    prior_light: np.ndarray

@dataclass
class MaterialLabels:
    points: np.ndarray
    costs: np.ndarray
    weights: np.ndarray
    queries: int
    candidates: np.ndarray
    n_frames: int

def chart_from_offsets(seed, knots, centre, width, source='material_coordinate_partition'):
    y=np.unique(np.r_[seed.ordinates[0],knots,seed.ordinates[-1]])
    c,_,g,_=seed.sample(y)
    return Curve(tuple(y),tuple(c+np.interp(y,knots,centre)),
                 tuple(np.maximum(0.,g+np.interp(y,knots,width))),source)

def grid_sites(curve, obs, mask, *, step=2, lateral=6., maximum=700, block=None):
    h,w=obs.reference.shape
    ys=np.arange(6,h-6,step)
    l,r=curve.edges(ys)
    if block is not None:
        l,r=block.map(l,-1),block.map(r,1)
    bounds=np.linspace(0.,h-1.,h)
    lines=[]
    for p in (l,r):
        order=np.argsort(p[:,1])
        lines.append(np.interp(bounds,p[order,1],p[order,0]))
    base_x=(lines[0]+lines[1])/2.
    radius=np.abs(lines[1]-lines[0])/2.+lateral
    xx,yy=np.meshgrid(np.arange(w),ys)
    bands=(abs(xx-base_x[yy])<=radius[yy])&(xx>=4)&(xx<w-4)&mask[yy,xx]
    points=np.c_[xx[bands],yy[bands]].astype(float)
    if len(points)>maximum:
        idx=np.rint(np.linspace(0,len(points)-1,maximum)).astype(int)
        points=points[idx]
    return points

def common_native(obs, curve, models):
    # These raw integer sites are independent of later candidate charts.
    spatial=[None,*models]
    train=[]; held=[]; final=[]
    for model in spatial:
        train.append(grid_sites(curve,obs,obs.train_mask,block=model))
        held.append(grid_sites(curve,obs,obs.val_mask,block=model,maximum=440))
        final.append(grid_sites(curve,obs,obs.test_mask,block=model,maximum=440))
    return train,held,final

def native_block(image, query, atlas, curve, motion, knots, camera, background):
    if len(query)==0:
        return None, 0
    sigma_y,sigma_x=camera.native_sigma
    covariance=np.diag([sigma_x*sigma_x+1./12.,sigma_y*sigma_y+1./12.])
    pts=[]; good=[]; inverse=[]
    for sign in (-1,1):
        if motion is None:
            x=query
            use=np.ones(len(x),bool)
            F=np.broadcast_to(np.eye(2),(len(x),2,2))
        else:
            x,use,_,_,F=motion.inverse(query,sign if motion.width==0 else None,True)
        use=use&np.all((x>=.9)&(x<=np.asarray(atlas.shape[::-1])-2.),axis=1)
        pts.append(x)
        good.append(use)
        inverse.append(F)
    x=np.asarray(pts)
    flag=np.asarray(good)
    g,d,w,dw=curve.sample(x[:,:,1].ravel())
    g=g.reshape(2,-1);d=d.reshape(2,-1);w=w.reshape(2,-1);dw=dw.reshape(2,-1)
    sign=np.array([1.,-1.])[:,None]
    # The normal coordinate is defined in the reference, not by the apparent
    # target trace at the pixel's row. F is the inverse material Jacobian.
    normal=np.stack((np.ones_like(d),-d+.5*sign*dw),axis=-1)
    J=np.asarray(inverse)
    V=np.einsum('tnij,jk,tnlk->tnil',J,covariance,J)
    Vn=np.einsum('tnij,tnj->tni',V,normal)
    s=np.sqrt(np.maximum(.10,np.einsum('tni,tni->tn',normal,Vn)))
    value,gradient=sample(atlas,x.reshape(-1,2),True)
    radiance=value.reshape(2,-1)
    grads=gradient.reshape(*x.shape)
    projected=np.einsum('tni,tni->tn',grads,-sign[:,:,None]*Vn)/s
    coordinate=sign*(g-x[:,:,0])-.5*w
    b=basis(x[:,:,1],knots)
    return NativeBlock(x,coordinate,b,s,radiance,projected,flag,sample(image,query),
                       np.array([1.,0.,background])),2*len(query)

def optical_design(block,centre,width,jac=False):
    spec=np.stack((centre-.5*width,-centre-.5*width))
    z=(block.prior_distance+np.einsum('bnk,bk->bn',block.basis,spec))/block.sigma
    m=ndtr(z)*block.visible
    d=np.exp(-.5*z*z)/ROOT2PI*block.visible
    sm=m.sum(axis=0)
    cap=np.maximum(1.,sm)
    # A first-order radiance contribution integrates the truncated optical
    # kernel, including the nonzero normal moment of the material shoulder.
    # Limit extrapolation in highly textured or unresolved conditions.
    tilt=np.clip(block.gradient,-.16,.16)
    V=(block.radiance*m+tilt*d).sum(axis=0)
    A=np.c_[V/cap,np.minimum(1.,sm),np.maximum(0.,1.-sm)]
    if not jac:
        return A
    dz=np.concatenate((block.basis*np.array([1.,-1.])[:,None,None],
                       -.5*block.basis),axis=-1)/block.sigma[:,:,None]
    dp=d[:,:,None]*dz
    delta=dp.sum(axis=0)
    dp0=((block.radiance-tilt*z)[:,:,None]*dp).sum(axis=0)
    C=(dp0-A[:,:1]*delta*(sm>1.)[:,None])/cap[:,None]
    M=delta*(sm<1.)[:,None]
    return A,C,M

def light_fit(A, target, prior, weight=None):
    weight=np.ones(len(target)) if weight is None else weight
    scale=max(.8,.013*len(target))
    ridge=scale*np.diag([1.,.7,.92])
    coef=np.linalg.solve(A.T@(weight[:,None]*A)+ridge,
                         A.T@(weight*target)+ridge@prior)
    return coef,ridge

def rho(r, cap):
    m=np.sqrt(1.+(r/cap)**2)
    return cap*cap*(m-1.),r/m

def image_profile(block,centre,width):
    A,C,M=optical_design(block,centre,width,True)
    prior=block.prior_light
    coef,ridge=light_fit(A,block.target,prior)
    # These IRLS steps profile radiometry with the same smooth robust objective.
    for _ in range(4):
        r=A@coef-block.target
        w=1./np.sqrt(1.+(r/.045)**2)
        coef,ridge=light_fit(A,block.target,prior,w)
    p=coef-prior
    e,d=rho(A@coef-block.target,.045)
    loss=(e.sum()+.5*p@ridge@p)/len(A)
    grad=(coef[0]*C+(coef[1]-coef[2])*M).T@d/len(A)
    return loss,grad,coef

def material_partition(obs, curve, panel, models, *, oracle=None):
    """Compare both region-compatible interpretations using the same patch pixels."""
    # A fixed scanner frame avoids inheriting tangents of the unknown interface.
    P=panel.points
    if len(P)==0:
        return MaterialLabels(P,np.empty((0,2)),np.empty(0),0,panel.seeds,len(models))
    steps=np.array([(x,y) for x in (-1.16,-.51,0.,.51,1.16) for y in (-2.,-.8,.8,2.)])
    weight=np.exp(-np.sum((steps/[1.3,2.1])**2,axis=-1)*.5)
    shape=(len(P),panel.seeds.shape[2],len(steps))
    u=sample(obs.reference,(P[:,None,:]+steps).reshape(-1,2)).reshape(len(P),-1)
    ref_active=sample(panel.mask,(P[:,None,:]+steps).reshape(-1,2)).reshape(u.shape)>.90
    all_costs=[];quality=[];queries=0; targets=[]
    for i,m in enumerate(models):
        # The bank has the previous two physical branch positions plus direct
        # existing material tracks. The final centre is refined on a common patch.
        Z=panel.seeds[i]
        Q=Z[:,:,None,:]+steps
        I,V=sample(obs.targets[i],Q.reshape(-1,2),True)
        I=I.reshape(shape)
        V=V.reshape(*shape,2)
        support=(sample(panel.mask,Q.reshape(-1,2)).reshape(shape)>.90)&ref_active[:,None,:]
        inview=((Q>=1.)&(Q<np.asarray(obs.reference.shape[::-1])-2.)).all(axis=-1)
        w=w0=weight*support*inview
        a,s=standard(I,w)
        b,s0=standard(u[:,None,:],w)
        R=a-b
        D=V/s[...,None,None].clip(.018)
        D-=np.sum(D*w[...,None],axis=-2,keepdims=True)/w.sum(axis=-1)[...,None,None].clip(1.)
        H=np.einsum('napi,nap,napj->naij',D,w,D)+.59*np.eye(2)
        rhs=-np.einsum('napi,nap,nap->nai',D,w,R)
        shift=np.linalg.solve(H,rhs[...,None])[...,0]
        shift*=np.minimum(1.,.68/np.linalg.norm(shift,axis=-1).clip(.004))[...,None]
        Q=Q+shift[:,:,None]
        both=(sample(panel.mask,Q.reshape(-1,2)).reshape(shape)>.90)&support
        U=sample(obs.targets[i],Q.reshape(-1,2)).reshape(shape)
        ap,sp=standard(U,weight*both)
        bp,sb=standard(u[:,None],weight*both)
        next_cost=(np.minimum((ap-bp)**2,2.2)*weight*both).sum(axis=-1)/(weight*both).sum(axis=-1).clip(.001)
        old_cost=(np.minimum(R*R,2.2)*w).sum(axis=-1)/w.sum(axis=-1).clip(.001)
        take=(next_cost<old_cost)&(both.sum(axis=-1)>=.84*support.sum(axis=-1))
        err=np.where(take,next_cost,old_cost)
        Z=Z+shift*take[...,None]
        anchor=np.stack((m.map(P,-1),m.map(P,1)),axis=1)
        distance=np.linalg.norm(Z[:,:,None,:]-anchor[:,None,:,:],axis=-1)
        enough=(np.minimum(s,s0)>.014)&(w0.sum(axis=-1)>4.)
        # Marginal/conditional identity losses for each region. All costs
        # retain the same empty state so absent measurements have no signed vote.
        a=err+.19*np.minimum((distance[:,:,0]/.45)**2,3.8)
        b=err+.19*np.minimum((distance[:,:,1]/.45)**2,3.8)
        a=np.minimum(np.where(enough,a,4.).min(axis=1),.84)
        b=np.minimum(np.where(enough,b,4.).min(axis=1),.84)
        if oracle is not None:
            exact,vis=oracle[i]
            is_actual=np.linalg.norm(Z-exact[:,None],axis=-1)<=.45
            di=np.where(is_actual[:,:,None],distance,20.).min(axis=1)
            a=np.where(vis,.84*np.minimum(1.,(di[:,0]/.75)**2),.84)
            b=np.where(vis,.84*np.minimum(1.,(di[:,1]/.75)**2),.84)
        contrast=np.linalg.norm(anchor[:,0]-anchor[:,1],axis=-1)
        q=np.minimum(1.,contrast/.79)*np.maximum(0.,1.-np.minimum(a,b)/.84)
        all_costs.append(np.c_[a,b])
        quality.append(q)
        targets.append(Z)
        queries+=4*np.prod(shape)
    q=np.asarray(quality)
    support=q.sum(axis=0)
    cost=np.sum(np.asarray(all_costs)*q[...,None],axis=0)/support[:,None].clip(.01)
    weights=np.minimum(1.,support/.85)
    return MaterialLabels(P,cost,weights,int(queries),np.asarray(targets),len(models))

def regional_profile(labels,origin,knots,centre):
    if not len(labels.points):
        return 0.,np.zeros_like(centre)
    p=labels.points
    B=basis(p[:,1],knots)
    distance=p[:,0]-origin.sample(p[:,1])[0]
    z=(distance-B@centre)/.31
    w=labels.weights*(np.abs(distance)<6.8)
    # Use a bounded overlap region. Single patch evidence is weighted once
    # per material center, even when multiple destination candidates agree.
    signed=labels.costs[:,1]-labels.costs[:,0]
    p=ndtr(z)
    return (w*(labels.costs[:,0]+p*signed)).sum()/max(1.,w.sum()), \
           -B.T@(w*signed*np.exp(-.5*z*z))/(.31*ROOT2PI*max(1.,w.sum()))

def infer_partition(obs, curve, models, steps, camera, labels, *, trace_weight=.64, rounds=25, limit=1.7, smooth_prior=.00016, atlas=None):
    start=monotonic()
    h=obs.reference.shape[0]
    knots=np.linspace(6.,h-7.,12 if h<220 else 23)
    k=len(knots)
    positive=curve.gap>.34
    y=np.linspace(10.,h-11.,67)
    c,_,g,_=curve.sample(y)
    texture=gaussian_filter(obs.reference,.24) if atlas is None else atlas
    if positive:
        # Initial brightness comes from nominal centers. It is weakly
        # regularized and then profiled on the fixed native pixels.
        beta=float(np.clip(np.quantile(sample(obs.reference,np.c_[c,y]),.43),.05,.62))
    else:
        beta=.29
    blocks=[]; inverses=0
    for i,(im,q,m) in enumerate(zip([obs.reference,*obs.targets],steps,[None,*models])):
        if i==0 and not positive:
            continue
        a,n=native_block(im,q,texture,curve,m,knots,camera,beta)
        if a is not None:
            blocks.append(a)
            inverses+=n
    dm=np.diff(np.eye(k),n=2,axis=0)
    d1=np.diff(np.eye(k),axis=0)
    S=.00016*(dm.T@dm)+.000021*(d1.T@d1)+.0000035*np.eye(k)
    G=.00022*(dm.T@dm)+.00012*np.eye(k)
    bend=dm@curve.sample(knots)[0]
    count=0
    quotient=trace_weight*.0012
    def cost(par):
        nonlocal count
        count+=1
        x,w=np.split(par,2)
        value=.5*(x@S@x+w@G@w)
        curvature=bend+dm@x
        value+=.5*smooth_prior*(curvature@curvature-bend@bend)
        derivative=np.r_[S@x+smooth_prior*dm.T@curvature,G@w]
        for item in blocks:
            e,j,_=image_profile(item,x,w)
            value+=e/max(1,len(blocks))
            derivative+=j/max(1,len(blocks))
        a,b=regional_profile(labels,curve,knots,x)
        value+=quotient*a
        derivative[:k]+=quotient*b
        return value,derivative
    x=np.zeros(2*k)
    extent=min(4.5,limit/camera.pitch)
    gap=curve.sample(knots)[2]
    bounds=[(-extent,extent)]*k+[(max(-min(1.05,extent),-.94*float(v)),min(1.,extent))
                                 if positive else (0.,0.) for v in gap]
    init=cost(x)[0]
    sol=minimize(cost,x,jac=True,method='L-BFGS-B',bounds=bounds,
             options=dict(maxiter=rounds,maxfun=rounds+18,ftol=3e-10,gtol=4e-7))
    xx,w=np.split(sol.x,2)
    G1=chart_from_offsets(curve,knots,xx,w)
    profile=dict(value=float(sol.fun),original=float(init),steps=int(sol.nit),objective_calls=count,
                 valid=True,native_pixels=sum(len(x.target) for x in blocks),analytic_inverse_queries=inverses,
                 material_queries=labels.queries,learned_centre=xx.tolist(),learned_width=w.tolist(),
                 knots=knots.tolist(),seconds=monotonic()-start)
    return G1,profile

@dataclass
class FixedPanel:
    points: np.ndarray
    seeds: np.ndarray
    mask: np.ndarray
    lk_calls: int

def fixed_lattice(obs,graph,curve,models,smooth,mask=None):
    from graph_tracks import direction_image, transfer, u8

    H,W=obs.reference.shape
    mask=obs.train_mask if mask is None else mask
    # The reference sampling lattice is anchored to the physical image. The
    # inherited curve delimits a search region, not each station or its side.
    y=np.arange(7,H-6,4 if H<260 else max(4,H//170))
    x=np.arange(4,W-4,dtype=float)+.31
    yy,xx=np.meshgrid(y,x,indexing='ij')
    c,_,g,_=curve.sample(y)
    region=abs(xx-c[:,None])<=6.7+.5*g[:,None]
    region&=mask[yy, xx.astype(int)]
    p=np.c_[xx[region],yy[region]]
    if len(p)>740:
        p=p[np.rint(np.linspace(0,len(p)-1,740)).astype(int)]
    choices=[]
    R=u8(obs.reference)
    previous=None
    for i, (frame,m,q) in enumerate(zip(obs.targets,models,smooth)):
        if len(p)==0:
            choices.append(np.empty((0,8,2)))
            continue
        a,b=m.map(p,-1),m.map(p,1)
        flow=transfer(graph.flow[i],p)[0]
        F=u8(frame)
        direct=direction_image(R,F,p,flow)
        if i:
            approx=transfer(graph.temporal[i-1],previous)[0]
            chain=direction_image(u8(obs.targets[i-1]),F,previous,approx)
        else:
            chain=direct
        previous=chain
        c=.5*(a+b)
        choices.append(np.stack((a,b,direct,chain,q.map(p),flow,c+[0.,.68],c-[0.,.68]),axis=1))
    return FixedPanel(p,np.asarray(choices),mask.astype(float),max(0,2*len(choices)-1) if len(p) else 0)
