"""Numerical kernel for reference-coordinate discontinuous DIC."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from joint_motion import Curve
from discovery import follow, stripe_trace
from forward_dic import sample

def dense_flow(reference,targets):
    h,w=reference.shape
    scale=min(1.,520/max(h,w))
    size=(int(round(w*scale)),int(round(h*scale)))
    def prepare(im):
        v=np.asarray(np.clip(im,0,1)*255,dtype=np.uint8)
        return cv2.resize(v,size,interpolation=cv2.INTER_AREA) if scale<1 else v
    a=prepare(reference)
    solver=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    solver.setFinestScale(0)
    solver.setPatchSize(8)
    solver.setPatchStride(4)
    solver.setVariationalRefinementIterations(4)
    flow=[]
    for image in targets:
        b=prepare(image)
        u=solver.calc(a,b,None)
        back=solver.calc(b,a,None)
        grid_y,grid_x=np.indices(a.shape,dtype=np.float32)
        gx=grid_x+u[:,:,0]
        gy=grid_y+u[:,:,1]
        rev=cv2.remap(back,gx,gy,cv2.INTER_LINEAR)
        err=np.linalg.norm(rev+u,axis=-1)
        inside=(gx>3)&(gx<a.shape[1]-4)&(gy>3)&(gy<a.shape[0]-4)
        confidence=np.exp(-.5*(err/max(.45,1.2*scale))**2)*inside
        flow.append((u.astype(float)/scale,confidence.astype(float),scale))
    return flow

def gather(record,xy):
    u,q,s=record
    z=xy*s
    return np.c_[sample(u[:,:,0],z),sample(u[:,:,1],z)],sample(q,z)

def dense_ridge(obs,flow,old,local=False):
    h,w=obs.reference.shape
    small=max(h,w)<400
    y=np.linspace(.045*h,.955*h,min(52,max(28,h//4)))
    x=np.arange(max(10,int(.12*w)),min(w-10,int(.88*w)),max(1,round(w/240)))
    yy,xx=np.meshgrid(y,x,indexing='ij')
    p=np.c_[xx.ravel(),yy.ravel()]
    ratio=1. if small else max(1.55,w/500)
    r0=max(3.25,4.15*ratio)
    r1=2.6*r0
    primary=np.zeros_like(yy)
    second=np.zeros_like(yy)
    for record,b in zip(flow,obs.targets):
        u,q=gather(record,p)
        ul,av=gather(record,p-[r0,0])
        ur,bv=gather(record,p+[r0,0])
        ua,qa=gather(record,p-[r1,0])
        ub,qb=gather(record,p+[r1,0])
        dv=ur-ul
        dx=ub-ua
        aligned=(np.sum(dv*dx,axis=1)+1e-3)/(np.maximum(.15,np.linalg.norm(dv,axis=1)*np.linalg.norm(dx,axis=1)))
        reliable=np.sqrt(np.clip(av*bv*qa*qb,0,1))*np.clip(aligned,.20,1.)
        contrast=np.linalg.norm(dv-(r0/r1)*dx,axis=1)*reliable
        contrast=np.clip(contrast,0,5.5*ratio)
        primary+=contrast.reshape(yy.shape)
        target=p+u
        # Require a change in the dark ridge from the matched reference.
        def valley(image,pos):
            return np.minimum(sample(image,pos-[r0,0]),sample(image,pos+[r0,0]))-sample(image,pos)
        sm=gaussian_filter(b,(max(.8,h/700),max(.63,w/1100)))
        sr=gaussian_filter(obs.reference,(max(.8,h/700),max(.63,w/1100)))
        v=np.maximum(0.,valley(sm,target)-.65*np.maximum(0,valley(sr,p)))
        second+=(v*q).reshape(yy.shape)
    field=gaussian_filter(primary/max(1,len(flow)),(1.,1.0))
    dark=gaussian_filter(second/max(1,len(flow)),(1.,1.25))
    floor=np.quantile(field,.78,axis=1,keepdims=True)
    normal=np.maximum(.19,.85*np.quantile(field,.96,axis=1,keepdims=True))
    darknorm=np.maximum(.031,np.quantile(dark,.96,axis=1,keepdims=True))
    score=(field-floor)/normal+.26*np.clip(dark/darknorm,0,2.)
    cx=old.sample(y)[0]
    offset=xx-cx[:,None]
    span=max(12.,w*(.11 if small else .049))
    score-=((.34 if small else .60)*(offset/span)**2)
    if local or old.gap>1.:
        radius=(6.5 if small else max(8.,.012*w)) if local else (9.5 if small else max(15.,w*.019))
        score-=2.3*np.maximum(0.,abs(offset)/radius-1.)**2
    path=follow(score,x,y,max_slope=max(1.15,min(2.,w/h)),step_penalty=.16)
    path=gaussian_filter1d(path.astype(float),.81)
    raw=sample(field,np.c_[np.interp(path,x,np.arange(len(x))),np.arange(len(y))])
    strength=np.maximum(.15,np.clip(raw/np.maximum(.13,normal[:,0]),0,1.2))
    knots=np.linspace(0,h-1,min(13, max(8,int(h/20))))
    yy0=np.interp(knots,y,path)
    baseline=old.sample(knots)[0]
    wt=np.interp(knots,y,strength)
    second_difference=np.diff(np.eye(len(knots)),n=2,axis=0)
    regular=.34*second_difference.T@second_difference
    old_weight=.10 if small else .28
    c=np.linalg.solve(np.diag(wt+old_weight)+regular,wt*yy0+old_weight*baseline)
    g=old.sample(knots)[2]
    return Curve(tuple(knots),tuple(c),tuple(g),'local_material_motion_ridge'),dict(
        station_y=y.tolist(),path=path.tolist(),strength=strength.tolist(),
        pixel_queries=int(len(flow)*len(p)*5),dense_pyramid_pixels=int(sum(np.prod(a.shape[:2])*2 for a,_,_ in flow)))

def refine_source_edges(reference,curve,mask):
    """Use aligned left/right edge observations to refine center and width."""
    prior_gap=curve.gap
    if prior_gap<.8:
        return curve,0
    h,w=reference.shape
    rec=stripe_trace(reference,curve,mask,max(3.8,.009*w))
    if rec is None:
        return curve,0
    cs=curve.sample(rec.y)[0]
    keep=rec.reliable&(abs(cs-rec.x)<max(3.5,.008*w))
    if keep.sum()<5:
        return curve,int(len(rec.y))
    y=np.asarray(curve.ordinates)
    c,_,g,_=curve.sample(y)
    yy=rec.y[keep]
    found_c=np.interp(y,yy,rec.x[keep])
    found_w=np.interp(y,yy,rec.gap[keep])
    sep=np.min(abs(y[:,None]-yy),axis=1)
    weight=.78*np.exp(-.5*(sep/max(5,h*.045))**2)
    a=c+weight*np.clip(found_c-c,-max(2.,.007*w),max(2.,.007*w))
    z=np.maximum(0.,g+weight*np.clip(found_w-.65-g,-2.3,2.3))
    return Curve(tuple(y),tuple(a),tuple(z),'local_dual_edge_profile'),int(len(rec.y))

def geometry_support(curve,flow,shape,y):
    h,w=shape
    ref=np.c_[curve.sample(y)[0],y]
    rr=max(4.0,w*.011)
    numbers=[]
    for rec in flow:
        a,qa=gather(rec,ref-[rr,0])
        b,qb=gather(rec,ref+[rr,0])
        u,qu=gather(rec,ref-[rr*2.5,0])
        v,qv=gather(rec,ref+[rr*2.5,0])
        values=np.linalg.norm(b-a-.40*(v-u),axis=1)*np.sqrt(qa*qb*qu*qv)
        numbers.append(np.clip(values,0.,6.0))
    return float(np.mean(numbers))
