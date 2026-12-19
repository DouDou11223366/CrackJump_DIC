"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import time
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.interpolate import RegularGridInterpolator
from graph_tracks import transfer
from discovery import follow, profile
from joint_motion import Curve
from joint_evidence import interval_fit
from forward_dic import sample

@dataclass
class Search:
    y: np.ndarray
    x: np.ndarray
    gap: np.ndarray
    opening: np.ndarray
    motion: np.ndarray
    material: np.ndarray
    target_ridge: np.ndarray
    curves: list
    counts: dict

def difference(record,p,offset):
    lm,ql=transfer(record,p-offset)
    rm,qr=transfer(record,p+offset)
    base=(2.*np.asarray(offset))@record[0][:,:2].T
    return rm-lm-base,.5*(lm+rm),np.sqrt(np.clip(ql*qr,0.,1.))

def confidence_strip(im,p,width):
    left=.65*sample(im,p-[width,0])+.35*sample(im,p-[1.7*width,0])
    right=.65*sample(im,p+[width,0])+.35*sample(im,p+[1.7*width,0])
    v=sample(im,p)
    return np.minimum(left,right)-v, v

def darkness(im,p,ratio):
    runs=[confidence_strip(im,p,d*ratio) for d in (2.25,3.7,6.1,9.)]
    return np.max([r[0] for r in runs],axis=0),runs[0][1]

def luminance_factor(image,values):
    low,high=np.quantile(image,[.06,.35])
    return np.clip((high-values)/max(high-low,.052),0.,1.40)

def point_lattice(graph,z,t,p,r):
    x,y,step=graph.lattice
    lt=z[t]
    d=graph.bank[t,np.arange(len(lt)),lt]-graph.points@graph.affine[t][:,:2].T-graph.affine[t][:,2]
    c=np.exp(-np.min(graph.cost[t,:,:-1],axis=1)/.48)*(lt!=graph.bank.shape[2]-1)
    args=(y,x)
    weight=RegularGridInterpolator(args,c.reshape(len(y),len(x)),bounds_error=False,fill_value=0.)
    motion=RegularGridInterpolator(args,(d*c[:,None]).reshape(len(y),len(x),2),bounds_error=False,fill_value=0.)
    left,right=(p-[r,0])[:,::-1],(p+[r,0])[:,::-1]
    a,b=weight(left),weight(right)
    diff=motion(right)/np.maximum(b[:,None],.13)-motion(left)/np.maximum(a[:,None],.13)
    return diff,np.sqrt(a*b)

def fit_curve(search,reference,score,source,opening_prior=None):
    h,w=reference.shape
    y,x=search.y,search.x
    raw=follow(score,x,y,max_slope=min(1.8,max(1.05,w/h)),step_penalty=.175)
    raw=gaussian_filter1d(raw.astype(float),.65)
    knots=np.linspace(0.,h-1,min(17,max(11,h//13)))
    path=np.interp(knots,y,raw)
    sm=gaussian_filter(reference,(max(.85,h/600),max(.57,w/1700)))
    widths=np.zeros(len(y))
    yc=raw.copy()
    ratio=max(1.,w/560)
    if opening_prior is not None:
        slope=np.gradient(raw,y)
        for i,(a,b) in enumerate(zip(y,raw)):
            lx,p=profile(sm,a,b,slope[i],max(10,int(13*ratio)))
            c=len(p)//2
            lo0,hi0=max(0,c-round(2*ratio)),min(len(p),c+round(2*ratio)+1)
            k=lo0+int(np.argmin(p[lo0:hi0]))
            shoulder=min(np.quantile(p[:c//2],.66),np.quantile(p[-c//2:],.66))
            depth=shoulder-p[k]
            if depth<.075 or p[k]>np.quantile(sm,.085)+.028 or opening_prior[i]<.40:
                continue
            threshold=p[k]+.48*depth
            j,m=k,k
            while j>0 and p[j]<threshold:
                j-=1
            while m<len(p)-1 and p[m]<threshold:
                m+=1
            if j==0 or m==len(p)-1 or m-j>16*ratio:
                continue
            l=lx[j]+(p[j]-threshold)/max(p[j]-p[j+1],1e-6)
            r=lx[m]-(p[m]-threshold)/max(p[m]-p[m-1],1e-6)
            widths[i]=max(0.,r-l-.54*ratio)
            yc[i]=b+.5*(l+r)
        if np.count_nonzero(widths>=.7*ratio)>=max(5,len(y)//7):
            widths=gaussian_filter1d(widths,.69)
            path=np.interp(knots,y,gaussian_filter1d(yc,.65))
        else:
            widths[:]=0.
    return Curve(tuple(knots),tuple(path),tuple(np.interp(knots,y,widths)),source)

def rows_at(scan,field,path):
    index=np.searchsorted(scan.x,path)
    index=np.clip(index,1,len(scan.x)-1)
    frac=np.clip((path-scan.x[index-1])/(scan.x[index]-scan.x[index-1]),0.,1.)
    r=np.arange(len(path))
    if field.ndim==3:
        frac=frac[:,None]
    return (1-frac)*field[r,index-1]+frac*field[r,index]

def search(reference,targets,graph,z):
    start=time.monotonic()
    h,w=reference.shape
    ratio=max(1.,w/560.)
    y=np.linspace(max(6.,.035*h),min(h-7.,.965*h),min(83,max(37,h//3)))
    x=np.arange(max(11.,.050*w),min(w-11.,.95*w),max(.85,w/325.))
    yg,xg=np.meshgrid(y,x,indexing='ij')
    p=np.c_[xg.ravel(),yg.ravel()]
    kernel=(.95,max(.65,1.20*ratio/(x[1]-x[0])))
    dim=xg.shape
    sr=gaussian_filter(reference,(max(.92,h/630.),max(.60,w/1600.)))
    d0,l0=darkness(sr,p,ratio)
    ref=np.maximum(0.,d0-.023)*luminance_factor(sr,l0)
    reference_gap=gaussian_filter(ref.reshape(dim),kernel)
    edge=[]
    jumps=[]
    links=[]
    for t,(image,rec) in enumerate(zip(targets,graph.flow)):
        u2,m2,q2=difference(rec,p,[2.7*ratio,0.])
        u5,m5,q5=difference(rec,p,[5.8*ratio,0.])
        u13,m13,q13=difference(rec,p,[12.8*ratio,0.])
        near=.38*u2+.62*u5
        wide=(.38*2.7+.62*5.8)/12.8
        delta=(near-wide*u13)/(1.-wide)
        scale=1./max(ratio,1.)
        # Truncated support caused by camera motion is missing information.
        # Keeping both sides inside the overlapping views avoids a spurious
        # crack along the crop boundary of a translated or occluded image.
        border=np.minimum.reduce((p[:,0]-15.*ratio,w-1-p[:,0]-15.*ratio,
                                  m13[:,0]-15.*ratio,w-1-m13[:,0]-15.*ratio))
        available=np.clip(border*scale/3.,0.,1.)
        conf=np.maximum(.19,(q2*q5*q13)**.25)*available
        align=np.einsum('ij,ij->i',delta,u13)/np.maximum(.12,np.linalg.norm(delta,axis=1)*np.linalg.norm(u13,axis=1))
        delta*=((.66+.34*np.clip(align,0.,1.))*conf)[:,None]
        diff,q=point_lattice(graph,z,t,p,max(5.,graph.lattice[2]*.70))
        broad=point_lattice(graph,z,t,p,max(13.,graph.lattice[2]*1.85))[0]
        frac=max(5.,graph.lattice[2]*.70)/max(13.,graph.lattice[2]*1.85)
        detail=np.linalg.norm(diff-frac*broad,axis=1)*q*available
        native=gaussian_filter(image,(max(.93,h/620.),max(.59,w/1700.)))
        a,b=darkness(native,m5,ratio)
        cc,dd=darkness(native,m13,ratio)
        ddice,dl=darkness(native,m2,ratio)
        a=np.maximum(.75*cc*luminance_factor(native,dd),np.maximum(a*luminance_factor(native,b),.88*ddice*luminance_factor(native,dl)))
        # A target valley needs local narrowing or a reliable material-side
        # contrast. Persistent reference darkness alone does not imply opening.
        ridge=np.maximum(0.,a-.68*ref-.019)*np.maximum(.48,np.sqrt(q5*q13))*available
        edge.append(gaussian_filter(ridge.reshape(dim),kernel))
        jumps.append(gaussian_filter(delta.reshape(*dim,2),(*kernel,0.)))
        links.append(gaussian_filter(detail.reshape(dim),kernel))
    motion=np.array(jumps)
    target=np.array(edge)
    material=np.array(links)
    jump=np.mean(np.linalg.norm(motion,axis=-1),axis=0)
    graph_score=np.mean(material,axis=0)
    ab=np.max(target,axis=0)
    tb=.65*ab+.35*np.mean(target,axis=0)
    normalized=lambda a,lo,p: np.clip((a-np.quantile(a,.60))/max(lo,np.quantile(a,p)-np.quantile(a,.60)),0.,3.)
    j=normalized(jump,.36*ratio,.94)
    s=normalized(graph_score,.48*ratio,.94)
    m=normalized(tb,.035,.96)
    r=normalized(reference_gap,.038,.96)
    # A ridge must stay close to measured material and will receive no special
    # preference for agreeing with the previous interface.
    score=.97*j+.34*s+.62*m+.30*r
    independent=.90*m+.96*r+.17*j
    result=Search(y,x,reference_gap,target,motion,material,tb,[],dict())
    baseline=fit_curve(result,reference,score,'full_chart_relative_material_motion')
    ref_strength=rows_at(result,r,baseline.sample(y)[0])
    new=fit_curve(result,reference,score+.50*r,'full_chart_relative_material_motion',ref_strength)
    if new.gap<.7:
        new=baseline
    independent_seed=fit_curve(result,reference,independent,'reference_or_target_dual_edge')
    cue=rows_at(result,r,independent_seed.sample(y)[0])
    a=fit_curve(result,reference,independent,'reference_or_target_dual_edge',cue)
    sep=np.median(abs(a.sample(y)[0]-new.sample(y)[0]))
    options=[new]
    evidence=rows_at(result,np.maximum(tb,reference_gap),a.sample(y)[0])
    if (sep>1.25*ratio or abs(a.gap-new.gap)>.80*ratio) and np.mean(evidence>.054)>=.22:
        options.append(a)
    result.curves=options
    result.counts=dict(scan_pixels=len(p), optical_appearance_samples=int(len(p)*16*(1+3*len(targets))),
                       flow_queries=int(len(p)*6*len(targets)),seconds=time.monotonic()-start,
                       curve_sep=float(sep),ridge_quantiles=dict(motion=np.quantile(jump,[.50,.90,.99]).tolist(),
                       opening=np.quantile(tb,[.50,.90,.99]).tolist(), reference=np.quantile(ref,[.50,.90,.99]).tolist()))
    return result

def activity(scan,curve,shape):
    y=scan.y
    x,s,g,_=curve.sample(y)
    n=np.c_[np.ones(len(s)),-s]/np.sqrt(1+s*s)[:,None]
    t=np.c_[-n[:,1],n[:,0]]
    intervals=[]
    rows=[]
    ratio=max(1.,shape[1]/560.)
    for a,d,l in zip(scan.opening,scan.motion,scan.material):
        delta=rows_at(scan,d,x)
        normal=(delta*n).sum(axis=1)
        shear=(delta*t).sum(axis=1)
        motion=np.hypot(normal,shear)
        mp=rows_at(scan,l,x)
        ep=rows_at(scan,a,x)
        base=np.clip((motion-.31*ratio)/(.99*ratio),0,2.)
        local=np.clip((mp-.52*ratio)/(1.6*ratio),0.,1.1)
        open_signal=np.clip((ep-.030)/.091,0.,2.)
        ref_open=np.clip((g-.68*ratio)/(2.6*ratio),0.,1.)
        # Inactive ends retain elastic motion. A spatially extended opening
        # must be supported by both local brightness and side displacement.
        channel=np.maximum(.86*base+.22*local,.79*open_signal+.19*np.maximum(normal,0.)/ratio)
        evidence=gaussian_filter1d(channel+.32*ref_open-.34,.65)
        interval=interval_fit(y,evidence,shape)
        intervals.append(interval)
        rows.append(dict(ordinates=y.tolist(),normal=normal.tolist(),tangent=shear.tolist(),
                         localized_motion=motion.tolist(),contrast=ep.tolist(),profile=evidence.tolist(),
                         intervals=interval.to_dict()))
    return intervals,rows

def local_profile(reference,targets,graph,curve,scan):
    """Fit curve ordinates to a profiled two-transport image likelihood.

    Each candidate is compared on the same native reference strips. Side
    transport and affine brightness are learned outside the profile strip.
    The profile uses differences of robust residuals, so raw image levels
    alone cannot favor a cut.
    """
    h,w=reference.shape
    ratio=max(1.,w/570.)
    y=np.linspace(9.,h-10.,min(55,max(37,h//4)))
    yc,gradient,gap,_=curve.sample(y)
    offsets=ratio*np.linspace(-3.45,3.45,19)
    dx=ratio*np.linspace(-6.,6.,31)
    dy=ratio*np.linspace(-3.0,3.0,7)
    yy=(y[:,None,None]+dy[None,:,None])+np.zeros((1,1,len(dx)))
    xx=yc[:,None,None]+gradient[:,None,None]*dy[None,:,None]+dx[None,None,:]
    local=np.stack((xx,yy),axis=-1)
    ref=gaussian_filter(reference,(.48,.48))
    values=sample(ref,local.reshape(-1,2)).reshape(xx.shape)
    ll=np.zeros((len(y),len(offsets)))
    evidence=np.zeros(len(y))
    cutoff=3.9*ratio
    for image,record in zip(targets,graph.flow):
        sm=gaussian_filter(image,(.34,.34))
        p=np.c_[yc,y]
        moved=[]
        cert=[]
        for side in (-1.,1.):
            d=side*np.array([5.6,8.6,12.6])*ratio+.5*gap[:,None]*side
            q=p[:,None,:]+np.stack((d,np.zeros_like(d)),axis=-1)
            image_xy,qf=transfer(record,q.reshape(-1,2))
            image_xy=image_xy.reshape(*q.shape)
            # Deformation slope and intercept are fitted within one material
            # half; the opposite material never supplies the slope.
            dx0=(image_xy[:,2]-image_xy[:,1])/(d[:,2]-d[:,1])[:,None]
            dx0=.64*dx0+.36*record[0][:,:2][:,0]
            phi=np.clip(dx0-record[0][:,:2][:,0],-.2,.2)
            base=.69*(image_xy[:,0]-q[:,0]@record[0][:,:2].T)+.31*(image_xy[:,1]-q[:,1]@record[0][:,:2].T)
            total=local@record[0][:,:2].T+base[:,None,None,:]+np.clip(xx-yc[:,None,None],-8*ratio,8*ratio)[...,None]*phi[:,None,None,:]
            pred=sample(sm,total.reshape(-1,2)).reshape(xx.shape)
            overlap=(total[...,0]>4)&(total[...,0]<w-5)&(total[...,1]>4)&(total[...,1]<h-5)
            exterior=side*dx>cutoff
            a=values[:,:,exterior]
            b=pred[:,:,exterior]
            means=a.mean(axis=(1,2),keepdims=True)
            gain=np.clip(((a-means)*(b-b.mean(axis=(1,2),keepdims=True))).mean(axis=(1,2))/
                         (np.var(b,axis=(1,2))+.003),.72,1.30)
            exp=(a-gain[:,None,None]*b).mean(axis=(1,2))
            residual=values-pred*gain[:,None,None]-exp[:,None,None]
            err=np.minimum((residual/.075)**2,3.4)
            moved.append(err)
            cert.append(np.mean(qf.reshape(d.shape),axis=1)*np.mean(overlap[:,:,exterior],axis=(1,2)))
        lhs,rhs=moved
        rel=.5*(lhs-rhs).mean(axis=1)
        # Exterior contrast constrains this local fit even when both warps
        # give similar photometry at the interface.
        support=np.minimum(np.maximum(0.,np.mean(rel[:,dx>cutoff],axis=1)),
                           np.maximum(0.,np.mean(-rel[:,dx< -cutoff],axis=1)))
        conf=np.sqrt(cert[0]*cert[1])*np.clip(support/.24,.0,1.)
        evidence+=conf
        for index,shift in enumerate(offsets):
            ramp=np.clip(.5+.5*(dx-shift)/(.62*ratio),0.,1.)
            loss=(ramp[None,:]*rel).mean(axis=1)
            ll[:,index]+=conf*loss
    ll=np.divide(ll,np.maximum(1.,evidence)[:,None])
    ll=gaussian_filter(ll,(1.2,.34))
    ll-=ll[:,len(offsets)//2,None]
    score=ll-.023*(offsets[None,:]/(2.0*ratio))**2
    off=follow(score,offsets,y,max_slope=.42,step_penalty=.070)
    off=gaussian_filter1d(off.astype(float),1.07)
    strength=gaussian_filter1d(np.clip(evidence/.55,0.,1.),1.1)
    width_allowed=np.clip(1.-gap/(1.05*ratio),0.,1.)
    off*=strength*width_allowed
    out=Curve(curve.ordinates,tuple(np.asarray(curve.centers)+np.interp(curve.ordinates,y,off)),
              curve.openings,curve.source+'_profiled_sides')
    stat=dict(median_shift=float(np.median(abs(off))),max_shift=float(np.max(abs(off))),
              rows_with_warp_contrast=int(np.sum(evidence>.28)),photo_samples=int(3*len(targets)*values.size),
              common_reference_locations=values.size,offset_trial_count=len(offsets),ordinates=y.tolist(),
              offsets=off.tolist(),support=evidence.tolist())
    return out,stat
