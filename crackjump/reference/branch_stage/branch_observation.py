"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, spline_filter
from scipy.spatial import cKDTree
from forward_dic import grid, sample
from joint_motion import Curve

@dataclass
class Observation:
    cost: np.ndarray
    supported: np.ndarray
    separating: np.ndarray
    motion_distance: np.ndarray
    noise: float
    exposure: list

def robust(e):
    return np.minimum(5.,2.*(np.sqrt(1.+np.square(e))-1.))

def cubic(image, points):
    return map_coordinates(image,points.T[::-1],order=3,mode='nearest',prefilter=False)

def map_both(model,points):
    parts=[[],[]]
    for i in range(0,len(points),4096):
        X=points[i:i+4096]
        for j,side in enumerate((-1,1)):
            parts[j].append(model.map(X,side))
    return np.stack([np.concatenate(a) for a in parts],axis=1)

def available(P,shape,mask=None):
    in_frame=((P>=2.).all(axis=1)&(P<np.asarray(shape[::-1])-3.).all(axis=1))
    return in_frame if mask is None else in_frame&(sample(mask,P)>=2.05)

def exposure(reference,target,model,mask,camera):
    X=grid(reference.shape,max(3,round(min(reference.shape)/47)),5)
    P=map_both(model,X)
    common=available(X,reference.shape,mask)
    common&=available(P[:,0],reference.shape,mask)&available(P[:,1],reference.shape,mask)
    common&=np.linalg.norm(P[:,1]-P[:,0],axis=1)*camera.pitch<.21
    A=np.c_[sample(reference,X[common]),np.ones(np.count_nonzero(common))]
    b=sample(target,P[common,0])
    scale=max(.021,2.*camera.noise)
    prior=np.array([1.,0.])
    if len(b)<18:
        return prior,max(.033,scale)
    G=np.diag([.22,.18])
    coef=prior
    for _ in range(4):
        e=A@coef-b
        w=1./np.sqrt(1.+(e/scale)**2)
        coef=np.linalg.solve(A.T@(w[:,None]*A)+G,A.T@(w*b)+G@prior)
    e=A@coef-b
    noise=max(.023,2.2*camera.noise,1.4826*np.median(abs(e-np.median(e))))
    return coef,noise

def photo_observation(ref,tar,ref_coeff,tar_coeff,model,X,mask,camera):
    eta,sigma=exposure(ref,tar,model,mask,camera)
    Q=map_both(model,X)
    usable=available(X,ref.shape,mask)
    for s in (0,1):
        usable&=available(Q[:,s],ref.shape,mask)
    tr=cubic(tar_coeff,Q.reshape(-1,2)).reshape(-1,2)
    expected=np.c_[cubic(ref_coeff,X),np.ones(len(X))]@eta
    tension=np.linalg.norm(Q[:,1]-Q[:,0],axis=1)*camera.pitch
    sep=np.abs(tr[:,1]-tr[:,0])/sigma
    reliability=np.minimum(1.,tension/.55)
    cost=robust((tr-expected[:,None])/sigma)*reliability[:,None]
    cost[~usable]=0.
    separating=usable&(tension>=.18)&(sep>=.55)
    return Observation(cost,usable,separating,tension,sigma,eta.tolist())

def track_observation(track,model,X,mask,pitch):
    if not len(track.reference):
        return np.zeros((len(X),2))
    height,width=mask.shape
    mask=mask.astype(float)
    P,Q=track.reference,track.target
    good=(sample(mask,P)>.94)&(sample(mask,Q)>.94)&(track.quality>.015)
    good&=((Q>=2.).all(axis=1)&(Q<=[width-3,height-3]).all(axis=1))
    if not np.any(good):
        return np.zeros((len(X),2))
    P,Q,q=P[good],Q[good],track.quality[good]
    M=map_both(model,P)
    tension=np.linalg.norm(M[:,1]-M[:,0],axis=1)*pitch
    weight=q*np.minimum(1.,tension/.65)
    size=min(len(P),6)
    scope=np.array([1.55,2.60])/np.sqrt(pitch)
    distances,idx=cKDTree(P/scope).query(X/scope,k=size)
    if size==1:
        distances,idx=distances[:,None],idx[:,None]
    W=np.exp(-.5*distances**2)*weight[idx]
    E=robust(np.linalg.norm(M-Q[:,None],axis=2)*pitch/.43)
    common=np.sum(W,axis=1).clip(.56)
    return np.einsum('nm,nms->ns',W,E[idx])/common[:,None]

class BranchLattice:
    """Competing label evidence measured before proposing a boundary."""
    def __init__(self,obs,models,camera,split='train',mesh=.25):
        self.shape=obs.reference.shape
        self.camera=camera
        self.mask=getattr(obs,split+'_mask') if split else None
        mask=None if self.mask is None else distance_transform_edt(self.mask)
        H,W=self.shape
        self.x=np.arange(4.,W-4.,max(mesh,(W-8.)/2200))
        self.y=np.r_[0.,np.arange(5.,H-4.,3.),H-1.]
        yy,xx=np.meshgrid(self.y,self.x,indexing='ij')
        self.P=np.c_[xx.ravel(),yy.ravel()]
        self.models=models
        self.reference=obs.reference
        self.ref_coeff=spline_filter(gaussian_filter(obs.reference,.24))
        items=[];traces=[];coefficients=[];targets=[]
        for t,m,track in zip(obs.targets,models,obs.tracks):
            b=spline_filter(gaussian_filter(t,.24))
            items.append(photo_observation(obs.reference,t,self.ref_coeff,b,m,self.P,mask,camera))
            coefficients.append(b)
            targets.append(t)
            common_mask=self.mask if split else np.ones(self.shape,bool)
            traces.append(track_observation(track,m,self.P,common_mask,camera.pitch))
        if not items:
            raise ValueError('At least one target state is needed.')
        self.frames=items
        self.traces=traces
        self.target_coeff=coefficients
        self.targets=targets
        self.frame_count=len(items)

    def evidence(self,frames=None,material=False):
        ids=list(range(self.frame_count)) if frames is None else list(frames)
        photo=sum(self.frames[i].cost for i in ids)
        supported=np.sum([self.frames[i].supported for i in ids],axis=0)
        separating=np.sum([self.frames[i].separating for i in ids],axis=0)
        value=photo+(sum(self.traces[i] for i in ids)*.48 if material else 0.)
        shape=(len(self.y),len(self.x))
        return (value/len(ids)).reshape(*shape,2),supported.reshape(shape),separating.reshape(shape)

    def curve(self,seed,frames=None,material=False):
        e,_,separating=self.evidence(frames,material)
        X,Y=self.x,self.y
        h,n=len(Y),len(X)
        dx=X[1]-X[0]
        pitch=self.camera.pitch
        c,_,w,_=seed.sample(Y)
        # The same lattice supports the complete left / gap / right path.
        z=np.pad(np.cumsum(e[:,:,0]-e[:,:,1],axis=1)*dx,((0,0),(0,1)))
        widths=np.maximum(0.,w[:,None]+np.array([-.6,0.,.6])[None,:]/pitch)
        if seed.gap<.19/pitch:
            widths=np.zeros((h,1))
        B=np.empty((h,n,widths.shape[1]))
        Ir=sample(self.reference,self.P).reshape(h,n)
        yy=np.arange(h)
        current=(abs(X[None,:]-c[:,None])<.30*w[:,None])&(w[:,None]>.8/pitch)
        level=float(np.median(Ir[current])) if current.any() else .30
        contrast=abs(Ir-level)<.17
        gap_cost=np.where(contrast,.36,1.35)-e[:,:,1]*.65
        Pg=np.cumsum(gap_cost,axis=1)*dx
        for j,ww in enumerate(widths.T):
            for i in yy:
                left=X-.5*ww[i]
                right=X+.5*ww[i]
                B[i,:,j]=np.interp(left,X,z[i,:n])
                B[i,:,j]+=np.interp(right,X,Pg[i])-np.interp(left,X,Pg[i])
                B[i,:,j]+=.39*pitch*abs(ww[i]-w[i])
        widths_index=np.argmin(B,axis=-1)
        loss=np.take_along_axis(B,widths_index[...,None],axis=-1)[...,0]
        weight=np.minimum(1.,np.sum(separating,axis=1)*dx/1.2)
        loss=loss-np.min(loss,axis=1,keepdims=True)
        dev=(X[None,:]-c[:,None])*pitch
        loss+=.018*dev**2+.045*(1.-weight)[:,None]*dev**2
        score=loss[0]+.035*dev[0]**2
        back=[]
        for i in range(1,h):
            dy=max(1.,Y[i]-Y[i-1])
            guided=float(np.clip(c[i]-c[i-1],-1.2*dy,1.2*dy))
            jump=int(np.ceil((1.35*dy+1.5)/dx))
            shifts=np.arange(-jump,jump+1)
            ids=np.arange(n)[:,None]+shifts
            objective=score[np.clip(ids,0,n-1)]+.38*pitch*(dx*shifts+guided)**2/dy
            objective[(ids<0)|(ids>=n)]=np.inf
            best=np.argmin(objective,axis=1)
            score=loss[i]+objective[np.arange(n),best]
            back.append(ids[np.arange(n),best])
        path=[int(np.argmin(score))]
        for predecessor in back[::-1]:
            path.append(int(predecessor[path[-1]]))
        path=np.asarray(path[::-1])
        centers=X[path].copy()
        openings=widths[yy,widths_index[yy,path]]
        for i,j in enumerate(path):
            if 0<j<n-1:
                a,b,d=loss[i,j-1:j+2]
                if a-2*b+d>1.e-8:
                    centers[i]+=dx*float(np.clip(.5*(a-d)/(a-2*b+d),-.45,.45))
        if len(centers)>5:
            centers=gaussian_filter(centers,.54)
            openings=gaussian_filter(openings,.64)
        curve=Curve(tuple(Y),tuple(centers),tuple(openings),'direct_reference_material_branch')
        details=dict(frame_ids=list(range(self.frame_count)) if frames is None else list(frames),
            sites=int(len(self.P)),x_positions=int(n),row_count=int(h),
            supported_counts=[int(a.supported.sum()) for a in self.frames],
            separable_counts=[int(a.separating.sum()) for a in self.frames],
            sigma=[a.noise for a in self.frames],exposure=[a.exposure for a in self.frames],
            paths_near_separating=float(np.mean(separating[yy,path]>0)),
            photo_interpolations=int(len(self.P)*3*self.frame_count),trace_evidence=material,
            centre_change_rms=float(np.sqrt(np.mean((pitch*(centers-c))**2))))
        return curve,details
