"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from forward_dic import Tracks, sample
from geometry_joint import dense_flow, gather

LABELS=('direct','reference_lk','frame_path','frame_path_lk','affine_lk','null')

@dataclass
class Association:
    points: np.ndarray
    pairs: np.ndarray
    lattice: tuple
    bank: np.ndarray
    cost: np.ndarray
    affine: list
    flow: list
    temporal: list
    inverse_flow: list
    labels: np.ndarray
    chosen_cost: np.ndarray
    frames: list
    counts: dict

def u8(image):
    return np.asarray(np.clip(image*255,0,255),dtype=np.uint8)

def affine_seed(a,b):
    h,w=a.shape
    margin=max(8,int(min(h,w)*.065))
    a1,b1=map(lambda x:x[margin:-margin,margin:-margin].astype(np.float32),(a,b))
    window=cv2.createHanningWindow(a1.shape[::-1],cv2.CV_32F)
    shift,response=cv2.phaseCorrelate(a1,b1,window)
    if not np.isfinite(shift).all() or np.linalg.norm(shift)>min(h,w)*.40:
        shift=(0.,0.)
    base=np.c_[np.eye(2),shift]
    detector=cv2.ORB_create(nfeatures=1000,edgeThreshold=12,patchSize=23,fastThreshold=9)
    p,x=detector.detectAndCompute(u8(a),None)
    q,y=detector.detectAndCompute(u8(b),None)
    n=0
    if x is not None and y is not None and min(len(x),len(y))>=12:
        mm=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(x,y)
        items=[u for u in mm if u.distance<63]
        if len(items)>=10:
            k=np.array([p[v.queryIdx].pt for v in items],np.float32)
            z=np.array([q[v.trainIdx].pt for v in items],np.float32)
            M,keep=cv2.estimateAffinePartial2D(k,z,method=cv2.RANSAC,ransacReprojThreshold=2.4,maxIters=1200)
            if M is not None:
                n=int(keep.sum())
                usable=n>=max(9,len(k)*.20) and np.max(abs(M[:,:2]-np.eye(2)))<.18
                if usable and (response<.27 or np.linalg.norm(M[:,:2]@[w/2,h/2]+M[:,2]-[w/2,h/2]-shift)<12.):
                    base=M
    return base,dict(phase_response=float(response),phase=tuple(map(float,shift)),affine_inliers=n)

def link(a,b,M=None):
    h,w=a.shape
    if M is None:
        M=affine_seed(a,b)[0]
    warped=cv2.warpAffine(b,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)
    return M,dense_flow(a,[warped])[0]

def transfer(record,p):
    M,f=record
    u,q=gather(f,p)
    return (p+u)@M[:,:2].T+M[:,2],q

def direction_image(a,b,p,q):
    x=np.ascontiguousarray(p.astype(np.float32).reshape(-1,1,2))
    init=np.ascontiguousarray(np.clip(q,[-170,-170],np.array(b.shape[::-1])+170).astype(np.float32).reshape(-1,1,2))
    result,st,_=cv2.calcOpticalFlowPyrLK(a,b,x,init,winSize=(13,13),maxLevel=1,
         criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,14,.035),
         flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=.00003)
    if result is None:
        return q.copy()
    answer=result.reshape(-1,2).astype(float)
    ok=st.ravel().astype(bool)&np.isfinite(answer).all(axis=1)
    ok&=(np.linalg.norm(answer-q,axis=1)<14.)
    return np.where(ok[:,None],answer,q)

def lattice(shape):
    h,w=shape
    step=max(7,int(np.sqrt(h*w/610.)))
    x=np.arange(9,w-9,step)
    y=np.arange(9,h-9,step)
    if min(len(x),len(y))<3:
        raise ValueError('ROI is too small for structural DIC')
    yy,xx=np.meshgrid(y,x,indexing='ij')
    pts=np.c_[xx.ravel(),yy.ravel()]
    index=np.arange(len(pts)).reshape(len(y),len(x))
    pairs=np.r_[np.c_[index[:,:-1].ravel(),index[:,1:].ravel()],
                np.c_[index[:-1].ravel(),index[1:].ravel()]]
    return pts.astype(float),pairs,(x,y,step)

def exposure_cost(a,b,points,bank):
    # Every candidate uses the same reference samples and texture channels.
    d=np.arange(-5,6,2)
    dx,dy=np.meshgrid(d,d)
    offset=np.c_[dx.ravel(),dy.ravel()]
    h,w=a.shape
    source=sample(a,(points[:,None,:]+offset).reshape(-1,2)).reshape(len(points),-1)
    source-=source.mean(axis=-1,keepdims=True)
    refnorm=np.sqrt(np.sum(source**2,axis=1)+.0004)
    target=sample(b,(bank[:,:,None,:]+offset).reshape(-1,2)).reshape(*bank.shape[:2],len(offset))
    target-=target.mean(axis=-1,keepdims=True)
    dot=np.einsum('nk,nmk->nm',source,target)
    corr=dot/(refnorm[:,None]*np.sqrt(np.sum(target**2,axis=-1)+.0004))
    cost=1-np.clip(corr,-1,1)
    eligible=(bank>=6).all(axis=-1)&(bank<=[w-7,h-7]).all(axis=-1)
    cost[~eligible]=2.3
    return cost,int(source.size+target.size)

def build(reference,targets):
    start=time.monotonic()
    cv2.setNumThreads(1)
    pts,pairs,grid=lattice(reference.shape)
    images=[reference,*targets]
    small=[gaussian_filter(a,.62) for a in images]
    camera=[]
    banks=[]
    flux=[]
    inv=[]
    dt=[]
    frames=[]
    cs=[]
    shift_log=[]
    queries=0
    chain=pts
    for i,b in enumerate(targets):
        M,diag=affine_seed(small[0],small[i+1])
        direct=link(small[0],small[i+1],M)
        backward=link(small[i+1],small[0],cv2.invertAffineTransform(M))
        camera.append(M)
        shift_log.append(diag)
        flux.append(direct)
        inv.append(backward)
        t,q=transfer(direct,pts)
        if i:
            temporal=link(small[i],small[i+1])
            dt.append(temporal)
            chain,qa=transfer(temporal,chain)
        else:
            qa=q
            chain=t.copy()
        aa,bb=u8(reference),u8(b)
        g=pts@M[:,:2].T+M[:,2]
        lp=direction_image(aa,bb,pts,t)
        cp=direction_image(aa,bb,pts,chain)
        ap=direction_image(aa,bb,pts,g)
        raw=np.stack((t,lp,chain,cp,ap,pts),axis=1)
        value,n=exposure_cost(small[0],small[i+1],pts,raw)
        back,_=transfer(backward,raw.reshape(-1,2))
        e=np.linalg.norm(back.reshape(raw.shape)-pts[:,None,:],axis=-1)
        value+=.105*np.minimum(e,4.)
        value+=.020*np.minimum(np.linalg.norm(raw-g[:,None,:],axis=-1)/max(1.,grid[2]/7.),7.)
        value[:,-1]=.61
        banks.append(raw)
        cs.append(value)
        queries+=n
        frames.append({'direct_uncertainty':q,'time_uncertainty':qa})
    data=np.array(cs)
    bank=np.array(banks)
    label=np.argmin(data,axis=-1)
    return Association(pts,pairs,grid,bank,data,camera,flux,dt,inv,label,
                       np.take_along_axis(data,label[:,:,None],axis=-1)[:,:,0],
                       frames,dict(build_seconds=time.monotonic()-start,patch_pixels=queries,
                        proposed=len(targets)*len(pts)*(len(LABELS)-1),nodes=len(pts),camera=shift_log))

def optimize(graph,curve=None,intervals=None,steps=7,spatial=True,temporal=True):
    start=time.monotonic()
    z=graph.labels.copy()
    T,N,K=graph.cost.shape
    P=graph.points
    xx,yy,step=graph.lattice
    parity=(np.indices((len(yy),len(xx))).sum(axis=0).ravel())%2
    null=K-1
    lane=np.arange(K)
    arc=np.r_[graph.pairs,graph.pairs[:,::-1]]
    source,target=arc.T
    loss=graph.cost.copy()
    weights=np.full((T,len(arc)),.145)
    if curve is not None:
        s=P[:,0]-curve.sample(P[:,1])[0]
        cross=(s[source]>=0)!=(s[target]>=0)
        heights=.5*(P[source,1]+P[target,1])
        for t in range(T):
            b=intervals[t].at(heights)[0] if intervals is not None else np.ones(len(arc))
            weights[t]*=1.-.94*cross*b
    step_scale=max(.87,.17*step)
    spatial_expected=np.array([(P[target]-P[source])@M[:,:2].T for M in graph.affine])
    flow_pred=[]
    for ti,a in enumerate(graph.temporal):
        u,q=transfer(a,graph.bank[ti].reshape(-1,2))
        flow_pred.append((u.reshape(N,K,2),q.reshape(N,K)))
    positions=np.arange(N)
    for _ in range(steps):
        for color in (0,1):
            for t in range(T):
                unary=graph.cost[t].copy()
                if spatial:
                    y=graph.bank[t,target,z[t,target]]
                    e=y[:,None,:]-graph.bank[t,source]-spatial_expected[t,:,None,:]
                    cost=np.minimum(np.linalg.norm(e,axis=-1)/step_scale,2.8)*weights[t,:,None]
                    cost[:,null]=weights[t]*.38
                    cost[z[t,target]==null]=0.
                    np.add.at(unary,source,cost)
                if temporal and t:
                    p,q=flow_pred[t-1]
                    matched=p[positions,z[t-1]]
                    e=np.linalg.norm(graph.bank[t]-matched[:,None,:],axis=-1)
                    v=.10*np.minimum(e/step_scale,3.0)*q[positions,z[t-1],None]
                    v[z[t-1]==null]=0.
                    v[:,null]=.025
                    unary+=v
                if temporal and t<T-1:
                    p,q=flow_pred[t]
                    old=graph.bank[t+1,positions,z[t+1]]
                    e=np.linalg.norm(p-old[:,None,:],axis=-1)
                    v=.10*np.minimum(e/step_scale,3.)*q
                    v[z[t+1]==null]=0.
                    v[:,null]=.025
                    unary+=v
                region=(parity+t)%2==color
                z[t,region]=np.argmin(unary[region],axis=1)
                loss[t]=unary
    chosen=np.take_along_axis(loss,z[:,:,None],axis=-1)[:,:,0]
    graph.counts['last_graph_seconds']=time.monotonic()-start
    return z,chosen

def selected_tracks(graph,labels,split=None,curve=None):
    Q=graph.bank[np.arange(len(labels))[:,None],np.arange(len(graph.points))[None,:],labels]
    confidence=np.exp(-graph.cost[np.arange(len(labels))[:,None],np.arange(len(graph.points))[None,:],labels]/.49)
    tracks=[]
    for p,c,l in zip(Q,confidence,labels):
        use=l!=graph.bank.shape[-2]-1
        if split is not None:
            img=split.astype(float)
            use&=(sample(img,graph.points)>.96)&(sample(img,p)>.96)
        if curve is not None and curve.gap>.035:
            x,_,g,_=curve.sample(graph.points[:,1])
            use&=abs(graph.points[:,0]-x)>.5*g+.8
        tracks.append(Tracks(graph.points[use],p[use],c[use]))
    return tracks
