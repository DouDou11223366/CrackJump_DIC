"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from model import Curve
from forward_dic import sample

@dataclass
class Stripe:
    y: np.ndarray
    x: np.ndarray
    gap: np.ndarray
    strength: np.ndarray
    reliable: np.ndarray

def follow(score,xs,ys,max_slope=1.4,step_penalty=.12):
    if len(xs)<2:
        return np.full(len(ys),xs[0])
    ns = len(xs)
    dp = score[0].copy()
    source = []
    for j,row in enumerate(score[1:],1):
        radius = max(2,int(max_slope*(ys[j]-ys[j-1])/(xs[1]-xs[0]))+1)
        offsets = np.arange(-radius,radius+1)
        v = np.arange(ns)[None,:]+offsets[:,None]
        k = np.clip(v,0,ns-1)
        transition = dp[k]-step_penalty*(offsets[:,None]/max(radius/3,1))**2
        transition[(v<0)|(v>=ns)] = -1e6
        best = np.argmax(transition,axis=0)
        source.append(k[best,np.arange(ns)])
        dp = row+transition[best,np.arange(ns)]
    key = np.argmax(dp)
    ids = [key]
    for parent in reversed(source):
        key = parent[key]
        ids.append(key)
    return xs[np.array(ids[::-1])]

def profile(image,y,x,slope,size):
    dx = np.arange(-size,size+1)
    dy = np.arange(-4,5)
    xx = x+dx[None,:]+dy[:,None]*slope
    yy = np.broadcast_to(y+dy[:,None],xx.shape)
    v = sample(image,np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
    return dx,gaussian_filter1d(np.median(v,axis=0),.55)

def stripe_trace(image,guide=None,train=None,gate=None):
    h,w = image.shape
    stride = max(1,int(w/360))
    ys = np.linspace(max(10,h*.03),min(h-11,h*.97),min(55,max(22,h//4)))
    xs = np.arange(12,w-12,stride)
    if not len(xs):
        return None
    sm = gaussian_filter(image,(max(1.4,h/370),max(.75,w/1350)))
    qq = np.c_[np.tile(xs,len(ys)),np.repeat(ys,len(xs))]
    center = sample(sm,qq)
    ranges = sorted(set([3,5,8,max(11,round(w*.009)),max(15,round(w*.015))]))
    scores = []
    for width in ranges:
        l = .6*sample(sm,qq-[width,0])+.4*sample(sm,qq-[width+4,0])
        r = .6*sample(sm,qq+[width,0])+.4*sample(sm,qq+[width+4,0])
        scores.append(np.minimum(l,r)-center)
    contrast = np.max(scores,axis=0).reshape(len(ys),-1)
    base = np.median(contrast,axis=1,keepdims=True)
    scale = np.maximum(np.median(abs(contrast-base),axis=1,keepdims=True)*1.4826,.017)
    score = np.clip((contrast-base)/scale,-2,8)
    if train is not None:
        valid = sample(train.astype(float),qq).reshape(len(ys),-1)>.9
        score = np.where(valid,score,0.)
    if guide is not None:
        rough = guide.sample(ys)[0]
        offset = xs[None,:]-rough[:,None]
        score -= .45*(offset/max(18,.14*w))**2
        if gate is not None:
            score -= 3.*np.maximum(0.,abs(offset)/gate-1.)**2
    path = gaussian_filter1d(follow(score,xs,ys,max_slope=max(1.35,w/h)).astype(float),.83)
    slope = np.gradient(path,ys)
    gap,depth = [],[]
    center = path.copy()
    for i,(y,x) in enumerate(zip(ys,path)):
        size = max(14,int(w*.027))
        u,v = profile(sm,y,x,slope[i],size)
        i0 = size
        base = min(np.quantile(v[:size//2],.65),np.quantile(v[-size//2:],.65))
        floor = float(np.min(v[i0-2:i0+3]))
        height = base-floor
        level = floor+.53*height
        low,high = i0,i0
        if v[i0]<level and height>.025:
            while low>1 and v[low]<level:
                low -= 1
            while high<len(v)-2 and v[high]<level:
                high += 1
            left = np.interp(level,[v[low+1],v[low]],[u[low+1],u[low]]) if low<i0 else 0.
            right = np.interp(level,[v[high-1],v[high]],[u[high-1],u[high]]) if high>i0 else 0.
            center[i] += .5*(right+left)
            gap.append(right-left)
        else:
            gap.append(0.)
        depth.append(height)
    gap,depth = np.asarray(gap),np.asarray(depth)
    reliable = (depth>max(.045,2.15*float(np.median(scale))))&(gap>=1.0)&(gap<=max(14,.031*w))
    if train is not None:
        reliable &= sample(train.astype(float),np.c_[center,ys])>.95
    return Stripe(ys,center,gap,depth,reliable)

def fill(y,obs_y,x):
    order = np.argsort(obs_y)
    return np.interp(y,obs_y[order],x[order])

def from_history(spec,shape):
    h,w = shape
    c = np.asarray(spec['c'],dtype=float)
    nodes = np.linspace(0,h-1,len(c))
    return Curve(tuple(nodes),tuple(c),tuple(np.zeros(len(c))),'material_history')

def reference_curve(image,guide,train):
    s = stripe_trace(image,guide,train)
    if s is None or s.reliable.sum()<max(4,.17*len(s.reliable)):
        return None,s
    ok = s.reliable
    y = np.linspace(0,image.shape[0]-1,11)
    c = fill(y,s.y[ok],s.x[ok])
    ww = fill(y,s.y[ok],s.gap[ok])
    inside = (y>=s.y[ok].min()-image.shape[0]*.07)&(y<=s.y[ok].max()+image.shape[0]*.07)
    return Curve(tuple(y),tuple(c),tuple(np.where(inside,np.maximum(0,ww-.85),0.)),
                 'reference_two_edges'),s

def median_valley(image,xy,widths):
    center = sample(image,xy)
    responses = []
    for d in widths:
        l,r = sample(image,xy-[d,0]),sample(image,xy+[d,0])
        responses.append(np.minimum(l,r)-center)
    return np.max(responses,axis=0)

def warped_guide(reference,targets,old,guide,train):
    """Find a common reference-space band from warped target valley responses."""
    h,w = reference.shape
    ys = np.linspace(.055*h,.945*h,min(49,max(24,h//5)))
    step = max(1.,w/390)
    xs = np.arange(11,w-11,step)
    q = np.c_[np.tile(xs,len(ys)),np.repeat(ys,len(xs))]
    widths = (2.8,4.7,max(6.8,w*.007))
    sm = lambda a:gaussian_filter(a,(max(1.2,h/480),max(.64,w/1900)))
    ref_score = median_valley(sm(reference),q,widths).reshape(len(ys),len(xs))
    measures = []
    for t,b in enumerate(targets):
        p = q+.5*(old.displacement(t,q,-1)+old.displacement(t,q,1))
        shape = ref_score.shape
        v = median_valley(sm(b),p,widths).reshape(shape)
        v -= .48*np.maximum(ref_score,0.)
        legal = (sample(train.astype(float),p)>.90).reshape(shape)
        v = np.where(legal,v,0.)
        bg = np.median(v,axis=1,keepdims=True)
        scale = np.maximum(1.4826*np.median(abs(v-bg),axis=1,keepdims=True),.018)
        measures.append(np.clip((v-bg)/scale,-2,8))
    broad = np.stack(measures)
    score = .42*broad.mean(axis=0)+.58*np.max(broad,axis=0)
    score -= .75*((xs[None,:]-guide.sample(ys)[0][:,None])/max(12,.060*w))**2
    path = follow(score,xs,ys,max_slope=max(1.25,w/h),step_penalty=.24)
    trace = np.rint((path-xs[0])/step).astype(int)
    quality = float(np.median(score[np.arange(len(ys)),trace]))
    if quality<1.10:
        return guide,quality
    y = np.linspace(0,h-1,11)
    centers = fill(y,ys,gaussian_filter1d(path.astype(float),.74))
    return Curve(tuple(y),tuple(centers),tuple(np.zeros(len(y))),'projected_dark_valleys'),quality

def map_guide(guide,old,t,shape):
    h,w = shape
    y = np.linspace(0,h-1,32)
    c = guide.sample(y)[0]
    p = np.c_[c,y]
    p = p+.5*(old.displacement(t,p,-1)+old.displacement(t,p,1))
    out_y = np.linspace(0,h-1,17)
    center = fill(out_y,p[:,1],p[:,0])
    return Curve(tuple(out_y),tuple(center),tuple(np.zeros(len(out_y))),'target_guide')

def pull_target(targets,old,guide,train,confident=False):
    """Back-map independently detected target edges through the two sides."""
    h,w = targets[0].shape
    y = np.linspace(0,h-1,11)
    pulled = []
    for i,b in enumerate(targets):
        g = map_guide(guide,old,i,(h,w))
        s = stripe_trace(b,g,train,max(5.,.028*w) if confident else None)
        if s is None or s.reliable.sum()<4:
            continue
        k = s.reliable
        l = np.c_[s.x[k]-s.gap[k]/2,s.y[k]]
        r = np.c_[s.x[k]+s.gap[k]/2,s.y[k]]
        ml,el = old.inverse(i,l,-1)
        mr,er = old.inverse(i,r,1)
        good = (el<.08)&(er<.08)&(abs(ml[:,1]-mr[:,1])<max(14,.045*h))
        good &= np.all((ml>0)&(mr>0)&(ml<np.array([w-1,h-1]))&(mr<np.array([w-1,h-1])),axis=1)
        if good.sum()<4:
            continue
        q = (ml[good]+mr[good])*.5
        pred = fill(y,q[:,1],q[:,0])
        visible = (y>=q[:,1].min()-h*.085)&(y<=q[:,1].max()+h*.085)
        pulled.append(dict(frame=i,center=pred,visible=visible,
                           openings=fill(y,q[:,1],mr[good,0]-ml[good,0]),
                           target_x=s.x[k][good],target_y=s.y[k][good],target_gap=s.gap[k][good],
                           strength=float(np.median(s.strength[k][good]))))
    if not pulled:
        return None,pulled
    c = guide.sample(y)[0]
    for k in range(len(y)):
        vals = np.array([p['center'][k] for p in pulled if p['visible'][k]])
        if len(vals) and (len(vals)==1 or np.ptp(vals)<max(12,.07*w)):
            c[k] = np.median(vals)
    c = gaussian_filter1d(c,.47)
    return Curve(tuple(y),tuple(c),tuple(np.zeros(len(y))),'target_two_edges_pulled_back'),pulled

def motion_curve(tracks,guide,shape):
    h,w = shape
    ys = np.linspace(.06*h,.94*h,min(38,max(22,h//6)))
    xs = np.arange(10,w-11,max(1,w//300))
    score = np.zeros((len(ys),len(xs)))
    n = 0
    radius = max(16,min(h,w)*.105)
    for traces in tracks:
        X = traces.reference
        if len(X)<14:
            continue
        u = traces.target-X
        coord = (X-np.median(X,axis=0))/np.array([w,h])
        D = np.c_[np.ones(len(X)),coord,coord[:,0]*coord[:,1],coord**2]
        v = u-D@np.linalg.lstsq(D,u,rcond=None)[0]
        ij = cKDTree(X).query_pairs(radius,output_type='ndarray')
        if not len(ij):
            continue
        l,r = ij.T
        d = X[l]-X[r]
        cross = (abs(d[:,0])>max(2,w*.012))&(abs(d[:,1])<(.6*abs(d[:,0])+h*.023))
        if not cross.any():
            continue
        l,r = l[cross],r[cross]
        mid = (X[l]+X[r])*.5
        value = np.linalg.norm(v[l]-v[r],axis=1)
        value = np.minimum(value,np.quantile(value,.87))*np.sqrt(traces.quality[l]*traces.quality[r])
        value /= np.maximum(.7,abs(X[l,0]-X[r,0])/radius)
        wy = np.exp(-.5*((ys[:,None]-mid[None,:,1])/max(6,h*.085))**2)
        wx = np.exp(-.5*((xs[None,:]-mid[:,None,0])/max(4.,w*.023))**2)
        score += (wy*value[None,:])@wx
        n += len(value)
    if n<30:
        return None
    score /= np.maximum(np.quantile(score,.89,axis=1,keepdims=True),.15)
    score -= .32*((xs[None,:]-guide.sample(ys)[0][:,None])/max(21,w*.17))**2
    cc = follow(score,xs,ys,max_slope=max(1.35,w/h),step_penalty=.15)
    yy = np.linspace(0,h-1,9)
    c = fill(yy,ys,gaussian_filter1d(cc.astype(float),1.))
    return Curve(tuple(yy),tuple(c),tuple(np.zeros(len(yy))),'trace_change_path')
