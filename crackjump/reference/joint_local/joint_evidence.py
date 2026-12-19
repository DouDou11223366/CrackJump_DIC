"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from joint_motion import Intervals
from geometry_joint import gather
from profiles import finite_probes, projected_frames, station_grid
from forward_dic import Tracks, sample

def patch_tracks(obs,points,meas):
    p=points.reshape(-1,2)
    v=meas.reshape(-1,3)
    ok=np.isfinite(v[:,0])&(v[:,2]>.18)
    p,v=p[ok],v[ok]
    targets=p+v[:,:2]
    ok=(sample(obs.train_mask.astype(float),p)>.9)&(sample(obs.train_mask.astype(float),targets)>.9)
    return Tracks(p[ok],targets[ok],.72*v[ok,2])

def smooth_observed(value,support,sigma):
    sup=gaussian_filter1d(support.astype(float),sigma)
    vv=gaussian_filter1d(value*support,sigma)
    return vv/np.maximum(.17,sup)

def amplitude_profile(points,probes,geometry,y):
    # Linear extrapolation removes the first transverse gradient term.
    vv=probes[:,:, :, :2]
    q=np.sqrt(probes[:,0,:,2]*probes[:,1,:,2])
    q=np.where(np.isfinite(vv[:,0,:,0])&np.isfinite(vv[:,1,:,0]),q,0.)
    d=np.where(q[...,None]>0,vv[:,1]-vv[:,0],0.)
    r=np.linalg.norm(points[:,1]-points[:,0],axis=2)
    n=geometry['unit']
    t=np.c_[-n[:,1],n[:,0]]
    h,tang=[],[]
    support=[]
    for i in range(len(y)):
        lo,hi=max(0,i-1),min(len(y),i+2)
        names=slice(lo,hi)
        w=q[names].ravel()
        weight=w*np.tile(np.array([1.0,1.0,.82]),hi-lo)
        v=d[names].reshape(-1,2)
        a=np.c_[np.ones(len(w)),r[names].ravel()/15.]
        den=a.T@(a*weight[:,None])+np.diag([.09,.21])
        fit=np.linalg.solve(den,a.T@(weight[:,None]*v))
        if weight.sum()<.25:
            h.append(0.); tang.append(0.); support.append(0.)
        else:
            h.append(float(fit[0]@n[i]))
            tang.append(float(fit[0]@t[i]))
            support.append(min(1.,weight.sum()/2.3))
    return np.array(h),np.array(tang),np.array(support)

def interval_fit(y,scores,shape):
    """Maximize integrated interval evidence with a cost per end pair."""
    h,w=shape
    step=float(np.median(np.diff(y)))
    min_runtime=max(10.,.080*h)
    min_count=max(2,int(np.ceil(min_runtime/step)))
    n=len(y)
    prefix=np.r_[0.,np.cumsum(scores)]
    best=np.zeros(n+1)
    parent=np.full(n+1,-1)
    for b in range(1,n+1):
        best[b]=best[b-1]
        for a in range(0,b-min_count+1):
            prior=best[max(0,a-1)]
            e=prior+prefix[b]-prefix[a]-.49
            if e>best[b]:
                parent[b]=a
                best[b]=e
    intervals=[]
    j=n
    while j>0:
        i=parent[j]
        if i<0:
            j-=1
            continue
        def crossing(k,l):
            z=np.clip(-scores[k]/(scores[l]-scores[k]),.18,.82) if abs(scores[l]-scores[k])>1e-9 else .5
            return y[k]+z*(y[l]-y[k])
        a=0. if i==0 else crossing(i-1,i)
        b=h-1. if j==n else crossing(j-1,j)
        intervals.append((a,b))
        j=max(0,i-1)
    return Intervals(tuple(reversed(intervals)),max(3.5,.035*h))

def combine_tracks(tracks,other):
    return Tracks(np.r_[tracks.reference,other.reference],np.r_[tracks.target,other.target],
                  np.r_[tracks.quality,other.quality])

def measure(obs,curve,old,rough_hard,rough_wide,flow,tracks,records,temporal=True):
    h,w=obs.reference.shape
    y=station_grid(curve,h,w)
    raw=[]
    for t,b in enumerate(obs.targets):
        geom=projected_frames(curve,rough_hard[t],b,y,[r for r in records if r['frame']==t],obs.reference,obs.val_mask)
        p,q=finite_probes(obs,curve,rough_hard[t],rough_wide[t],y,t)
        n,s,mat=amplitude_profile(p,q,geom,y)
        probe=patch_tracks(obs,p,q)
        n=smooth_observed(n,mat,.69)
        s=smooth_observed(s,mat,.69)
        amp=np.hypot(n,s)
        gap=geom['ref_gap']
        edge=geom['edge_match'].astype(float)
        if curve.gap>.7 or old.gap>.7:
            gap=np.maximum(gap,.65*old.sample(y)[2])
        proxy=geom['normal']
        edge_share=np.mean(edge)
        local_open=(1.35*(gap>.83)+1.02*gaussian_filter1d(edge,1.32)
                    +.41*np.clip((n-.20)/.82,0,1)*np.clip(edge_share/.14,0,1)
                    +.26*np.clip((proxy-.26)/1.1,0,1)*np.clip(edge_share/.14,0,1))
        sabs=abs(s)
        flank=max(np.median(sabs[:3]),np.median(sabs[-3:]))
        peak=np.quantile(sabs,.84)
        concentration=np.clip((peak-flank-.28)/.85,0,1)
        pulse=np.clip((sabs-flank-.19)/max(.54,.63*(peak-flank)),0,1)
        local_slip=(.29*np.clip((amp-.18)/1.15,0,1)*mat
                    +.82*concentration*pulse*np.maximum(.60,mat))
        support_xy=np.c_[curve.sample(y)[0],y]
        left,ql=gather(flow[t],support_xy-[max(3.7,w*.011),0])
        right,qr=gather(flow[t],support_xy+[max(3.7,w*.011),0])
        dense_confidence=np.sqrt(ql*qr)
        d=np.linalg.norm(right-left,axis=1)*dense_confidence
        local_slip+=.14*np.clip((d-.25)/1.25,0,1)*mat
        valid=dense_confidence>.46
        if valid.sum()>=max(5,len(y)//2):
            lo,hi=np.quantile(d[valid],[.19,.87])
            band=np.clip((d-lo-.10)/max(.29,.66*(hi-lo)),0,1)
            concentration=np.clip((hi-lo-.25)/.46,0,1)*np.clip((.78-lo/max(.16,hi))/.40,0,1)
            dense_finite=.65*band*concentration*np.clip((dense_confidence-.28)/.47,0,1)
        else:
            dense_finite=np.zeros(len(y))
        local_slip+=dense_finite
        raw.append(dict(y=y,n=n,s=s,amplitude=amp,reliability=mat,edge=edge,opening=local_open,slip=local_slip,
                        support_geometry=d,dense_interval_evidence=dense_finite,rough_normal=proxy,trial_queries=int(np.prod(q.shape[:-1])),train_probes=len(probe.reference),
                        data=combine_tracks(tracks[t],probe),probe_data=probe))
    seen=np.max([gaussian_filter1d(q['edge'],1.8) for q in raw],axis=0)
    repeated_frame=max(float(np.mean(q['edge'])) for q in raw)
    output=[]
    for r in raw:
        normal=np.maximum(r['n'],.75*r['rough_normal'])
        repeat=(.82*np.maximum(seen,np.clip((repeated_frame-.08)*1.8,0,.53))
                *np.clip((normal-.24)/.68,0,1)) if temporal else 0.
        opening=r['opening']+repeat
        cost=np.maximum(opening,r['slip'])-.46
        cost=gaussian_filter1d(cost,.62)
        interval=interval_fit(y,cost,(h,w))
        q={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items() if k not in ('data','probe_data')}
        q['profile_margin']=cost.tolist()
        q['opening']=opening.tolist()
        output.append((interval,r['data'],q,r['probe_data']))
    return output
