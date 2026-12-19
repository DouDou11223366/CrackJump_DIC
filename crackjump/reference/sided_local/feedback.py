"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sided_motion import Curve
from joint_evidence import interval_fit

def adjust_interval(interval,measurements,shape):
    """Fit endpoints from transverse contrast at the observed lip stations."""
    rows=measurements.rows
    if len(rows)<16:
        return interval,dict(reason='limited_bilateral_material',stations=0)
    frames=np.unique(rows[:,10]).astype(int)
    y=[]
    contrast=[]
    for j in frames:
        pairs=[]
        for d in (.72,1.45,2.7,4.8,8.5):
            a=rows[(rows[:,10]==j)&(rows[:,6]<0)&(rows[:,5]==d)]
            b=rows[(rows[:,10]==j)&(rows[:,6]>0)&(rows[:,5]==d)]
            if len(a) and len(b):
                pairs.append((d,(b[0,2:4]-b[0,:2])-(a[0,2:4]-a[0,:2]),min(a[0,4],b[0,4]),
                              .5*(a[0,1]+b[0,1])))
        if len(pairs)<2 or min(p[0] for p in pairs)>2.7:
            continue
        d,v,q,yy=zip(*pairs)
        F=np.c_[np.ones(len(d)),np.asarray(d)/8]
        q=np.array(q)
        a=np.linalg.solve(F.T@(q[:,None]*F)+np.diag([.04,.072]),F.T@(q[:,None]*np.array(v)))
        y.append(float(np.mean(yy)))
        contrast.append(float(np.linalg.norm(a[0])))
    if len(y)<6:
        return interval,dict(reason='limited_bilateral_pairs',stations=len(y))
    y=np.asarray(y)
    contrast=np.asarray(contrast)
    keep=np.argsort(y)
    y,contrast=y[keep],contrast[keep]
    if np.min(np.diff(y),initial=1.)<.1:
        return interval,dict(reason='repeated_stations',stations=len(y))
    lo,hi=np.quantile(contrast,[.20,.85])
    old=interval.at(y)[0]
    if hi-lo<.45 or lo/max(hi,.05)>.64:
        return interval,dict(reason='no_supported_local_change',stations=len(y),contrast=contrast.tolist())
    score=(contrast-(lo+.38*(hi-lo)))/max(.6,hi-lo)+.35*(old-.58)
    q=interval_fit(y,gaussian_filter1d(score,.65),shape)
    if not interval.bounds:
        # The relative signal cannot itself distinguish a narrow smooth layer.
        # Preserve it as a candidate support only when both an active and an
        # inactive region are actually observed.
        amount=sum(b-a for a,b in q.bounds)/shape[0]
        if len(q.bounds)<1 or amount>.82 or hi<.95:
            q=interval
    return q,dict(reason='conditioned_transverse_difference',stations=len(y),y=y.tolist(),
                  contrast=contrast.tolist(),prior=interval.to_dict(),proposed=q.to_dict())

def feedback_curve(curve,measurements,shape):
    """Cross-fit local side profiles and update only supported curve controls."""
    h,w=shape
    y=np.linspace(.06*h,.94*h,17 if max(shape)<400 else 23)
    centers,_,gap,_=curve.sample(y)
    result=[]
    hits=[]
    offsets=np.array([-1.35,-.70,0.,.70,1.35])*(1. if max(shape)<400 else min(1.7,w/700))
    pools=[m.rows for m in measurements]
    improvement=[]
    for yc,c in zip(y,centers):
        frame_cost=[]
        hits.append(0)
        for source in pools:
            p=source[(abs(source[:,1]-yc)<max(10.,.11*h))&(source[:,5]<8.6)]
            if len(p)<20 or min(np.sum(p[:,6]<0),np.sum(p[:,6]>0))<6:
                continue
            yy=p[:,1]
            phi=p[:,0]-curve.sample(yy)[0]
            observed=p[:,2:4]-p[:,:2]
            labels=p[:,7].astype(int)
            wt=p[:,4]*np.exp(-.5*((yy-yc)/max(8,.085*h))**2)
            train=labels==1
            val=labels==2
            if train.sum()<12 or val.sum()<6:
                val=(p[:,10].astype(int)%3)==1
                train=~val
            if train.sum()<12 or val.sum()<6:
                continue
            hits[-1]+=len(p)
            costs=[]
            for d in offsets:
                z=(phi-d)/7.
                D=np.c_[np.ones(len(z)),z,(yy-yc)/max(8,.085*h),np.sign(z),np.sign(z)*z]
                P=np.diag([.022,.11,.08,.032,.16])
                a=D[train]
                b=wt[train]
                p1=np.linalg.solve(a.T@(b[:,None]*a)+P,a.T@(b[:,None]*observed[train]))
                pred=D[val]@p1-observed[val]
                loss=np.minimum(1.8,np.linalg.norm(pred,axis=1))
                costs.append(float(np.average(loss,weights=wt[val])+.033*d*d))
            frame_cost.append(costs)
        if not frame_cost:
            result.append(0.)
            improvement.append(0.)
            continue
        profile=np.asarray(frame_cost)
        costs=profile.mean(axis=0)
        j=int(np.argmin(costs))
        gain=costs[2]-costs[j]
        consistent=(profile[:,2]-profile[:,j]>-.02).all()
        result.append(float(offsets[j] if gain>.027 and consistent else 0.))
        improvement.append(float(gain))
    info=dict(y=y.tolist(),conditioned_displacement=result,holdout_improvement=improvement,measurements=hits)
    if np.count_nonzero(result)<2 and max(improvement,default=0.)<.085:
        return curve,dict(info,amended=False)
    knobs=np.asarray(curve.ordinates)
    shift=np.interp(knobs,y,gaussian_filter1d(result,.80))
    c1=curve.sample(knobs)[0]+shift
    g1=curve.sample(knobs)[2]
    alt=Curve(tuple(knobs),tuple(c1),tuple(g1),'material_conditioned_local_profile')
    return alt,dict(info,amended=True)
