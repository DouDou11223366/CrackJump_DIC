"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import time
import numpy as np
from forward_dic import Tracks, sample
from geometry_joint import dense_flow, gather
from lip_tracks import DISTANCES, LipMeasurements
from profiles import station_grid
from physical_patch import Patch, SCALE, affine, map_local, reference_radiance

@dataclass
class MaterialBundle:
    modes: dict
    selected: list
    alternatives: list
    footprints: list
    counts: dict
    paths: dict
    sites: tuple

def station_sites(curve, shape, real):
    h,w=shape
    s=station_grid(curve,h,w)
    y=np.interp(np.linspace(0,len(s)-1,22 if real else 15),np.arange(len(s)),s)
    c,dc,g,dg=curve.sample(y)
    n=np.c_[np.ones(len(y)),-dc]/np.sqrt(1+dc*dc)[:,None]
    t=np.c_[-n[:,1],n[:,0]]
    u,v=curve.edges(y)
    k=(curve.sample(y+2.)[0]+curve.sample(y-2.)[0]-2.*c)/8.
    return np.c_[c,y],np.stack((n,t),axis=-1),np.stack((u,v),axis=1),g*n[:,0],k

def field_seed(model, origin, axes, sign, radius):
    near=origin+sign*radius*axes[:,0]
    xx=np.array([near,near+axes[:,0],near+axes[:,1]])
    p=model.map(xx,sign if model.width==0 else None)
    d=(p-xx)@axes
    gradient=np.stack((d[1]-d[0],d[2]-d[0]))*SCALE
    gradient=np.clip(gradient,-1.65,1.65)
    return np.r_[((d[0]-sign*radius/SCALE*gradient[0]))[None],gradient]

def inverse_temporal_flow(images):
    out={}
    for j,img in enumerate(images[:-1]):
        for k,z in enumerate(dense_flow(img,images[j+1:j+3]),j+1):
            out[j,k]=z
    return out

def portal_candidates(curve,origin,axis,flow):
    a=np.array([-1.35,0.,1.35])
    n=axis[:,0]
    x=origin+a[:,None]*n
    layers=[]
    for f in flow:
        u,r=gather(f,x-3*n)
        v,s=gather(f,x+3*n)
        z,q=gather(f,x-7.5*n)
        b,w=gather(f,x+7.5*n)
        signal=np.linalg.norm((v-u)-.4*(b-z),axis=1)*np.sqrt(r*s*q*w)
        layers.append(signal)
    d=np.mean(layers,axis=0)
    j=np.argmax(d)
    return float(a[j]*.68) if j!=1 and d[j]-d[1]>.13 and d[j]>.5 else 0.

def local_patch(obs, i, origin, axes, gap, curvature, tex, bg, seed, point=False):
    xy0=origin+seed[:,0].mean(axis=0)@axes.T
    h,w=obs.reference.shape
    delta=2
    x,y=np.meshgrid(np.arange(-12,13,delta),np.arange(-9,10,delta))
    xy=np.c_[x.ravel(),y.ravel()]+np.rint(xy0)
    rel=(xy-xy0)@axes
    keep=np.all((xy>=3)&(xy<=np.array([w-4,h-4])),axis=1)
    keep&=sample(1.-obs.test_mask.astype(float),xy)>.99
    xy,rel=xy[keep],rel[keep]
    inside=(abs(rel[:,0])<=13.6)&(abs(rel[:,1])<=10.5)
    xy,rel=xy[inside],rel[inside]
    hold=(np.floor((xy[:,0]-xy[:,0].min(initial=0))/delta).astype(int)+
          2*np.floor((xy[:,1]-xy[:,1].min(initial=0))/delta).astype(int))%5==0
    weights=np.exp(-.5*((rel[:,0]/9.0)**2+(rel[:,1]/6.9)**2))
    return Patch(origin,axes,gap,curvature,tex,bg,xy,sample(obs.targets[i],xy),
                 np.flatnonzero(~hold),np.flatnonzero(hold),weights)

def transport_score(a,b,edge,origin,axes,gap):
    if a is None or b is None or edge is None:
        return 0.
    x=np.c_[np.array([-1.,1.,-1.,1.])*(.5*gap+np.array([2.5,2.5,6.,6.])),np.zeros(4)]
    def to_target(s):
        return origin+np.stack([map_local(s.pars[i%2],q) for i,q in enumerate(x)])@axes.T
    m,n=to_target(a),to_target(b)
    delta,q=gather(edge,m)
    e=np.linalg.norm(n-m-delta,axis=1)
    return float(np.mean(q*np.minimum(2.8,e)))

def null_cost(states):
    q=[r.validation_rms for r in states]
    return (.103 if not q else min(.111,max(.063,float(np.median(q))+.020)))

def choose_path(states,links,origin,axes,gap,mode):
    """Retain missing/reappearing material without a smooth-motion prior."""
    if mode=='independent':
        out=[]
        for q in states:
            local=[x for x in q if x.geometry_offset==0.]
            out.append(min([*local,None],key=lambda x:x.cost if x is not None else null_cost(local)))
        return out
    offsets=sorted({0.,*[r.geometry_offset for q in states for r in q]})
    best=None
    for delta in offsets:
        paths=[(0.,[])]
        for t,available in enumerate(states):
            allowed=[z for z in available if z.geometry_offset==delta or (z is not None and z.family=='continuous')]
            choices=[*allowed,None]
            updated=[]
            for loss,path in paths:
                for s in choices:
                    c=loss+(s.cost if s is not None else null_cost(allowed))
                    if mode=='joint' and s is not None:
                        for span in (1,2):
                            if len(path)>=span and path[-span] is not None:
                                factor=transport_score(path[-span],s,links.get((t-span,t)),origin,axes,gap)
                                c+=.021*factor/(1. if span==1 else 1.65)
                                break
                    updated.append((c,path+[s]))
            paths=sorted(updated,key=lambda a:a[0])[:7]
        if best is None or paths[0][0]<best[0]:
            best=paths[0]
    return best[1]

def reference_cov(gray, x, scale=.052):
    u,v=np.meshgrid(np.arange(-2,3),np.arange(-2,3))
    shift=np.c_[u.ravel(),v.ravel()]
    _,g=sample(gray,x+shift,True)
    w=np.exp(-.5*np.sum(shift**2,axis=1)/2.2)
    cov=np.linalg.inv((g.T@(w[:,None]*g))/scale**2+np.eye(2)*3.8)
    return cov

def make_measurements(obs, path, sites, index):
    origins,axes,edges,gaps,_=sites
    h,w=obs.reference.shape
    a=[]
    meta=[]
    mtrain=obs.train_mask.astype(float)
    mval=obs.val_mask.astype(float)
    view=1.-obs.test_mask.astype(float)
    for j,state in enumerate(path):
        if state is None:
            continue
        org,Q=origins[j],axes[j]
        base,gap=edges[j],gaps[j]
        # Geometry offset changes the candidate ownership and translation
        # together. Each reported row still has a definite source X.
        offset_x=state.geometry_offset*Q[:,0]
        for i,sign in enumerate((-1,1)):
            F=Q@affine(state.pars[i])@Q.T
            lip=base[i]+offset_x
            for d in DISTANCES:
                x=lip+sign*d*Q[:,0]
                local=(x-org)@Q
                yt=org+map_local(state.pars[i],local)@Q.T
                if np.any(yt<3.) or np.any(yt>np.array([w-4,h-4])) or np.any(x<3.) or np.any(x>np.array([w-4,h-4])):
                    continue
                pair=np.stack((x,yt))
                if np.min(sample(view,pair))<.97 or np.linalg.det(F)<=.24:
                    continue
                # Near-lip occlusion is a distinct state from coordinate error.
                inv_other=np.linalg.inv(affine(state.pars[1-i]))
                back=((yt-org)@Q-state.pars[1-i,0])@inv_other.T
                own=sign*(local[0]-state.geometry_offset)-.5*gap
                clash=-sign*(back[0]-state.geometry_offset)-.5*gap
                if own<-.07 or clash>max(.83,own+.55):
                    continue
                V=np.kron(np.r_[1.,local/SCALE],np.eye(2))
                block=state.covariance[i*6:(i+1)*6,i*6:(i+1)*6]
                cy=Q@V@block@V.T@Q.T
                cx=reference_cov(obs.reference,x)
                total=cy+(F-np.eye(2))@cx@(F-np.eye(2)).T
                sigma=float(np.sqrt(.5*np.trace(total)))
                if sigma>2.2 or state.validation_rms>.128:
                    continue
                # Derived radial observations are correlated within a single fit.
                # The normalized group mass, not the row count, sets its influence.
                q=float(np.exp(-.5*(state.validation_rms/.11)**2)/(1.+sigma/.50))
                if np.min(sample(mtrain,pair))>.92:
                    split=1
                elif np.min(sample(mval,pair))>.91:
                    split=2
                else:
                    split=0
                a.append([*x,*yt,q,d,sign,split,sigma,state.validation_rms,j])
                meta.append(dict(station=j,side=sign,distance=d,reference_cov=cx.tolist(),
                                 target_cov=(cy+F@cx@F.T).tolist(),cross=(cx@F.T).tolist(),
                                 relative_cov=total.tolist(),gradient=F.tolist(),mode=state.family,
                                 reference_aperture_shift=state.geometry_offset))
    rows=np.asarray(a,dtype=float).reshape(-1,11)
    def tracks(mask):
        subset=rows[mask]
        q=subset[:,4].copy()
        if len(q):
            _,ig,count=np.unique(subset[:,[6,10]],axis=0,return_inverse=True,return_counts=True)
            q*=1.65/np.maximum(1.,count[ig]**.86)
        return Tracks(subset[:,:2],subset[:,2:4],q)
    meta_info=dict(attempted=2*len(DISTANCES)*len(origins),accepted=len(rows),
        train=int((rows[:,7]==1).sum()),validation=int((rows[:,7]==2).sum()),
        null_stations=sum(p is None for p in path),
        accepted_by_distance={str(d):int(np.sum(rows[:,5]==d)) for d in DISTANCES},
        phase=index)
    return LipMeasurements(tracks(rows[:,7]==1),tracks(rows[:,7]==2),rows,meta_info),meta

def anchored(seed,prior,station,x,Q):
    state=seed.copy()
    if prior is None:
        return state
    for arm,sign in enumerate((-1,1)):
        r=prior[(prior[:,10]==station)&(prior[:,6]==sign)&(prior[:,5]<9.0)]
        if len(r)<2:
            continue
        u=(r[:,:2]-x)@Q
        design=np.c_[np.ones(len(r)),u[:,0]/SCALE,u[:,1]/SCALE]
        d=(r[:,2:4]-r[:,:2])@Q
        q=np.maximum(.12,r[:,4])
        P=np.diag([.08,.38,1.1])
        state[arm]=np.linalg.solve(design.T@(q[:,None]*design)+P,
                                  design.T@(q[:,None]*d)+P@seed[arm])
    return state

def acquire(obs,curve,models,baseflow,mode='all',old_lips=None):
    start=time.monotonic()
    sites=station_sites(curve,obs.reference.shape,obs.real)
    origins,axes,edges,gaps,curv=sites
    # Independent raw-image temporal registrations serve as pair factors;
    # they share the images with the likelihood and are not new sensors.
    links=inverse_temporal_flow(obs.targets)
    tex,background=reference_radiance(obs.reference,curve)
    point_texture=[obs.reference,obs.reference]
    states=[]
    counts=dict(physical=[],point=[])
    point_states=[]
    for j,(x,Q,g,k) in enumerate(zip(origins,axes,gaps,curv)):
        shift=portal_candidates(curve,x,Q,baseflow)
        station=[]
        points=[]
        for t,m in enumerate(models):
            seed=np.stack([field_seed(m,x,Q,i,.5*g+3.2) for i in (-1,1)])
            sigma=(.69,.81)
            patch=local_patch(obs,t,x,Q,g,k,tex,background,seed)
            fc,conf=gather(baseflow[t],x+np.array([-1,1])[:,None]*(.5*g+4.3)*Q[:,0])
            seed_flow=seed.copy()
            delta=fc@Q-seed[:,0]
            seed_flow[:,0]+=.76*np.clip(delta,-(5. if obs.real else 2.8),(5. if obs.real else 2.8))*conf[:,None]
            alt_offset=shift if shift else 0.
            anchor=anchored(seed,old_lips[t].rows if old_lips else None,j,x,Q)
            cfg=[(anchor,0.,'split',False),(seed_flow,alt_offset,'target_transport',False),
                 (.6*seed+.4*seed_flow,0.,'continuous',True)]
            options=[]
            pc=[]
            ppoint=local_patch(obs,t,x,Q,g,k,point_texture,background,seed,True) if mode=='all' else None
            for init,offset,method,lock in cfg:
                z=patch.solve(init,offset,5,4,method,lock)
                if z is not None:
                    options.append(z)
                if method=='split' and old_lips is not None:
                    anchor_trial=patch.solve(init,offset,5,0,'reciprocal_seed',lock)
                    if anchor_trial is not None:
                        options.append(anchor_trial)
                if ppoint is not None:
                    z=ppoint.solve(init,offset,1,4,method,lock)
                    if z is not None:
                        pc.append(z)
                    if method=='split' and old_lips is not None:
                        q0=ppoint.solve(init,offset,1,0,'reciprocal_seed',lock)
                        if q0 is not None:
                            pc.append(q0)
            high=[]
            for option in options:
                # Common native pixels with moving material cuts. Keep the
                # fast initial optimizer but decide on the partitioned operator.
                corrected=patch.solve(option.pars,option.geometry_offset,-3,
                    0 if option.family in ('reciprocal_seed','continuous') else 1,
                    option.family,option.family=='continuous')
                if corrected is not None:
                    high.append(corrected)
            station.append(high)
            if ppoint is not None:
                pc=[z for q in pc if (z:=ppoint.solve(q.pars,q.geometry_offset,1,
                    0 if q.family in ('reciprocal_seed','continuous') else 1,
                    q.family,q.family=='continuous')) is not None]
            points.append(pc)
            counts['physical'].append(patch.count())
            if ppoint is not None:
                counts['point'].append(ppoint.count())
        states.append(station)
        point_states.append(points)
    variants={}
    meta={}
    all_paths={}
    mode_names=('independent','shared','joint','point') if mode=='all' else ('joint',)
    for method in mode_names:
        collection=point_states if method=='point' else states
        paths=[choose_path(s,links,x,Q,g,'independent' if method=='point' else method)
               for s,x,Q,g in zip(collection,origins,axes,gaps)]
        all_paths[method]=list(zip(*paths))
        z=[make_measurements(obs,p,sites,t) for t,p in enumerate(all_paths[method])]
        variants[method]=[p[0] for p in z]
        meta[method]=[p[1] for p in z]
    def encoded(s):
        if s is None:
            return None
        return dict(family=s.family,geometry_offset=s.geometry_offset,validation_rms=s.validation_rms,
                    train_rms=s.train_rms,parameters=s.pars.tolist(),covariance=s.covariance.tolist(),
                    n_eff=s.n_effective,common_pixels=s.common_support)
    support=[[[encoded(p) for p in options] for options in s] for s in states]
    counts['seconds']=time.monotonic()-start
    counts['temporal_pairs']=len(links)
    counts['temporal_pixels']=int(sum(np.prod(r[0].shape[:2])*2 for r in links.values()))
    counts['sites']=len(origins)
    return MaterialBundle(variants,meta['joint'],support,origins.tolist(),counts,all_paths,sites)

def row_handle(x):
    return (int(x[10]),int(x[6]),round(float(x[5]),2))

def reconcile(obs,bundle,old):
    """One observation per material label, with a conservative uncertainty mixture."""
    out=[]
    meta=[]
    mtrain=obs.train_mask.astype(float)
    mval=obs.val_mask.astype(float)
    for t,(new,previous,metadata) in enumerate(zip(bundle.modes['joint'],old,bundle.selected)):
        old_by={row_handle(r):r for r in previous.rows}
        new_by={row_handle(r):(r,b) for r,b in zip(new.rows,metadata)}
        selected=[]
        provenance=[]
        moved,fill=0,0
        for k in sorted(set(old_by)|set(new_by)):
            prior=old_by.get(k)
            item=new_by.get(k)
            if not item:
                selected.append(prior)
                provenance.append(None)
                continue
            update,info=item
            state=bundle.paths['joint'][t][k[0]]
            local=bundle.alternatives[k[0]][t]
            seed=[r['validation_rms'] for r in local if r['family']=='reciprocal_seed']
            uplift=(min(seed)-state.validation_rms) if seed else 0.
            if prior is None:
                if state.validation_rms>.076 or update[8]>.78 or state.family=='reciprocal_seed':
                    continue
                upd=update.copy()
                upd[4]*=.67
                selected.append(upd)
                provenance.append(info)
                fill+=1
                continue
            # Candidates need evidence on the same held native pixels.
            e=np.linalg.norm((update[2:4]-update[:2])-(prior[2:4]-prior[:2]))
            if uplift<.0025 or e>1.25 or update[8]>1.10 or np.linalg.norm(update[:2]-prior[:2])>.92:
                selected.append(prior)
                provenance.append(None)
                continue
            weight=np.clip(.21+18.*uplift,.25,.69)/(1.+.28*e)
            r=prior.copy()
            # Use the estimated reference coordinate and push both ends
            # through the candidate rather than moving a target independently.
            r[:4]=prior[:4]*(1.-weight)+update[:4]*weight
            r[4]=max(.10,(1.-weight)*prior[4]+weight*update[4])
            pair=r[:4].reshape(2,2)
            r[7]=(1 if np.min(sample(mtrain,pair))>.92 else 2 if np.min(sample(mval,pair))>.91 else 0)
            cov=np.array(info['relative_cov'])+.15*np.eye(2)+weight*(1.-weight)*np.outer(
                update[2:4]-update[:2]-prior[2:4]+prior[:2],update[2:4]-update[:2]-prior[2:4]+prior[:2])
            r[8]=float(np.sqrt(np.trace(cov)/2))
            selected.append(r)
            provenance.append(dict(info,relative_cov=cov.tolist(),fraction=float(weight)))
            moved+=1
        rr=np.array(selected,dtype=float).reshape(-1,11)
        def as_tracks(s):
            data=rr[rr[:,7]==s]
            q=data[:,4].copy()
            if len(q):
                _,ids,count=np.unique(data[:,[6,10]],axis=0,return_inverse=True,return_counts=True)
                q/=np.sqrt(count[ids])
            return Tracks(data[:,:2],data[:,2:4],q)
        out.append(LipMeasurements(as_tracks(1),as_tracks(2),rr,
                    dict(attempted=new.metadata['attempted'],accepted=len(rr),moved=moved,filled=fill,
                         train=int((rr[:,7]==1).sum()),validation=int((rr[:,7]==2).sum()),
                         null_stations=new.metadata['null_stations'],phase=t,
                         accepted_by_distance={str(d):int(np.sum(rr[:,5]==d)) for d in DISTANCES})))
        meta.append(provenance)
    return out,meta
