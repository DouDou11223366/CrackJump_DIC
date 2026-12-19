"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from forward_dic import radiometry, sample
from joint_motion import Curve
from joint_evidence import interval_fit
from physical_patch import SCALE
from sided_fit import far_fit, material_terms, project_update, validate

def grouped_factors(model, rows, meta, states, sites):
    org,Q,_,_,_=sites
    linear={}
    for i,(r,info) in enumerate(zip(rows,meta)):
        if r[7]!=1 or info is None:
            continue
        station=int(r[10])
        if states[station] is not None:
            linear.setdefault(station,[]).append(i)
    factors=[]
    for j,id0 in linear.items():
        s=states[j]
        ii=[]
        for sign in (-1,1):
            g=sorted((i for i in id0 if rows[i,6]==sign),key=lambda i:rows[i,5])
            if len(g)>1:
                ii.extend((g[0],g[len(g)//2]))
            elif g:
                ii.extend(g)
        r=rows[ii]
        theta=[]
        for i in ii:
            p=rows[i]
            arm=int(p[6]>0)
            local=(p[:2]-org[j])@Q[j]
            L=np.zeros((2,12))
            fraction=meta[i].get('fraction',1.)
            L[:,6*arm:6*arm+6]=fraction*Q[j]@np.kron(np.r_[1.,local/SCALE],np.eye(2))
            theta.append(L)
        L=np.concatenate(theta)
        cov=L@s.covariance@L.T
        for k,i in enumerate(ii):
            sl=slice(2*k,2*k+2)
            # The residual contains a shared-source coordinate term and
            # a model discrepancy floor in addition to photometric error.
            cov[sl,sl]+=.20*np.array(meta[i]['relative_cov'])+np.eye(2)*.18
        weight=np.repeat(np.sqrt(np.clip(r[:,4],.10,1.)),2)
        precision=np.linalg.solve(cov,np.eye(len(cov)))*weight[:,None]*weight
        B=np.kron(model.basis(r[:,:2]),np.eye(2))
        v=(r[:,2:4]-r[:,:2]).ravel()
        factors.append((B,v,precision))
    return factors

def adjust_with_covariance(item, ordinary, row, meta, states, sites, seed, image, v, lp, train, held):
    m=item.model
    coef=item.coef.copy()
    start=m.parameters.copy()
    ref,far,_=far_fit(m,ordinary,seed)
    value=far[:,:m.base]@ref
    jac=m.basis(m.check_points(),None,True)[1]
    factors=grouped_factors(m,row,meta,states,sites)
    used=0
    records=[]
    old=validate(m,v,lp,image,held,coef)
    for _ in range(2):
        H,b,_=material_terms(m,ordinary,far,value)
        gram=np.kron(H,np.eye(2))
        rhs=b.ravel()
        if not factors:
            break
        for B,z,C in factors:
            residual=B@m.parameters.ravel()-z
            w=.38/max(1.,np.sqrt(residual@C@residual/max(1.,len(residual)))/1.05)
            gram+=w*B.T@C@B
            rhs+=w*B.T@C@z
        current=m.parameters.copy()
        desired=np.linalg.solve(gram,rhs).reshape(m.size,2)
        desired=current+.64*(desired-current)
        log=project_update(m,desired,gram[::2,::2],jac,current)
        new=radiometry(train.design(m)[0],sample(image,train.xy))
        risk=validate(m,v,lp,image,held,new)
        go=(log['success'] and risk['value']<old['value']+.002 and risk['track']<old['track']+.011
            and risk['rmse']<=old['rmse']+.0015)
        records.append(dict(condition=log,held=risk,accepted=go))
        if go:
            coef=new
            old=risk
            used+=1
        else:
            m.parameters=current
            break
    item.coef=coef
    item.validation=old
    item.diagnostics['material_covariance']=dict(station_groups=len(factors),accepted=used,log=records,
                             displacement_coefficient_change=float(np.linalg.norm(m.parameters-start)))
    return item

def geometry_update(curve,bundle,shape):
    y=np.array(bundle.footprints)[:,1]
    deltas=[]
    weight=[]
    for j in range(len(y)):
        selected=[x[j] for x in bundle.paths['joint'] if x[j] is not None]
        x=[s.geometry_offset for s in selected if s.validation_rms<.089]
        z=float(np.median(x)) if len(x)>=2 else 0.
        deltas.append(z)
        weight.append(len(x))
    if np.count_nonzero(deltas)<2:
        return curve,dict(changed=False,delta=deltas,frames=weight)
    knots=np.array(curve.ordinates)
    c,sl,g,_=curve.sample(knots)
    add=np.interp(knots,y,gaussian_filter1d(np.array(deltas),.74))
    estimate=Curve(tuple(knots),tuple(c+add*np.sqrt(1.+sl*sl)),tuple(g),'multi_frame_material_support')
    return estimate,dict(changed=True,delta=deltas,frames=weight,maximum_update=float(np.max(abs(add))))

def activation_update(model,continuous,lip,bundle,frame):
    """Use a contrast intercept profile that can retain two occupied intervals."""
    x=lip.rows
    top=bundle.sites[0]
    signal=[]
    y=[]
    for i,origin in enumerate(top):
        d=[]
        z=[]
        wt=[]
        for ds in (.72,1.45,2.7,4.8,8.5):
            a=x[(x[:,10]==i)&(x[:,6]<0)&(x[:,5]==ds)]
            b=x[(x[:,10]==i)&(x[:,6]>0)&(x[:,5]==ds)]
            if not len(a) or not len(b):
                continue
            p,q=a[0],b[0]
            v=(q[2:4]-q[:2])-(p[2:4]-p[:2])
            v-=continuous.displacement(q[:2][None])[0]-continuous.displacement(p[:2][None])[0]
            d.append(ds)
            z.append(v)
            wt.append(min(p[4],q[4]))
        if len(d)<3 or min(d)>2.7:
            continue
        M=np.c_[np.ones(len(d)),np.array(d)/7.]
        wt=np.array(wt)
        fit=np.linalg.solve(M.T@(wt[:,None]*M)+np.diag([.09,.10]),M.T@(wt[:,None]*np.array(z)))
        y.append(origin[1])
        signal.append(float(np.linalg.norm(fit[0])))
    if len(y)<7:
        return model.interval,dict(eligible=False,n=len(y))
    y=np.array(y)
    z=gaussian_filter1d(np.array(signal),.51)
    base=model.interval.at(y)[0]
    contrast=z-max(.58,np.quantile(z,.29)+.19)+.12*(base-.42)
    propose=interval_fit(y,contrast,model.shape)
    if not propose.bounds or len(propose.bounds)>3:
        propose=model.interval
    return propose,dict(eligible=True,y=y.tolist(),evidence=contrast.tolist(),interval=propose.to_dict())
