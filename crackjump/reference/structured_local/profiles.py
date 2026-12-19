"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.special import ndtr
from motion import MOTIONS, NARROW, PLAIN, SPLIT, WIDE
from model import Family, OpticalIntegral
from forward_dic import Photometry, huber, radiometry, sample
from correlation import local_match
from evidence import local_opening_profile, relative_trace

def station_grid(curve, h, w):
    # Uniform arc-length coverage of the graph, expressed in reference y.
    y = np.linspace(max(8,.035*h),min(h-9,.965*h),4*h)
    slope = curve.sample(y)[1]
    arc = np.cumsum(np.sqrt(1+slope*slope))
    amount = min(25,max(16,h//8))
    return np.interp(np.linspace(arc[0],arc[-1],amount),arc,y)

def finite_probes(obs, curve, hard, alternate, y, frame):
    """Check both sides at several distances with reciprocal patch matching.

    Query patches have common material support. Test-block pixels are excluded
    from acquisition. Seeds from the split and continuous fits are both checked
    when they disagree enough to expose an ambiguous local correlation peak.
    """
    a,b = obs.reference,obs.targets[frame]
    h,w = a.shape
    r = 5
    yy,xx = np.mgrid[-r:r+1,-r:r+1]
    offsets = np.c_[xx.ravel(),yy.ravel()]
    gaussian = np.exp(-.5*np.sum(offsets**2,axis=1)/19.)
    xs,slope,gap,_ = curve.sample(y)
    unit = np.c_[np.ones(len(y)),-slope]/np.sqrt(1+slope*slope)[:,None]
    center = np.c_[xs,y]
    offsets_x = (.75 if max(h,w)<400 else 1.)*np.array([4.,7.,13.])
    points = center[:,None,None,:]+unit[:,None,None,:]*(
        np.array([-1.,1.])[None,:,None,None]*(offsets_x[None,None,:,None]
        + .5*gap[:,None,None,None]*unit[:,None,None,:1]))
    result = np.zeros((*points.shape[:-1],3))
    result[...,:2] = np.nan
    domain = (~obs.test_mask).astype(float)
    for k,xy in enumerate(points.reshape(-1,2)):
        side = 2*((k//len(offsets_x))%2)-1
        source = xy+offsets
        local_distance,_,ref_open,_ = curve.fields(source,h)
        valid_ref = (source>1).all(axis=1)&(source<np.array([w-2,h-2])).all(axis=1)
        keep = gaussian*valid_ref*(sample(domain,source)>.98)
        keep *= ndtr((local_distance*side-curve.gap*ref_open*.5)/.70)**2
        if keep.sum()<18:
            continue
        origin = xy[None,:]
        p0 = hard.map(origin,side)[0]
        p1 = alternate.map(origin)[0]
        near = p0+offsets
        mask = keep*(near>1).all(axis=1)*(near<np.array([w-2,h-2])).all(axis=1)
        mask *= sample(domain,near)>.98
        if mask.sum()<18:
            continue
        found,log = local_match(a,b,xy,p0,np.eye(2),mask,offsets,False,5,2.7)
        candidate_error = log['error']
        if candidate_error is None:
            continue
        if np.linalg.norm(p1-p0)>.64:
            other,more = local_match(a,b,xy,p1,np.eye(2),mask,offsets,False,5,2.7)
            if more['error'] is not None:
                if np.linalg.norm(found-other)>.85 and abs(more['error']-candidate_error)<.0012:
                    continue
                if more['error']<candidate_error:
                    found,candidate_error = other,more['error']
        back,rev = local_match(b,a,found,xy,np.eye(2),mask,offsets,False,4,1.2)
        cycle = np.linalg.norm(back-xy)
        if cycle>.65 or candidate_error>.012 or rev['error'] is None:
            continue
        support = min(1.,mask.sum()/40.)
        q = support*np.exp(-candidate_error/.006-.5*(cycle/.45)**2)
        result.reshape(-1,3)[k] = [*(found-xy),q]
    return points,result

def projected_frames(curve, hard, b, y, records, reference, mask):
    c,s,g,_ = curve.sample(y)
    unit = np.c_[np.ones(len(y)),-s]/np.sqrt(1+s*s)[:,None]
    l,r = curve.edges(y)
    ml,mr = hard.map(l,-1),hard.map(r,1)
    mid = .5*(ml+mr)
    displacement = (mr-r)-(ml-l)
    normal = np.sum(displacement*unit,axis=1)
    tangent = np.sum(displacement*np.c_[-unit[:,1],unit[:,0]],axis=1)
    aperture = np.sum((mr-ml)*unit,axis=1)
    nx = np.zeros(len(y))
    support = np.zeros(len(y),dtype=bool)
    spread = max(3.4,.009*reference.shape[1])
    for p in records:
        yy = np.asarray(p['target_y'])
        center = np.interp(mid[:,1], yy, p['target_x'])
        width = np.interp(mid[:,1], yy, p['target_gap'])*unit[:,0]
        dy = np.min(abs(mid[:,1,None]-yy),axis=1)
        valid = (dy<max(7.,reference.shape[0]*.05))&(abs(center-mid[:,0])<spread)
        valid &= (aperture>.55)&(abs(aperture-width)<np.maximum(2.25,.60*width))
        support |= valid
        nx = np.where(valid,width,nx)
    local,depth = local_opening_profile(reference,b,hard,curve,y,unit,aperture,mask)
    return dict(unit=unit, center=mid, normal=normal, tangent=tangent, aperture=aperture,
                ref_gap=g*unit[:,0], edge_match=support, edge_width=nx, dark=local, contrast=depth)

def common_points(center, unit, obs):
    side = np.array([-6.,-3.,-1.40,0.,1.40,3.,6.])
    tang = np.c_[-unit[:,1],unit[:,0]]
    tangent_shift = np.array([-2.7,0.,2.7])
    coords = center[:,None,None,:]+side[None,None,:,None]*unit[:,None,None,:]
    coords = coords+tangent_shift[None,:,None,None]*tang[:,None,None,:]
    labels = np.repeat(np.arange(len(center)),len(side)*len(tangent_shift))
    p = coords.reshape(-1,2)
    outer = sample(distance_transform_edt(obs.val_mask),p)>2.1
    inner = sample(distance_transform_edt(obs.train_mask),p)>2.1
    h,w = obs.reference.shape
    safe = np.all((p>6)&(p<np.array([w-7,h-7])),axis=1)
    return p,labels,inner&safe,outer&safe

def partitioned_light(xy, texture, model, order=4, sigma=(.69,.81)):
    """Pixel-PSF aperture in x, split at moving material/ramp contours.

    Gauss rules in y and on every horizontal subinterval share the same
    aperture support. Two orders are used in actual model selection.
    """
    from aperture_curved import aperture_weight, contours, legendre_quadrature
    if not len(xy):
        return np.empty((0,4))
    radius = 3.9*np.asarray(sigma)+.5
    yn,yw = legendre_quadrature(np.linspace(-radius[0],radius[0],4),order)
    yn,yw = yn.ravel(),yw.ravel()
    yw *= aperture_weight(yn,sigma[0])
    xgrid = np.linspace(-radius[1],radius[1],6)
    branches = contours(model,.52)
    blocks = []
    for first in range(0,len(xy),18):
        p = xy[first:first+18]
        ys = p[:,1,None]+yn
        xs = p[:,0,None]
        cuts = [np.broadcast_to(xgrid,(*ys.shape,len(xgrid)))]
        cuts.extend(np.clip(np.interp(ys,v,u)-xs,-radius[1],radius[1])[...,None] for v,u in branches)
        xn,xw = legendre_quadrature(np.sort(np.concatenate(cuts,axis=-1),axis=-1),order)
        weight = xw*aperture_weight(xn,sigma[1])*yw[None,:,None,None]
        ok = weight>1e-12
        xx = xn+xs[:,:,None,None]
        yy = np.broadcast_to(ys[:,:,None,None],xx.shape)
        ids = np.broadcast_to(np.arange(len(p))[:,None,None,None],xx.shape)[ok]
        design,status = Photometry(np.c_[xx[ok],yy[ok]],texture,None).design(model)
        ww = weight[ok]
        n = np.bincount(ids,weights=ww,minlength=len(p))
        design = np.c_[design,status[:,0]]
        parts = [np.bincount(ids,weights=ww*d,minlength=len(p))/n for d in design.T]
        blocks.append(np.column_stack(parts))
    return np.concatenate(blocks,axis=0)

def photometric_profiles(obs, image, models, coefs, geometry, strength, expensive):
    xy,labels,train,valid = common_points(geometry['center'],geometry['unit'],obs)
    n = len(strength)
    count = np.bincount(labels[valid],minlength=n)
    loss = np.zeros((len(models),n))
    delta = np.zeros(n)
    if not valid.any():
        return loss,delta,count
    relevant = (abs(np.tile(np.array([-6.,-3.,-1.40,0.,1.40,3.,6.]),len(xy)//7))<=3)
    use_high = (valid|train)&relevant&(strength[labels]>.12)
    pixel = sample(image,xy)
    for i,(m,coef) in enumerate(zip(models,coefs)):
        taken = valid|train
        d,_ = OpticalIntegral(xy[taken],obs.texture,nodes=5).design(m)
        full = np.zeros((len(xy),3))
        full[taken] = d
        err = np.zeros(len(xy))
        if expensive and use_high.any() and i in (NARROW,SPLIT):
            hi = partitioned_light(xy[use_high],obs.texture,m,4)
            lo = partitioned_light(xy[use_high],obs.texture,m,3)
            full[use_high] = hi[:,:3]
            err[use_high] = abs((hi[:,:3]-lo[:,:3])@coef)+.16*hi[:,3]
        # Fit nuisance gain, offset and gap radiance on training pixels only.
        for j in range(n):
            fold = (abs(labels-j)<=2)&train
            held = (labels==j)&valid
            if not held.any():
                continue
            cf = coef
            if fold.sum()>=15:
                a = full[fold]
                r = pixel[fold]-a@coef
                _, wt = huber(r/.052)
                pen = np.diag([2.6,3.,1.8])
                cf = coef+np.linalg.solve(a.T@(wt[:,None]*a)+pen,a.T@(wt*r))
            resid = (full[held]@cf-pixel[held])/.042
            loss[i,j] = np.mean(huber(resid)[0])
            delta[j] = max(delta[j],float(np.mean(err[held])))
    return loss,delta,count

def local_candidate(model, tracks, y, shape):
    """Weighted tied-capacity material refit on a trusted ordinate window."""
    sigma = max(18.,.19*shape[0])
    b = model.basis(tracks.reference)
    v = tracks.target-tracks.reference
    o = tracks.reference[:,1]
    q = tracks.quality*np.exp(-.5*((o-y)/sigma)**2)
    if q.sum()<5:
        return model.parameters
    penalty = max(12.,q.sum())*(.95*model.penalty+np.eye(model.size)*.0014)
    p0 = model.parameters
    p = p0
    for _ in range(3):
        w = q/np.maximum(1.,np.linalg.norm(b@p-v,axis=1)/.63)
        p = np.linalg.solve(b.T@(w[:,None]*b)+penalty,b.T@(w[:,None]*v)+penalty@p0)
    center = model.geometry.sample(np.array([y]))[0][0]
    offsets = np.array([-.09,0.,.09,.5,-.5,-3.,3.])
    xy = np.c_[center+offsets,np.full(len(offsets),y)]
    _,grad = model.basis(xy,None,True)
    jac = np.eye(2)+np.einsum('nki,kj->nji',grad,p)
    return p if np.min(np.linalg.det(jac))>.075 else p0

def material_profiles(models,traces,held,points,probes,stations,unit):
    n = len(stations)
    out = np.zeros((len(models),n))
    amplitude = np.zeros(n)
    ratio = np.zeros(n)
    ratio_trust = np.zeros(n)
    trust = np.zeros(n)
    near = np.isfinite(probes[...,0]).all(axis=1)
    delta = np.where(near[...,None],probes[:,1,:,:2]-probes[:,0,:,:2],0.)
    q = np.sqrt(probes[:,0,:,2]*probes[:,1,:,2])*near
    # Near and shoulder differences are kept paired by ordinate and distance.
    for k in range(n):
        lo,hi = max(0,k-1),min(n,k+2)
        ids = slice(lo,hi)
        weights = q[ids]*np.array([1.,.89,.63])
        trust[k] = min(1.,weights.sum()/2.8)
        if weights.sum()>0:
            amplitude[k] = np.average(np.linalg.norm(delta[ids],axis=-1),weights=weights)
        tangent = np.c_[-unit[ids,1],unit[ids,0]]
        signed = np.abs(np.einsum('ndk,nk->nd',delta[ids],tangent))
        joint = np.sqrt(q[ids,0]*q[ids,-1])
        if joint.sum()>.23:
            near_mean = np.average(signed[:,0],weights=joint)
            far_mean = np.average(signed[:,-1],weights=joint)
            ratio[k] = min(near_mean/max(.4,far_mean),1.35)
            ratio_trust[k] = min(1.,joint.sum()/1.25)*min(1.,near_mean/.50)
        window = np.exp(-.5*((held.reference[:,1]-stations[k])/max(12.,models[0].shape[0]*.09))**2)
        window *= held.quality
        for i,m in enumerate(models):
            p = local_candidate(m,traces,stations[k],m.shape)
            r = m.basis(points[ids,1].reshape(-1,2))-m.basis(points[ids,0].reshape(-1,2))
            d = np.linalg.norm((r@p).reshape(delta[ids].shape)-delta[ids],axis=-1)
            dl = np.average(huber(d/.55)[0],weights=weights) if weights.sum()>.15 else 0.
            err = np.linalg.norm(held.reference+m.basis(held.reference)@p-held.target,axis=1)
            single = np.average(huber(err/.62)[0],weights=window) if window.sum()>.12 else 0.
            out[i,k] = .72*trust[k]*dl+.28*min(1.,window.sum()/2.)*single
    return out,amplitude,trust,ratio,ratio_trust

def emission(obs,curve,hard,wide,narrow,previous,tracks,expensive,cache=None,share=True):
    h,w = obs.reference.shape
    y = station_grid(curve,h,w)
    projected = [projected_frames(curve,hd,b,y,[r for r in previous['pulled'] if r['frame']==t],
                 obs.reference,obs.val_mask) for t,(b,hd) in enumerate(zip(obs.targets,hard.models))]
    geometry_support = []
    for g in projected:
        v=g['edge_match'].astype(float)
        if curve.source in ('target_two_edges_pulled_back','projected_dark_valleys','local_trace_geometry'):
            v=np.maximum(v,g['dark']*.70)
        geometry_support.append(v)
    pooled = float(max(np.mean(v) for v in geometry_support))
    data,unary,temporal_bonus,saved = [],[],[],[]
    for t,b in enumerate(obs.targets):
        hd,cs,cn = hard.models[t],wide.models[t],narrow.models[t]
        flat = Family((h,w),curve,11.)
        frozen = flat.penalty.copy()
        k = 16 if flat.q4 else 6
        flat.penalty[k:,k:] += 1e6*np.eye(flat.size-k)
        flat.fit(tracks[t])
        flat.penalty = frozen
        models = [flat,cs,cn,hd]
        g = projected[t]
        jmag = np.hypot(g['normal'],g['tangent'])
        strength = np.clip(jmag/.9,0,1)
        if cache is None:
            train = OpticalIntegral(obs.train[:320],obs.texture,nodes=3)
            coef = radiometry(train.design(flat)[0],sample(b,train.xy))
            coefs=[coef,wide.radiometry[t],narrow.radiometry[t],hard.radiometry[t]]
            points,probes = finite_probes(obs,curve,hd,cs,y,t)
            pl,change,count = photometric_profiles(obs,b,models,coefs,g,strength,expensive)
        else:
            points,probes,pl,change,count=cache[t]
        saved.append((points,probes,pl,change,count))
        ml,amplitude,reliable,ratio,ratio_trust = material_profiles(
            models,tracks[t],obs.validation[t],points,probes,y,g['unit'])
        trace,trace_n = relative_trace(tracks[t],curve,y,(h,w))
        trace_agreement = np.linalg.norm(trace-hd.mapped_boundary(y)[2],axis=1)
        dual = np.clip((np.min(trace_n,axis=1)-1)/4,0.,1.)*np.exp(-trace_agreement/(.45+.40*jmag))
        gap_support = geometry_support[t]
        clustered_edges = gaussian_filter1d(gap_support,max(1.1,1.8*len(y)/20))
        frame_support = float(gap_support.mean())
        normal = np.maximum(0.,g['normal'])
        strength_n = np.clip((normal-.33)/.82,0.,1.)
        local_open = strength_n*(.32+1.10*clustered_edges+.8*frame_support)*np.clip(frame_support/.14,0.,1.)
        local_open += (g['ref_gap']>.85)*1.25 + .66*gap_support
        # Across frames, reuse evidence that an aperture exists on this chart,
        # but require positive conditional normal motion at the current node.
        material_support = np.maximum(reliable,dual)
        projected_ok = curve.source in ('target_two_edges_pulled_back','projected_dark_valleys',
                                       'local_trace_geometry','reference_two_edges')
        common_open = (.70*strength_n*min(1.,pooled/.16)*np.clip((pooled-.055)/.07,0,1)
                       *np.maximum(.30,material_support)) if projected_ok else np.zeros(len(y))
        j = abs(g['tangent'])
        shoulder = max(np.median(j[:3]),np.median(j[-3:]))
        pulse = np.clip((j-shoulder-.20)/max(.55,.55*max(j.max()-shoulder,.4)),0,1)
        pulse *= np.clip((j.max()-shoulder-.42)/.73,0,1)
        sharp = (np.clip((ratio-.63)/.31,0,1)*ratio_trust)
        deviation = sharp-max(np.median(sharp[:4]),np.median(sharp[-4:]))
        finite = np.maximum(pulse,np.clip((deviation-.17)/.42,0,1)*np.clip((j-.52)/1.1,0,1))
        confidence = np.minimum(count/7.,1.)*np.maximum(0.,1.-change/.022)
        photo_margin = np.clip(pl[WIDE]-pl[SPLIT],-.50,.50)
        resolution = np.clip(pl[NARROW]-pl[SPLIT]-.07,-.35,.36)*confidence
        # A clamped narrow candidate does not measure resolution.
        if narrow.logs[t].get('legal_seed_scale',1.)<.75:
            resolution = np.minimum(0.,resolution)
        smooth_advantage = np.maximum(0.,ml[SPLIT]-np.minimum(ml[NARROW],ml[WIDE]))
        slip = (np.clip((j-.45)/1.55,0,1.)*(.17*dual+.22*reliable)
                + .57*finite*(.48+.52*material_support)+.21*sharp*finite
                + .37*np.maximum(0.,ml[WIDE]-ml[SPLIT]) + .15*photo_margin*confidence)
        u = .67*ml + .24*confidence[None,:]*pl
        u[PLAIN] += .16*np.clip((amplitude-.34)/.75,0,1)*reliable
        u[NARROW] += .027-.11*sharp
        u[SPLIT] += .365-local_open-slip-.46*resolution
        u[SPLIT] += .22*(jmag<.40)+.075*smooth_advantage*(1.-finite)
        if obs.real:
            u[SPLIT] += .12*(gap_support==0.)
        u = gaussian_filter1d(u,.64,axis=1,mode='nearest')
        unary.append(u.T)
        temporal_bonus.append(gaussian_filter1d(common_open,.64,mode='nearest'))
        data.append(dict(y=y.tolist(),material_cost=ml.tolist(),photometric_cost=pl.tolist(),
                         aperture_order_difference=change.tolist(),heldout_pixels=count.tolist(),
                         probe_support=reliable.tolist(),finite_distance_relative=amplitude.tolist(),
                         distance_ratio=ratio.tolist(),distance_ratio_support=ratio_trust.tolist(),
                         paired_material_count=np.sum(probes[:,:,:,2]>0,axis=(1,2)).tolist(),
                         opening_support=(local_open+common_open).tolist(),edge_match=g['edge_match'].tolist(),
                         open_width=g['edge_width'].tolist(),predicted_gap=g['aperture'].tolist(),
                         normal=g['normal'].tolist(),tangent=g['tangent'].tolist(),
                         slip_score=slip.tolist(),optical_split_margin=resolution.tolist(),
                         target_frame_edge_fraction=frame_support, local_amplitude_support=finite.tolist(),
                         ordinary_material_support=dual.tolist()))
    single=np.array(unary)
    joint=single.copy()
    if share:
        joint[:,:,SPLIT]-=np.asarray(temporal_bonus)
    return y,joint,data,saved,single

def minimizer(unary, transition):
    value = unary[0]
    parents = []
    for row in unary[1:]:
        options = value[:,None]+transition
        ix = np.argmin(options,axis=0)
        value = row+options[ix,np.arange(len(row))]
        parents.append(ix)
    state = int(np.argmin(value))
    result = [state]
    for ix in parents[::-1]:
        state = int(ix[state])
        result.append(state)
    return np.array(result[::-1])

def states_over_time(unary, coupling):
    amount = len(MOTIONS)
    rank = np.arange(amount)
    sd = .20*(rank[:,None]!=rank)+.38*((rank[:,None]==SPLIT)!=(rank==SPLIT))
    td = coupling*(.30*(rank[:,None]!=rank)+.70*((rank[:,None]==SPLIT)!=(rank==SPLIT)))
    q = np.array([minimizer(cost,sd) for cost in unary])
    for _ in range(3 if coupling and len(q)>1 else 0):
        for j in range(q.shape[1]):
            local = unary[:,j,:].copy()
            for k in (j-1,j+1):
                if 0<=k<q.shape[1]:
                    local += sd[q[:,k]]
            q[:,j] = minimizer(local,td)
        for t in range(len(q)):
            local = unary[t].copy()
            for k in (t-1,t+1):
                if 0<=k<len(q):
                    local += td[q[k]]
            q[t] = minimizer(local,sd)
    return q
