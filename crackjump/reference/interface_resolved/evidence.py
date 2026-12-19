"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from model import Activation, Family, OpticalIntegral
from forward_dic import sample

STATES = {'unresolved':0,'continuous_explanation':1,'local_split_evidence':2,'visible_opening':3,'conditional_slip':4}

def held_out_near(y,curve,seed,mask):
    p = seed.map(np.c_[curve.sample(y)[0],y])
    r = np.arange(-18,19,2.)
    yy = np.arange(-4,5,2.)
    offsets = np.c_[np.tile(r,len(yy)),np.repeat(yy,len(r))]
    xy = (p[:,None,:]+offsets).reshape(-1,2)
    labels = np.repeat(np.arange(len(y)),len(offsets))
    legal = sample(distance_transform_edt(mask),xy)>3
    h,w = mask.shape
    legal &= np.all((xy>5)&(xy<np.array([w-6,h-6])),axis=1)
    return xy[legal],labels[legal]

def relative_trace(track,curve,y,shape):
    h,w = shape
    p = track.reference
    x,_,_,_ = curve.fields(p,h)
    velocity = track.target-p
    rx = max(13.,min(47.,.085*w))
    ry = max(14.,min(110.,.113*h))
    ret,counts = [],[]
    for k in y:
        lr,n = [],[]
        for sign in (-1,1):
            ok = (abs(p[:,1]-k)<2*ry)&(x*sign>.65)&(abs(x)<rx*1.55)
            n.append(int(np.sum(ok)))
            if n[-1]<3:
                lr.append(None)
                continue
            a = np.column_stack((np.ones(n[-1]),x[ok]/rx,(p[ok,1]-k)/ry))
            q = track.quality[ok]*np.exp(-.5*((p[ok,1]-k)/ry)**2-.5*(x[ok]/rx)**2)
            pmat = a.T@(q[:,None]*a)+np.diag([.02,.18,.27])
            coeff = np.linalg.solve(pmat,a.T@(q[:,None]*velocity[ok]))
            lr.append(coeff[0])
        ret.append(lr[1]-lr[0] if min(n)>=3 else [0.,0.])
        counts.append(n)
    return np.asarray(ret),np.array(counts)

def sequence_states(score,penalty):
    emission = np.column_stack((np.zeros(len(score)),score))
    cost = emission[0].copy()
    idx = []
    transition = np.array([[0.,penalty],[penalty,0.]])
    for e in emission[1:]:
        total = cost[:,None]-transition
        best = np.argmax(total,axis=0)
        idx.append(best)
        cost = e+total[best,np.arange(2)]
    r = [int(np.argmax(cost))]
    for parent in idx[::-1]:
        r.append(int(parent[r[-1]]))
    return np.array(r[::-1])

def bridge_pairs(track,curve,shape):
    """Observed differences of nearby opposite-side material motions."""
    h,w = shape
    q = track.reference
    phi = curve.fields(q,h)[0]
    span = max(17.,.135*w)
    left = np.flatnonzero((phi<-.6)&(phi>-span))
    right = np.flatnonzero((phi>.6)&(phi<span))
    x,y = np.meshgrid(left,right,indexing='ij')
    a,b = x.ravel(),y.ravel()
    dy = abs(q[a,1]-q[b,1])
    keep = dy<max(16.,.069*h)
    a,b,dy = a[keep],b[keep],dy[keep]
    radius_y = max(10.,.047*h)
    coherence = np.exp(-.5*(dy/radius_y)**2-.5*((phi[a]+phi[b])/(.45*span))**2)
    coherence /= 1.+(.45*(abs(phi[a])+abs(phi[b]))/span)**2
    weight = coherence*np.sqrt(track.quality[a]*track.quality[b])
    observed = (track.target[b]-q[b])-(track.target[a]-q[a])
    return q[a],q[b],observed,weight,(q[a,1]+q[b,1])*.5

def bridge_profile(models,data,stations,h):
    a,b,delta,w,sy = data
    if not len(a):
        return np.zeros((len(models),len(stations))),np.zeros(len(stations))
    window = np.exp(-.5*((stations[:,None]-sy)/max(12.,.092*h))**2)*w[None,:]
    mass = window.sum(axis=1)
    errors = []
    for m in models:
        delta_p = m.displacement(b)-m.displacement(a)
        r = np.minimum(np.linalg.norm(delta_p-delta,axis=1),3.)
        errors.append((window@r)/np.maximum(mass,1e-9))
    return np.asarray(errors),mass

def crossfit_bridges(models,track,curve,stations,shape):
    """Leave entire ordinate bands out of the material-only control."""
    h,w = shape
    band = np.floor(track.reference[:,1]/max(12.,.095*h)).astype(int)%2
    errors = np.zeros((len(models),len(stations)))
    support = np.zeros(len(stations))
    for parity in (0,1):
        held = band==parity
        if held.sum()<3 or (~held).sum()<8:
            continue
        pairs = bridge_pairs(track.subset(held),curve,shape)
        if not len(pairs[0]):
            continue
        variants = []
        for m in models:
            inner = Family(shape,curve,m.continuous_width,m.activation)
            inner.fit(track.subset(~held))
            inner.make_legal()
            variants.append(inner)
        errors_at,support_at = bridge_profile(variants,pairs,stations,h)
        errors += errors_at*support_at[None,:]
        support += support_at
    return errors/np.maximum(support[None,:],1e-9),support

def measured_opening(pulled,frame,hard,left,right,unit,w):
    pleft,pright = hard.map(left,-1),hard.map(right,1)
    mid = (pleft+pright)*.5
    opening = np.sum((pright-pleft)*unit,axis=1)
    true_width = np.zeros(len(left))
    aligned = np.zeros(len(left),bool)
    for rec in pulled:
        if rec['frame']!=frame:
            continue
        yy = np.asarray(rec['target_y'])
        xx = np.interp(mid[:,1],yy,rec['target_x'])
        width = np.interp(mid[:,1],yy,rec['target_gap'])*unit[:,0]
        match = (abs(mid[:,0]-xx)<max(3.,w*.010))&(mid[:,1]>=yy.min())&(mid[:,1]<=yy.max())
        aligned |= match
        true_width = np.where(match,width,true_width)
    return opening,true_width,aligned

def local_opening_profile(reference,image,model,curve,stations,unit,opening,visible_mask):
    """Check the projected center against a two-sided contrast profile."""
    h,w = reference.shape
    c = curve.sample(stations)[0]
    q = np.c_[c,stations]
    left,right = curve.edges(stations)
    p = (model.map(left,-1)+model.map(right,1))*.5
    distance = np.maximum(2.3,.58*opening+1.5)
    side = np.array([-1.,0.,1.])
    tangent = np.c_[-unit[:,1],unit[:,0]]
    def values(im,mid,radius):
        xy = mid[:,None,:]+side[None,:,None]*radius[:,None,None]*unit[:,None,:]
        cross = xy[:,:,None,:]+np.linspace(-1.8,1.8,5)[None,None,:,None]*tangent[:,None,None,:]
        return np.median(sample(im,cross.reshape(-1,2)).reshape(len(mid),3,5),axis=2),xy
    value,xy = values(image,p,distance)
    before,_ = values(reference,q,np.full(len(q),2.8))
    target_depth = np.minimum(value[:,0],value[:,2])-value[:,1]
    reference_depth = np.maximum(0.,np.minimum(before[:,0],before[:,2])-before[:,1])
    legal = (sample(visible_mask.astype(float),xy.reshape(-1,2)).reshape(len(xy),3)>.9).all(axis=1)
    # This is an image-only validation of an independently proposed path.
    contrast = target_depth-.55*reference_depth
    good = legal&(contrast>max(.053,1.25*np.median(abs(target_depth-np.median(target_depth)))))&(opening>.44)
    return good,contrast

def longitudinal_support(tangent_jump,slip):
    v = abs(tangent_jump)
    edge = max(np.median(v[:3]),np.median(v[-3:]))
    peak = np.max(v)
    if peak-edge<.65 or peak<1.47*max(.35,edge) or np.max(slip)<.46:
        return np.zeros(len(v))
    p = np.clip((v-edge-.22*(peak-edge))/max(.30,.60*(peak-edge)),0.,1.)
    p[:2] = 0.
    p[-2:] = 0.
    return p

def local_profiles(obs,curve,hard,continuous,narrow,pulled,optical_nodes=7,tracks=None):
    h,w = obs.reference.shape
    y = np.linspace(max(9,.03*h),min(h-10,.97*h),min(24,max(12,h//11)))
    activations,states,notes = [],[],[]
    clock = np.zeros(len(y))
    _,slope,gap,_ = curve.sample(y)
    l,r = curve.edges(y)
    unit = np.c_[np.ones(len(y)),-slope]/np.sqrt(1+slope*slope)[:,None]
    tangent = np.c_[-unit[:,1],unit[:,0]]
    family_margin = np.clip((continuous.risk_u-hard.risk_u)*2.1,-.50,.50)
    for i,b in enumerate(obs.targets):
        hc,cc = hard.models[i],continuous.models[i]
        xy,k = held_out_near(y,curve,cc,obs.val_mask)
        count = np.bincount(k,minlength=len(y))
        if len(xy):
            ob = sample(b,xy)
            errors = []
            for nodes in (3,optical_nodes):
                photo = OpticalIntegral(xy,obs.texture,nodes=nodes)
                errors.append([photo.design(f.models[i])[0]@f.radiometry[i]-ob for f in
                               (hard,continuous,narrow)])
            h0,c0,n0 = errors[0]
            h1,c1,n1 = errors[1]
            sig = max(.025,1.4826*float(np.median(abs(np.r_[h1,c1,n1]))))
            r0 = np.clip((np.minimum(c0*c0,n0*n0)-h0*h0)/sig**2,-4,4)
            r1 = np.clip((np.minimum(c1*c1,n1*n1)-h1*h1)/sig**2,-4,4)
            def bins(v):
                return np.bincount(k,weights=v,minlength=len(y))/np.maximum(count,1)
            gain0,gain1 = bins(r0),bins(r1)
            numerical = bins(abs(h0-h1)+abs(n0-n1))
        else:
            gain0 = gain1 = numerical = np.zeros(len(y))
        v,count_side = relative_trace((tracks or obs.tracks)[i],curve,y,obs.reference.shape)
        j_expected = hc.displacement(r,1)-hc.displacement(l,-1)
        jmag = np.linalg.norm(j_expected,axis=1)
        agreement = np.exp(-np.linalg.norm(v-j_expected,axis=1)/np.maximum(.5,.45*jmag))
        reliability = np.clip((count_side.min(axis=1)-1)/4,0.,1.)
        opening,observed_width,opening_matched = measured_opening(pulled,i,hc,l,r,unit,w)
        edge_support = opening_matched&(opening>.52)&(abs(opening-observed_width)<np.maximum(1.9,.72*observed_width))
        checked,depth = local_opening_profile(obs.reference,b,hc,curve,y,unit,opening,obs.val_mask)
        if curve.source not in ('projected_dark_valleys','target_two_edges_pulled_back'):
            checked[:] = False
        # A local dark profile contributes only when a separate geometric
        # projection has already located the candidate aperture.
        gap_vote = (gap>.95)|edge_support|checked
        image_vote = np.where((gain0*gain1>0)&(count>=12),
                              np.sign(gain1)*np.minimum(abs(gain0),abs(gain1)),0)
        paths = [hc,cc,narrow.models[i]]
        bridges,mass = bridge_profile(paths,bridge_pairs(obs.validation[i],curve,obs.reference.shape),y,h)
        folded,fold_mass = crossfit_bridges(paths,obs.tracks[i],curve,y,obs.reference.shape)
        weights = np.minimum(fold_mass,4.)
        bridges = (bridges*mass[None,:]+folded*weights[None,:])/np.maximum(mass[None,:]+weights[None,:],1e-9)
        mass += weights
        pair_vote = np.clip((np.minimum(bridges[1],bridges[2])-bridges[0])/.46,-1.,1.)
        pair_vote *= np.clip(mass/2.,0.,1.)
        normal_jump = np.sum(j_expected*unit,axis=1)
        tangent_jump = np.sum(j_expected*tangent,axis=1)
        trace_normal = np.sum(v*unit,axis=1)
        trace_tangent = np.sum(v*tangent,axis=1)
        normal_vote = reliability*agreement*np.clip((trace_normal-.37)/.85,0,1.4)
        slip_vote = reliability*agreement*np.clip((abs(trace_tangent)-.20)/.74,0,1.65)
        # Optical certification needs a margin robust enough to survive the
        # change of quadrature. Conditional motion can draw on bridge pairs.
        numeric_ok = numerical<.025
        strong = (count>=18)&(image_vote>.14)&numeric_ok&(reliability>.15)&(jmag>.40)
        opening_score = 1.55*gap_vote+.88*normal_vote+.60*np.clip(image_vote,-.45,.75)
        slip_score = 1.25*slip_vote+.96*pair_vote+.46*np.clip(image_vote,-.55,.75)
        # When a smooth-transition solution generalizes across the two
        # sides, jump extrapolation alone is weak structural evidence.
        supported_smooth = (cc.continuous_width>=.48)&(mass>.50)&(pair_vote<0.)&(image_vote<.12)
        concentration = longitudinal_support(tangent_jump,slip_vote)
        slip_score += .82*concentration
        slip_score -= .90*supported_smooth*(1.-concentration)
        # Do not treat large-aperture blur or unknown transition width as a
        # physical class. DP controls the conditional spatial prediction.
        score = -.47+np.maximum(opening_score,slip_score)+family_margin+.21*(clock-.4)
        score -= .27*(jmag<.36)
        active = sequence_states(np.clip(score,-2.3,2.3),.58)
        clock = active
        labels = np.full(len(y),STATES['unresolved'],dtype=int)
        labels[(count>=16)&(gain0<-.11)&(gain1<-.11)&~gap_vote&(pair_vote<.18)] = STATES['continuous_explanation']
        labels[(active==1)&((slip_vote>.23)|(concentration>.4))&(labels==STATES['unresolved'])] = STATES['conditional_slip']
        labels[(active==1)&strong] = STATES['local_split_evidence']
        labels[(active==1)&gap_vote] = STATES['visible_opening']
        ya = np.r_[0.,y,h-1.]
        z = np.r_[active[0],active,active[-1]]
        activations.append(Activation(tuple(ya),tuple(z)))
        states.append(labels.tolist())
        notes.append(dict(y=y.tolist(),image_gain_low=gain0.tolist(),image_gain_high=gain1.tolist(),
            numerical_difference=numerical.tolist(),heldout_count=count.tolist(),trace_count=count_side.tolist(),
            trace_jump=v.tolist(),conditional_jump=j_expected.tolist(),predicted_opening_px=opening.tolist(),
            observed_opening_px=observed_width.tolist(),target_opening_matched=opening_matched.tolist(),
            normal_jump=normal_jump.tolist(),tangent_jump=tangent_jump.tolist(),
            normal_vote=normal_vote.tolist(),slip_vote=slip_vote.tolist(),bridge_vote=pair_vote.tolist(),
            longitudinal_support=concentration.tolist(),held_out_aperture_depth=depth.tolist(),
            bridge_mass=mass.tolist(),visible_vote=gap_vote.tolist(),score=score.tolist(),inferred_activity=active.tolist()))
    return activations,states,notes

def structural_risk(obs,curve,fit,notes,states):
    """Rank conditional J separately, using bridge differences and edge widths."""
    h,w = obs.reference.shape
    rows = []
    for i,m in enumerate(fit.models):
        note = notes[i]
        yy = np.asarray(note['y'])
        left,right = curve.edges(yy)
        j = m.displacement(right,1)-m.displacement(left,-1)
        expect = np.asarray(note['trace_jump'])
        sides = np.asarray(note['trace_count'])
        active = np.asarray(note['inferred_activity'],dtype=bool)
        label = np.asarray(states[i])
        reliable = np.clip((sides.min(axis=1)-1)/4,0,1)
        bridge,mass = bridge_profile([m],bridge_pairs(obs.validation[i],curve,obs.reference.shape),yy,h)
        usable = mass>.25
        valid = active&(reliable>.10)
        target_open = np.asarray(note['observed_opening_px'])
        target_match = np.asarray(note['target_opening_matched'])
        slope = curve.sample(yy)[1]
        unit = np.c_[np.ones(len(yy)),-slope]/np.sqrt(1+slope*slope)[:,None]
        size = np.sum((m.map(right,1)-m.map(left,-1))*unit,axis=1)
        pos_error = np.average(np.minimum(np.linalg.norm(j[valid]-expect[valid],axis=1),4.),
                               weights=reliable[valid]) if valid.any() else 0.
        gap_error = np.mean(np.minimum(abs(size[target_match]-target_open[target_match]),4.)) if target_match.any() else 0.
        bridge_error = np.average(bridge[0,usable],weights=np.minimum(mass[usable],3.)) if usable.any() else 0.
        null = (~active)&(label==STATES['continuous_explanation'])
        closure = np.mean(np.minimum(np.linalg.norm(j[null],axis=1),3.)) if null.any() else 0.
        # Coefficients are fixed before independent evaluation.
        v = .44*bridge_error+.24*pos_error+.22*gap_error+.26*closure
        rows.append(dict(value=float(v),bridge=float(bridge_error),trace=float(pos_error),
                         gap=float(gap_error),excess=float(closure)))
    return float(np.mean([q['value'] for q in rows])),rows
