"""Numerical kernel for reference-coordinate discontinuous DIC."""

from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter1d
from graph_tracks import selected_tracks
from forward_dic import radiometry
from infer_global import score_with_ops
from infer_scale import DISTANCES, domain_rows, jumps
from infer_multi_state import acquisition, fit_arm, held_discrepancy, held_material, infer as multi_infer, intervals, native_queries, traces
from material_states import atlas
from chart_states import moved_curve
from sensor_optics import Camera, latent_fit, matrix, photo, score

RES_WIDTHS=(0.,.05,.10,.18,.25,1.2)

BASELINE_KEYS=('scale_auto','global_hard','strong_visible','narrow','multi_auto',
               'joint_0.00','joint_0.05','joint_0.10','joint_0.18','joint_0.25','joint_4.50')

def lip_distance(points,curve,model,shape):
    y=np.linspace(-2,shape[0]+1,109)
    lips=curve.edges(y)
    if model is not None:
        lips=[model.map(a,s) for a,s in zip(lips,(-1,1))]
    R=[]
    for p in lips:
        ids=np.argsort(p[:,1])
        x=np.interp(points[:,1],p[ids,1],p[ids,0])
        R.append(abs(points[:,0]-x))
    return np.min(R,axis=0)

def select_native(mask,curves,models,shape,n,seed,pitch):
    y,x=np.nonzero(mask)
    p=np.c_[x,y].astype(float)
    use=((p>=3)&(p<=np.array(shape[::-1])-4)).all(axis=1)
    p=p[use]
    depths=np.min([lip_distance(p,c,m,shape) for c,m in zip(curves,models)],axis=0)*pitch
    ids=np.flatnonzero(depths<min(4.6,6.6*pitch))
    g=np.random.default_rng(seed)
    picked=[]
    for part in np.array_split(ids,min(12,len(ids)) or 1):
        v=part.copy()
        g.shuffle(v)
        picked.extend(v[:max(1,n//12)].tolist())
    m=max(0,n-len(picked))
    if m:
        left=np.setdiff1d(np.argsort(depths,kind='stable')[:max(n,len(ids))],picked)
        g.shuffle(left)
        picked.extend(left[:m].tolist())
    return p[picked[:n]]

def sample_layout(obs,kinematic,prior,camera,size):
    x=kinematic.models; y=prior.models
    geom=(x[0].geometry,y[0].geometry)
    pairs=[(None,None),*zip(x,y)]
    train=[]; held=[]; test=[]
    for i,m in enumerate(pairs):
        train.append(select_native(obs.train_mask,geom,m,obs.reference.shape,size,1801+i,camera.pitch))
        if i:
            held.append(select_native(obs.val_mask,geom,m,obs.reference.shape, max(27,size//2),1827+i,camera.pitch))
            test.append(select_native(obs.test_mask,geom,m,obs.reference.shape,max(28,size//2),1872+i,camera.pitch))
    return train,held,test

def motion_variant(parent,ref,imgs,curve,initial,width,wide=False):
    o,g=parent['obs'],parent['parent']['g']
    # Atlas sites are remade in the physical chart for every proposed geometry.
    A=atlas(o,g,curve,initial)
    J,ledger=acquisition(o,curve,initial)
    route=A.jets['equal_direct'] if not wide else A.jets['incremental']
    interval=[m.interval for m in initial]
    iv=intervals(o,interval,J,route) if not wide else interval
    T=traces(parent['parent'],curve)
    S,info=fit_arm(o,curve,initial,T,J,route,iv,width)
    return S,dict(atlas=A.budget,patches=ledger,fit=info)

def offset_curve(curve,shifts):
    y=np.linspace(curve.ordinates[0]+2.,curve.ordinates[-1]-2.,len(shifts))
    # Permit width changes on known reference openings. For zero width the
    # side hypotheses change centre, preserving a well-defined reference chart.
    opening=np.zeros(len(y))
    if curve.gap>.55:
        opening=.22*np.tanh(np.gradient(shifts))
    return moved_curve(curve,y,np.asarray(shifts),opening,'native_aperture_profile')

def native_profile_curve(shape,curve,verts,imgs,train,camera):
    # Alternating discrete feasible prediction profile. Motion was refitted for
    # the ± arms before looking at these common training rays.
    y=np.linspace(curve.ordinates[0]+2.,curve.ordinates[-1]-2.,9)
    L=[]
    for f in verts:
        field=f.models
        c=field[0].geometry
        hint,eta,k=latent_fit(imgs[0],c,field,imgs[1:],train,camera,2,joint=False)
        loss=[]
        for t,m in enumerate(field):
            M=matrix(train[t+1],shape,c,m,camera,2)
            p=photo(M,hint,eta[t+1])
            zz=train[t+1].astype(int)
            residual=np.minimum((p-imgs[t+1][zz[:,1],zz[:,0]])**2,.025)
            # Target ordinate is inverse registered to the reference chart.
            rows=m.target_inverse(train[t+1])[0][:,1]
            support=np.exp(-.5*((y[:,None]-rows)/max(8.,shape[0]/8.))**2)
            loss.append((support@residual)/np.maximum(.05,support.sum(axis=1)))
        L.append(np.mean(loss,axis=0))
    a,b,c=np.asarray(L)
    curvature=a+c-2*b
    raw=np.divide(.5*(a-c),np.maximum(.0005,curvature)).clip(-1.,1.)
    raw=np.where(curvature>.00016,raw,np.where(np.minimum(a,c)+.00013<b,np.sign(a-c),0.))
    applied=.30/camera.pitch*gaussian_filter1d(raw,.85)
    cost=np.asarray(L)
    return offset_curve(curve,applied),dict(centre_offset_native=applied.tolist(),training_loss=cost.tolist())

def candidate_optics(f,obs,pixels,camera):
    train,held,test=pixels
    models=f.models
    c=models[0].geometry
    M=[matrix(a,obs.reference.shape,c,m,camera,2) for a,m in zip(held,models)]
    I=[matrix(p,obs.reference.shape,c,m,camera,2) for p,m in zip(train,[None,*models])]
    L,j,k=latent_fit(obs.reference,c,models,obs.targets,train,camera,2,True,I)
    P,h,t=latent_fit(obs.reference,c,models,obs.targets,train,camera,2,False,I)
    raw=obs.reference.ravel()
    def at(im,p):
        a=p.astype(int)
        return im[a[:,1],a[:,0]]
    # The conventional texture arm also trains its radiation on the same raw rays.
    v=[radiometry(photo(m,raw),at(im,p)) for m,im,p in zip(I[1:],obs.targets,train[1:])]
    a=score(M,obs.targets,held,L,j[1:])
    b=score(M,obs.targets,held,P,h[1:])
    d=score(M,obs.targets,held,raw,v)
    payload=dict(latent=a,reference_only=b,blurred=d,joint_train=k,reference_train=t,
                 common_train_rays=sum(m.rays for m in I))
    return payload,(L,j[1:])

def fair_select(fields,obs_info,material,mode,noise,prior_key='multi_auto'):
    names=list(obs_info)
    losses={}
    glob=np.array([fields[k].risk_u for k in names])
    local=np.array([material[k] for k in names])
    band=np.array([obs_info[k][mode]['robust_mse'] for k in names])
    for i,k in enumerate(names):
        # A common native optical score and a two-sided material check are
        # interpreted as separate validation residuals. Family class gets no bonus.
        losses[k]=float(glob[i]+.24*local[i]+.34*(band[i]-band.min())/
                         max(.00075,6*noise**2))
    return min(losses,key=losses.get),losses

def infer(ref,targets,camera=None,parent=None,real=False,block=28,budget=73,controls=False,optical_size=48):
    start=monotonic()
    sensor=camera or Camera()
    old=parent if parent is not None else multi_infer(ref,targets,block,budget,real,controls=False)
    o=old['obs']
    proposed=old['alternatives']['joint_0.00']
    inherited=old['fit']
    base=proposed.models
    C=base[0].geometry
    pixels=sample_layout(o,proposed,inherited,sensor,optical_size)
    pool={k:old['alternatives'][k] for k in BASELINE_KEYS if k in old['alternatives']}
    pool['multi_auto']=inherited
    refits={}
    lo=offset_curve(C,np.full(9,-.30/sensor.pitch))
    hi=offset_curve(C,np.full(9,.30/sensor.pitch))
    L,logs=motion_variant(old,ref,targets,lo,base,0.)
    H,logh=motion_variant(old,ref,targets,hi,base,0.)
    refits.update(negative=logs,positive=logh)
    chart,curve_log=native_profile_curve(ref.shape,C,(L,proposed,H),[ref,*targets],pixels[0],sensor)
    queries=native_queries(o,old['parent']['g'],[C,chart,inherited.models[0].geometry])
    g=old['parent']['g']
    held=selected_tracks(g,g.labels,o.val_mask)
    valid=held_material(o,g,C,base)
    optical={}; latents={}; near={}
    fitting={}
    moved={}
    # The best original low-width alternative and the original automatic arm
    # are measured under the same native observation budget as the new fields.
    old_narrow=min((f'joint_{w:.2f}' for w in (.05,.10,.18,.25)),key=lambda k:pool[k].risk_u)
    scoring=('multi_auto','narrow','joint_0.00',old_narrow)
    for place,geometry in [('native',chart),('fixed',C)]:
        if place=='fixed' and not controls:
            continue
        A=atlas(o,g,geometry,base)
        J,jlog=acquisition(o,geometry,base)
        iv=intervals(o,[m.interval for m in base],J,A.jets['equal_direct'])
        T=traces(old['parent'],geometry)
        for w in RES_WIDTHS:
            k=f'{place}_{w:.2f}'
            f,fl=fit_arm(o,geometry,base,T,J,A.jets['equal_direct'],iv,w/sensor.pitch)
            pool[k]=f
            fitting[k]=fl
            if place=='native' and w in (0.,.05,.10,.18,.25,1.2):
                scoring+= (k,)
            if place=='fixed' and w in (0.,.05,.10,.18,.25,1.2):
                scoring+= (k,)
        moved[place]=dict(atlas=A.budget,patch=jlog)
    for k in dict.fromkeys(scoring):
        fit,_=score_with_ops(pool[k],o,queries,held)
        pool[k]=fit
        optical[k],latents[k]=candidate_optics(fit,o,pixels,sensor)
        near[k]=held_discrepancy(fit,valid,C)
    advance={k:x for k,x in optical.items() if not k.startswith('fixed_')}
    choose,rs=fair_select(pool,advance,near,'latent',sensor.noise)
    low,rs0=fair_select(pool,advance,near,'blurred',sensor.noise)
    single,rref=fair_select(pool,advance,near,'reference_only',sensor.noise)
    if controls:
        candidates={k:v for k,v in optical.items() if not k.startswith('native_')}
        fixed,rf=fair_select(pool,candidates,near,'latent',sensor.noise)
        pool['fixed_automatic']=pool[fixed]
    else:
        fixed,rf=None,{}
    winner=pool[choose]
    pool['raw_automatic']=pool[low]
    pool['reference_only_automatic']=pool[single]
    pool['deployed']=winner
    yy=np.linspace(13.,ref.shape[0]-14.,80)
    distances=np.asarray(DISTANCES)/sensor.pitch
    def draw(k):
        f=pool[k]
        return np.asarray([jumps(m,m.geometry,yy,distances)*sensor.pitch for m in f.models])
    point=draw(choose)
    # Folded or near-equivalent physical modes remain as candidate explanations.
    loss_floor=.13 if sensor.pitch>=.8 else .18
    plausible=sorted(k for k,v in rs.items() if v<=rs[choose]+loss_floor)
    labels=[]
    for k in plausible:
        w=[m.width for m in pool[k].models]
        labels.append('hard' if all(v==0. for v in w) else 'continuous')
    d=np.array([abs(draw(k)-point) for k in plausible])
    # The band is calibrated on whole held-out cases. The radius is reported in
    # the same physical units as the supplied Camera specification.
    pad=np.asarray([.12+.08/(r+.9) for r in DISTANCES])
    raw=d.max(axis=0)+pad[None,:,None,None]
    train,validation,test=pixels
    camera_test={}
    for k in dict.fromkeys((choose,'multi_auto','native_0.00','native_0.10')):
        f=pool[k]
        L0,eta=latents[k]
        q=[matrix(s,ref.shape,f.models[0].geometry,m,sensor,3) for s,m in zip(test,f.models)]
        s=score(q,targets,test,L0,eta)
        camera_test[k]=s
    ledger=dict(camera=sensor.__dict__,refits=refits,geometry=curve_log,acquisition=moved,fitting=fitting,
                scores=optical,native_test=camera_test,near_validation=near,
                rank=rs,raw_rank=rs0,reference_rank=rref,fixed_rank=rf,fixed_selected=fixed,
                raw_selected=low,reference_only_selected=single,compatible_models=plausible,
                seconds=monotonic()-start)
    return dict(selected=choose,fit=winner,scene_shape=ref.shape,curve=winner.models[0].geometry,
                geometries=[C,chart],alternatives=pool,parent=old,obs=o,budget=ledger,
                optics_pitches=sensor.pitch,geometry_diagnostics=ledger,seconds=ledger['seconds'],
                activity=domain_rows(winner.models,winner.models[0].geometry,yy),
                prediction_observability=dict(y=yy.tolist(),radii=list(DISTANCES),estimate=point,raw_radius=raw,
                    physical_categories=sorted(set(labels))))
