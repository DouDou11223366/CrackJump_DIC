"""Reference-coordinate chart initialization and material transport."""

from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from graph_tracks import build, selected_tracks
from chart_fit import activity
from fitting import Fit
from forward_dic import grid, sample
from infer_global import score_with_ops
from infer_multi_state import native_queries
from infer_scale import DISTANCES, jumps
from invert import infer as previous_infer, measured_activity, rechart
from lip_scale import acquire
from material_chart import common_native, fixed_lattice, image_profile, infer_partition, material_partition, native_block, optical_design
from anchored_motion import optimize
from sensor_optics import Camera
from sided_motion import SidedFamily
from sided_fit import project_update
from trace_bank import associate, make_panel, traces_as_jets

CONTROLS=('mat_fixed_geometry','mat_fixed_identity','mat_native','mat_one_way','mat_joint')

WIDTHS=(0.,.10,.25)

def regrid(seed, guide, effective, width=0., trust=1.):
    """Transport coefficient initializations while keeping stable far-field evidence."""
    if not isinstance(seed,SidedFamily):
        raise TypeError('Initial conditional side field is required.')
    model=SidedFamily(seed.shape,guide,seed.interval,width,radius=seed.radius)
    pieces=grid(seed.shape,max(7,min(seed.shape)//13),6)
    y=np.linspace(11,seed.shape[0]-12,41)
    g=guide.edges(y)
    offsets=np.array([1.0,2.2,4.5,7.5])
    near=[np.c_[(side_vec[:,0,None]+sign*offsets).ravel(),np.repeat(y,len(offsets))]
          for sign,side_vec in zip((-1.,1.),g)]
    near=np.concatenate(near,axis=0)
    # Use a stable full-ROI field only as the weak background initializer.
    xx=np.r_[pieces,near]
    depth=abs(pieces[:,0]-guide.sample(pieces[:,1])[0])
    far=depth>max(7.5,.62*seed.radius)
    sided=np.where(xx[:,0]>=guide.sample(xx[:,1])[0],1,-1)
    targets=seed.displacement(xx,sided)
    targets[:len(pieces)][far]=((1-trust)*targets[:len(pieces)][far]
                                 +trust*effective.displacement(pieces[far]))
    B=model.basis(xx)
    W=np.r_[np.where(far,1.15,.70),np.full(len(near),.49)]
    A=B.T@(B*W[:,None])+.46*model.penalty+.00009*np.eye(model.size)
    q=B.T@(W[:,None]*targets)
    theta=np.linalg.solve(A,q)
    start=np.zeros_like(seed.parameters)
    start[:model.base]=seed.parameters[:model.base]
    V=model.basis(model.check_points(),None,True)[1]
    note=project_update(model,theta,A,V,start)
    if not note['success'] or model.legality()<.06:
        model=rechart(seed,guide)
    return model

def new_array(obs,graph,chart,hypotheses,smooth):
    # The training acquisition can physically be reconstructed in the moved
    # material chart. Validation points and native pixels are never moved.
    return make_panel(obs,graph,chart,dict(hard=hypotheses,continuous=smooth),'train')

def compare_registrations(old_panel,old_state,panel,z):
    if len(old_panel.points)==0 or len(panel.points)==0:
        return dict(previous=len(old_panel.points),new=len(panel.points),covered_new=0,
                    moved_targets_greater_018=0,stations_newly_admitted=0)
    from scipy.spatial import cKDTree
    dist,idx=cKDTree(old_panel.points).query(panel.points)
    new_location=dist>.23
    old_good=old_state.supported[:,idx]&(dist[None,:]<=.23)
    both=z.supported&old_good
    movement=np.linalg.norm(old_state.targets[:,idx]-z.targets,axis=-1)
    return dict(previous=len(old_panel.points),new=len(panel.points),covered_new=int(z.supported.sum()),
                moved_targets_greater_018=int(np.sum(both&(movement>.18))),
                stations_newly_admitted=int(np.sum(z.supported&new_location[None,:])))

def motion_fit(obs,G,start,activity_intervals,width,aux,measurements,train,camera):
    models=[]; counts=[]
    for i,(m,a,jets,old,im) in enumerate(zip(start,activity_intervals,measurements,obs.tracks,obs.targets)):
        new,log=optimize(m,G,a,width/camera.pitch,obs,old,jets,aux[i],im,train[i+1],camera,True)
        models.append(new)
        counts.append(log)
    return models,counts

def native_score(obs,fit,common,camera):
    train,held,_=common
    G=fit.models[0].geometry
    k=np.linspace(6.,obs.reference.shape[0]-7.,8)
    x=np.zeros(len(k))
    ref=gaussian_filter(obs.reference,.24)
    y=np.linspace(8.,obs.reference.shape[0]-9.,40)
    b=np.c_[G.sample(y)[0],y]
    base=float(np.clip(np.quantile(sample(obs.reference,b),.43),.05,.65)) if G.gap>.34 else .29
    records=[]; params=[]
    for i,(im,m) in enumerate(zip([obs.reference,*obs.targets],[None,*fit.models])):
        a,c=native_block(im,train[i],ref,G,m,k,camera,base)
        v,q=native_block(im,held[i],ref,G,m,k,camera,base)
        if a is None or v is None:
            records.append(dict(rmse=None,robust=.0064,train=len(train[i]),held=len(held[i]),queries=c+q))
            params.append([1.,0.,base])
            continue
        _,_,phi=image_profile(a,x,x)
        Q=optical_design(v,x,x)
        e=Q@phi-v.target
        loss=np.mean(np.minimum(e*e,.105*np.abs(e)))+.0026*np.mean((~v.visible).any(axis=0))
        records.append(dict(rmse=float(np.sqrt(np.mean(e*e))),robust=float(loss),
                            train=len(train[i]),held=len(held[i]),queries=c+q))
        params.append(phi.tolist())
    cost=float(np.mean([x['robust'] for x in records[1:]]))
    return cost,records,params

def train_check(obs,G,state,models,native,camera):
    # Fit illumination on training sites for every checked shape. The
    # arm acceptance sees the same raw locations and finite null likelihood.
    ref=gaussian_filter(obs.reference,.24)
    h=obs.reference.shape[0]
    k=np.linspace(6.,h-7.,8)
    z=np.zeros(len(k))
    losses=[]; checked=0
    for m,I,x in zip(models,obs.targets,native[1:]):
        a,q=native_block(I,x,ref,G,m,k,camera,.30)
        checked+=q
        if a is not None:
            losses.append(image_profile(a,z,z)[0])
    R=float(np.mean(losses)) if losses else .008
    return R+.00105*state.objective,checked

def late_refits(name,obs,camera,graph,seed,smooth,legal_prior,train,common,shared,panel_initial,initial_state,
                carrier):
    start_clock=monotonic()
    G=seed[0].geometry
    lead=seed
    active,evidence=panel_initial,initial_state
    history=[]
    trace_factor=0. if name=='mat_native' else .64
    for j in range(2):
        fixed=initial_state if name=='mat_fixed_identity' else None
        if j==0 or fixed is not None:
            plan,lattice=shared
        else:
            lattice=fixed_lattice(obs,graph,G,lead,smooth)
            plan=material_partition(obs,G,lattice,lead)
        guess,diag=infer_partition(obs,G,lead,common[0],camera,plan,trace_weight=trace_factor,
                           limit=1.7 if j==0 else .40,rounds=21,smooth_prior=0.)
        may_move=name!='mat_fixed_geometry' and (j==0 or name not in ('mat_one_way','mat_native'))
        old_energy,q0=train_check(obs,G,evidence,lead,common[0],camera)
        # Split the chart and motion acceptance decisions. A real interface
        # change transports branchwise extensions before data are reselected.
        proposed=guess if may_move else G
        pre_pose=carrier if j==0 else lead
        carry=[regrid(u,proposed,v,trust=.09 if not obs.real else .83)
               for u,v in zip(pre_pose,legal_prior)]
        panel=panel_initial if fixed is not None else new_array(obs,graph,proposed,carry,smooth)
        z=associate(panel,proposed,carry,fixed=fixed)
        transfer_energy,q1=train_check(obs,proposed,z,carry,common[0],camera)
        moved=may_move and diag['value']<diag['original']-4.e-7
        if j:
            moved&=transfer_energy<old_energy-.000009
        if not moved and may_move:
            proposed=G
            carry=lead
            panel=active
            z=evidence
            transfer_energy=old_energy
        local_aux=[acquire(obs,i,m,proposed)[0] for i,m in enumerate(carry)]
        local_state=activity(panel,z,carry,proposed)
        fits,log=motion_fit(obs,proposed,carry,local_state,0.,local_aux,
                            traces_as_jets(panel,z,proposed),train,camera)
        new_trace=associate(panel,proposed,fits,fixed=fixed)
        energy_new,q2=train_check(obs,proposed,new_trace,fits,common[0],camera)
        accepted=energy_new<=transfer_energy+.000012
        active=panel
        G=proposed
        if accepted:
            lead,evidence=fits,new_trace
        else:
            lead,evidence=carry,z
        diag.update(allowed_to_move=may_move,applied=moved)
        history.append(dict(geometry=diag,accepted_motion=bool(accepted),
                    energy=[float(old_energy),float(transfer_energy),float(energy_new)],
                    conditional_refits=log,updates=sum(v['fit_frame_updates'] for v in log),
                    trace_pixels=int(z.budget['pixels']+new_trace.budget['pixels']),
                    energy_inverse_queries=q0+q1+q2,
                    brought_positions=compare_registrations(panel_initial,initial_state,panel,evidence),
                    material_queries=diag.get('material_queries',0),
                    ancillary_material_panels=sum(len(a) for a in local_aux)))
    f={name+'_0.00':Fit(lead,[],[],0.,[])}
    data=traces_as_jets(active,evidence,G)
    for w in WIDTHS[1:]:
        m,record=motion_fit(obs,G,lead,[a.interval for a in lead],w,local_aux,data,train,camera)
        f[f'{name}_{w:.2f}']=Fit(m,[],record,0.,[])
    return f,dict(steps=history,near_rebuilt=evidence.budget,seconds=monotonic()-start_clock)

def prediction_affinity(obs,graph,held_panel,canonical,fields,camera):
    curves=(fields['native_0.00'].models[0].geometry,fields['old_coupled'].models[0].geometry)
    Q=native_queries(obs,graph,list(curves))
    held=selected_tracks(graph,graph.labels,obs.val_mask)
    costs={}
    for k,m in fields.items():
        f,uses=score_with_ops(m,obs,Q,held,partition=False,order=2)
        opt,row,eta=native_score(obs,f,canonical,camera)
        c=f.models[0].geometry
        a=associate(held_panel,c,f.models)
        legal=min(u.legality() for u in f.models)>.055
        # Compare predictions at fixed common observations. Original
        # global framework's residual already includes raw native sites.
        objective=f.risk_u+.21*a.objective+(.32 if not obs.real else .17)*opt/.0028
        if not legal:
            objective+=1.5
        costs[k]=dict(risk=float(objective),base_risk=float(f.risk_u),photo=float(opt),vtrace=float(a.objective),
                      covered=int(a.supported.sum()),available=int(a.supported.size),
                      raw_native=row,base_operators=uses,legal=bool(legal),radiometry=eta)
        fields[k]=f
    return costs

def infer(reference,images,camera=None,previous=None,block=28,budget=73,real=False,controls=True):
    start=monotonic()
    camera=camera or Camera()
    old=previous or previous_infer(reference,images,camera,block=block,budget=budget,
                                   real=real,ablations=controls)
    obs=old['obs']
    models=old['alternatives']['native_0.00'].models
    smooth=old['alternatives']['native_0.10'].models
    canonical=models[0].geometry
    graph=build(reference,images)
    seed=dict(hard=models,continuous=smooth)
    held=make_panel(obs,graph,canonical,seed,'validation')
    train=make_panel(obs,graph,canonical,seed,'train')
    a=associate(train,canonical,models)
    common=common_native(obs,canonical,models)
    refit_sites=[x[::max(1,len(x)//100)][:100] for x in common[0]]
    a0=fixed_lattice(obs,graph,canonical,models,smooth)
    regional=material_partition(obs,canonical,a0,models)
    keys=('resolution_auto','native_0.00','narrow','strong_visible','coupled','fixed_geometry','fixed_trace',
          'one_way','legacy_budget','multi_auto')
    fields={k:old['alternatives'][k] for k in keys if k in old['alternatives']}
    fields['old_coupled']=old['fit']
    carrier=old['alternatives'].get('coupled_0.00',old['alternatives']['native_0.00']).models
    logs={}
    for key in CONTROLS if controls else ('mat_joint',):
        r,rec=late_refits(key,obs,camera,graph,models,smooth,fields['old_coupled'].models,refit_sites,
                          common,(regional,a0),train,a,carrier)
        fields.update(r)
        logs[key]=rec
    rank=prediction_affinity(obs,graph,held,common,fields,camera)
    for k in CONTROLS:
        names=[x for x in fields if x.startswith(k+'_')]
        if names:
            choice=min(names,key=lambda q:rank[q]['risk'])
            fields[k]=fields[choice]
            rank[k]=dict(rank[choice],selected_width_key=choice)
    alternatives=[k for k in rank if k.startswith('mat_joint_')]
    old_rank=rank['old_coupled']
    # A geometry-conditioned replacement cannot sacrifice the reliable
    # background fit to win on a small number of local interface pixels.
    admissible=[k for k in alternatives if rank[k]['legal'] and (
        rank[k]['base_risk']<=old_rank['base_risk']+(.022 if not real else .009))]
    if admissible:
        candidate=min(admissible,key=lambda q:rank[q]['risk'])
        large_local_gain=rank[candidate]['photo']<.92*old_rank['photo'] and (
            rank[candidate]['vtrace']<=old_rank['vtrace']+.026)
        accept=rank[candidate]['risk']<=old_rank['risk']-.002 or large_local_gain
        chosen=candidate if accept else 'old_coupled'
    else:
        chosen='old_coupled'
    f=fields[chosen]
    fields['deployed']=f
    G=f.models[0].geometry
    y=np.linspace(13.,reference.shape[0]-14.,80)
    allowed=[k for k in ['old_coupled',*alternatives]
             if rank[k]['risk']<=rank[chosen]['risk']+.13]
    distance=np.asarray(DISTANCES)/camera.pitch
    series=lambda k: np.asarray([jumps(m,m.geometry,y,distance)*camera.pitch for m in fields[k].models])
    predicted=series(chosen)
    radius=np.max([abs(series(k)-predicted) for k in allowed],axis=0)
    radius+=(.115+.09/(np.asarray(DISTANCES)+.75))[None,:,None,None]
    return dict(scene_shape=reference.shape,curve=G,selected=chosen,fit=f,alternatives=fields,
                geometries=[G,canonical],obs=obs,common=common,
                seconds=monotonic()-start,geometry_diagnostics=dict(allowed=allowed),
                budget=dict(controls=logs,rank=rank,graph=graph.counts,physical_pixel_pitch=camera.pitch,
                            shared_training_pixels=list(map(len,common[0])),shared_held_pixels=list(map(len,common[1])),
                            shared_test_pixels=list(map(len,common[2])),site_grid=len(a0.points)),
                activity=measured_activity(f,G,y,camera.pitch),
                observation=dict(radii=DISTANCES,y=y.tolist(),estimate=predicted,raw_radius=radius))
