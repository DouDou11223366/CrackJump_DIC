"""Numerical kernel for reference-coordinate discontinuous DIC."""

from time import monotonic
import numpy as np
from graph_tracks import build, selected_tracks
from fitting import Fit
from forward_dic import radiometry, sample
from infer_global import score_with_ops
from infer_multi_state import native_queries
from infer_resolution import infer as resolution_infer, sample_layout
from infer_scale import ACTIVATION_THRESHOLD, DISTANCES, activity_smoothing, jumps
from scipy.ndimage import gaussian_filter1d
from joint_optics import JointOptics
from lip_scale import acquire
from sensor_optics import Camera
from sided_fit import project_update
from sided_motion import SidedFamily
from motion_update import optimize as optimize_motion
from chart_fit import activity, update
from trace_bank import associate, make_panel, traces_as_jets

ARMS=('fixed_geometry','fixed_trace','one_way','coupled','legacy_budget')

ADDED_WIDTHS=(0.,.10,.25)

PRIOR_KEYS=('multi_auto','strong_visible','narrow','joint_0.00','native_0.00',
            'native_0.05','native_0.10','native_0.18','native_0.25')

def rechart(old,C):
    new=SidedFamily(old.shape,C,old.interval,old.width,radius=old.radius)
    if len(old.parameters)!=len(new.parameters):
        raise ValueError('The seeded family lacks the side-specific degrees of freedom.')
    start=np.zeros_like(old.parameters)
    start[:new.base]=old.parameters[:old.base]
    G=new.basis(new.check_points(),None,True)[1]
    project_update(new,old.parameters,np.eye(new.size),G,start)
    return new

def material_delta(x,z,y,C):
    a=np.abs(x.points[:,0]-C.sample(x.points[:,1])[0])
    both=z.supported&y.supported
    change=np.linalg.norm(z.targets-y.targets,axis=-1)
    return dict(assignment_changed=int(((z.labels!=y.labels)&both).sum()),
                physical_target_changed=int(((change>.18)&both).sum()),
                eligibility_changed=int((z.supported!=y.supported).sum()),
                side_changed=int((z.side!=y.side).sum()),common_matches=int(both.sum()),
                mean_common_target_shift=float(change[both].mean()) if both.any() else None,
                near_input_stations=int((a<2.).sum()))

def motion_fit(obs,panel,state,C,models,iv,width,aux,opt_train,camera,photo_step):
    track=traces_as_jets(panel,state,C)
    output=[]; log=[]
    for i,(seed,interval,im,prior,jets) in enumerate(zip(models,iv,obs.targets,obs.tracks,track)):
        f,rec=optimize_motion(seed,C,interval,width/camera.pitch,obs,prior,jets,
                              aux[i],im,opt_train[i+1],camera,photo_step)
        output.append(f)
        log.append(dict(rec,width_physical=width))
    return output,log

def solution_energy(obs,fields,C,traces,train,camera):
    optical=[]
    ray_ledger=0
    for k,(m,image) in enumerate(zip(fields,obs.targets)):
        query=train[k+1]
        op=JointOptics(query,obs.reference,np.ones(len(query),bool),
                      sigma=camera.native_sigma,order=2,partition=False)
        A,stats=op.design(m)
        B=sample(image,query)
        e=A@radiometry(A,B)-B
        robust=np.minimum(e*e,.095*np.abs(e))
        optical.append(float(np.mean(robust)/(.055**2)+.17*stats[:,0].mean()+.21*stats[:,1].mean()))
        ray_ledger+=int(len(query))*4
    return .37*traces.objective+.31*float(np.mean(optical)),ray_ledger

def solve_arm(name,obs,panel,initial,C0,initial_state,aux,train,camera,photo_step=True):
    start=monotonic()
    C=C0
    models=initial
    arm=[]
    last=None
    for step in range(2):
        mode='legacy' if name=='legacy_budget' else 'joint'
        z=associate(panel,C,models,mode,
                    fixed=initial_state if name=='fixed_trace' else None)
        should_move=name!='fixed_geometry' and not(name=='one_way' and step>0)
        # Every arm uses the same native pixels and a chart profile. The fixed
        # geometry arm spends its candidate refits on the inherited chart.
        proposal,chart=update(obs,panel,z,models,C,train,camera,
                              trace=name in ('coupled','fixed_trace','registered'))
        if should_move:
            G=proposal
            current=[rechart(m,G) for m in models]
        else:
            G=C
            current=models
        linked=associate(panel,G,current,mode,
                         fixed=initial_state if name=='fixed_trace' else None)
        change=material_delta(panel,z,linked,C0)
        structure=activity(panel,linked,current,G)
        fitted,schedule=motion_fit(obs,panel,linked,G,current,structure,0.,aux,train,camera,photo_step)
        relink=associate(panel,G,fitted,mode,
                         fixed=initial_state if name=='fixed_trace' else None)
        old_energy,q0=solution_energy(obs,models,C,z,train,camera)
        new_energy,q1=solution_energy(obs,fitted,G,relink,train,camera)
        # Permit a small tolerance for the lightweight optical approximation.
        # Each proposal includes material reassociation and a legal fit before
        # this check. Rejections never alter the frozen observation domain.
        allowed=new_energy<=old_energy+.022
        if allowed:
            models=fitted
            C=G
            last=relink
        else:
            last=z
        arm.append(dict(step=step,trace_before=z.budget,trace_after=linked.budget,
                         post_motion_trace=relink.budget,optical_solution_rays=q0+q1,
                         training_energy=[old_energy,new_energy],accepted=bool(allowed),
                         curve_profile=chart,geometry_applied=bool(should_move and allowed),
                         link_change=change,fit=schedule))
    choices={}
    for width in ADDED_WIDTHS:
        if width==0.:
            f=models
            budget=[]
        else:
            f,budget=motion_fit(obs,panel,last,C,models,[m.interval for m in models],
                                width,aux,train,camera,photo_step)
        choices[f'{name}_{width:.2f}']=Fit(f,[],budget,0.,[])
    return choices,dict(iterations=arm,seconds=monotonic()-start,trained_material=last)

def held_cue(panel,state,models):
    if len(panel.points)==0:
        return dict(objective=.65,matched=0,ambiguous=0,valid_motion_error=None,
                    eligible=0,unsupported=0,unsupported_policy='uniform_null_cost')
    radius=np.linalg.norm(np.asarray([m.map(panel.points) for m in models])-state.targets,axis=-1)
    eligible=state.supported.size
    return dict(objective=state.objective, matched=int(state.supported.sum()),
                ambiguous=int(state.ambiguity.sum()),unsupported=eligible-int(state.supported.sum()),
                valid_motion_error=float(radius[state.supported].mean()) if state.supported.any() else None,
                eligible=eligible)

def evidence(obs,g,bank,pixels,curves,fields,camera):
    held=selected_tracks(g,g.labels,obs.val_mask)
    Q=native_queries(obs,g,curves)
    stats={}
    for name,fit in fields.items():
        f,b=score_with_ops(fit,obs,Q,held,partition=False,order=2)
        fields[name]=f
        C=f.models[0].geometry
        z=associate(bank,C,f.models)
        m=held_cue(bank,z,f.models)
        records=[]
        for n,X in enumerate(f.models):
            # Use the raw reference as a lightweight shared appearance proxy.
            # Native sample sites were fixed before considering any candidate.
            train=JointOptics(pixels[0][n+1],obs.reference,np.ones(len(pixels[0][n+1]),bool),
                              sigma=camera.native_sigma,order=2,partition=False)
            val=JointOptics(pixels[1][n],obs.reference,np.ones(len(pixels[1][n]),bool),
                           sigma=camera.native_sigma,order=2,partition=False)
            basis=train.design(X)[0]
            gain=radiometry(basis,sample(obs.targets[n],train.xy))
            d,flags=val.design(X)
            err=d@gain-sample(obs.targets[n],val.xy)
            k=np.maximum(.04,.055)
            penalty=np.mean(np.minimum(err*err,1.6*k*abs(err)))/(.055**2)
            penalty+=.17*flags[:,0].mean()+.22*flags[:,1].mean()
            records.append(dict(cost=float(penalty),rmse=float(np.sqrt(np.mean(err**2))),
                                original_pixels=len(err),queries=val.counts(),training=train.counts()))
        pt=float(np.mean([v['cost'] for v in records]))
        risk=f.risk_u+.31*m['objective']+(.32 if not obs.real else .20)*pt
        stats[name]=dict(metric=float(risk),global_risk=f.risk_u,material=m,photometric=pt,
                         sensor=records,global_optical=b,trace_queries=z.budget)
    return stats

def infer(ref,images,camera=None,prior=None,block=28,budget=73,real=False,ablations=False,photo_step=True,registered_geometry=None):
    tic=monotonic()
    cam=camera if camera else Camera()
    old=prior if prior is not None else resolution_infer(ref,images,cam,block=block,budget=budget,
                                                        real=real,controls=False,optical_size=48)
    obs=old['obs']
    graph=build(ref,images)
    hard=old['alternatives']['native_0.00']
    smooth=old['alternatives']['native_0.10']
    C=hard.models[0].geometry
    seeds=dict(hard=hard.models,continuous=smooth.models)
    training=make_panel(obs,graph,C,seeds,'train')
    validation=make_panel(obs,graph,C,seeds,'validation')
    inherited=associate(training,C,hard.models,'independent')
    train,valid,test=sample_layout(obs,hard,old['fit'],cam,68 if not real else 74)
    aux=[]; prior_patch=[]
    for k,m in enumerate(hard.models):
        j,log=acquire(obs,k,m,C)
        aux.append(j)
        prior_patch.append(log)
    priors={k:old['alternatives'][k] for k in PRIOR_KEYS if k in old['alternatives']}
    priors['resolution_auto']=old['fit']
    fields=dict(priors)
    available=ARMS if ablations else ('coupled',)
    if registered_geometry is not None:
        available=(*available,'registered')
    budgets={}
    learned={}
    for name in available:
        U,G=(hard.models,C) if name!='registered' else (
            [rechart(m,registered_geometry) for m in hard.models],registered_geometry)
        f,info=solve_arm(name,obs,training,U,G,inherited,aux,train,cam,photo_step)
        learned[name]=info.pop('trained_material')
        fields.update(f)
        budgets[name]=info
    fixed_references=[C,old['fit'].models[0].geometry]
    metrics=evidence(obs,graph,validation,(train,valid,test),fixed_references,fields,cam)
    chosen={}
    stock=['resolution_auto']
    for a in available:
        n=[k for k in fields.keys() if k.startswith(a+'_')]
        chosen[a]=min(n,key=lambda k:metrics[k]['metric'])
        fields[a]=fields[chosen[a]]
    ranks={k:metrics[k]['metric'] for k in stock+[k for k in metrics if k.startswith(('coupled_','registered_'))]}
    selected=min(ranks,key=ranks.get)
    prior_key='resolution_auto'
    # The older complete scene remains a deployable candidate on the same
    # held observations. A negligible change does not trigger a new field.
    if ranks[prior_key]<= ranks[selected]+(.005 if not real else .015):
        selected=prior_key
    f=fields[selected]
    fields['deployed']=f
    G=f.models[0].geometry
    v=np.linspace(13.,ref.shape[0]-14.,80)
    def contrast(key):
        return np.asarray([jumps(m,m.geometry,v,np.asarray(DISTANCES)/cam.pitch)*cam.pitch
                           for m in fields[key].models])
    best=contrast(selected)
    plausible=[k for k,c in ranks.items() if c<=ranks[selected]+.13]
    radius=np.max(np.abs([contrast(k)-best for k in plausible]),axis=0)+(
                   .115+.09/(np.asarray(DISTANCES)+.75))[None,:,None,None]
    note=dict(train=training.budget,validation=validation.budget,legacy_precision_patches=prior_patch,
              per_arm=budgets,all_ranks=ranks,selection=chosen,common_evidence=metrics,
              selected=selected,compatible=plausible,camera=cam.__dict__)
    return dict(scene_shape=ref.shape,selected=selected,curve=G,
                geometries=[C,G],fit=f,alternatives=fields,obs=obs,
                geometry_diagnostics=dict(compatible=plausible,selection=chosen),
                seconds=monotonic()-tic,budget=note,train_panel=training,
                near_models=learned,validation_panel=validation,
                activity=measured_activity(f,G,v,cam.pitch),
                observability=dict(radii=DISTANCES,y=v,estimate=best,raw_radius=radius),
                routing=dict(selected=selected,compatible=plausible))

def measured_activity(fit, curve, y, pitch):
    rows = []
    for model in fit.models:
        q = jumps(model, curve, y, (2. / pitch, 8. / pitch)) * pitch
        signal = gaussian_filter1d(abs(q[0] - .25 * q[1]), activity_smoothing(curve), axis=0)
        bounds = {}
        for i, name in enumerate(('normal','tangent')):
            active = signal[:, i] >= ACTIVATION_THRESHOLD[i]
            knots = np.flatnonzero(np.diff(np.r_[False, active, False]))
            bounds[name] = [[float(y[a]), float(y[b - 1])] for a,b in knots.reshape(-1,2) if b - a >= 3]
        w = model.width * pitch
        family = 'conditional_split' if w == 0. else ('narrow_continuous' if w <= .25 else 'continuous')
        rows.append(dict(y=y.tolist(), intervals=bounds, amplitude=signal.tolist(), amplitude_in='physical_pitch_units',
                         physical_probe_distances=[2.,8.], reference_gap=float(curve.gap)*pitch,
                         kinematic_family=family, independent_opening_or_slip_confirmation=None))
    return rows
