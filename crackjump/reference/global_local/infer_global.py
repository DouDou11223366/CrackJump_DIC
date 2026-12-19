"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import time
import numpy as np
from graph_tracks import build, optimize, selected_tracks, transfer
from structure_global import activity, local_profile, rows_at, search
from infer_identity import solve as identity_solve
from fitting import Fit
from forward_dic import Tracks, huber, radiometry, sample
from infer_joint import target_edge_observations
from joint_motion import Intervals
from joint_optics import JointOptics
from sided_fit import fit_candidate, join_tracks
from infer_sided import rough_models
from lip_tracks import patch_sample

WIDTHS=(0.,.05,.10,.18,.25,4.5)

CHEAP=(0.,.10,4.5)

@dataclass
class Configuration:
    curve: object
    intervals: list
    material: list
    lips: list
    edges: list

def empty_tracks():
    return Tracks(np.empty((0,2)),np.empty((0,2)),np.empty(0))

def absorb(a,b,fraction):
    if len(b.reference)==0:
        return a
    b=Tracks(b.reference,b.target,b.quality*fraction)
    return join_tracks(a,b)

def actual_flow(graph,shape):
    h,w=shape
    mapped=[]
    for record in graph.flow:
        s=record[1][2]
        u=record[1][0]
        y,x=np.indices(u.shape[:2],dtype=float)
        p=np.c_[x.ravel(),y.ravel()]/s
        q,wf=transfer(record,p)
        mapped.append(((q-p).reshape(*u.shape),wf.reshape(u.shape[:2]),s))
    return mapped

def shared_pixels(obs,graph,curves):
    h,w=obs.reference.shape
    outputs=[]
    for record in graph.flow:
        y=np.linspace(5,h-6,109)
        edges=[]
        for c in curves:
            l,r=c.edges(y)
            for e in (l,r):
                p=transfer(record,e)[0]
                edges.append(p[np.argsort(p[:,1])])
        def queries(p,near,far):
            d=np.min([abs(p[:,0]-np.interp(p[:,1],s[:,1],s[:,0])) for s in edges],axis=0)
            j=np.argsort(d,kind='stable')[:near]
            k=np.setdiff1d(np.arange(len(p)),j)[:far]
            a=p[np.r_[j,k]]
            return a,np.arange(len(a))<len(j)
        outputs.append((queries(obs.train,16,138),queries(obs.select,12,108)))
    return outputs

def motion_loss(model,tracks):
    if not len(tracks.reference) or sum(tracks.quality)<1e-9:
        return None
    e=np.linalg.norm(model.map(tracks.reference)-tracks.target,axis=1)
    return float(np.average(huber(e/.58)[0],weights=tracks.quality))

def risk(model,op,image,coef,ordinary,graph):
    d,s=op.design(model)
    er=d@coef-sample(image,op.xy)
    photo=float(np.mean(huber(er/.052)[0]))
    o=motion_loss(model,ordinary)
    g=motion_loss(model,graph)
    wt=np.asarray([.39 if o is not None else 0.,.61 if g is not None else 0.])
    mv=float(wt@np.asarray([o or 0.,g or 0.])/sum(wt)) if sum(wt) else photo
    val=.76*mv+.24*photo+1.05*float(np.mean(s[:,0]))+.48*float(np.mean(s[:,1]))
    return dict(value=val,track=o,graph=g,photo=photo,rmse=float(np.sqrt(np.mean(er**2))),
                atlas_fail=float(np.mean(s[:,0])),overlap=float(np.mean(s[:,1])))

def pack(rows,records=None):
    return Fit([v[0] for v in rows],[v[1] for v in rows],[] if records is None else records,
               float(np.mean([v[2]['value'] for v in rows])),[v[2] for v in rows])

def score_with_ops(fit,obs,pixels,held,partition=False,order=3):
    rows=[]
    counter=[]
    for mod,(a,b),im,ordinary,graph in zip(fit.models,pixels,obs.targets,obs.validation,held):
        x,ma=a
        y,mb=b
        train=JointOptics(x,obs.texture,ma,order=order,partition=partition)
        test=JointOptics(y,obs.texture,mb,order=order,partition=partition)
        a,_=train.design(mod)
        coef=radiometry(a,sample(im,x))
        rows.append((mod,coef,risk(mod,test,im,coef,ordinary,graph)))
        counter.append(dict(train=train.counts(),validation=test.counts()))
    return pack(rows,fit.logs),counter

def geometry_reward(curve,scan):
    # A weak, shared image-derived geometry term. The denominator includes
    # the complete interface length, so short isolated dark outliers lose.
    y=scan.y
    x=curve.sample(y)[0]
    target=rows_at(scan,scan.target_ridge,x)
    ref=rows_at(scan,scan.gap,x)
    aa=np.mean(np.minimum(target/.14,1.0))
    rr=np.mean(np.minimum(ref/.20,1.0)) if curve.gap>.70 else 0.
    return float(.075*aa+.09*rr)

def config_lips(obs,curve,material,enabled):
    if not enabled:
        return [None]*len(material)
    result=[]
    for i,track in enumerate(material):
        a,b=rough_models(obs,curve,track)
        # Precise patch fits are spent after full-view identity association.
        # Larger supports provide a check on the near-lip candidates.
        result.append(patch_sample(obs,i,curve,a,b,levels=(.72,1.45,2.7,4.8,8.5)))
    return result

def full_intervals(shape):
    return Intervals(((0.,shape[0]-1.),),max(3.5,.035*shape[0]))

def run_fits(config,obs,pixels,held,seed,widths,photo=False,partition=False,order=3):
    pool={w:[] for w in widths}
    ledger=[]
    for t,(im,(a,b),interval,warm,v,hold,trace,lips) in enumerate(zip(obs.targets,pixels,config.intervals,
                         seed,obs.validation,held,config.material,config.lips)):
        train=JointOptics(a[0],obs.texture,a[1],order=order,partition=partition)
        val=JointOptics(b[0],obs.texture,b[1],order=order,partition=partition)
        raw=trace
        p=empty_tracks() if lips is None else lips.validation
        mat=trace if lips is None else absorb(trace,lips.train,.66)
        chosen={}
        for width in widths:
            f=fit_candidate(im.shape,config.curve,interval,width,mat,raw,v,p,im,warm,
                            config.edges,t,train,val,photo)
            # The same check points and graph observations score every field.
            s=risk(f.model,val,im,f.coef,v,hold)
            pool[width].append((f.model,f.coef,s))
            chosen[str(width)]=f.diagnostics
        ledger.append(dict(fits=len(widths), photo_fits=len(widths)*int(photo), train=train.counts(),
                           validation=val.counts(), optimization=chosen))
    return {w:pack(rows,[d['optimization'][str(w)] for d in ledger]) for w,rows in pool.items()},ledger

def field_rank(f,scan):
    # A positive-width model can still predict a real reference void.
    # The same curve evidence is therefore used for all widths.
    g=f.models[0].geometry
    return f.risk_u-geometry_reward(g,scan)

def width_ranking(pool,scan):
    return min(pool,key=lambda w:field_rank(pool[w],scan))

def profile_fits(labels,curve,obs,graph,acquire=True):
    traces=selected_tracks(graph,labels,obs.train_mask,curve)
    material=[]
    for raw,earlier in zip(traces,obs.tracks):
        # Maintain genuine global observations and preserve the ordinary
        # correspondence pool when the lattice leaves little support.
        influence=1.20 if obs.real else 1.85
        combined=absorb(earlier,raw,influence)
        material.append(combined)
    lips=config_lips(obs,curve,material,acquire)
    return material,lips

def budget_optics(f,config,obs,pixels,held,seed,mode):
    """Run a real fixed motion-refit schedule with shared image coordinates."""
    widths=[m.continuous_width for m in f.models]
    result=[]
    counters=[]
    for t,(model,im,data,lips,slot,ordinary,z,warm,width,interval) in enumerate(zip(
        f.models,obs.targets,config.material,config.lips,pixels,obs.validation,held,seed,widths,config.intervals)):
        (x,m),(y,n)=slot
        if mode=='fast':
            m=m*False
            n=n*False
        if mode=='selective':
            py=interval.at(x[:,1]-(np.median(data.target[:,1]-data.reference[:,1]) if len(data.reference) else 0.))[0]
            qy=interval.at(y[:,1]-(np.median(data.target[:,1]-data.reference[:,1]) if len(data.reference) else 0.))[0]
            m=m&(py>.30)
            n=n&(qy>.30)
        if mode=='spread':
            def take(mask,num):
                ids=np.flatnonzero(mask)
                out=mask*False
                if num:
                    out[ids[np.rint(np.linspace(0,len(ids)-1,num)).astype(int)]]=True
                return out
            shift=np.median(data.target[:,1]-data.reference[:,1]) if len(data.reference) else 0.
            num=np.sum(m&(interval.at(x[:,1]-shift)[0]>.30))
            den=np.sum(n&(interval.at(y[:,1]-shift)[0]>.30))
            m,n=take(m,int(num)),take(n,int(den))
        train=JointOptics(x,obs.texture,m,order=5,keep_all_nodes=True)
        test=JointOptics(y,obs.texture,n,order=5,keep_all_nodes=True)
        near=empty_tracks() if lips is None else lips.validation
        material=data if lips is None else absorb(data,lips.train,.66)
        m=fit_candidate(im.shape,config.curve,interval,width,material,data,ordinary,
                         near,im,warm,config.edges,t,train,test,True,optical_scales=(1.,))
        stats=risk(m.model,test,im,m.coef,ordinary,z)
        result.append((m.model,m.coef,stats))
        counters.append(dict(train=train.counts(),validation=test.counts(),state=m.diagnostics['optical']))
    field=pack(result,[v['state'] for v in counters])
    diagnostic=dict(mode=mode,frames=counters,attempted_motion_refits=len(counters))
    return field,diagnostic

def solve(ref,targets,block=32,budget=100,real=False,baseline=None,controls=True):
    start=time.monotonic()
    if baseline is None:
        parent,old=identity_solve(ref,targets,block,budget,real,controls=False)
        obs=parent['obs']
    else:
        obs,old=baseline
    old_main=old['deployed']
    g=build(ref,targets)
    z0,_=optimize(g)
    seen=selected_tracks(g,z0,obs.val_mask)
    s=search(ref,targets,g,z0)
    fixed=old_main.models[0].geometry
    # The global nomination is developed from raw images without the previous
    # geometries. The inherited field enters only as a full comparator.
    pre=[]
    flow=actual_flow(g,ref.shape)
    feedback_log=[]
    for first in s.curves:
        iv,audit=activity(s,first,ref.shape)
        z1,_=optimize(g,first,iv)
        updated=search(ref,targets,g,z1)
        q=min(updated.curves,key=lambda c:np.median(abs(c.sample(s.y)[0]-first.sample(s.y)[0])))
        displacement=np.median(abs(q.sample(s.y)[0]-first.sample(s.y)[0]))
        # Re-associate variable sites after any material-induced curve update.
        same_chart=displacement<max(9.5,.028*ref.shape[1])
        update_chart=same_chart and displacement>.15
        val,profile=local_profile(ref,targets,g,q if update_chart else first,updated if update_chart else s)
        act,audit1=activity(updated if update_chart else s,val,ref.shape)
        zz,_=optimize(g,val,act)
        ee,_=target_edge_observations(obs,val,flow,[])
        material,lips=profile_fits(zz,val,obs,g,acquire=True)
        config=Configuration(val,act,material,lips,ee)
        pre.append((config,zz,first,iv,ee))
        feedback_log.append(dict(initial=first.to_dict(),updated=val.to_dict(),median_shift=float(displacement),
                         changed_first=int((z0!=z1).sum()),changed_feedback=int((z1!=zz).sum()),
                         profile_initial=audit,profile_final=audit1,native_two_sided_profile=profile,
                         optical_query=updated.counts))
    allcurves=[fixed,*[p[0].curve for p in pre]]
    queries=shared_pixels(obs,g,allcurves)
    counters={}
    alts={}
    native_hold={}
    for k in ('deployed','old_joint','previous_visible','global_split','new_narrow','prior_sided'):
        if k in old:
            alts['identity' if k=='deployed' else k],counters['common_'+k]=score_with_ops(old[k],obs,queries,seen)
    config,z,first,iv,edges=pre[0]
    p,b=run_fits(config,obs,queries,seen,old_main.models,WIDTHS)
    counters['full_chart']=b
    nf=(config,z,p,'full_chart')
    shortlist=[nf]
    if len(pre)>1:
        a,z_alt,_,_,_=pre[1]
        q,b=run_fits(a,obs,queries,seen,old_main.models,CHEAP)
        counters['independent_edges']=b
        shortlist.append((a,z_alt,q,'independent_edges'))
    def ascending(entry):
        return min(field_rank(f,s) for f in entry[2].values())
    chosen_config,labels,pool,name=min(shortlist,key=ascending)
    w=width_ranking(pool,s)
    for a,zx,p,k in shortlist:
        for width,result in p.items():
            alts[f'{k}_width_{width:.2f}']=result
    winner=pool[w]
    fast,ledger=budget_optics(winner,chosen_config,obs,queries,seen,old_main.models,'fast')
    alts['fast_optics']=fast
    counters['fast_optics']=ledger
    selective,ledger=budget_optics(winner,chosen_config,obs,queries,seen,old_main.models,'selective')
    alts['selective_optics']=selective
    counters['selective_optics']=ledger
    alts['new_structure']=winner
    if controls:
        complete,eth=budget_optics(winner,chosen_config,obs,queries,seen,old_main.models,'full')
        spread,es=budget_optics(winner,chosen_config,obs,queries,seen,old_main.models,'spread')
        alts['full_precision_optics']=complete
        alts['equal_optical_budget_spread']=spread
        counters['full_precision_optics']=eth
        counters['equal_optical_budget_spread']=es
        v,_=activity(s,fixed,ref.shape)
        same_edges,_=target_edge_observations(obs,fixed,flow,[])
        # Equal native score pixels and real width fits as in the complete
        # six-width globally discovered arm. Material identities are shared.
        c=Configuration(fixed,v,config.material,config.lips,same_edges)
        control,b=run_fits(c,obs,queries,seen,old_main.models,WIDTHS)
        counters['equal_budget_fixed_geometry']=b
        alts['equal_budget_fixed_geometry']=control[width_ranking(control,s)]
        alts['fixed_geometry']=control[w]
        # Material ablation retains the actual new geometry and intervals.
        c=Configuration(chosen_config.curve,chosen_config.intervals,obs.tracks,
                        [None]*len(targets),chosen_config.edges)
        q,b=run_fits(c,obs,queries,seen,old_main.models,(w,))
        alts['fixed_material']=q[w]
        counters['fixed_material']=b
        v=[full_intervals(ref.shape) for _ in targets]
        c=Configuration(chosen_config.curve,v,chosen_config.material,chosen_config.lips,chosen_config.edges)
        q,b=run_fits(c,obs,queries,seen,old_main.models,(w,))
        alts['fixed_structure']=q[w]
        counters['fixed_structure']=b
        c=Configuration(chosen_config.curve,chosen_config.intervals,chosen_config.material,[None]*len(targets),chosen_config.edges)
        q,b=run_fits(c,obs,queries,seen,old_main.models,(w,))
        alts['without_lip_precision']=q[w]
        counters['without_lip_precision']=b
        c=Configuration(first,iv,config.material,config.lips,edges)
        q,b=run_fits(c,obs,queries,seen,old_main.models,(w,))
        alts['no_material_geometry_feedback']=q[w]
        counters['no_material_geometry_feedback']=b
    # Refits and inherited hypotheses face the same blind decision criterion.
    choices={k:alts[k] for k in ('identity','previous_visible','new_narrow','new_structure','fast_optics','selective_optics')
               if k in alts}
    # Validate selective refits with the same scoring operator as all others.
    for k in ('fast_optics','selective_optics'):
        choices[k],native_hold[k]=score_with_ops(choices[k],obs,queries,seen)
        alts[k]=choices[k]
    # Continuous and split structures compete unconditionally.
    for a,zx,p,k in shortlist:
        best_n=min((v for zz,v in p.items() if zz>0.),key=lambda f:field_rank(f,s))
        choices[k+'_continuous']=best_n
        choices[k+'_hard']=p[0.]
    name=min(choices,key=lambda k:field_rank(choices[k],s))
    main=choices[name]
    alts.update(choices)
    counters['final_common']=native_hold
    lids=[x.metadata for x in chosen_config.lips if x is not None]
    geometry_diag=dict(global_search=s.counts,material_feedback=feedback_log,
                         graph=g.counts,selected=name,conditional_geometry=chosen_config.curve.to_dict(),
                         structure_width=w, reassigned_count=int((z0!=labels).sum()),
                         ranking={k:field_rank(v,s) for k,v in choices.items()},
                         local_measurements=lids)
    return dict(scene_shape=ref.shape,obs=obs,fit=main,selected=name,
                alternatives=alts,geometry_diagnostics=geometry_diag,geometries=allcurves,curve=main.models[0].geometry,
                budget=counters,seconds=time.monotonic()-start,graph=g,labels=labels,initial_labels=z0,
                acquisition=chosen_config.lips)
