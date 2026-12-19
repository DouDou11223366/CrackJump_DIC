"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
from time import monotonic
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from graph_tracks import build
from fitting import Fit
from forward_dic import sample
from material_chart import fixed_lattice, grid_sites, material_partition, native_block, optical_design
from trace_bank import associate, make_panel
from transport import ShapeChart, branch_anchors, clone, feasible, gram_matrix, motion_modes, transport

STEPS=(1.,.5,.25)

def stack(parts):
    return np.concatenate([np.ravel(x) for x in parts])

def corr_masks(a,points):
    return sample(a.astype(float),points)>.90

def shrink(e,scale):
    # Residual whose square equals the smooth robust loss up to a constant.
    return e*np.sqrt(2./(1.+np.sqrt(1.+(e/scale)**2)))

def solve_light(A,y,noise):
    prior=np.array([1.,0.,.30])
    reg=max(.50,.012*len(y))*np.array([1.,.78,.81])
    p=prior.copy()
    for _ in range(5):
        w=1./np.sqrt(1.+((A@p-y)/noise)**2)
        p=np.linalg.solve(A.T@(w[:,None]*A)+np.diag(reg), A.T@(w*y)+reg*prior)
    return p, np.sqrt(reg)*(p-prior)

def common_sites(obs,models,maximum=240):
    """Choose integer measurement sites once, keeping train, validation and test disjoint."""
    g=models[0].geometry
    reference=[None,*models]
    return tuple([grid_sites(g,obs,m,lateral=9.2,maximum=maximum,block=a) for a in reference]
                 for m in (obs.train_mask,obs.val_mask,obs.test_mask))

@dataclass
class TrackRows:
    points: np.ndarray
    targets: np.ndarray
    side: np.ndarray
    weight: np.ndarray
    robust_radius: float

    def residual(self,model):
        e=model.map(self.points,self.side)-self.targets
        return (self.weight[:,None]*shrink(e,self.robust_radius)).ravel()

@dataclass
class Energy:
    residual: np.ndarray
    signature: np.ndarray
    photo: np.ndarray
    info: dict

class FrameResidual:
    def __init__(self,model,atlas,image,queries,camera,tracks,anchor,weight,operator=native_block):
        self.atlas=atlas
        self.image=image
        self.queries=queries
        self.camera=camera
        self.tracks=tracks
        self.start=model
        self.P,self.sign,w=anchor
        outside=abs(self.P[:,0]-model.geometry.sample(self.P[:,1])[0])>max(7.,.65*model.radius)
        self.far=self.P[outside]
        self.farside=self.sign[outside]
        self.fartarget=model.map(self.far,self.farside)
        self.w=weight
        self.operator=operator
        self.calls=0
        self.pixels=0
        self.inverse_queries=0

    def native(self,model):
        q=self.queries
        self.calls+=1
        self.pixels+=len(q)
        if not len(q):
            return (),np.empty(0,dtype=bool),np.empty(0),dict(native_pixels=0,latent_invalid=None)
        g=model.geometry
        zero=np.zeros(1)
        block,n=self.operator(self.image,q,self.atlas,g,model,np.array([0.]),self.camera,.30)
        self.inverse_queries+=n
        A=optical_design(block,zero,zero)
        noise=max(.039,2.5*self.camera.noise)
        eta,delta=solve_light(A,block.target,noise)
        pred=A@eta
        e=pred-block.target
        z=np.sqrt(self.w/max(1,len(q)))
        missing=(~block.visible).sum(axis=0)*.028
        details=dict(native_pixels=len(q),fixed_sample_rmse=float(np.sqrt(np.mean(e*e))),
                     invalid_branch=float(np.mean(~block.visible)),radiometry=eta.tolist())
        return (z*shrink(e,noise),z*delta,z*missing),block.visible.ravel(),pred,details

    def residual(self,model):
        n,flags,photo,info=self.native(model)
        track_parts=[x.residual(model) for x in self.tracks]
        far=model.map(self.far,self.farside)-self.fartarget
        z=np.sqrt(self.w*.0024/max(1,len(far)))
        data=stack((*n,*track_parts))
        return Energy(np.r_[data,z*far.ravel()],flags,photo,
                      dict(info,data_length=len(data),fixed_track_count=sum(len(x.points) for x in self.tracks)))

    def counts(self):
        return dict(native_calls=self.calls,native_pixel_queries=self.pixels,inverse_queries=self.inverse_queries)

def frame_tracks(obs,model,panel,z,i,weight):
    # Global anchor material points are kept on one reference partition in
    # each tangent step. Near correspondences can return as discrete choices.
    T=obs.tracks[i]
    keep=corr_masks(obs.train_mask,T.reference)&corr_masks(obs.train_mask,T.target)
    X,P,q=T.reference[keep],T.target[keep],T.quality[keep]
    s=np.where(X[:,0]<model.geometry.sample(X[:,1])[0],-1,1)
    far=np.abs(X[:,0]-model.geometry.sample(X[:,1])[0])>max(6.,.48*model.radius)
    w=np.sqrt(weight*.0021*(q*np.where(far,1.,.35))/max(1.,q.sum()))
    arms=[TrackRows(X,P,s,w,.65)]
    use=z.supported[i]
    X,P=panel.points[use],z.targets[i,use]
    q=z.weight[i,use]
    w=np.sqrt(weight*.0038*q/max(8.,q.sum()))
    arms.append(TrackRows(X,P,z.side[use],w,.55))
    return arms

class RegionResidual:
    def __init__(self,plan,curve,camera,models):
        self.xy=plan.points
        self.weights=plan.weights
        self.c=plan.costs
        c,s,g,_=curve.sample(self.xy[:,1])
        cov=np.asarray(camera.native_sigma[::-1])**2 + 1./12.
        if len(c):
            # Project the native resolution along the candidate reference normal.
            normals=np.c_[np.ones(len(c)),-s]/np.sqrt(1.+s*s)[:,None]
            sigma2=(normals*normals)@cov
            strength=np.mean([np.linalg.norm(m.map(self.xy,-1)-m.map(self.xy,1),axis=1)
                              for m in models],axis=0)
            separated=strength/(strength+np.sqrt(sigma2)+.2)
            directional=(abs(np.diff(self.c,axis=1)[:,0])/.84).clip(0.,1.)
            # Uncertain centers have wider assignments, constrained by the
            # PSF and actual separation of the two transported tracks.
            width=np.sqrt(sigma2)*(.43+.31*(1.-separated*directional))
            self.sigma=width*np.sqrt(1.+s*s)
        else:
            self.sigma=np.empty(0)
        self.queries=int(plan.queries)

    def residual(self,curve):
        c,_,_,_=curve.sample(self.xy[:,1])
        p=ndtr((self.xy[:,0]-c)/self.sigma.clip(.20))
        term=np.c_[1.-p,p]*self.c
        return np.sqrt(.000768*self.weights[:,None]*term.clip(0.)/max(1.,self.weights.sum())).ravel()

def projected_information(G,A):
    hgg=G.T@G
    if A.size:
        Q,s,_=np.linalg.svd(A,full_matrices=False)
        threshold=max(float(s.max(initial=0.))*.00035,1.e-9)
        rank=int(np.sum(s>threshold))
        basis=Q[:,:rank]
        eliminated=G-basis@(basis.T@G)
    else:
        s=np.empty(0)
        threshold=1.e-9
        rank=0
        eliminated=G
    reduced=eliminated.T@eliminated
    v,V=np.linalg.eigh(reduced)
    fixed=np.linalg.eigvalsh(hgg)
    m=len(G.T)
    return dict(motion_rank=rank,motion_modes=A.shape[1],svd_threshold=threshold,
               motion_singular_values=s.tolist(),fixed_spectrum=fixed.tolist(),schur_spectrum=v.tolist(),
               fixed_trace=float(np.trace(hgg)),conditional_trace=float(np.trace(reduced)),
               remaining_fraction=float(np.trace(reduced)/max(np.trace(hgg),1.e-15)),
               weakest_geometry=V[:,0].tolist(),dimension=m,
               Hgg=hgg.tolist(),Hga=(G.T@A).tolist(),Haa=(A.T@A).tolist(),schur=reduced.tolist())

class LinearizedObjective:
    def __init__(self,context,current,state,regional=True,mode_count=14,chart=None):
        self.context=context
        self.current=current
        self.chart=chart or ShapeChart(current[0].geometry,current[0].shape[0],context.camera.pitch)
        self.k=self.chart.size
        self.regional=regional
        panel,z,evidence=state
        self.region=evidence
        self.anchors=[branch_anchors(m) for m in current]
        self.M=[motion_modes(m,a,mode_count) for m,a in zip(current,self.anchors)]
        self.frames=[]
        w=1./max(1,len(current))
        for i,(m,a) in enumerate(zip(current,self.anchors)):
            t=frame_tracks(context.obs,m,panel,z,i,w)
            self.frames.append(FrameResidual(context.reference_models[i],context.atlas,context.obs.targets[i],
                       context.sites[0][i+1],context.camera,t,a,w,context.optics))
        self.base=[f.residual(m) for f,m in zip(self.frames,current)]
        self.pos=np.cumsum(np.r_[0,[len(x.residual) for x in self.base]])
        self.nuisance_pos=np.cumsum(np.r_[0,[2*x.shape[1] for x in self.M]])
        self.base_region=self.extra(current[0].geometry)
        self.data=np.concatenate([np.arange(self.pos[i],self.pos[i]+x.info['data_length']) for i,x in enumerate(self.base)])
        self.root_switch_pairs=0

    def difference(self,plus,minus,step):
        change=(plus.residual-minus.residual)/(2.*step)
        if len(plus.signature):
            bad=(plus.signature!=minus.signature).reshape(2,-1).any(axis=0)
            self.root_switch_pairs+=int(bad.sum())
            i=np.flatnonzero(bad)
            change[i]=0.
            change[len(bad)+3+i]=0.
        return change

    def extra(self,g):
        p=self.context.ref_sites
        result=[]
        if len(p):
            zero=np.zeros(1)
            b,_=self.context.optics(self.context.obs.reference,p,self.context.atlas,g,None,np.array([0.]),
                             self.context.camera,.30)
            A=optical_design(b,zero,zero)
            n=.039
            v,re=solve_light(A,b.target,n)
            result.extend((shrink(A@v-b.target,n),re))
            result=[x*np.sqrt(.65/max(1,len(p))) for x in result]
        if self.regional:
            result.append(self.region.residual(g))
        return stack(result) if result else np.empty(0)

    def columns(self,step=.012,diagnostics=False):
        n=self.pos[-1]+len(self.base_region)
        G=np.zeros((n,self.k))
        fixed_coeff=np.zeros_like(G) if diagnostics else None
        A=np.zeros((n,self.nuisance_pos[-1]))
        for j in range(self.k):
            v=np.zeros(self.k)
            v[j]=step
            gp,gm=(self.chart.curve_at(s*v) for s in (1.,-1.))
            G[self.pos[-1]:,j]=(self.extra(gp)-self.extra(gm))/(2.*step)
            if diagnostics:
                fixed_coeff[self.pos[-1]:,j]=G[self.pos[-1]:,j]
            for i,f in enumerate(self.frames):
                m=self.current[i]
                ap,am=(transport(m,g,self.anchors[i],check=False)[0] for g in (gp,gm))
                I=slice(self.pos[i],self.pos[i+1])
                plus,minus=f.residual(ap),f.residual(am)
                G[I,j]=self.difference(plus,minus,step)
                if diagnostics:
                    fixed_coeff[I,j]=self.difference(f.residual(clone(m,gp)),f.residual(clone(m,gm)),step)
        eps=.009
        for i,(f,T,m) in enumerate(zip(self.frames,self.M,self.current)):
            I=slice(self.pos[i],self.pos[i+1])
            for j in range(2*T.shape[1]):
                w=np.zeros_like(m.parameters)
                w[:,j%2]=eps*T[:,j//2]
                plus,minus=(f.residual(clone(m,coefficients=m.parameters+s*w)) for s in (1.,-1.))
                A[I,self.nuisance_pos[i]+j]=self.difference(plus,minus,eps)
        return G,A,fixed_coeff,stack((*(b.residual for b in self.base),self.base_region))

    def trial(self,delta,coefs,step,project=True):
        trial=self.chart.curve_at(step*delta)
        result=[]
        log=[]
        for i,(m,t) in enumerate(zip(self.current,self.M)):
            a,info=transport(m,trial,self.anchors[i],check=False)
            p=coefs[self.nuisance_pos[i]:self.nuisance_pos[i+1]].reshape(-1,2)
            a.parameters+=step*t@p
            q,note=feasible(a,m,gram_matrix(a,self.anchors[i])) if project else (a,dict(ok=True,projected=False))
            result.append(q)
            log.append(dict(info,**{f'constraint_{k}':v for k,v in note.items()}))
        change=stack((*(f.residual(m).residual for f,m in zip(self.frames,result)),self.extra(trial)))
        return result,change,log

    def stats(self):
        m=[x.counts() for x in self.frames]
        return {k:sum(q[k] for q in m) for k in m[0]}

    def nuisance_summary(self,G,A,G0):
        phot=[]
        for i,f in enumerate(self.frames):
            if len(f.queries):
                phot.extend(self.pos[i]+np.arange(len(f.queries)))
        ix=np.asarray(phot,dtype=int)
        rows=np.r_[self.data,np.arange(self.pos[-1],len(G))]
        return dict(conditional_on_current_identity=projected_information(G[rows],A[rows]),
                    transported_native_only=projected_information(G[ix],A[ix]),
                    fixed_coefficient_native_only=projected_information(G0[ix],A[ix]),
                    identity_and_native_reference_rows=len(self.base_region),root_switches_in_linearization=self.root_switch_pairs)

class Context:
    def __init__(self,obs,start,smooth,native,camera,graph=None,sites=None,optics=native_block):
        self.obs=obs
        self.camera=camera
        self.graph=build(obs.reference,obs.targets) if graph is None else graph
        self.atlas=gaussian_filter(obs.reference,.24)
        self.optics=optics
        self.reference_models=start
        self.smooth=smooth
        self.native=native
        self.sites=common_sites(obs,native) if sites is None else sites
        self.ref_sites=self.sites[0][0] if start[0].geometry.gap>.24/camera.pitch else np.empty((0,2))
        self.held=make_panel(obs,self.graph,native[0].geometry,dict(hard=native,continuous=smooth),'validation')

    def state(self,models):
        g=models[0].geometry
        panel=make_panel(self.obs,self.graph,g,dict(hard=models,continuous=self.smooth),'train')
        assoc=associate(panel,g,models)
        plan=fixed_lattice(self.obs,self.graph,g,models,self.smooth)
        raw=material_partition(self.obs,g,plan,models)
        return panel,assoc,RegionResidual(raw,g,self.camera,models)

    def score(self,models,split=1):
        rows=[]
        preds=[]
        for i,(m,image) in enumerate(zip(models,self.obs.targets),1):
            train=self.sites[0][i]
            held=self.sites[split][i]
            if not len(train) or not len(held):
                continue
            g=m.geometry
            knots=np.array([0.])
            zero=np.zeros(1)
            t,_=native_block(image,train,self.atlas,g,m,knots,self.camera,.30)
            eta,_=solve_light(optical_design(t,zero,zero),t.target,max(.039,2.5*self.camera.noise))
            b,_=native_block(image,held,self.atlas,g,m,knots,self.camera,.30)
            pred=optical_design(b,zero,zero)@eta
            preds.extend(pred.tolist())
            e=pred-b.target
            err=e*e
            rows.append(dict(native_pixels=len(e),rmse=float(np.sqrt(np.mean(err))),
                             invalid=float(np.mean(~b.visible)),robust=float(np.mean(shrink(e,.043)**2)),
                             radiometry=eta.tolist(),exposure_index=i-1))
        if rows:
            rmse=float(np.sqrt(np.average([x['rmse']**2 for x in rows],weights=[x['native_pixels'] for x in rows])))
            loss=float(np.mean([x['robust']+.00064*x['invalid'] for x in rows]))
        else:
            rmse=None
            loss=.012
        if split==1:
            a=associate(self.held,models[0].geometry,models)
            valid_count=int(a.supported.sum())
            traces=dict(risk=float(a.objective),matched=valid_count,opportunities=int(a.supported.size),ambiguous=int(a.ambiguity.sum()))
        else:
            traces=None
        return dict(native_rmse=rmse,common_loss=loss,trace=traces,frames=rows,
                    held_prediction=preds)

    def far_risk(self,models):
        p=[];weights=[]
        curve=self.native[0].geometry
        for m,t in zip(models,self.obs.validation):
            X=t.reference
            c,_,_,_=curve.sample(X[:,1])
            use=np.abs(X[:,0]-c)>10.
            e=np.linalg.norm(m.map(X[use])-t.target[use],axis=1)
            p.extend(np.minimum(e,5.).tolist())
            weights.extend(t.quality[use].tolist())
        return None if not p or sum(weights)<=0 else float(np.average(p,weights=weights))

def proposal(G,A,r,arm,policy='fixed'):
    lamg=.007
    lama=.00115
    if policy=='evidence_scaled':
        gg=np.sum(G*G,axis=0)
        aa=np.sum(A*A,axis=0)
        # A relative Levenberg norm respects the physical shape units and
        # prevents a scene-independent ridge from suppressing small Hessians.
        lamg=max(6.e-6,.28*float(np.median(gg)))
        lama=max(.00016,.15*float(np.median(aa))) if len(aa) else .00016
    H=G.T@G+lamg*np.eye(G.shape[1])
    D=A.T@A+lama*np.eye(A.shape[1])
    b=-G.T@r
    c=-A.T@r
    if arm=='joint' or arm=='fixed_identity':
        C=G.T@A
        transfer=np.linalg.solve(D,C.T)
        y=np.linalg.solve(D,c)
        g=np.linalg.solve(H-C@transfer,b-C@y)
        return g,y-transfer@g
    if arm=='fixed_geometry':
        return np.zeros(G.shape[1]),np.linalg.solve(D,c)
    g=np.linalg.solve(H,b)
    a=np.zeros(A.shape[1]) if arm=='shape_only' else np.linalg.solve(D,c-A.T@G@g)
    return g,a

def fit(context,start,arm,rounds=2,information=False,mode_count=14,policy='fixed'):
    tick=monotonic()
    current=start
    history=[]
    first=context.state(start)
    diagnostics={}
    for iteration in range(rounds):
        state=first if iteration==0 or arm=='fixed_identity' else context.state(current)
        operator=LinearizedObjective(context,current,state,mode_count=mode_count)
        G,A,G0,r=operator.columns(diagnostics=information and iteration==0)
        if G0 is not None:
            diagnostics=operator.nuisance_summary(G,A,G0)
        mode='fixed_geometry' if arm=='one_way' and iteration else ('block' if arm=='one_way' else arm)
        g,a=proposal(G,A,r,mode,policy)
        k=1./max(1.,float(np.max(abs(g),initial=0.))/.64,
                     float(np.linalg.norm(a)/np.sqrt(max(1,len(current))))/.38)
        g*=k
        a*=k
        leading=current
        eps=float(r@r)
        score=eps
        chosen=0.
        trials=[]
        for f in STEPS:
            m,e,log=operator.trial(g,a,f)
            valid=all(x['constraint_ok'] for x in log)
            E=float(e@e)
            predicted=r+f*(G@g+A@a)
            trials.append(dict(step=f,actual=E,predicted=float(predicted@predicted),valid=valid,
                               constraint_projection=log))
            if valid and E<score-1.e-8:
                leading=m
                score=E
                chosen=f
        history.append(dict(initial=eps,accepted=score,chosen=chosen,step=trials,
                      displaced_shape=g.tolist(),actual_motion_mode_norm=float(np.linalg.norm(a)),
                      cross_frobenius=float(np.linalg.norm(G.T@A)),relative_cross=float(
                        np.linalg.norm(G.T@A)/max(1.e-12,np.linalg.norm(G)*np.linalg.norm(A))),
                      evidence=dict(state[1].budget,regions_sampled=len(state[2].xy),region_queries=state[2].queries,
                                    stable_null=int(np.sum(~state[1].supported))),
                      native_work=operator.stats(),unstable_root_flags=operator.root_switch_pairs))
        current=leading
    return Fit(current,[],[],0.,[]),dict(steps=history,information=diagnostics,seconds=monotonic()-tick,policy=policy)
