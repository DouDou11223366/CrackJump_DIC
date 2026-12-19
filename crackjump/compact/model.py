"""Compact target-grid DIC with a shared geometry and 68 motion coefficients."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.special import erf, expit
from scipy.ndimage import gaussian_filter, map_coordinates, sobel
from scipy.optimize import least_squares, minimize
from time import perf_counter


@dataclass
class Config:
    height: int = 48
    width: int = 48
    nx: int = 6
    ny: int = 4
    jump_nodes: int = 5
    loads: tuple = (0.50, 0.90, 1.35)
    history: tuple = (0.0, 0.60, -0.35)
    camera_psf: float = 0.65
    camera_noise: float = 0.006
    tip_transition: float = 0.85
    sample_stride: int = 2
    margin: int = 4
    reg_common: float = 0.105
    reg_jump: float = 0.135
    reg_history: float = 0.18
    reg_l2: float = 0.020
    reg_geometry: float = 0.013
    robust_scale: float = 0.025
    max_nfev_q4: int = 10
    max_nfev_joint: int = 14
    z_candidates: tuple = (-0.38, 0.0, 0.38)
    z_anchor_weight: float = 0.012


def field_basis(xx: np.ndarray, yy: np.ndarray, width: int, height: int,
                nx: int, ny: int) -> np.ndarray:
    """Tensor Q4 FE basis, (nPixels, nNodes), partition of unity."""
    xx=np.asarray(xx,dtype=float).ravel(); yy=np.asarray(yy,dtype=float).ravel()
    u=np.clip(xx/(width-1)*(nx-1),0,nx-1-1e-10)
    v=np.clip(yy/(height-1)*(ny-1),0,ny-1-1e-10)
    i=np.floor(u).astype(int); j=np.floor(v).astype(int)
    du=u-i; dv=v-j
    out=np.zeros((len(xx),nx*ny),dtype=float)
    row=np.arange(len(xx))
    for ix,iy,w in [(0,0,(1-du)*(1-dv)),(1,0,du*(1-dv)),
                    (0,1,(1-du)*dv),(1,1,du*dv)]:
        np.add.at(out,(row,(j+iy)*nx+i+ix),w)
    return out


def linear_j_basis(yy:np.ndarray,height:int,nodes:int=5) -> np.ndarray:
    y=np.asarray(yy,dtype=float).ravel()
    u=np.clip(y/(height-1)*(nodes-1),0,nodes-1-1e-10)
    i=np.floor(u).astype(int); d=u-i
    b=np.zeros((len(y),nodes)); k=np.arange(len(y));b[k,i]=1-d;b[k,i+1]=d
    return b


def tiles_on_grid(xx, yy, height, width):
    """Non-overlapping, reference-fixed candidate material tiles."""
    yy=np.asarray(yy); xx=np.asarray(xx)
    centers_x=[width*0.31,width*0.69]
    centers_y=[height*0.36,height*0.67]
    ids=np.full(np.broadcast(xx,yy).shape,-1,dtype=np.int32)
    for iy,cy in enumerate(centers_y):
        for ix,cx in enumerate(centers_x):
            condition=((np.abs(xx-cx)<width*.10)&(np.abs(yy-cy)<height*.14))
            ids[condition]=iy*2+ix
    return ids


class JointModel:
    def __init__(self, reference:np.ndarray, cfg:Config):
        self.cfg=cfg
        self.ref=np.asarray(reference,dtype=float)
        assert self.ref.shape==(cfg.height,cfg.width)
        self.texture=gaussian_filter(self.ref,cfg.camera_psf)
        self.gx=np.gradient(self.texture,axis=1)
        self.gy=np.gradient(self.texture,axis=0)
        y,x=np.mgrid[cfg.margin:cfg.height-cfg.margin:cfg.sample_stride,
                      cfg.margin:cfg.width-cfg.margin:cfg.sample_stride]
        self.x=x.astype(float).ravel();self.y=y.astype(float).ravel()
        self.n_pixels=len(self.x)
        self.N=field_basis(self.x,self.y,cfg.width,cfg.height,cfg.nx,cfg.ny)
        self.B=linear_j_basis(self.y,cfg.height,cfg.jump_nodes)
        self.tile_ids=tiles_on_grid(self.x,self.y,cfg.height,cfg.width)
        self.n_frames=len(cfg.loads)
        self.R=self._make_regularizer()
        self.z=np.zeros(4)
        self.anchor_cost=np.zeros((4,len(cfg.z_candidates)))
        self.anchor_registered=False
        self.anchor_drift=None

    def _make_regularizer(self):
        cfg=self.cfg
        rows=[]
        def adjacent(cols,edges,weight):
            for a,b in edges:
                for dim in (0,1):
                    r=np.zeros(68)
                    r[cols+2*a+dim]=weight
                    r[cols+2*b+dim]=-weight
                    rows.append(r)
        e=[(j*cfg.nx+i,j*cfg.nx+i+1) for j in range(cfg.ny) for i in range(cfg.nx-1)]
        e += [(j*cfg.nx+i,(j+1)*cfg.nx+i) for j in range(cfg.ny-1) for i in range(cfg.nx)]
        adjacent(0,e,cfg.reg_common)
        e2=[(i,i+1) for i in range(cfg.jump_nodes-1)]
        adjacent(48,e2,cfg.reg_jump)
        adjacent(58,e2,cfg.reg_history)
        for k in range(68):
            r=np.zeros(68);r[k]=cfg.reg_l2 if k<58 else cfg.reg_history*.30
            rows.append(r)
        return np.vstack(rows)

    def initial(self):
        p=np.zeros(68+3+2*self.n_frames)
        p[68:71]=[self.cfg.width/2,0.0,self.cfg.height*.34]
        for t in range(self.n_frames):
            p[71+2*t]=1.0
        return p

    def _sample(self, texture,x,y):
        return map_coordinates(texture,[y,x],order=1,mode='nearest',prefilter=False)

    def _frame(self,p,t,width_mode,z=None,need_jac=False):
        c=self.cfg; z=self.z if z is None else np.asarray(z)
        com=p[:48].reshape(24,2); jb=p[48:58].reshape(5,2); jh=p[58:68].reshape(5,2)
        x0,slope,tip=p[68:71]; a,b=p[71+2*t:73+2*t]
        uc=c.loads[t]*(self.N@com)
        jt=self.B@(jb+c.history[t]*jh)
        d=self.x-x0-slope*(self.y-c.height/2)
        gate=expit(np.clip((self.y-tip)/c.tip_transition,-35,35))
        zd=np.zeros(self.n_pixels)
        for k in range(4):zd[self.tile_ids==k]=z[k]
        xw=self.x-uc[:,0]+zd
        yw=self.y-uc[:,1]
        sigma=np.sqrt(c.camera_psf**2 + (0.0 if width_mode=='hard' else float(width_mode)**2))
        if width_mode=='hard':
            alpha=0.5*(1+erf(d/(np.sqrt(2)*max(sigma,.07))))
            jg=gate[:,None]*jt
            xm=xw+.5*jg[:,0];ym=yw+.5*jg[:,1]
            xp=xw-.5*jg[:,0];yp=yw-.5*jg[:,1]
            im=self._sample(self.texture,xm,ym);ip=self._sample(self.texture,xp,yp)
            raw=(1-alpha)*im+alpha*ip
            if need_jac:
                gm=np.stack((self._sample(self.gx,xm,ym),self._sample(self.gy,xm,ym)),axis=1)
                gp=np.stack((self._sample(self.gx,xp,yp),self._sample(self.gy,xp,yp)),axis=1)
                gc=(1-alpha)[:,None]*gm+alpha[:,None]*gp
                gj=.5*gate[:,None]*((1-alpha)[:,None]*gm-alpha[:,None]*gp)
        else:
            m=gate*erf(d/(np.sqrt(2)*max(sigma,.07)))
            xp=xw-.5*m*jt[:,0];yp=yw-.5*m*jt[:,1]
            raw=self._sample(self.texture,xp,yp)
            if need_jac:
                gc=np.stack((self._sample(self.gx,xp,yp),self._sample(self.gy,xp,yp)),axis=1)
                gj=-.5*m[:,None]*gc
        pred=a*raw+b
        if not need_jac:return pred
        jac=np.zeros((self.n_pixels,len(p)),dtype=float)
        for dim in range(2):
            jac[:,dim:48:2]=-a*c.loads[t]*gc[:,dim,None]*self.N
            jac[:,48+dim:58:2]=a*gj[:,dim,None]*self.B
            jac[:,58+dim:68:2]=a*c.history[t]*gj[:,dim,None]*self.B
        jac[:,71+2*t]=raw;jac[:,72+2*t]=1
        return pred,jac

    def predict(self,p,width_mode='hard',z=None):
        return np.concatenate([self._frame(p,t,width_mode,z) for t in range(self.n_frames)])

    def _jac_full(self,p,width_mode,z):
        pieces=[]
        for t in range(self.n_frames):
            pred,jac=self._frame(p,t,width_mode,z,need_jac=True)
            pieces.append(jac)
        full=np.vstack(pieces)
        # geometry columns: derivatives of the same image renderer (3 continuous variables)
        for idx,eps in zip(range(68,71),[.035,.0009,.04]):
            hi=p.copy();lo=p.copy();hi[idx]+=eps;lo[idx]-=eps
            full[:,idx]=(self.predict(hi,width_mode,z)-self.predict(lo,width_mode,z))/(2*eps)
        return full

    def observation(self,images):
        assert len(images)==self.n_frames
        return np.concatenate([np.asarray(im)[self.y.astype(int),self.x.astype(int)] for im in images])

    def residual(self,p,obs,width_mode,z,weights=None):
        res=self.predict(p,width_mode,z)-obs
        if weights is not None:res=res*np.sqrt(weights)
        r_reg=self.R@p[:68]
        rg=self.cfg.reg_geometry*np.array([(p[68]-self.cfg.width/2)/4.0,p[69]*3])
        r_photo=[]
        for t in range(self.n_frames):
            r_photo.extend([(p[71+2*t]-1)*.12,p[72+2*t]*.12])
        return np.r_[res,r_reg,rg,r_photo]

    def jac(self,p,obs,width_mode,z,weights=None):
        J=self._jac_full(p,width_mode,z)
        if weights is not None:J=J*np.sqrt(weights)[:,None]
        Jreg=np.zeros((len(self.R),len(p)));Jreg[:,:68]=self.R
        Jg=np.zeros((2,len(p)));Jg[0,68]=self.cfg.reg_geometry/4.;Jg[1,69]=self.cfg.reg_geometry*3
        Jp=np.zeros((2*self.n_frames,len(p)))
        for t in range(self.n_frames):Jp[2*t,71+2*t]=.12;Jp[2*t+1,72+2*t]=.12
        return np.vstack([J,Jreg,Jg,Jp])

    def robust(self,p,obs,width_mode,z):
        res=self.predict(p,width_mode,z)-obs
        scale=self.cfg.robust_scale
        # Student-t / outlier responsibility (IRLS, not independent visibility GT)
        return np.clip(1/(1+(res/scale)**2/4),.15,1.0)

    def _bounds(self,fix_geom=False):
        n=len(self.initial());lo=np.full(n,-4.0);hi=np.full(n,4.0)
        lo[68:71]=[self.cfg.width*.20,-.38,1];hi[68:71]=[self.cfg.width*.80,.38,self.cfg.height-2]
        for t in range(self.n_frames):
            lo[71+2*t:73+2*t]=[.70,-.20];hi[71+2*t:73+2*t]=[1.35,.20]
        return lo,hi

    def optimize(self,p,obs,width_mode='hard',z=None,active='all',nfev=None,robust_iters=2):
        z=self.z if z is None else np.asarray(z)
        ids=np.arange(len(p))
        if active=='q4':ids=np.r_[np.arange(48),np.arange(71,len(p))]
        if active=='motion':ids=np.r_[np.arange(68),np.arange(71,len(p))]
        lo,hi=self._bounds();prior=p.copy()
        t0=perf_counter();run=[]
        for irls in range(robust_iters):
            weights=self.robust(p,obs,width_mode,z) if irls else np.ones(len(obs))
            def pack(x):
                y=prior.copy();y[ids]=x;return y
            def fun(x):return self.residual(pack(x),obs,width_mode,z,weights)
            def jac(x):return self.jac(pack(x),obs,width_mode,z,weights)[:,ids]
            ans=least_squares(fun,p[ids],jac=jac,bounds=(lo[ids],hi[ids]),
                              max_nfev=nfev or self.cfg.max_nfev_joint,
                              method='trf',xtol=2e-5,ftol=2e-5,gtol=2e-5)
            p=pack(ans.x);prior=p.copy();run.append(dict(status=int(ans.status),nfev=ans.nfev,success=bool(ans.success)))
        return p,dict(wall_s=perf_counter()-t0,trace=run,
                      rmse=float(np.sqrt(np.mean((self.predict(p,width_mode,z)-obs)**2))))

    def anchor_register(self,anchor):
        """Fit camera dx/dy and global gain/bias ONLY on material-tile-free support."""
        c=self.cfg
        y,x=np.mgrid[c.margin:c.height-c.margin,c.margin:c.width-c.margin]
        ids=tiles_on_grid(x,y,c.height,c.width)
        keep=ids<0
        xx=x[keep].astype(float); yy=y[keep].astype(float)
        measured=anchor[yy.astype(int),xx.astype(int)]
        def f(v):
            dx,dy,gain,bias=v
            return gain*self._sample(self.texture,xx-dx,yy-dy)+bias-measured
        r=least_squares(f,np.array([0.,0.,1.,0.]),bounds=([-2,-2,.7,-.25],[2,2,1.4,.25]),
                        loss='soft_l1',f_scale=.03,max_nfev=25)
        dx,dy,gain,bias=r.x
        self.anchor_drift=(float(dx),float(dy))
        cand=np.asarray(c.z_candidates)
        all_cost=[]
        for tile in range(4):
            sel=ids==tile
            xi=x[sel].astype(float);yi=y[sel].astype(float)
            tar=anchor[yi.astype(int),xi.astype(int)]
            scores=[]
            for zz in cand:
                ref=self._sample(self.texture,xi-dx+zz,yi-dy)
                e=np.mean((gain*ref+bias-tar)**2)
                scores.append(e)
            all_cost.append(scores)
        score=np.asarray(all_cost)
        # Scale is calibrated only on independent anchor noise model, not TEST GT.
        temp=max(c.camera_noise**2*2,.00004)
        self.anchor_cost=(score-score.min(axis=1,keepdims=True))/temp
        self.anchor_registered=True
        return dict(drift=self.anchor_drift,photometric_gain=float(gain),
                    photometric_bias=float(bias),
                    anchor_cost=self.anchor_cost.tolist(),
                    z_anchor_init=[float(cand[i]) for i in np.argmin(self.anchor_cost+.17*(cand[None,:]!=0),axis=1)])

    def update_z(self,p,obs,width_mode,anchor_on=False):
        c=self.cfg
        z=self.z.copy()
        def score(cur):
            r=self.predict(p,width_mode,cur)-obs
            # All loaded pixels counted once; prior from independent anchor counted once.
            cost=np.sum((c.robust_scale**2)*np.log1p((r/c.robust_scale)**2))
            cost+=.002*np.count_nonzero(cur)
            if anchor_on and self.anchor_registered:
                for k in range(4):
                    i=int(np.argmin(np.abs(np.array(c.z_candidates)-cur[k])))
                    cost+=c.z_anchor_weight*self.anchor_cost[k,i]
            return float(cost)
        old=score(z)
        for tile in range(4):
            costs=[]
            for v in c.z_candidates:
                zz=z.copy();zz[tile]=v;costs.append(score(zz))
            z[tile]=c.z_candidates[int(np.argmin(costs))]
        new=score(z)
        if new<=old+1e-7:self.z=z
        return dict(initial_score=old,new_score=new,z=self.z.tolist())

    def conditional_gamma_information(self,p,obs,width_mode,z=None):
        z=self.z if z is None else z
        J=self._jac_full(p,width_mode,z)
        nuisance=np.r_[np.arange(68),np.arange(71,len(p))]
        Jg=J[:,68:71];Jn=J[:,nuisance]
        # Ridge stabilizes gauge/texture degeneracy, so result is conditional information only.
        lam=.04
        D=Jn.T@Jn+lam*np.eye(len(nuisance))
        Q=Jn.T@Jg
        S=Jg.T@Jg-Q.T@np.linalg.solve(D,Q)
        return dict(schur_eigenvalues=np.linalg.eigvalsh(S).tolist(),
                    gamma_x_conditional=float(S[0,0]),
                    geometry_rank=int(np.linalg.matrix_rank(S,tol=1e-5)))

    def solve(self,images,anchor:Optional[np.ndarray]=None, width_mode='hard',
              gamma_search=(-2.0,0.0,2.0),joint_z=True):
        obs=self.observation(images)
        initial=self.initial();timings={};start=perf_counter()
        # separate Q4 FE-DIC warmstart with same 48 Q4 DOFs and frame radiometry.
        q4,d=self.optimize(initial,obs,width_mode,active='q4',nfev=self.cfg.max_nfev_q4,robust_iters=2)
        timings['q4']=d['wall_s'];best=None
        if anchor is not None:
            ar=self.anchor_register(anchor)
            self.z=np.asarray(ar['z_anchor_init'])
        else: ar=None;self.anchor_registered=False;self.z=np.zeros(4)
        # True coarse profile: candidate Gamma positions all refit same motion capacity.
        for offset in gamma_search:
            p=q4.copy();p[68]=self.cfg.width/2+offset
            # Mild nonzero signed jump initialization prevents zero-jump geometry gauge.
            p[48:58:2]=.12
            p[49:58:2]=.025
            p,d0=self.optimize(p,obs,width_mode,z=self.z,active='motion',nfev=max(5,self.cfg.max_nfev_joint//2),robust_iters=1)
            cost=float(np.sum(self.residual(p,obs,width_mode,self.z)**2))
            if best is None or cost<best[0]:best=(cost,p.copy(),d0)
        coarse=best[1]
        timings['coarse_search']=perf_counter()-start-timings['q4']
        p,d1=self.optimize(coarse,obs,width_mode,z=self.z,active='all',nfev=self.cfg.max_nfev_joint,robust_iters=2)
        timings['joint_continuous']=d1['wall_s']
        if joint_z:
            zupdate=self.update_z(p,obs,width_mode,anchor_on=anchor is not None)
            p,d2=self.optimize(p,obs,width_mode,z=self.z,active='all',nfev=self.cfg.max_nfev_joint//2,robust_iters=1)
            timings['z_refine']=d2['wall_s']
        else:zupdate=None
        out=dict(
            params=p, q4_params=q4, coarse_params=coarse,z=self.z.copy(),
            anchor=ar,z_update=zupdate,
            q4_rmse=float(np.sqrt(np.mean((self.predict(q4,width_mode,np.zeros(4))-obs)**2))),
            final_rmse=float(np.sqrt(np.mean((self.predict(p,width_mode,self.z)-obs)**2))),
            gamma=[float(x) for x in p[68:71]],
            timings={**timings,'total_wall_s':perf_counter()-start},
            conditional=self.conditional_gamma_information(p,obs,width_mode),
            width_mode=width_mode,
            termination={'q4':d['trace'],'selected_coarse':best[2]['trace'],
                         'joint':d1['trace'],
                         'z_refine':(d2['trace'] if joint_z else None)}
        )
        return out
