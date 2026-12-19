"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from scipy.ndimage import gaussian_filter1d
from chart_states import moved_curve
from forward_dic import sample
from lip_scale import gradient_at
from structure_global import interval_fit

@dataclass
class Strip:
    basis: np.ndarray
    left_distance: np.ndarray
    right_distance: np.ndarray
    left_scale: np.ndarray
    right_scale: np.ndarray
    left_tone: np.ndarray
    right_tone: np.ndarray
    observed: np.ndarray
    weight: np.ndarray
    background: float
    sigma: float

def basis(y,knots):
    return np.stack([np.interp(y,knots,e) for e in np.eye(len(knots))],axis=-1)

def native_strips(obs,curve,models,points,knots,camera):
    strips=[]
    width=curve.gap
    cap=.5*np.sqrt(camera.sigma_x**2+camera.sigma_y**2)*np.sqrt(2.)/camera.pitch
    cap=np.sqrt(cap*cap+1./12.)
    y=np.linspace(-2,obs.reference.shape[0]+1,157)
    lips=curve.edges(y)
    for frame,(m,p) in enumerate(zip([None,*models],points)):
        if frame==0 and width<.40:
            continue
        X=[]; Y=[]; S=[]; tones=[]
        for sign,edge in zip((-1,1),lips):
            if m is None:
                b=edge
                F=np.tile(np.eye(2),(len(y),1,1))
            else:
                b=m.map(edge,sign)
                F=np.eye(2)+gradient_at(m,edge,sign)
            order=np.argsort(b[:,1])
            bx=np.interp(p[:,1],b[order,1],b[order,0])
            s=np.gradient(b[order,0])/np.maximum(.20,np.gradient(b[order,1]))
            dx=F[order,0,0]-s*F[order,1,0]
            X.append(p[:,0]-bx)
            Y.append(np.interp(p[:,1],b[order,1],y[order]))
            S.append(np.interp(p[:,1],b[order,1],np.clip(dx,.24,2.)))
            if m is None:
                # Pure shoulder extrapolation on a visible reference gap.
                root=np.c_[bx+sign*np.maximum(2.0,sign*(p[:,0]-bx)),p[:,1]]
            else:
                root=m.inverse(p,sign if m.width==0 else None)[0]
            tones.append(sample(obs.reference,root))
        I=obs.reference if m is None else obs.targets[frame-1]
        vec=sample(I,p)
        domain=np.minimum(abs(X[0]),abs(X[1]))
        weight=.32+.68*np.exp(-.5*(domain/4.4)**2)
        bg=float(np.clip(np.quantile(vec,.14),.07,.68))
        strips.append(Strip(basis(.5*(Y[0]+Y[1]),knots),X[0],X[1],S[0],S[1],*tones,
                            vec,weight,bg,cap))
    return strips

def photo_cost(strip,v,g):
    B=strip.basis
    shift=B@v
    opening=B@g
    a=(strip.left_scale*(shift-.5*opening)-strip.left_distance)/strip.sigma
    b=(strip.right_distance-strip.right_scale*(shift+.5*opening))/strip.sigma
    L,R=ndtr(a),ndtr(b)
    S=L+R
    # A collapsed apparent gap should yield a mixture of material radiance.
    nonover=(S<=1.)
    P=np.maximum(1.,S)
    mat=(L*strip.left_tone+R*strip.right_tone)/P
    gap=np.maximum(0.,1.-S)
    F=np.c_[mat, np.minimum(S,1.), gap]
    prior=np.array([1.,0.,strip.background])
    ridge=np.diag([.24,.12,.16])
    w=strip.weight
    c=np.linalg.solve(F.T@(w[:,None]*F)+ridge,F.T@(w*strip.observed)+ridge@prior)
    e=F@c-strip.observed
    scale=max(.1,float(w.sum()))*.055**2
    E=.5*(w@(e*e)+(c-prior)@ridge@(c-prior))/scale
    da=strip.left_scale*np.exp(-.5*a*a)/(2.5066282746*strip.sigma)
    db=-strip.right_scale*np.exp(-.5*b*b)/(2.5066282746*strip.sigma)
    gradL=np.where(nonover,c[0]*strip.left_tone+c[1]-c[2],
                   c[0]*(strip.left_tone-mat)/P)
    gradR=np.where(nonover,c[0]*strip.right_tone+c[1]-c[2],
                   c[0]*(strip.right_tone-mat)/P)
    fL=w*e*gradL*da/scale
    fR=w*e*gradR*db/scale
    return E, np.r_[B.T@(fL+fR),.5*B.T@(-fL+fR)]

def trace_data(panel,z,curve,models,knots):
    p=panel.points
    B=basis(p[:,1],knots)
    c,_,width,_=curve.sample(p[:,1])
    result=[]
    for k,m in enumerate(models):
        obs=z.targets[k]
        left=m.map(p,-1)
        right=m.map(p,1)
        a=np.linalg.norm(left-obs,axis=1)
        b=np.linalg.norm(right-obs,axis=1)
        contrast=np.linalg.norm(left-right,axis=1)
        dist=p[:,0]-c
        valid=z.supported[k]&(contrast>.23)&(abs(dist)<6.5+.5*width)
        evidence=z.weight[k]*valid*np.minimum(1.0,contrast/.65)
        scale=max(3.5,evidence.sum())
        evidence=evidence/scale
        LL=np.exp(-np.minimum((a/.44)**2,12.)*.5)
        LR=np.exp(-np.minimum((b/.44)**2,12.)*.5)
        result.append((B,dist,evidence,LL,LR))
    return result

def trace_cost(rows,delta):
    loss=0.
    D=np.zeros(len(delta))
    for B,d,w,l,r in rows:
        gate=expit((d-B@delta)/.26)
        s=(1.-gate)*l+gate*r
        loss-=w@np.log(s.clip(1.e-7))
        dlog=(r-l)*gate*(1.-gate)/(.26*s.clip(1.e-7))
        D+=B.T@(w*dlog)
    m=max(1,len(rows))
    return loss/m,D/m

def update(obs,panel,assignment,models,curve,points,camera,trace=True,step_cap=.92):
    knots=np.linspace(7.,obs.reference.shape[0]-8.,11)
    k=len(knots)
    psf=native_strips(obs,curve,models,points,knots,camera)
    tr=trace_data(panel,assignment,curve,models,knots)
    diff=np.diff(np.eye(k),2,axis=0)
    regular=.013*np.eye(k)+.043*(diff.T@diff)
    gap=curve.sample(knots)[2]
    width_cap=np.minimum(.48,.62*gap) if curve.gap>.50 else np.zeros(k)
    centre_cap=step_cap/max(.6,camera.pitch)
    bounds=[(-centre_cap,centre_cap)]*k+[(float(-v),float(v)) for v in width_cap]
    calls=0
    def cost(x):
        nonlocal calls
        calls+=1
        d,g=x[:k],x[k:]
        value=.5*(d@regular@d+g@(regular+.008*np.eye(k))@g)
        vec=np.r_[regular@d,(regular+.008*np.eye(k))@g]
        for q in psf:
            e,j=photo_cost(q,d,g)
            value+=e/max(1,len(psf))
            vec+=j/max(1,len(psf))
        if trace:
            e,j=trace_cost(tr,d)
            value+=.74*e
            vec[:k]+=.74*j
        return float(value),vec
    x=np.zeros(2*k)
    f0=cost(x)[0]
    fit=minimize(cost,x,jac=True,method='L-BFGS-B',bounds=bounds,
                options=dict(maxiter=8,maxfun=19,ftol=.00009))
    d,g=np.split(fit.x,2)
    if fit.fun>=f0-.00005:
        d,g=np.zeros(k),np.zeros(k)
    d=gaussian_filter1d(d,.42)
    g=gaussian_filter1d(g,.48)
    out=moved_curve(curve,knots,d,g,'coupled_trace_optical_chart')
    only_trace,grad=trace_cost(tr,d)
    return out,dict(variables=2*k,objective_evaluations=calls,delta=d.tolist(),gap_delta=g.tolist(),
                    ordinal=knots.tolist(),start=f0,final=float(fit.fun),
                    signed_trace_gradient=grad.tolist(),trace_objective=float(only_trace),trace_used=bool(trace),
                    native_pixels=sum(len(z.observed) for z in psf))

def activity(panel,z,models,curve):
    y=np.linspace(8,models[0].shape[0]-9,54)
    P=panel.points
    depth=z.side*(P[:,0]-curve.sample(P[:,1])[0])-.5*curve.sample(P[:,1])[2]
    if len(P)==0:
        return [m.interval for m in models]
    kernel=np.exp(-.5*((y[:,None]-P[:,1])/6.6)**2)
    result=[]
    for j,m in enumerate(models):
        active=m.interval.at(y)[0]
        D=z.targets[j]-P
        far_model=m.background_model.basis(P)@m.parameters[:m.base]
        correction=D-far_model
        weights=z.weight[j]*z.supported[j]*(depth>.42)*(depth<5.2)
        value=[]; count=[]
        for s in (-1,1):
            W=kernel*(weights*(z.side==s))
            V=W.sum(axis=1)
            value.append((W@correction)/V[:,None].clip(.05))
            count.append(V)
        amplitude=np.linalg.norm(value[1]-value[0],axis=-1)
        trusted=np.minimum(1.,np.minimum(count[0],count[1])/2.9)
        detect=np.clip((amplitude-.52)/.74,-1.,1.)
        score=(active-.51)*(1.-.57*trusted)+.51*trusted*detect
        result.append(interval_fit(y,score,m.shape))
    return result
