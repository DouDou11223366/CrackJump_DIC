"""Numerical kernel for reference-coordinate discontinuous DIC."""

from dataclasses import dataclass
import numpy as np
from model import Curve, Family, OpticalIntegral, Tracks
from forward_dic import huber, latent_texture, radiometry, refine, sample
from infer_boundary import REF_PSF, legacy, positions
from beam_warm_start import ArchivedBasis, ArchivedGeometry

WIDTHS = (.05,.10,.18,.25,.48,1.6,4.5,11.)

@dataclass
class Observations:
    reference: np.ndarray
    targets: list
    raw: list
    tracks: list
    validation: list
    inherited: list
    stronger_seed: object
    shift: list
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    train: np.ndarray
    select: np.ndarray
    test: np.ndarray
    texture: np.ndarray
    real: bool
    block: int

@dataclass
class Fit:
    models: list
    radiometry: list
    logs: list
    risk_u: float
    frame_risk: list

    def describe(self):
        models = []
        for m in self.models:
            if hasattr(m,'describe'):
                models.append(m.describe())
            else:
                models.append(dict(curve=m.report_curve.to_dict(),historical_basis=True,tip=float(m.old.tip),
                                   continuous_width=0.,activation=None,parameters=m.parameters.tolist()))
        return dict(model=models,radiometry=[x.tolist() for x in self.radiometry],
                    log=self.logs,risk_u=self.risk_u,frame_risk=self.frame_risk)

def collect(a,bs,block,budget,real,prepared=None):
    hist = legacy()
    hist_infer = hist.infer(a,bs,block,budget,real,('B',),pre=prepared)
    old = hist_infer['models']['B']['reranked']
    pre = hist_infer['pre']
    rows = hist_infer['branches']['B']
    train,val,test,_ = hist.masks(a.shape,block,real)
    geom = ArchivedGeometry(a.shape[0],old.c,old.tip)
    tr,sel,te = positions(a.shape,train,val,test,geom,real)
    if not min(len(tr),len(sel),len(te)):
        raise ValueError('Too few spatial blocks for this ROI and block size')
    return Observations(a,bs,rows,[Tracks.from_rows(v) for v in rows],
        [Tracks.from_rows(v) for v in pre['sel']],
        [Tracks.from_rows(v) for v in pre['prior']],old,pre['sh'],train,val,test,
        tr,sel,te,latent_texture(a,REF_PSF),real,block)

def track_risk(model,trace):
    if not len(trace.reference):
        return None
    e = np.minimum(12.,np.linalg.norm(model.map(trace.reference)-trace.target,axis=1))
    return float(.68*np.average(e,weights=trace.quality)+.32*np.quantile(e,.84))

def frame_risk(model,trace,photo,image,coef,real):
    d,s = photo.design(model)
    e = abs(d@coef-sample(image,photo.xy))
    img = float(huber(e/.045)[0].mean())
    r = track_risk(model,trace)
    share = (.72 if real else .46) if r is not None else 0.
    risk = share*(r or 0.)/.75+(1-share)*img+1.5*s[:,0].mean()
    return float(risk),dict(risk=float(risk),trace=r,image=img,root_fail=float(s[:,0].mean()))

def fit_models(obs,curve,width,tracks,steps=2,activation=None,optics=3,starts=None,weight=None):
    xy = obs.train[:480]
    val = obs.select[:420]
    texture = obs.texture if optics else obs.reference
    if optics:
        ph,pv = OpticalIntegral(xy,texture,nodes=optics),OpticalIntegral(val,texture,nodes=optics)
    else:
        ph,pv = OpticalIntegral(xy,texture,sigma=None,nodes=3),OpticalIntegral(val,texture,sigma=None,nodes=3)
    if weight is None:
        weight = .64 if obs.real else .30
    models,coefs,logs,risk,frame = [],[],[],[],[]
    for t,(b,data,check) in enumerate(zip(obs.targets,tracks,obs.validation)):
        a = activation[t] if activation is not None else None
        m = Family(obs.reference.shape,curve,width,a)
        if starts is None:
            m.fit(data)
        else:
            m.parameters = starts[t].parameters.copy()
        scale = m.make_legal()
        train = sample(b,xy)
        before = m.parameters.copy()
        if steps:
            row = refine(m,data,ph,train,steps,weight)
            if m.legality()<=.075:
                m.parameters = before
                row['termination'] = 'returned_legal_seed'
        else:
            row = dict(accepted=0,termination='trace')
        co = radiometry(ph.design(m)[0],train)
        row['legal_seed_scale'] = scale
        row['radiometry'] = co.tolist()
        row['minimum_sampled_determinant'] = m.legality()
        value,record = frame_risk(m,check,pv,b,co,obs.real)
        models.append(m)
        coefs.append(co)
        logs.append(row)
        risk.append(value)
        frame.append(record)
    return Fit(models,coefs,logs,float(np.mean(risk)),frame)

def history_fit(obs,refine_motion):
    previous = obs.stronger_seed
    h,w = obs.reference.shape
    geom = ArchivedGeometry(h,previous.c,previous.tip)
    photo = OpticalIntegral(obs.train[:480],obs.texture,nodes=3)
    valid = OpticalIntegral(obs.select[:420],obs.texture,nodes=3)
    nodes = tuple(np.linspace(0,h-1,len(previous.c)))
    display = Curve(nodes,tuple(previous.c),tuple(0. for p in nodes),'historical_ordinary_reverse')
    models,coefs,logs,risk,frame = [],[],[],[],[]
    for i,(b,v) in enumerate(zip(obs.targets,obs.validation)):
        model = ArchivedBasis(previous,geom,previous.p[i])
        obj = sample(b,photo.xy)
        if refine_motion:
            log = refine(model,obs.tracks[i],photo,obj,2,.64)
            cf = np.array(log['radiometry'])
        else:
            cf = radiometry(photo.design(model)[0],obj)
            log = dict(accepted=0,termination='historical_trace')
        result,rec = frame_risk(model,v,valid,b,cf,obs.real)
        model.report_curve = display
        models.append(model)
        coefs.append(cf)
        logs.append(log)
        risk.append(result)
        frame.append(rec)
    return Fit(models,coefs,logs,float(np.mean(risk)),frame)
