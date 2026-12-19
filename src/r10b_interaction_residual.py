"""R10 continuation: testable physical-prior + learned graph residual.

TRAIN facts supervise residuals.  A separate CAL supports self-rollout selection.
Nothing here observes the unperformed-world ground truth.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from typing import Iterable
import json, math
import numpy as np
from s3s4_closedloop import clamp
from r10_graph_dynamics import FEAT,features,fit_graph,GraphResponse

# Graph terms exclude own speed, own acceleration, own yaw, speed-target gap.
# Separate ego-conditioning terms from peer interaction features.
PEER_FEATURE_IDS=(5,6,7,8,9,10,11,12,20,21,22)
EGO_FEATURE_IDS=(13,14,15,16,17,18,19)
GRAPH_FEATURE_IDS=tuple(sorted(set(PEER_FEATURE_IDS+EGO_FEATURE_IDS)))
OWN_FEATURE_IDS=(0,1,2,3,4)


@dataclass
class StableGraphResidual:
    """A physical autoregressive base plus a bounded graph delta.

    The *learned* graph correction may become zero if data do not support it;
    nonzero dynamics are never forced just to create model-set disagreement.
    """
    accel_weights:list
    omega_weights:list
    mean:list
    scale:list
    ridge:float
    damping_a:float
    damping_omega:float
    response_multiplier:float
    train_rows:int
    train_scenes:int
    graph_features:list
    model_family:str='R10B_STABLE_GRAPH_RESIDUAL'
    cal_factual_descriptive_support:bool|None=None
    factual_only_trained:bool=True
    real_action_counterfactual_supervision:bool=False
    def __post_init__(self):
        assert len(self.accel_weights)==len(self.graph_features)==len(self.mean)==len(self.scale)
    def as_dict(self):return asdict(self)
    @classmethod
    def load(cls,path):return cls(**json.loads(open(path,encoding='utf-8').read()))
    def predict(self,s,states,ego_action=(0.,0.)):
        ff=features(s,states,ego_action)
        f=np.asarray(self.graph_features,int)
        z=(ff[f]-np.asarray(self.mean))/np.asarray(self.scale)
        delta_a=float(z@np.asarray(self.accel_weights))
        delta_omega=float(z@np.asarray(self.omega_weights))
        # The graph-to-physics influence is bounded. Trust is learned by CAL
        # not selected on unseen DEV, and there is no artificial positive gain.
        a_prior=self.damping_a*s.a
        o_prior=self.damping_omega*s.omega
        prox=max(float(ff[5]),float(ff[10]),float(ff[13]))
        gate=clamp(prox/.25,0.,1.)
        return (clamp(a_prior+self.response_multiplier*gate*clamp(delta_a,-1.2,1.2),-4.5,2.2),
                clamp(o_prior+self.response_multiplier*gate*clamp(delta_omega,-.15,.15),-.65,.65))


def _robust_ridge(X,y,lam):
    n,p=X.shape; weights=np.ones(n,float);w=np.zeros(p,float)
    for _ in range(4):
        w=np.linalg.solve(X.T@(X*weights[:,None])+lam*np.eye(p),X.T@(y*weights))
        res=y-X@w
        delta=max(.08,float(1.5*np.median(np.abs(res)))+1e-6)
        weights=np.minimum(1.,delta/np.maximum(np.abs(res),1e-10))
    return w


def fit_stable_residual(rows, ridge=30.,damping_a=.90,damping_omega=.90,
                        response_multiplier=1.0,graph_features=GRAPH_FEATURE_IDS):
    rows=list(rows)
    if len(rows)<80:raise ValueError('R10B_INSUFFICIENT_TRAIN_TRANSITIONS')
    ids=tuple(graph_features)
    x=np.array([r['x'] for r in rows],dtype=float)
    if x.shape[1]!=len(FEAT):raise ValueError('R10B_GRAPH_INPUT_WIDTH')
    z=x[:,ids];mu=z.mean(0);scale=np.maximum(z.std(0),.08)
    Z=(z-mu)/scale
    y_a=np.asarray([r['a'] for r in rows],dtype=float)-damping_a*4*x[:,2]
    y_w=np.asarray([r['omega'] for r in rows],dtype=float)-damping_omega*.5*x[:,3]
    reg=float(ridge)*max(1.,len(rows)/1000.)
    wa=_robust_ridge(Z,y_a,reg);wo=_robust_ridge(Z,y_w,reg)
    return StableGraphResidual(wa.tolist(),wo.tolist(),mu.tolist(),scale.tolist(),float(ridge),
          float(damping_a),float(damping_omega),float(response_multiplier),len(rows),
          len({r.get('scene_id','UNSPECIFIED') for r in rows}),list(ids))


def fit_own_only_graph(rows,ridge=30.):
    """Retrained own-kinematics ablation, not posthoc edge-masking only."""
    rows=list(rows)
    modified=[]
    for r in rows:
        new=dict(r)
        x=list(r['x'])
        for i in range(len(x)):
            if i not in OWN_FEATURE_IDS:x[i]=0.
        new['x']=x
        modified.append(new)
    return fit_graph(modified,ridge=ridge,source_scenes=[r.get('scene_id','UNKNOWN') for r in rows])


class GraphAblation:
    def __init__(self,graph,mask_ids,model_family):
        self.graph=graph;self.mask=tuple(mask_ids)
        self.model_family=model_family
        self.cal_factual_descriptive_support=getattr(graph,'cal_factual_descriptive_support',None)
    def predict(self,s,states,ego_action=(0.,0.)):
        x=features(s,states,ego_action)
        for i in self.mask:x[i]=self.graph.feature_mean[i]
        z=(x-np.asarray(self.graph.feature_mean))/np.asarray(self.graph.feature_scale)
        return (clamp(float(z@np.asarray(self.graph.wa)),-4.5,2.2),
                clamp(float(z@np.asarray(self.graph.wo)),-.65,.65))


class OwnOnlyGraph(GraphAblation):
    def __init__(self,graph):
        super().__init__(graph,tuple(i for i in range(len(FEAT)) if i not in OWN_FEATURE_IDS),
                         'R10B_RETRAINED_OWN_ONLY')


def load_any_model(kind,path=None):
    if kind=='R10_GRAPH':return GraphResponse.load(path)
    if kind=='R10B_RESIDUAL':return StableGraphResidual.load(path)
    raise ValueError('R10B_UNKNOWN_MODEL_KIND')
