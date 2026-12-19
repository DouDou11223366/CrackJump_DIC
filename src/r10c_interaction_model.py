"""R10C: identifiable-on-facts (NOT causal-identified) graph-gated interaction dynamics.

Physics prior + own-state correction + peer/ego graph gate. Trained with natural
AV2 factual transitions and partial self-rollout (own a/omega autoregressive;
peer geometric features at later instants remain observed and are NOT CF GT).
Network is exported to NumPy to make the original S17 CPU world loop cheap.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,field
import json,math,collections
import numpy as np
from r10_graph_dynamics import features
from s3s4_closedloop import clamp
OWN=(0,1,2,3,4);PEER=(5,6,7,8,9,10,11,12,20,21,22);EGO=(13,14,15,16,17,18,19)

@dataclass
class GraphGatedWorld:
    mu:list
    scale:list
    params:dict
    own_damping:float=.92
    model_family:str='R10C_LEARNED_GRAPH_GATED_INTERACTION'
    train_rows:int=0
    train_scenes:int=0
    active_groups:list=field(default_factory=lambda:['OWN','PEER','EGO'])
    factual_supervision_only:bool=True
    counterfactual_action_GT_observed:bool=False
    def as_dict(self):return asdict(self)
    @classmethod
    def load(cls,path):return cls(**json.loads(open(path,encoding='utf8').read()))
    def predict_from_raw(self,x,override_group=None):
        x=np.asarray(x,float);z=(x-np.asarray(self.mu,float))/np.asarray(self.scale,float)
        if 'PEER' not in self.active_groups:z[list(PEER)]=0.
        if 'EGO' not in self.active_groups:z[list(EGO)]=0.
        if override_group=='NO_PEER':z[list(PEER)]=0.
        if override_group=='NO_EGO':z[list(EGO)]=0.
        if override_group=='OWN_ONLY':z[list(PEER)+list(EGO)]=0.
        p=self.params
        def mlp(name,v):
            W=np.asarray(p[name+'.0.weight']);b=np.asarray(p[name+'.0.bias'])
            W2=np.asarray(p[name+'.2.weight']);b2=np.asarray(p[name+'.2.bias'])
            h=np.maximum(0.,W@v+b)
            return W2@h+b2
        own=mlp('own',z[list(OWN)])
        msg=mlp('message',z[list(PEER)+list(EGO)])
        gates=mlp('gate',z[list(PEER)+list(EGO)])
        gate=1/(1+np.exp(-np.clip(gates,-30,30)))
        base=np.array([self.own_damping*4*x[2],self.own_damping*.5*x[3]])
        y=base+.45*np.tanh(own)+gate*np.array([1.2,.15])*np.tanh(msg)
        return (clamp(float(y[0]),-4.5,2.2),clamp(float(y[1]),-.65,.65))
    def predict(self,s,states,ego_action=(0.,0.)):
        return self.predict_from_raw(features(s,states,ego_action))


def train_graph_gated(rows,epochs=14,batch_size=512,lr=0.002,lam_roll=.35,seed=1377,
                      device='cpu',patience=5,active_groups=('OWN','PEER','EGO')):
    """Train on factual AV2 source rows ONLY; no train/DEV mixing.

    L = Huber(one-step a,omega) + lam_roll*Huber(5-step own autoregressive
    controls | observed neighboring graph context) + weak L2. Multi-step
    training is NOT a full multi-agent closed-loop rollout or a real CF label.
    """
    import torch
    from torch import nn
    active_groups=tuple(active_groups)
    if 'OWN' not in active_groups or any(x not in ('OWN','PEER','EGO') for x in active_groups):
        raise ValueError('R10C_INVALID_ACTIVE_GROUPS')
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    rows=list(rows)
    if len(rows)<100:raise ValueError('R10C_INSUFFICIENT_TRAIN_ROWS')
    raw=np.asarray([r['x'] for r in rows],dtype=np.float32)
    if raw.shape[1]!=23:raise ValueError('R10C_FEATURE_WIDTH')
    y=np.asarray([[r['a'],r['omega']] for r in rows],dtype=np.float32)
    mu=raw.mean(0);sc=np.maximum(raw.std(0),.08)
    mu[0]=0.;sc[0]=1.
    z=torch.as_tensor((raw-mu)/sc,dtype=torch.float32,device=device)
    if 'PEER' not in active_groups:z[:,list(PEER)]=0.
    if 'EGO' not in active_groups:z[:,list(EGO)]=0.
    rawt=torch.as_tensor(raw,dtype=torch.float32,device=device)
    yt=torch.as_tensor(y,dtype=torch.float32,device=device)
    ownids=torch.as_tensor(OWN,device=device);otherids=torch.as_tensor(PEER+EGO,device=device)
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            def m(i):return nn.Sequential(nn.Linear(i,20),nn.ReLU(),nn.Linear(20,2))
            self.own=m(len(OWN));self.message=m(len(PEER)+len(EGO));self.gate=m(len(PEER)+len(EGO))
            # Zero initial message at initial training is allowed; not forced to stay nonzero.
            nn.init.zeros_(self.message[-1].bias)
        def forward(self,a,b,rawstate):
            own=self.own(a);msg=self.message(b);gate=torch.sigmoid(self.gate(b))
            base=torch.stack([.92*4*rawstate[...,2],.92*.5*rawstate[...,3]],dim=-1)
            v=base+.45*torch.tanh(own)+gate*torch.tensor([1.2,.15],device=device)*torch.tanh(msg)
            return torch.stack([v[...,0].clamp(-4.5,2.2),v[...,1].clamp(-.65,.65)],-1)
    model=Net().to(device);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0002)
    huber=nn.SmoothL1Loss(beta=.15)
    # Match actual consecutive agent windows (same scene+actor, t increment=1).
    groups=collections.defaultdict(dict)
    for i,r in enumerate(rows):groups[(r.get('scene_id'),r.get('aid'))][int(r.get('t',i))]=i
    windows=[]
    for trows in groups.values():
        for t in trows:
            if all(t+k in trows for k in range(5)):
                windows.append([trows[t+k] for k in range(5)])
    windows=np.asarray(windows,dtype=np.int64).reshape(-1,5)
    hist=[];best=None;best_score=float('inf');stale=0
    for epoch in range(epochs):
        order=rng.permutation(len(rows));tot=0.;count=0
        model.train()
        for start in range(0,len(order),batch_size):
            idx=torch.as_tensor(order[start:start+batch_size],device=device)
            pred=model(z[idx][:,ownids],z[idx][:,otherids],rawt[idx])
            loss=huber(pred,yt[idx])+0.0005*sum((p*p).sum() for p in model.parameters())
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            tot+=float(loss.detach())*len(idx);count+=len(idx)
        # Partial self-rollout: a/omega predicted at t recirculates to next own
        # state only, while neighbor and non-kinematic features use factual context.
        roll=0.
        if len(windows):
            order=rng.permutation(len(windows))[:min(len(windows),3072)]
            for begin in range(0,len(order),batch_size):
                inds=torch.as_tensor(windows[order[begin:begin+batch_size]],device=device)
                zz=z[inds] # [B,5,23]
                rawseq=rawt[inds]
                predicted=None;terms=[]
                for t in range(5):
                    xx=zz[:,t,:].clone();rr=rawseq[:,t,:].clone()
                    if predicted is not None:
                        # Feature x2 = a/4, x3 = omega/.5, both clamped.
                        rr[:,2]=predicted[:,0]/4.;rr[:,3]=predicted[:,1]/.5
                        xx[:,2]=(rr[:,2]-float(mu[2]))/float(sc[2]);xx[:,3]=(rr[:,3]-float(mu[3]))/float(sc[3])
                    predicted=model(xx[:,ownids],xx[:,otherids],rr)
                    terms.append(huber(predicted,yt[inds[:,t]]))
                seq_loss=torch.stack(terms).mean()*lam_roll
                opt.zero_grad();seq_loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                roll+=float(seq_loss.detach())*len(inds)
        score=tot/max(1,count)+roll/max(1,min(len(windows),3072))
        hist.append({'epoch':epoch,'one_step_plus_weight_penalty':tot/max(1,count),'partial_self_rollout_loss':roll/max(1,min(len(windows),3072)),'objective':score})
        if score<best_score-1e-6:best_score=score;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else:
            stale+=1
            if stale>=patience:break
    model.load_state_dict(best)
    model.eval();state={k:v.detach().cpu().numpy().tolist() for k,v in model.state_dict().items()}
    res=GraphGatedWorld(mu.tolist(),sc.tolist(),state,train_rows=len(rows),train_scenes=len(set(r.get('scene_id') for r in rows)),
                        active_groups=list(active_groups))
    return res,{'training_history':hist,'factual_partial_own_action_self_rollout':True,'not_full_closed_loop_multistep_training':True,
        'train_windows_5step':int(len(windows)),'active_groups':list(active_groups), 'train_rows':len(rows),'train_scenes':res.train_scenes,
        'not_real_counterfactual_supervision':True,'model_structure':'OWN_STATE_BASE+OWN_MLP+GATED_PEER_EGO_MESSAGE'}
