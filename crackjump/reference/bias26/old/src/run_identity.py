"""Numerical kernel for reference-coordinate discontinuous DIC."""

from identity import base, curve, discover, expit, hats, np

def initialize(a,bs,tr,block):
 H,W=a.shape;K=5;cs=[];ws=[]
 for im,t in [(a,None),(bs[-1],tr[-1])]:
  c,w,_=discover(im,K,block,step=max(2,W//240))
  if t is not None and len(t):
   sh=np.median(t[:,2:4]-t[:,:2],0);c=curve(c,np.linspace(0,H-1,K)+sh[1],H)-sh[0];w=np.zeros(K)
  cs.append(np.clip(c,20,W-20));ws.append(w)
 for cx in np.linspace(.25*W,.75*W,7):cs.append(np.full(K,cx));ws.append(np.zeros(K))
 vals=[];tips=[]
 for c,w in zip(cs,ws):
  for tip in [-H*.1,H*.25,H*.5]:
   val=0;n=0
   for t in tr:
    if not len(t):continue
    q=t[:,:2];d=t[:,2:4]-q;f=base(*q.T,W,H);dist=q[:,0]-curve(c,q[:,1],H);s=np.tanh(dist/2)*expit((q[:,1]-tip)/max(4,H*.035))*np.exp(-abs(dist)/max(20,W*.35));f=np.c_[f,hats(q[:,1],H,4)*s[:,None],hats(q[:,1],H,4)*s[:,None]*np.clip(dist/(W*.35),-1,1)[:,None]];r=f@np.linalg.solve(f.T@f+.1*np.eye(f.shape[1]),f.T@d)-d;val+=np.minimum(np.linalg.norm(r,axis=1),10).sum();n+=len(r)
   vals.append(val/max(n,1));tips.append(tip)
 k=int(np.argmin(vals));return cs[k//3],ws[k//3],tips[k]
