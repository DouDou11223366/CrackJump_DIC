"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from sampling_v2 import basis as qbasis

def hats(x,n,L):return np.maximum(0,1-abs(np.asarray(x)[:,None]/(L-1)*(n-1)-np.arange(n)))

def center(c,y,H):return np.interp(y,np.linspace(0,H-1,len(c)),c)

class Forward:
 def __init__(self,H,W,c,w,tip,kind):
  self.H=H;self.W=W;self.c=np.array(c);self.w=np.array(w);self.tip=tip;self.kind=kind;I=np.eye(24);grid=I[:16].reshape(4,4,24);self.R=np.r_[np.diff(grid,n=2,axis=0).reshape(-1,24),np.diff(grid,n=2,axis=1).reshape(-1,24),.12*I,.3*I[16:]];self.p=[];self.shift=[]
  if kind=='q48':
   grid=I.reshape(4,6,24);self.R=np.r_[np.diff(grid,n=2,axis=0).reshape(-1,24),np.diff(grid,n=2,axis=1).reshape(-1,24),.12*I]
 def B(self,X,side=None):
  x,y=X.T
  if self.kind=='q48':return qbasis(X,self.H,self.W)
  F=(hats(y,4,self.H)[:,:,None]*hats(x,4,self.W)[:,None,:]).reshape(-1,16);d=x-center(self.c,y,self.H);D=hats(y,4,self.H)*np.clip((y-self.tip)/max(4,self.H*.06),0,1)[:,None];# independently supported local enrichment
  D=D*np.exp(-.5*(d/(self.W*.30))**2)[:,None];E=np.c_[D,D*np.clip(d/(self.W*.30),-2,2)[:,None]]
  h=np.tanh(d/max(1,self.W*.035)) if self.kind=='continuous' else np.sign(d) if side is None else np.broadcast_to(side,len(X));return np.c_[F,E*h[:,None]]
 def fit(self,sets):
  for v in sets:
   X=v[:,:2];d=v[:,2:4]-X;B=self.B(X);w=v[:,8].copy();med=np.median(d,0) if len(v) else np.zeros(2);self.shift.append(med);n=24 if self.kind=='q48' else 16;prior=np.zeros((24,2));prior[:n]=med;P=prior.copy();pen=np.diag(np.r_[np.full(n,.18),np.full(24-n,.32)])
   for _ in range(5):
    P=np.linalg.solve(B.T@(w[:,None]*B)+.35*self.R.T@self.R+pen,B.T@(w[:,None]*d)+pen@prior);e=np.linalg.norm(B@P-d,axis=1);w=v[:,8]*np.minimum(1,2/np.maximum(e,.01))
   self.p.append(P)
  return self
 def displacement(self,t,X,side=None):return self.B(X,side)@self.p[t]
 def inverse(self,t,p,side=None):
  q=p-self.shift[t];P=self.p[t]
  def f(q):return q+self.B(q,side)@P-p
  for _ in range(15):
   e=f(q)
   if np.max(np.linalg.norm(e,axis=1))<1e-5:break
   J=np.stack([(f(q+v)-f(q-v))/.2 for v in (np.array([.1,0]),np.array([0,.1]))],2);d=np.linalg.det(J);ok=abs(d)>1e-6;step=np.zeros_like(q);step[ok]=np.linalg.solve(J[ok],e[ok,:,None])[:,:,0];q-=np.clip(step,-6,6)
  return q,np.linalg.norm(f(q),axis=1)
 def predict(self,t,p):
  if self.kind in ('q48','continuous'):
   X,r=self.inverse(t,p);return X-p,r,np.ones(len(p),bool)
  Xl,rl=self.inverse(t,p,-1);Xr,rr=self.inverse(t,p,1);dl=center(self.c,Xl[:,1],self.H)-Xl[:,0];dr=Xr[:,0]-center(self.c,Xr[:,1],self.H);widthl=center(self.w,Xl[:,1],self.H)/2 if self.kind=='gap' else 0;widthr=center(self.w,Xr[:,1],self.H)/2 if self.kind=='gap' else 0;dl-=widthl;dr-=widthr;vl=dl>=0;vr=dr>=0;take=(vl&~vr)|((vl==vr)&(dl-rl>=dr-rr));return np.where(take[:,None],Xl,Xr)-p,np.where(take,rl,rr),vl|vr

def task_matrices(m):
 H,W=m.H,m.W;y,x=np.mgrid[15:H-15:6,15:W-15:6];X=np.c_[x.ravel(),y.ravel()];B=m.B(X);MU=B.T@B/len(B);y=np.linspace(max(15,m.tip+15),H-15,40);y=np.clip(y,15,H-15);x=center(m.c,y,H);w=center(m.w,y,H)/2 if m.kind=='gap' else 0;D=m.B(np.c_[x+w,y],1)-m.B(np.c_[x-w,y],-1);return MU,D.T@D/len(D)
