"""Numerical kernel for reference-coordinate discontinuous DIC."""

from curved import curve, cv2, discover, held, np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

class Graph:
 def __init__(self,a,bs,block,train=True,n=600):
  self.ims=[np.uint8(np.clip(v,0,1)*255) for v in [a]+bs];self.H,self.W=a.shape;self.block=block;self.train=train
  H,W=a.shape;yy,xx=np.indices(a.shape);self.allowed=(~held(xx,yy,block) if train else held(xx,yy,block));self.safe=distance_transform_edt(self.allowed)>12
  p=cv2.goodFeaturesToTrack(self.ims[0],n,.003, max(6,min(15,W//45)),blockSize=7).reshape(-1,2);self.p=p[self.valid(p)];self.N=len(self.p);self.T=len(bs)
  self.ref=self.patch(self.ims[0],self.p);self.cand=[];self.cost=[];self.edge=[];self.source=[];self.build()
 def valid(self,p):
  H,W=self.H,self.W;x,y=p.T;ok=np.isfinite(p).all(1)&(x>=18)&(x<W-18)&(y>=18)&(y<H-18);x=np.clip(np.nan_to_num(x).astype(int),0,W-1);y=np.clip(np.nan_to_num(y).astype(int),0,H-1)
  return ok & (self.safe[y,x] if self.train else self.allowed[y,x])
 def patch(self,im,p):
  v=np.array([cv2.getRectSubPix(im,(15,15),tuple(q.astype('f'))).ravel() for q in p],dtype='f');v-=v.mean(1,keepdims=True);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6);return v
 def lk(self,i,j,p,guess=None):
  p=np.asarray(p,'f');q,s,e=cv2.calcOpticalFlowPyrLK(self.ims[i],self.ims[j],p[:,None],None if guess is None else np.asarray(guess,'f')[:,None].copy(),winSize=(31,31),maxLevel=3,flags=0 if guess is None else cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01));q=q[:,0];q=np.nan_to_num(q);r,b,_=cv2.calcOpticalFlowPyrLK(self.ims[j],self.ims[i],q[:,None],p[:,None].copy(),winSize=(31,31),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01));fb=np.linalg.norm(r[:,0]-p,axis=1);ok=(s[:,0]>0)&(b[:,0]>0)&(fb<2)&(e[:,0]<35)&self.valid(q);return q,ok,fb
 def build(self):
  p=self.p;seq=p.copy();alive=np.ones(self.N,bool)
  for t in range(1,self.T+1):
   d,dk,df=self.lk(0,t,p);seq,sk,sf=self.lk(t-1,t,seq);alive &= sk
   if t>=2:
    q,k,f=self.lk(0,t-1,p);v,vk,vf=self.lk(t-1,t,q);vk&=k
   else:v,vk,vf=d,dk,df
   if t>=3:
    q,k,f=self.lk(0,t-2,p);v2,k2,f2=self.lk(t-2,t,q);k2&=k
   else:v2,k2,f2=d,dk,df
   self.cand.append(np.stack([d,seq.copy(),v,v2,d],1));self.cost.append(np.stack([dk,alive.copy(),vk,k2,np.zeros(self.N,bool)],1));self.source.append(['direct','incremental','one_skip','two_skip','guided'])
  self.refresh_costs()
 def refresh_costs(self):
  self.unary=[];self.edge=[]
  for t,(c,k) in enumerate(zip(self.cand,self.cost),1):
   n=self.N;K=c.shape[1];patch=self.patch(self.ims[t],c.reshape(-1,2)).reshape(n,K,-1);D=1-np.sum(patch*self.ref[:,None,:],2);D=np.where(k,D,1e4);self.unary.append(D)
   if t>1:
    prev=self.cand[t-2];v,ok,fb=self.lk(t-1,t,prev.reshape(-1,2));v=v.reshape(n,K,2);ok=ok.reshape(n,K);dist=np.linalg.norm(v[:,:,None,:]-c[:,None,:,:],axis=-1);# edge is image-observed cross-frame transport, not velocity smoothness
    self.edge.append(np.where(ok[:,:,None],.12*np.minimum(dist/3,1),.055))
 def guide(self,m):
  for t in range(self.T):
   q=self.p.copy();
   for _ in range(4):q=self.p-m.displacement(t,q[:,0],q[:,1])
   q,k,_=self.lk(0,t+1,self.p,q);self.cand[t][:,4]=q;self.cost[t][:,4]=k
  self.refresh_costs()
 def select(self,m=None,graph=True,mode=None):
  T,N,K=self.T,self.N,5;U=[]
  for t in range(T):
   c=self.cand[t];u=self.unary[t].copy()
   if mode is not None:u[:,np.arange(K)!=mode]=1e4
   if m is not None:
    _,d,s,g=m.predict(t,c[:,:,0].ravel(),c[:,:,1].ravel());r=np.linalg.norm(c+d.reshape(N,K,2)-self.p[:,None,:],axis=2);u+=.24*np.minimum(r/8,2)+.16*(1-s.reshape(N,K));
   U.append(np.c_[u,np.full(N,.36)])
  dp=U[0];back=[]
  for t in range(1,T):
   e=np.full((N,K+1,K+1),.04);e[:,:K,:K]=self.edge[t-1] if graph else 0;e[:,K,K]=0;v=dp[:,:,None]+e;back.append(v.argmin(1));dp=U[t]+v.min(1)
  z=np.zeros((T,N),int);z[-1]=dp.argmin(1)
  for t in range(T-2,-1,-1):z[t]=back[t][np.arange(N),z[t+1]]
  tracks=[]
  for t in range(T):
   ok=z[t]<K;idx=np.where(ok)[0];q=self.cand[t][idx,z[t,idx]];tracks.append(np.c_[self.p[idx],q])
  return tracks,z

def hats(y,H,n):return np.maximum(1-abs(np.clip(y/(H-1)*(n-1),0,n-1)[:,None]-np.arange(n)),0)

def base(x,y,W,H,nx=4,ny=4):return (hats(y,H,ny)[:,:,None]*hats(x,W,nx)[:,None,:]).reshape(len(x),-1)
