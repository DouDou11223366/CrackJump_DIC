"""Numerical kernel for reference-coordinate discontinuous DIC."""

from identity import Graph, base, curve, cv2, discover, distance_transform_edt, expit, hats, held, np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter

K=8

class Peaks(Graph):
 def __init__(self,a,bs,block,n=420):
  super().__init__(a,bs,block,n=n);self.old_cand=np.array(self.cand);self.old_valid=np.array(self.cost);self.old_unary=np.array(self.unary);self.K=K
  pairs=cKDTree(self.p).query_pairs(max(20,min(100,self.W*.12)),output_type='ndarray');dist=np.linalg.norm(self.p[pairs[:,0]]-self.p[pairs[:,1]],axis=1);order=np.argsort(dist);degree=np.zeros(self.N,int);edges=[]
  for i,j in pairs[order]:
   if degree[i]<5 and degree[j]<5:edges.append((i,j));degree[i]+=1;degree[j]+=1
  self.pairs=np.array(edges,dtype=int).reshape(-1,2);self.adj=[[] for _ in self.p]
  for e,(i,j) in enumerate(self.pairs):self.adj[i].append((e,j,0));self.adj[j].append((e,i,1))
  self.cand=[];self.cost=[];self.unary=[];self.curvature=[]
  for t in range(self.T):
   c,d,h=self.search(t);self.cand.append(c);self.unary.append(d);self.curvature.append(h);self.cost.append(d<9)
  self.refresh_edges()
 def search(self,t,guide=None):
  im=self.ims[t+1];H,W=im.shape;radius=56 if W<400 else 125;out=np.zeros((self.N,K,2),np.float32);cost=np.full((self.N,K),10.);curv=np.zeros((self.N,K));r=7
  for i,p in enumerate(self.p):
   template=cv2.getRectSubPix(self.ims[0],(15,15),tuple(p));cx,cy=p;R=radius
   if guide is not None:cx,cy=guide[i];R=16 if W<400 else 27
   x0=max(0,int(cx)-R-r);x1=min(W,int(cx)+R+r+1);y0=max(0,int(cy)-R-r);y1=min(H,int(cy)+R+r+1)
   if x1-x0<17 or y1-y0<17:continue
   z=cv2.matchTemplate(im[y0:y1,x0:x1],template,cv2.TM_CCOEFF_NORMED);safe=self.safe[y0+r:y0+r+z.shape[0],x0+r:x0+r+z.shape[1]].copy();yy,xx=np.indices(z.shape);safe&=(xx+x0+r>=18)&(xx+x0+r<W-18)&(yy+y0+r>=18)&(yy+y0+r<H-18);z[~safe]=-2
   loc=np.argwhere((z==maximum_filter(z,size=5))&(z>.20));vals=z[loc[:,0],loc[:,1]];ids=np.argsort(vals)[::-1][:K*3];peaks=[]
   for ii in ids:
    y,x=loc[ii];v=float(z[y,x]);off=[];h=[]
    for a,b in [(z[y,x-1] if x>0 else v,z[y,x+1] if x+1<z.shape[1] else v),(z[y-1,x] if y>0 else v,z[y+1,x] if y+1<z.shape[0] else v)]:
     den=a+b-2*v;off.append(float(np.clip(.5*(a-b)/den,-.5,.5)) if den<-.001 and a>-1.5 and b>-1.5 else 0.);h.append(max(0,-den))
    q=np.array([x+x0+r+off[0],y+y0+r+off[1]])
    if all(np.linalg.norm(q-a[0])>=3 for a in peaks):peaks.append((q,1-v,min(h)))
   if guide is None:
    for q,ok,d in zip(self.old_cand[t,i],self.old_valid[t,i],self.old_unary[t,i]):
     if ok:peaks.append((q,float(d),0.))
   else:
    peaks.extend((q,d,h) for q,d,h in zip(self.cand[t][i],self.unary[t][i],self.curvature[t][i]) if d<9)
   peaks.sort(key=lambda x:x[1]);selected=[]
   for q,d,h in peaks:
    if all(np.linalg.norm(q-a[0])>=3 for a in selected):selected.append((q,d,h))
    if len(selected)>=K:break
   if guide is not None and len(selected)==K:
    # preserve an actual motion-centred peak even if its raw NCC rank is lower
    close=[v for v in peaks if np.linalg.norm(v[0]-guide[i])<6 and all(np.linalg.norm(v[0]-a[0])>=3 for a in selected[:-1])]
    if close:selected[-1]=close[0]
   for j,(q,d,h) in enumerate(selected):out[i,j]=q;cost[i,j]=d;curv[i,j]=h
   for j in range(len(selected),K):out[i,j]=p
  return out,cost,curv
 def refresh_edges(self):
  self.time={}
  for t in range(self.T):
   for s in range(max(0,t-2),t):
    p=self.cand[s];q,ok,_=self.lk(s+1,t+1,p.reshape(-1,2));q=q.reshape(self.N,K,2);ok=ok.reshape(self.N,K)
    d=np.linalg.norm(q[:,:,None]-self.cand[t][:,None],axis=-1);M=np.full((self.N,K+1,K+1),.035);M[:,:K,:K]=np.where(ok[:,:,None],.12*np.minimum(d/4,2),.045);M[:,K,K]=0;self.time[s,t]=M
 def guide_new(self,m):
  for t in range(self.T):
   q=self.p.copy()
   for _ in range(5):q=self.p-m.displacement(t,*q.T)
   c,d,h=self.search(t,q);self.cand[t]=c;self.unary[t]=d;self.curvature[t]=h;self.cost[t]=d<9
  self.refresh_edges()
 def cut(self,c,tip):
  if c is None:return np.zeros(len(self.pairs))
  p=self.p[self.pairs];d=p[:,:,0]-curve(c,p[:,:,1],self.H);prob=expit(d/2.5);cross=prob[:,0]*(1-prob[:,1])+prob[:,1]*(1-prob[:,0]);return cross*expit((p[:,:,1].mean(1)-tip)/max(3,self.H*.025))
 def spatial(self,t,c,tip):
  i,j=self.pairs.T;u=self.cand[t]-self.p[:,None];d=np.linalg.norm(u[i,:,None]-u[j,None,:],axis=-1);scale=np.maximum(2.,.08*np.linalg.norm(self.p[i]-self.p[j],axis=1));cross=self.cut(c,tip);M=np.full((len(i),K+1,K+1),.06);M[:,:K,:K]=.12*np.minimum(d/scale[:,None,None],3)*(1-.85*cross[:,None,None]);M[:,K,K]=0
  # finite penalty paid even for UNKNOWN states, so cuts do not freely delete edges
  M+=.10*cross[:,None,None];coll=np.linalg.norm(self.cand[t][i,:,None]-self.cand[t][j,None,:],axis=-1);M[:,:K,:K]+=.12*(coll<2.)
  return M
 def infer(self,m=None,c=None,tip=0,space=True,temporal=True,single=False):
  U=[]
  for t in range(self.T):
   u=self.unary[t].copy();q=self.cand[t]
   if single:u[:,1:]=10
   if m is not None:
    _,d,s,_=m.predict(t,*q.reshape(-1,2).T);r=np.linalg.norm(q+d.reshape(self.N,K,2)-self.p[:,None],axis=-1);u+=.12*np.minimum(r/5,3)+.14*(1-s.reshape(self.N,K))
   U.append(np.c_[u,np.full(self.N,.42)])
  U=np.array(U);z=U.argmin(2);sp=[self.spatial(t,c,tip) for t in range(self.T)] if space else None
  # coordinate descent on fixed finite label graph (not global optimum)
  for sweep in range(4):
   changed=0
   for t in range(self.T):
    for i in range(self.N):
     v=U[t,i].copy()
     if temporal:
      for s in range(max(0,t-2),t):v+=self.time[s,t][i,z[s,i],:]
      for s in range(t+1,min(self.T,t+3)):v+=self.time[t,s][i,:,z[s,i]]
     if space:
      for e,j,rev in self.adj[i]:v+=sp[t][e,z[t,j],:] if rev else sp[t][e,:,z[t,j]]
     k=v.argmin();changed+=k!=z[t,i];z[t,i]=k
   if not changed:break
  return z
 def tracks(self,z):
  return [np.c_[self.p[k<K],self.cand[t][np.where(k<K)[0],k[k<K]]] for t,k in enumerate(z)]
 def profile(self,m,z):
  # fixed-label geometry profile: shared optical samples + explicitly priced cut term
  opts=[(m.c.copy(),m.tip)]
  for s in [-.08,-.035,.035,.08]:opts.append((np.clip(m.c+s*self.W,16,self.W-16),m.tip))
  for s in [-.18,.18]:opts.append((m.c.copy(),np.clip(m.tip+s*self.H,-.15*self.H,.95*self.H)))
  for k in range(1,len(m.c)-1):
   for s in [-.04,.04]:
    c=m.c.copy();c[k]=np.clip(c[k]+s*self.W,16,self.W-16);opts.append((c,m.tip))
  vals=[];i,j=self.pairs.T
  for c,tip in opts:
   e=0.
   for t in range(self.T):
    p=m.render(m.p[t],c,m.w,tip,m.x,m.y,m.bg[t])[0];e+=np.mean(np.minimum(((p-m.obs[t])/.05)**2,4));sp=self.spatial(t,c,tip);e+=np.mean(sp[np.arange(len(i)),z[t,i],z[t,j]]) if len(i) else 0
   e+=.002*np.mean(np.diff(c,2)**2)/(self.W*.03)**2;vals.append(e)
  m.c,m.tip=opts[int(np.argmin(vals))];return vals
