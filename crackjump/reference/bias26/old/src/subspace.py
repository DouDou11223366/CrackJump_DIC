"""Numerical kernel for reference-coordinate discontinuous DIC."""

from confidence import Consistent, base, curve, map_coordinates, np
from scipy.linalg import eigh

class Adaptive(Consistent):
 def matrices(self,t,q,c,tip):
  if self.kind=='q48':
   f=base(*q.T,self.W,self.H,6,4);return f,f
  return super().matrices(t,q,c,tip)
 def render(self,t,p,q,c=None,tip=None,w=None,jac=False):
  if self.kind!='q48':return super().render(t,p,q,c,tip,w,jac)
  F=self.matrices(t,q,self.c,self.tip)[0];d=F@p[:48].reshape(2,24).T;v,gx,gy=self.interp(q+d);I=p[-2]*v+p[-1];s=np.ones(len(q));J=np.c_[p[-2]*gx[:,None]*F,p[-2]*gy[:,None]*F,v,s];return (I,d,s,J) if jac else (I,d,s)
 def design(self,t,tr):
  F=self.trackmat(t,tr,self.c,self.tip);J=np.zeros((2*len(tr),48));J[::2,:24]=F;J[1::2,24:]=F;return J
 def metric(self,t):
  # Same fixed target-domain grid for both branches; mean squared displacement.
  y,x=np.mgrid[15:self.H-15:complex(0,20),15:self.W-15:complex(0,24)];q=np.c_[x.ravel(),y.ravel()];L,R=self.matrices(t,q,self.c,self.tip);r=q+self.shift[t];side=r[:,0]>=curve(self.c,r[:,1],self.H);F=np.where(side[:,None],R,L);M0=F.T@F/len(F);M=np.kron(np.eye(2),M0);return M
 @staticmethod
 def white(M):
  # Euclidean cutoff after diagonal normalization, invariant under column units.
  d=np.sqrt(np.maximum(np.diag(M),1e-30));A=M/d[:,None]/d[None,:];s,V=eigh(A);ok=s>max(s[-1]*1e-9,1e-12);return (V[:,ok]/np.sqrt(s[ok]))/d[:,None]
 def information(self,t,p,tr,weight):
  S=self.white(self.metric(t));T=self.design(t,tr);er=T@p[:48]-(tr[:,:2]-tr[:,2:4]).ravel();tw=np.repeat(weight,2)*np.minimum(1,2/np.maximum(abs(er),1e-8))/max(1,len(tr));H=(T@S).T@(tw[:,None]*(T@S));lam,V=eigh(H);Q=S@V
  q=self.train;v,_,_,J=self.render(t,p,q,jac=True);e=v-map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1);rw=1/np.sqrt(1+(e/.06)**2)/len(q)/.06**2;A=J[:,:48]@Q;D=J[:,-2:];Ar=A*np.sqrt(rw[:,None]);Dr=D*np.sqrt(rw[:,None]);Aeff=Ar-Dr@np.linalg.lstsq(Dr,Ar,rcond=1e-8)[0];I=Aeff.T@Aeff;return Q,np.maximum(lam,0),I,tw
 def refine(self,t,tr,weight,p0,mode='spectral',steps=5):
  p=p0.copy();q=self.train;obs=map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1);T=self.design(t,tr);tar=(tr[:,:2]-tr[:,2:4]).ravel();Q,lam,I,tw=self.information(t,p,tr,weight);s=lam/(lam+.20);ip=np.diag(I);strong=lam>=.20;photo=ip>=.10
  # Penalty is physical displacement relative to the common starting point,
  # not an extra independent observation. Matched scalar penalty uses same mean.
  # Effective image information controls the weak-direction floor. The trace
  # strength also accounts for the number of supported locations (heuristic,
  # not independent sample count). Scalar comparator has identical mean penalty.
  s=(lam*min(1.,len(tr)/100))/(lam*min(1.,len(tr)/100)+.20)
  penalty0=.01+1.5*s+.25*(1-s)*(.10/(ip+.10))
  penalty=penalty0 if mode=='spectral' else np.full(len(lam),penalty0.mean())
  # Coordinate representation in the displacement metric; null-space stays at initializer.
  a=np.zeros(len(lam));M=self.metric(t);QT=Q.T@M
  def obj(v,aa):
   r=self.render(t,v,q)[0]-obs;return float(np.mean(2*(np.sqrt(1+(r/.06)**2)-1))+.35*np.sum(tw*(T@v[:48]-tar)**2)+np.dot(penalty,aa**2)+.1*np.sum((v[-2:]-[1,0])**2))
  status='budget';accepted=0
  for it in range(steps):
   pred,_,_,J=self.render(t,p,q,jac=True);r=pred-obs;rw=1/np.sqrt(1+(r/.06)**2)/len(q)/.06**2;A=np.c_[J[:,:48]@Q,J[:,-2:]];B=np.c_[T@Q,np.zeros((len(T),2))];H=A.T@(rw[:,None]*A)+.35*B.T@(tw[:,None]*B)+np.diag(np.r_[penalty,.1,.1]);g=A.T@(rw*r)+.35*B.T@(tw*(T@p[:48]-tar))+np.r_[penalty*a,.1*(p[-2:]-[1,0])];step=-np.linalg.solve(H+1e-8*np.eye(len(H)),g);mx=np.linalg.norm(step[:-2]);step*=min(1,2/max(mx,1e-12));old=obj(p,a);ok=False
   for f in [1,.5,.25,.125]:
    v=p+f*np.r_[Q@step[:-2],step[-2:]];v[-2:]=np.clip(v[-2:],[.6,-.3],[1.5,.3]);aa=QT@(v[:48]-p0[:48]);val=obj(v,aa)
    if val<old-1e-10:p=v;a=aa;accepted+=1;ok=True;break
   if not ok:status='no_descent';break
   if np.linalg.norm(f*step)<1e-4:status='small_step';break
  before=np.mean(self.errors(t,p0,self.val)**2);after=np.mean(self.errors(t,p,self.val)**2);chosen=p if after<before else p0.copy();d=QT@(chosen[:48]-p0[:48]);self.logs.append(dict(mode=mode,frame=t,termination=status,iterations=accepted,accepted=bool(after<before),val_before=float(before),val_after=float(after),rank=len(lam),trace_strong=int(strong.sum()),weak_photo_strong=int((~strong&photo).sum()),trace_strong_photo_weak=int((strong&~photo).sum()),both_strong=int((strong&photo).sum()),both_weak=int((~strong&~photo).sum()),strong_delta_rms=float(np.linalg.norm(d[strong])),weak_delta_rms=float(np.linalg.norm(d[~strong])),trace_eigenvalues=lam.tolist(),photo_diagonal=ip.tolist()));return chosen
 def geometry(self,tr,weights):
  # Local finite differences on actual motion+photo residual. Current material
  # branch fixed only within each derivative; at crossings it is nonsmooth.
  c0=self.c.copy();tip0=float(self.tip);w0=self.w.copy();ps=[p.copy() for p in self.p];g0=np.r_[c0,tip0];n=len(g0);h=.5 if self.W<400 else 2.;Gs=[];Rs=[];frozen_weights=[]
  def residual(t,p,c,tip):
   q=self.train;v,_,_,J=self.render(t,p,q,c,tip,w0,jac=True);r=(v-map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1));rw=1/np.sqrt(1+(r/.06)**2)/len(q)/.06**2;F=self.trackmat(t,tr[t],c,tip);e=F@p[:48].reshape(2,24).T-(tr[t][:,:2]-tr[t][:,2:4]);T=np.zeros((2*len(F),50));T[::2,:24]=F;T[1::2,24:48]=F;tw=.35*np.repeat(weights[t],2)/max(len(F),1)*np.minimum(1,2/np.maximum(abs(e.ravel()),1e-8));return np.r_[r,e.ravel()],np.r_[J,T],np.sqrt(np.r_[rw,tw])
  for t,p in enumerate(ps):
   r,A,W=residual(t,p,c0,tip0);G=[]
   for k in range(n):
    v=g0.copy();v[k]+=h;u=g0.copy();u[k]-=h;G.append((residual(t,p,v[:-1],v[-1])[0]-residual(t,p,u[:-1],u[-1])[0])/(2*h))
   frozen_weights.append(W);G=np.array(G).T*W[:,None];A=A*W[:,None];r=r*W;U,s,V=np.linalg.svd(A,full_matrices=False);U=U[:,s>s[0]*1e-7];G-=U@(U.T@G);r-=U@(U.T@r);Gs.append(G);Rs.append(r)
  G=np.vstack(Gs);r=np.concatenate(Rs);H=G.T@G;lam,V=eigh(H);good=lam>max(.00005,lam[-1]*.025);step=-V[:,good]@((V[:,good].T@(G.T@r))/(lam[good]+.002)) if good.any() else np.zeros(n);lim=3 if self.W<400 else 10;step*=min(1,lim/max(abs(step).max(),1e-12));
  def criterion():
   return float(np.mean([np.mean(self.errors(t,p,self.val)**2)+.0005*np.average(np.minimum(np.sum(self.trace_error(t,p,tr[t])**2,1),100),weights=weights[t]) if len(tr[t]) else np.mean(self.errors(t,p,self.val)**2) for t,p in enumerate(self.p)]))
  def profile_cost():
   return float(sum(.5*np.sum((residual(t,p,self.c,self.tip)[0]*frozen_weights[t])**2) for t,p in enumerate(self.p)))
  baseval=criterion();basecost=profile_cost();bestval=baseval;best=(c0,tip0,ps);records=[]
  # Reoptimize motion/radiometry on training data at each local shape candidate.
  for label,d in [('zero_refit',np.zeros(n)),('schur',step),('plus',V[:,-1]*h*2),('minus',-V[:,-1]*h*2)]:
   g=g0+d;self.c=np.clip(g[:-1],15,self.W-15);self.tip=float(np.clip(g[-1],-.25*self.H,.95*self.H));self.p=[self.refine(t,v,weights[t],self.regfit(t,v,self.c,self.tip,weights[t]),'spectral',steps=5) for t,v in enumerate(tr)];v=criterion();records.append(dict(candidate=label,criterion=v,predicted_delta=float((G.T@r)@d+.5*d@H@d),actual_profile_delta=profile_cost()-basecost,actual_shape=(self.c-c0).tolist(),tip=self.tip));
   if v<bestval*(1-1e-4):bestval=v;best=(self.c.copy(),self.tip,[p.copy() for p in self.p])
  self.c,self.tip,self.p=best;return dict(eigenvalues=lam.tolist(),rank=int(good.sum()),initial=baseval,chosen=bestval,shape_change=(self.c-c0).tolist(),tip_change=float(self.tip-tip0),candidates=records,tip_status='UNKNOWN',base_profile_cost=basecost)
