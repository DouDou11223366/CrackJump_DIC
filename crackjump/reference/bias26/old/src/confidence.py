"""Numerical kernel for reference-coordinate discontinuous DIC."""

from multipeak import K, Peaks, base, curve, cv2, discover, distance_transform_edt, hats, held
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.ndimage import map_coordinates
import numpy as np

class Consistent:
 def __init__(self,a,bs,tracks,c,w,tip,kind,block,seed=23):
  self.a=a;self.bs=bs;self.H,self.W=a.shape;self.c=np.array(c);self.w=np.array(w);self.tip=tip;self.kind=kind;self.block=block;self.p=[];self.logs=[];self.n=24;self.shift=[];self.bg=[]
  for b,tr in zip(bs,tracks):
   d=tr[:,:2]-tr[:,2:4];self.shift.append(np.median(d,0) if len(d) else np.zeros(2));self.bg.append(float(np.clip(np.percentile(b,3),.02,.3)));self.p.append(np.r_[np.zeros(48),1.,0.])
  yy,xx=np.indices(a.shape);safe=distance_transform_edt(~held(xx,yy,block))>12;h=distance_transform_edt(held(xx,yy,block))>6;inside=(xx>22)&(xx<self.W-22)&(yy>22)&(yy<self.H-22);rng=np.random.default_rng(seed)
  def sample(mask,n):
   q=np.argwhere(mask);return q[rng.choice(len(q),min(len(q),n),False)][:,::-1].astype(float)
  self.train=sample(safe&inside,750);self.val=sample(h&inside&((xx//block)%2==0),450);self.test=sample(h&inside&((xx//block)%2==1),2000)
  if not len(self.val) or not len(self.test):
   q=sample(h&inside,2000);self.val=q[::2];self.test=q[1::2]
  eye=np.eye(24);grid=eye[:16].reshape(4,4,24);self.R=np.r_[np.diff(grid,n=2,axis=0).reshape(-1,24),np.diff(grid,n=2,axis=1).reshape(-1,24),.12*eye,.3*eye[16:]]
 def matrices(self,t,q,c,tip):
  x,y=q.T;F=base(x,y,self.W,self.H,4,4);r=q+self.shift[t];dist=r[:,0]-curve(c,r[:,1],self.H);B=hats(r[:,1],self.H,4);B=np.c_[B,B*np.clip(dist/(self.W*.35),-1,1)[:,None]];B*= (expit((r[:,1]-tip)/max(4,self.H*.035))*np.exp(-abs(dist)/max(20,self.W*.35)))[:,None]
  if self.kind=='continuous':
   f=np.c_[F,B*np.tanh(dist/max(4,self.W*.035))[:,None]];return f,f
  return np.c_[F,-B],np.c_[F,B]
 def trackmat(self,t,tr,c,tip):
  L,R=self.matrices(t,tr[:,2:4],c,tip);side=tr[:,0]>=curve(c,tr[:,1],self.H);return np.where(side[:,None],R,L)
 def interp(self,q):
  # Piecewise exact bilinear value and derivatives, constant edge extrapolation.
  x=np.clip(q[:,0],0,self.W-1.00001);y=np.clip(q[:,1],0,self.H-1.00001);i=x.astype(int);j=y.astype(int);dx=x-i;dy=y-j;A=self.a[j,i];B=self.a[j,i+1];C=self.a[j+1,i];D=self.a[j+1,i+1];v=(1-dy)*((1-dx)*A+dx*B)+dy*((1-dx)*C+dx*D);gx=((1-dy)*(B-A)+dy*(D-C))*((q[:,0]>=0)&(q[:,0]<self.W-1));gy=((1-dx)*(C-A)+dx*(D-B))*((q[:,1]>=0)&(q[:,1]<self.H-1));return v,gx,gy
 def render(self,t,p,q,c=None,tip=None,w=None,jac=False):
  c=self.c if c is None else c;tip=self.tip if tip is None else tip;w=self.w if w is None else w;L,R=self.matrices(t,q,c,tip);P=p[:48].reshape(2,24).T;dl=L@P;dr=R@P;ql=q+dl;qr=q+dr;vl,lx,ly=self.interp(ql);vr,rx,ry=self.interp(qr);g,b=p[-2:];N=len(q)
  JL=np.c_[lx[:,None]*L,ly[:,None]*L];JR=np.c_[rx[:,None]*R,ry[:,None]*R]
  if self.kind=='continuous':return (g*vl+b,dl,np.ones(N),np.c_[g*JL,vl,np.ones(N)]) if jac else (g*vl+b,dl,np.ones(N))
  width=w if self.kind=='gap' else np.zeros_like(w);knots=np.linspace(0,self.H-1,len(c));low=c-width/2;high=c+width/2
  def slope(v,y):
   idx=np.clip(np.searchsorted(knots,y)-1,0,len(v)-2);return np.diff(v)[idx]/np.diff(knots)[idx]*((y>0)&(y<self.H-1))
  al=(curve(low,ql[:,1],self.H)-ql[:,0])/1.1;ar=(qr[:,0]-curve(high,qr[:,1],self.H))/1.1;ml=expit(al);mr=expit(ar);dlm=np.c_[-L,slope(low,ql[:,1])[:,None]*L]/1.1;drm=np.c_[R,-slope(high,qr[:,1])[:,None]*R]/1.1
  if self.kind=='gap':
   Dml=(ml*(1-ml))[:,None]*dlm;Dmr=(mr*(1-mr))[:,None]*drm;h=(1-ml)*(1-mr);Dh=-(1-mr)[:,None]*Dml-(1-ml)[:,None]*Dmr;den=ml+mr+h;wl=ml/den;wr=mr/den;wg=h/den;I=g*(wl*vl+wr*vr)+b*(wl+wr)+self.bg[t]*wg;d=np.where((al>=ar)[:,None],dl,dr)
   J=((g*vl+b-I)[:,None]*Dml+(g*vr+b-I)[:,None]*Dmr+(self.bg[t]-I)[:,None]*Dh)/den[:,None]+g*(wl[:,None]*JL+wr[:,None]*JR)
  else:
   # Log-domain normalization prevents false dark gaps from numerical underflow.
   logl=-np.logaddexp(0.,-al);logr=-np.logaddexp(0.,-ar);wl=expit(logl-logr);wr=1-wl;wg=np.zeros(N);I=g*(wl*vl+wr*vr)+b;d=np.where((logl>=logr)[:,None],dl,dr);dwl=(wl*wr)[:,None]*((1-ml)[:,None]*dlm-(1-mr)[:,None]*drm);J=g*((vl-vr)[:,None]*dwl+wl[:,None]*JL+wr[:,None]*JR)
  if not jac:return I,d,wl+wr
  return I,d,wl+wr,np.c_[J,wl*vl+wr*vr,wl+wr]

 def predict(self,t,x,y):
  i,d,s=self.render(t,self.p[t],np.c_[x,y]);return i,d,s,1-s
 def displacement(self,t,x,y):return self.predict(t,x,y)[1]
 def regfit(self,t,tr,c,tip,weight=None):
  F=self.trackmat(t,tr,c,tip);d=tr[:,:2]-tr[:,2:4];w=np.ones(len(tr)) if weight is None else weight.copy();P=np.zeros((24,2));prior=w.copy();center=np.zeros((24,2));center[:16]=self.shift[t];pen=np.diag(np.r_[np.full(16,.18),np.full(8,.32)])
  for _ in range(4):
   P=np.linalg.solve(F.T@(w[:,None]*F)+.35*self.R.T@self.R+pen,F.T@(w[:,None]*d)+pen@center);e=np.linalg.norm(F@P-d,axis=1);w=prior*np.minimum(1,2/np.maximum(e,.01))
  return np.r_[P.T.ravel(),1.,0.]
 def trace_error(self,t,p,tr,c=None,tip=None):
  return self.trackmat(t,tr,self.c if c is None else c,self.tip if tip is None else tip)@p[:48].reshape(2,24).T-(tr[:,:2]-tr[:,2:4])
 def errors(self,t,p,q,c=None,tip=None,w=None):return self.render(t,p,q,c,tip,w)[0]-map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1)
 def fit_motion(self,t,tr,weight,mode='protected',init=None):
  p=self.regfit(t,tr,self.c,self.tip,weight) if init is None else init.copy();F=self.trackmat(t,tr,self.c,self.tip);d=tr[:,:2]-tr[:,2:4];q=self.train;obs=map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1);N=len(q);M=max(1,len(tr));scale=np.sqrt(weight/M);photo=1/np.sqrt(N);lam=.035 if mode=='unprotected' else .075
  Jtr=np.zeros((2*len(tr),50));Jtr[::2,:24]=F;Jtr[1::2,24:48]=F;Jtr*=np.repeat(lam*scale,2)[:,None];Jreg=np.zeros((48,50));Jreg[:,:48]=np.eye(48)*.004;Jrad=np.zeros((2,50));Jrad[:,-2:]=np.eye(2)*.02
  def huber(r,k):
   a=np.sqrt(1+(r/k)**2);fac=np.sqrt(2/(a+1));return r*fac,1/(np.maximum(fac,1e-12)*a)
  def fun(v,jac=False):
   r=self.render(t,v,q,jac=jac);e,pe=huber(r[0]-obs,.06);rr=(F@v[:48].reshape(2,24).T-d).ravel();trr,te=huber(rr,2.);trr*=np.repeat(lam*scale,2);return np.r_[e*photo,trr,.004*(v[:48]-p[:48]),.02*(v[-2:]-[1,0])] if not jac else np.r_[r[3]*(pe*photo)[:,None],Jtr*te[:,None],Jreg,Jrad]

  lim=max(100,self.W*.4);lo=np.r_[np.full(48,-lim),.6,-.3];hi=np.r_[np.full(48,lim),1.5,.3];p=np.clip(p,lo+1e-7,hi-1e-7);ans=least_squares(fun,p,jac=lambda v:fun(v,True),bounds=(lo,hi),max_nfev=10,ftol=1e-5,gtol=1e-5,xtol=1e-5,x_scale=np.r_[np.full(48,5.),.1,.05]);v=ans.x
  # Protected validation uses held-out selection blocks, not final score. Preserve trusted track residual by line search.
  trust=weight>=.65;old=np.sqrt(np.mean(np.sum(self.trace_error(t,p,tr)[trust]**2,1))) if trust.any() else 0.;best=p;frac=0.;baseval=np.mean(self.errors(t,p,self.val)**2)
  if mode=='unprotected':best=v;frac=1.
  else:
   for f in [1.,.5,.25,.125]:
    vv=p+f*(v-p);e=np.sqrt(np.mean(np.sum(self.trace_error(t,vv,tr)[trust]**2,1))) if trust.any() else 0.
    if e<=old+.15 and np.mean(self.errors(t,vv,self.val)**2)<baseval:best=vv;frac=f;break
  self.logs.append(dict(frame=t,status=int(ans.status),nfev=int(ans.nfev),fraction=frac,trace_before=float(old),trace_after=float(np.sqrt(np.mean(np.sum(self.trace_error(t,best,tr)[trust]**2,1))) if trust.any() else 0),val_before=float(baseval),val_after=float(np.mean(self.errors(t,best,self.val)**2))))
  return best
 def profile(self,tracks,weights):
  opts=[(self.c.copy(),self.tip,self.w.copy())];step=max(2,self.W*.035)
  for s in [-step,step,-2*step,2*step]:opts.append((np.clip(self.c+s,15,self.W-15),self.tip,self.w.copy()))
  for d in [-.15*self.H,.15*self.H]:opts.append((self.c.copy(),np.clip(self.tip+d,-.2*self.H,.95*self.H),self.w.copy()))
  # Refit motion under each candidate; score on separate selection blocks.
  vals=[];params=[]
  for c,tip,w in opts:
   ps=[self.regfit(t,tr,c,tip,weights[t]) for t,tr in enumerate(tracks)];val=np.mean([np.mean(self.errors(t,p,self.val,c,tip,w)**2)+.0005*np.average(np.minimum(np.sum(self.trace_error(t,p,tr,c,tip)**2,1),16),weights=weights[t]) if len(tr) else 1 for t,(p,tr) in enumerate(zip(ps,tracks))]);vals.append(val);params.append(ps)
  k=int(np.argmin(vals));self.c,self.tip,self.w=opts[k];self.p=params[k];ww=np.exp(-(np.array(vals)-min(vals))/.00025);ww/=ww.sum();return [(c,tip,w,float(v)) for (c,tip,w),v in zip(opts,ww)]
