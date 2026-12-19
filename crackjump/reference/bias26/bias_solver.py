"""Numerical kernel for reference-coordinate discontinuous DIC."""

from run_subspace import Adaptive, BETA, base, curve, cv2, discover, distance_transform_edt, hats, held, np, setup, states, weight
from scipy.ndimage import map_coordinates

class Bias(Adaptive):
 def regfit(self,t,tr,c,tip,weight=None):
  if self.kind!='q48':return super().regfit(t,tr,c,tip,weight)
  F=self.trackmat(t,tr,c,tip);d=tr[:,:2]-tr[:,2:4];w=np.ones(len(tr)) if weight is None else weight.copy();prior=w.copy();center=np.tile(self.shift[t],(24,1));pen=.18*np.eye(24);R=self.R
  for _ in range(4):
   P=np.linalg.solve(F.T@(w[:,None]*F)+.35*R.T@R+pen,F.T@(w[:,None]*d)+pen@center);w=prior*np.minimum(1,2/np.maximum(np.linalg.norm(F@P-d,axis=1),.01))
  return np.r_[P.T.ravel(),1.,0.]
 def nuisance(self,q,pred):
  x=q[:,0]/self.W-.5;y=q[:,1]/self.H-.5
  return np.c_[x,y,x*pred,y*pred,x*x-1/12,y*y-1/12]
 def block_ids(self,q):return (np.minimum(3,(4*q[:,0]/self.W).astype(int))+4*np.minimum(3,(4*q[:,1]/self.H).astype(int)))
 def fit_bias(self,t,tr,weight,p0,steps=10,mode='bias'):
  p=p0.copy();q=self.train;obs=map_coordinates(self.bs[t],[q[:,1],q[:,0]],order=1);T=self.design(t,tr);target=(tr[:,:2]-tr[:,2:4]).ravel();S=self.white(self.metric(t));d=S.shape[1];bid=self.block_ids(q);tbid=self.block_ids(tr[:,2:4]);rad=np.eye(2)*.0004;old=p.copy();accepted=0;history=[];status='budget'
  def calc(v,ids=q,profile=None):
   pred=self.render(t,v,ids)[0];y=map_coordinates(self.bs[t],[ids[:,1],ids[:,0]],order=1);D=self.nuisance(ids,pred)
   if profile is None:profile=np.linalg.solve(D.T@D+4*np.eye(6),D.T@(y-pred)) if mode=='bias' else np.zeros(6)
   return pred+D@profile-y,profile
  def val(v):
   _,b=calc(v);r,_=calc(v,self.val,b);return float(np.mean(r*r)),b
  baseval=val(p)[0]
  for it in range(steps):
   pred,_,_,J=self.render(t,p,q,jac=True);r,b=calc(p);A=np.c_[J[:,:48]@S,J[:,-2:]];D=self.nuisance(q,pred);rw=1/np.sqrt(1+(r/.06)**2)/len(q);e=T@p[:48]-target;tw=np.repeat(weight,2)*np.minimum(1,2/np.maximum(abs(e),1e-8))/max(len(tr),1)
   # Spatial-block residual scale: bounded influence, not proof of correctness.
   scores=np.array([np.sqrt(np.mean(r[bid==k]**2)) if (bid==k).any() else np.nan for k in range(16)]);med=np.nanmedian(scores);bw=np.clip((1.5*med/np.maximum(scores,1e-5))**2,.12,1);bw=np.nan_to_num(bw,nan=1.);rw*=bw[bid] if mode=='bias' else 1.
   # Eliminate six smooth radiometric nuisance directions with ridge.
   if mode=='bias':
    Dw=D*np.sqrt(rw[:,None]);Aw=A*np.sqrt(rw[:,None]);rr=r*np.sqrt(rw);K=Dw.T@Dw+4/len(q)*np.eye(6);Aeff=Aw-Dw@np.linalg.solve(K,Dw.T@Aw);reff=rr-Dw@np.linalg.solve(K,Dw.T@rr)
   else:Aeff=A*np.sqrt(rw[:,None]);reff=r*np.sqrt(rw)
   B=np.c_[T@S,np.zeros((len(T),2))];lam=.04**2
   # Trace conflict is allowed to move the centre; no fixed initial spectral penalty.
   H=Aeff.T@Aeff+lam*B.T@(tw[:,None]*B)+np.diag(np.r_[np.full(d,2e-5),.0004,.0004]);g=Aeff.T@reff+lam*B.T@(tw*e)+np.r_[np.zeros(d),rad@(p[-2:]-[1,0])]
   step=-np.linalg.solve(H,g);step*=min(1,2/max(np.linalg.norm(step[:d]),1e-9));
   def obj(v):
    rr,_=calc(v);ee=T@v[:48]-target;return np.sum(rw*rr**2)+lam*np.sum(tw*ee**2)+.0004*np.sum((v[-2:]-[1,0])**2)
   before=obj(p);ok=False
   for f in (1,.5,.25,.125):
    v=p+f*np.r_[S@step[:d],step[-2:]];v[-2:]=np.clip(v[-2:],[.6,-.3],[1.5,.3]);
    if obj(v)<before-1e-12:p=v;ok=True;accepted+=1;break
   # leave-block gradient disagreement in common displacement coordinates: diagnostic only
   gg=np.array([Aeff[bid==k,:d].T@reff[bid==k] for k in range(16) if (bid==k).any()]);coh=float(np.linalg.norm(gg.sum(0))/max(np.linalg.norm(gg,axis=1).sum(),1e-12));history.append(dict(block_coherence=coh,block_weight_min=float(bw.min()),nuisance=b.tolist()))
   if not ok:status='no_descent';break
   if np.linalg.norm(f*step)<1e-4:status='small_step';break
  finalval,b=val(p);chosen=p if finalval<baseval else p0.copy();self.logs.append(dict(frame=t,mode=mode,termination=status,steps=accepted,selection_before=baseval,selection_after=finalval,accepted=bool(finalval<baseval),history=history));return chosen
 def refine(self,t,tr,weight,p0,mode='spectral',steps=5):return self.fit_bias(t,tr,weight,p0,steps=steps)

def global_search(m,tr,weights):
 # Global image/trace proposals. Local trace jump score from robust left/right
 # means relative to smooth local regression; DP links a set of five y knots.
 H,W=m.H,m.W;ys=np.linspace(0,H-1,5);xs=np.linspace(.18*W,.82*W,25);ev=np.zeros((5,len(xs)))
 for k,y in enumerate(ys):
  for j,x in enumerate(xs):
   vals=[]
   for tt in tr:
    q=tt[:,:2];u=q-tt[:,2:4];dx=q[:,0]-x;dy=q[:,1]-y;sel=(abs(dx)<.13*W)&(abs(dy)<.23*H);l=sel&(dx<0);r=sel&(dx>=0)
    if l.sum()<3 or r.sum()<3:continue
    # Compare a local affine fit with additional side contrast on same samples.
    D=np.c_[np.ones(sel.sum()),dx[sel]/W,dy[sel]/H];v=u[sel];D2=np.c_[D,np.sign(dx[sel])];e1=np.minimum(np.linalg.norm(v-D@np.linalg.lstsq(D,v,rcond=1e-6)[0],axis=1),8);e2=np.minimum(np.linalg.norm(v-D2@np.linalg.lstsq(D2,v,rcond=1e-6)[0],axis=1),8);vals.append(float(np.mean(e1-e2)))
   ev[k,j]=np.mean(vals) if vals else 0.
 opts=[(m.c.copy(),m.tip,m.w.copy(),'local_initial')]
 for penalty in (.03,.10,.30):
  dp=ev[0].copy();back=[]
  for row in ev[1:]:
   a=dp[:,None]-penalty*abs(np.arange(len(xs))[:,None]-np.arange(len(xs))[None,:]);back.append(a.argmax(0));dp=row+a.max(0)
  for end in np.argsort(dp)[-3:]:
   path=[end]
   for prev in back[::-1]:path.append(prev[path[-1]])
   c=xs[path[::-1]]
   for tip in (-.25*H,.25*H,.5*H):opts.append((c,tip,np.zeros(5),'trace_dp'))
 for x in xs[::3]:
  for slope in (-.22,0,.22):
   c=np.clip(x+slope*(ys-H/2),15,W-15);opts.append((c,-.25*H,np.zeros(5),'grid'))
 for im,shift in [(m.a,np.zeros(2)),(m.bs[-1],m.shift[-1])]:
  c,w,_=discover(im,5,m.block,step=max(2,W//240));c=curve(c,ys-shift[1],H)+shift[0];opts.append((np.clip(c,15,W-15),-.25*H,w,'dark'))
 # Same heldout image criterion across all candidates, plus robust trace term.
 vals=[];old=(m.c.copy(),m.tip,m.w.copy());ps=[]
 for c,tip,w,src in opts:
  m.c=c;m.tip=tip;m.w=w;p=[m.regfit(t,v,c,tip,weights[t]) for t,v in enumerate(tr)];v=np.mean([np.mean(m.errors(t,pp,m.val)**2)+.0005*np.average(np.minimum(np.sum(m.trace_error(t,pp,tr[t])**2,1),16),weights=weights[t]) if len(tr[t]) else np.mean(m.errors(t,pp,m.val)**2) for t,pp in enumerate(p)]);vals.append(float(v));ps.append(p)
 idx=int(np.argmin(vals));m.c,m.tip,m.w,_=opts[idx];m.p=ps[idx];return dict(candidates=[dict(c=c.tolist(),tip=float(t),w=w.tolist(),source=s,score=v) for (c,t,w,s),v in zip(opts,vals)],selected=idx,initial=old[0].tolist())
