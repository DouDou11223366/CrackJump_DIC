"""Numerical kernel for reference-coordinate discontinuous DIC."""

import cv2, numpy as np, time
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist

R=10

def basis(q,H,W,c=None):
 q=np.asarray(q).reshape(-1,2);x,y=q.T
 def hats(x,n,L):return np.maximum(0,1-abs(x[:,None]/(L-1)*(n-1)-np.arange(n)))
 F=(hats(y,4,H)[:,:,None]*hats(x,6,W)[:,None,:]).reshape(-1,24)
 return F

def masks(shape,block,real=False):
 y,x=np.indices(shape);col=(x//block+2*(y//block))%5
 train=col!=0 if real else col>=2;val=col==0 if not real else (col==0)&((x//block)%2==0)
 test=col==1 if not real else (col==0)&((x//block)%2==1)
 inside=(x>=R+2)&(x<shape[1]-R-2)&(y>=R+2)&(y<shape[0]-R-2)
 return train,val,test,inside

def pool(im,safe,grid=False):
 H,W=im.shape;N=800 if W<400 else 1600
 if grid:
  y,x=np.mgrid[14:H-14:9 if W<400 else 24,14:W-14:9 if W<400 else 24];q=np.c_[x.ravel(),y.ravel()];q=q[safe[q[:,1],q[:,0]]]
 else:
  p=cv2.goodFeaturesToTrack(im,N,.001,4 if W<400 else 12,mask=np.uint8(safe)*255,blockSize=5);q=p.reshape(-1,2) if p is not None else np.empty((0,2));q=np.round(q).astype(int)
 if not len(q):return np.empty((0,2)),np.empty(0)
 ev=cv2.cornerMinEigenVal(im,5);quality=ev[q[:,1],q[:,0]];quality=np.clip(quality/(np.percentile(quality,75)+1e-9),.1,2.)
 return q.astype(float),quality

def ncc_peaks(src,dst,q,cen,allowed,rad,k=3):
 H,W=dst.shape;x,y=q;cx,cy=cen;x0=max(0,int(cx)-rad-R);x1=min(W,int(cx)+rad+R+1);y0=max(0,int(cy)-rad-R);y1=min(H,int(cy)+rad+R+1)
 if x1-x0<2*R+3 or y1-y0<2*R+3:return []
 patch=cv2.getRectSubPix(src,(2*R+1,2*R+1),(float(x),float(y)))
 if patch.std()<6:return []
 cc=cv2.matchTemplate(dst[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED);valid=allowed[y0+R:y1-R,x0+R:x1-R];cc=np.where(valid,cc,-2.);a=cc.copy();out=[]
 for j in range(k):
  iy,ix=np.unravel_index(a.argmax(),a.shape);score=float(a[iy,ix]);
  if score<.45:break
  off=[]
  for u,v in [(cc[iy,ix-1] if ix>0 else -2,cc[iy,ix+1] if ix+1<cc.shape[1] else -2),(cc[iy-1,ix] if iy>0 else -2,cc[iy+1,ix] if iy+1<cc.shape[0] else -2)]:
   den=u+v-2*score;off.append(float(np.clip(.5*(u-v)/den,-.5,.5)) if den<-.001 and min(u,v)>.0 else 0.)
  out.append([x0+R+ix+off[0],y0+R+iy+off[1],score]);a[max(0,iy-3):iy+4,max(0,ix-3):ix+4]=-2
 return out

def smallcorr(a,b,X,p):
 x=cv2.getRectSubPix(a,(13,13),tuple(map(float,X))).astype(float);y=cv2.getRectSubPix(b,(13,13),tuple(map(float,p))).astype(float);x-=x.mean();y-=y.mean();return float(np.sum(x*y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-9))

def match(a,b,q,dir,shift,refok,tgtok,rad):
 # Same patch size, search radius, acceptance rules both directions.
 if dir=='F':peaks=ncc_peaks(a,b,q,q-shift,tgtok,rad)
 else:peaks=ncc_peaks(b,a,q,q+shift,refok,rad)
 rows=[]
 for x,y,v in peaks:
  X,p=(q,np.array([x,y])) if dir=='F' else (np.array([x,y]),q)
  rows.append([*X,*p,v])
 if not rows:return None,rows,0
 X,p=np.array(rows[0][:2]),np.array(rows[0][2:4]);s=rows[0][4];margin=s-(rows[1][4] if len(rows)>1 else .45);co=smallcorr(a,b,X,p)
 if s<.68 or margin<.045 or co<.60:return None,rows,0
 # Reciprocal search uses the same legality and radius, also on a fractional query patch.
 rec=ncc_peaks(b,a,p,p+shift,refok,rad,2) if dir=='F' else ncc_peaks(a,b,X,X-shift,tgtok,rad,2)
 cyc=float(np.linalg.norm(np.array(rec[0][:2])-(X if dir=='F' else p))) if rec else 1e3
 if cyc>2.0:return None,rows,1
 quality=float(np.clip(.3+.45*s+.8*margin-.07*cyc,.2,1.))
 return np.array([*X,*p,s,margin,co,cyc,quality,0 if dir=='F' else 1]),rows,1

def merge(old,new,mode='quality'):
 """All rows 10 cols. Exact duplicates: both endpoints near; conflicts: one endpoint near.
 Keep nearby distinct material pairs. Old mode never overwrites, replacement matches legacy 4px rule.
 """
 arr=[r.copy() for r in old];logs=dict(duplicate=0,conflict=0,removed=0,added=0)
 for r in new:
  if not arr:arr.append(r.copy());logs['added']+=1;continue
  a=np.array(arr);dX=np.linalg.norm(a[:,:2]-r[:2],axis=1);dp=np.linalg.norm(a[:,2:4]-r[2:4],axis=1);dup=(dX<1.5)&(dp<1.5);conf=((dX<1.5)|(dp<1.5))&~dup
  if mode=='replace':bad=(dX<4)|(dp<4);logs['removed']+=int(bad.sum());arr=[v for v,k in zip(arr,bad) if not k];arr.append(r.copy());logs['added']+=1;continue
  if dup.any():logs['duplicate']+=1;ix=np.where(dup)[0];j=ix[np.argmax(a[ix,8])];
  elif conf.any():logs['conflict']+=1;ix=np.where(conf)[0];j=ix[np.argmax(a[ix,8])]
  else:arr.append(r.copy());logs['added']+=1;continue
  if mode=='quality' and r[8]>a[j,8]+.04:
   arr[j]=r.copy();logs['removed']+=1
 return np.asarray(arr).reshape(-1,10),logs

def encode_old(v,w):
 return np.c_[v,np.full((len(v),4),np.nan),w,np.full(len(v),2)]

def measure(a,b,shift,train,inside,mode,budget,seed=0,old=None,grid=False,c=None):
 H,W=a.shape;safe=inside&(cv2.erode(np.uint8(train),np.ones((2*R+5,2*R+5),np.uint8))>0);refok=inside;rad=60 if W<400 else 140
 a=np.uint8(np.clip(a,0,1)*255);b=np.uint8(np.clip(b,0,1)*255)
 if old is None:old=np.empty((0,10))
 pf,qf=pool(a,safe if mode=='restricted' else refok,grid);pb,qb=pool(b,safe,grid);rng=np.random.default_rng(seed);start=time.perf_counter();rows=[];attempts=[];pk=[];recip=0
 # task metric on common legal image region; weak support ridged in actual field metric.
 yy,xx=np.mgrid[14:H-14:8 if W<400 else 32,14:W-14:8 if W<400 else 32];q=np.c_[xx.ravel(),yy.ravel()];B=basis(q,H,W);M0=B.T@B/len(B);M=M0.copy();
 if mode=='info_near' and c is not None:
  X=q+shift;near=np.abs(X[:,0]-np.interp(X[:,1],np.linspace(0,H-1,len(c)),c))<30
  if near.any():M=.5*M0+.5*(B[near].T@B[near]/near.sum())
 Hess=.5*M0+1e-7*np.eye(24);dist_safe=distance_transform_edt(~safe)
 if len(old):F=basis(old[:,2:4],H,W);Hess+=F.T@(old[:,8,None]*F)
 usedF=np.zeros(len(pf),bool);usedB=np.zeros(len(pb),bool);points=[]
 for j in range(budget):
  direction='F' if mode in ('F','restricted') else 'B' if mode in ('B','grid','info_B') else ('F' if j%2==0 else 'B')
  P,Q,used=(pf,qf,usedF) if direction=='F' else (pb,qb,usedB)
  avail=np.where(~used)[0]
  if not len(avail):continue
  pp=P[avail];target=pp-shift if direction=='F' else pp;D=basis(target,H,W);valid=(target[:,0]>=0)&(target[:,0]<W)&(target[:,1]>=0)&(target[:,1]<H)
  if mode.startswith('info'):
   V=np.linalg.inv(Hess);Z=D@V;value=np.einsum('ij,jk,ik->i',Z,M,Z)/(1+np.einsum('ij,ij->i',Z,D));score=value*np.sqrt(Q[avail])*np.where(valid,1,.1)
  elif mode=='texture':score=Q[avail]
  elif mode=='random':score=rng.random(len(avail))
  else:
   # Spatial coverage: start from uniform dispersed queries, using accepted and attempted locations.
   ds=np.min(cdist(target,np.array(points)),1) if points else np.full(len(target),max(W,H));score=ds*np.sqrt(Q[avail])*np.where(valid,1,.1)
   if mode=='grid':score=ds*np.where(valid,1,.1)
  # Soft visibility priority for forward queries, no reference block restriction except restricted control.
  if direction=='F':
   ix=np.clip(np.rint(target[:,0]).astype(int),0,W-1);iy=np.clip(np.rint(target[:,1]).astype(int),0,H-1);score*=.025+.975*np.exp(-dist_safe[iy,ix]/6)
  ii=avail[np.argmax(score)];used[ii]=True;pos=P[ii];points.append(pos-shift if direction=='F' else pos);r,peaks,nrec=match(a,b,pos,direction,shift,refok,safe,rad);recip+=nrec;attempts.append([*pos,0 if direction=='F' else 1,int(r is not None)]);pk.extend([[len(attempts)-1,*k] for k in peaks]);
  if r is not None:
   duplicate=any(np.linalg.norm(x[:2]-r[:2])<1.5 and np.linalg.norm(x[2:4]-r[2:4])<1.5 for x in rows)
   rows.append(r);v=basis(r[None,2:4],H,W)[0]
   if not duplicate:Hess+=r[8]*np.outer(v,v)
 return np.asarray(rows).reshape(-1,10),dict(attempts=np.asarray(attempts).reshape(-1,4),peaks=np.asarray(pk).reshape(-1,6),reciprocal=recip,wall=time.perf_counter()-start,trace_risk=float(np.trace(M@np.linalg.inv(Hess))))
