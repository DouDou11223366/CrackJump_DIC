"""Numerical kernel for reference-coordinate discontinuous DIC."""

from replay import cv2, distance_transform_edt, held, np

def reverse(a,bs,block,shifts,selection_mask=None):
 H,W=a.shape;yy,xx=np.indices(a.shape);mask=held(xx,yy,block)&((xx//block)%2==0) if selection_mask is None else selection_mask;safe=distance_transform_edt(mask)>11;safe&=(xx>=14)&(xx<W-14)&(yy>=14)&(yy<H-14);out=[]
 for t,b in enumerate(bs):
  # Dense independent target texture points; keep sufficient coverage, no model-derived location.
  im=np.uint8(np.clip(b,0,1)*255);ref=np.uint8(np.clip(a,0,1)*255);p=cv2.goodFeaturesToTrack(im,160 if W<400 else 220,.005,8 if W<400 else 18,mask=np.uint8(safe)*255,blockSize=7)
  p=p.reshape(-1,2) if p is not None else np.zeros((0,2));rows=[]
  for x,y in p:
   cen=np.array([x,y])+shifts[t];rad=60 if W<400 else 140;r=10;x0=max(0,int(cen[0])-rad-r);x1=min(W,int(cen[0])+rad+r+1);y0=max(0,int(cen[1])-rad-r);y1=min(H,int(cen[1])+rad+r+1)
   if x1-x0<2*r+3 or y1-y0<2*r+3:continue
   patch=cv2.getRectSubPix(im,(2*r+1,2*r+1),(float(x),float(y)))
   if patch.std()<6:continue
   cc=cv2.matchTemplate(ref[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED);_,score,_,(ix,iy)=cv2.minMaxLoc(cc);tmp=cc.copy();tmp[max(0,iy-3):iy+4,max(0,ix-3):ix+4]=-2;second=float(tmp.max());margin=score-second
   if score<.68 or margin<.045:continue
   offs=[]
   for u,v in [(cc[iy,ix-1] if ix>0 else score,cc[iy,ix+1] if ix+1<cc.shape[1] else score),(cc[iy-1,ix] if iy>0 else score,cc[iy+1,ix] if iy+1<cc.shape[0] else score)]:
    den=u+v-2*score;offs.append(float(np.clip(.5*(u-v)/den,-.5,.5)) if den<-.001 else 0.)
   rx=x0+r+ix+offs[0];ry=y0+r+iy+offs[1]
   # Different patch support: smaller centred template must agree at recovered reference position.
   r2=6;s=cv2.getRectSubPix(im,(13,13),(float(x),float(y))).astype(float);v=cv2.getRectSubPix(ref,(13,13),(float(rx),float(ry))).astype(float);s-=s.mean();v-=v.mean();co=np.sum(s*v)/max(np.linalg.norm(s)*np.linalg.norm(v),1e-9)
   if co<.60:continue
   rows.append([rx,ry,x,y,score,margin,co])
  out.append(np.asarray(rows).reshape(-1,7))
 return out
