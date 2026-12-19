"""Numerical kernel for reference-coordinate discontinuous DIC."""

import cv2, numpy as np
from scipy.ndimage import gaussian_filter

def held(x,y,block):return ((x.astype(int)//block+2*(y.astype(int)//block))%5==0)

def discover(im,K,block=128,step=4):
    # image-only dark ridge path; no manual line or target annotation. Broad ROI chosen by investigator.
    H,W=im.shape; s=max(1,step);small=cv2.resize(im,(W//s,H//s),interpolation=cv2.INTER_AREA)
    dark=gaussian_filter(small,8)-gaussian_filter(small,.6)
    yy,xx=np.indices(small.shape);valid=~held(xx*s,yy*s,block)
    # missing evaluation blocks contribute no unary data; fill by dynamic path continuity
    cost=-np.clip(dark,0,.50)*valid;cost[:,:max(2,20//s)]=.2;cost[:,-max(2,20//s):]=.2
    h,w=small.shape; prev=cost[0].copy();back=np.zeros((h,w),np.int16)
    shifts=np.arange(-4,5)
    for i in range(1,h):
        scores=np.array([np.roll(prev,d)+.002*abs(d) for d in shifts]);
        for j,d in enumerate(shifts):
            if d>0:scores[j,:d]=1e6
            elif d<0:scores[j,d:]=1e6
        k=np.argmin(scores,axis=0);back[i]=shifts[k];prev=cost[i]+scores[k,np.arange(w)]
    path=np.zeros(h);j=int(np.argmin(prev))
    for i in range(h-1,-1,-1):path[i]=j;j-=int(back[i,j])
    ky=np.linspace(0,H-1,K);c=np.array([np.median(path[np.abs(np.arange(h)*s-y)<max(12,H/K/3)])*s for y in ky]);
    # estimate horizontal visible opening using dark support near path; this is initialization not GT
    widths=[]
    for y,xc in zip(ky,c):
        vals=[]
        for row in range(max(0,int(y)-16),min(H,int(y)+17),4):
            lo=max(0,int(xc)-40);hi=min(W,int(xc)+41);line=im[row,lo:hi];
            if len(line)<5:continue
            med=np.median(line);idx=np.where(line<med-.10)[0];vals.append(len(idx))
        widths.append(np.clip(np.median(vals) if vals else 0,0,40))
    return c,np.array(widths),path*s

def curve(c,y,H):return np.interp(y,np.linspace(0,H-1,len(c)),c)
