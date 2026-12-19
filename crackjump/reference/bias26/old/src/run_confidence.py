"""Numerical kernel for reference-coordinate discontinuous DIC."""

from confidence import K, Peaks, base, curve, cv2, discover, distance_transform_edt, hats, held, np
from run_identity import initialize
from scipy.special import expit

def states(G,z):
 return [np.c_[G.p[k<K],G.cand[t][np.where(k<K)[0],k[k<K]]] for t,k in enumerate(z)]

def getfeat(G,t):
 d=G.unary[t];sort=np.sort(d,axis=1);margin=np.maximum(sort[:,1]-sort[:,0],0);return np.stack([np.ones_like(d),np.clip(1-d,-1,1),np.broadcast_to(np.minimum(margin,.5)[:,None],d.shape),np.clip(G.curvature[t],0,1),np.minimum(d-sort[:,0,None],1.)],axis=-1)

def setup(a,bs,block,n=170):
 G=Peaks(a,bs,block,n);z=G.infer(space=True,temporal=True);tr=G.tracks(z);c,w,tip=initialize(a,bs,tr,block);z=G.infer(c=c,tip=tip);return G,z,c,w,tip

def weight(G,z,beta):
 return [np.clip(expit(getfeat(G,t)[np.where(k<K)[0],k[k<K]]@beta),.1,1.) for t,k in enumerate(z)]
