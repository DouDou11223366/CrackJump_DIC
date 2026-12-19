"""Numerical kernel for reference-coordinate discontinuous DIC."""

from replay import BETA, D, base, curve, global_search, np, setup, states, weight
from reverse_checks import reverse
from scipy.ndimage import distance_transform_edt
import importlib

oldmake=D.make

def colors(x,y,b):return ((np.asarray(x).astype(int)//b+2*(np.asarray(y).astype(int)//b))%5)

def held2(x,y,b):return colors(x,y,b)<2

def balanced_make(a,bs,tr,c,w,tip,kind,block,style='dec',support=None,scale=.30):
 m=oldmake(a,bs,tr,c,w,tip,kind,block,style,support,scale);H,W=a.shape;yy,xx=np.indices(a.shape);col=colors(xx,yy,block);inside=(xx>22)&(xx<W-22)&(yy>22)&(yy<H-22);rng=np.random.default_rng(23)
 def sample(mask,n):
  q=np.argwhere(mask);return q[rng.choice(len(q),min(n,len(q)),False)][:,::-1].astype(float)
 m.train=sample((distance_transform_edt(col>=2)>12)&inside,750);m.val=sample((distance_transform_edt(col==0)>11)&inside,450);m.test=sample((distance_transform_edt(col==1)>11)&inside,2000)
 if min(len(m.train),len(m.val),len(m.test))<20:raise RuntimeError('insufficient spatial blocks')
 return m

def augment_tracks(G,z,extra):
 raw=states(G,z);ws=weight(G,z,BETA);out=[];ww=[]
 for tr,w,rev in zip(raw,ws,extra):
  v=rev[:,:4];keep=np.ones(len(tr),bool)
  if len(v) and len(tr):
   from scipy.spatial.distance import cdist
   keep=(cdist(tr[:,:2],v[:,:2]).min(1)>4)&(cdist(tr[:,2:4],v[:,2:4]).min(1)>4)
  out.append(np.r_[tr[keep],v]);ww.append(np.r_[w[keep],np.full(len(v),.85)])
 return out,ww
