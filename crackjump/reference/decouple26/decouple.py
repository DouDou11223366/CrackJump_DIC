"""Numerical kernel for reference-coordinate discontinuous DIC."""

from bias_solver import BETA, Bias, base, curve, cv2, distance_transform_edt, global_search, hats, held, np, setup, states, weight

class Decoupled(Bias):
 def __init__(self,*a,style='dec',support=None,scale=.30,transition=.035,**kw):
  super().__init__(*a,**kw);self.style=style;self.support=np.asarray(self.c if support is None else support).copy();self.scale=scale;self.transition=transition
  if self.kind=='q48':
   I=np.eye(24);g=I.reshape(4,6,24);self.R=np.r_[np.diff(g,n=2,axis=0).reshape(-1,24),np.diff(g,n=2,axis=1).reshape(-1,24),.12*I]
 def matrices(self,t,q,c,tip):
  if self.style=='old' or self.kind=='q48':return super().matrices(t,q,c,tip)
  x,y=q.T;r=q+self.shift[t];F=base(x,y,self.W,self.H,4,4);d=r[:,0]-curve(c,r[:,1],self.H);s=r[:,0]-curve(self.support,r[:,1],self.H);A=np.exp(-.5*(s/(self.W*self.scale))**2);B=hats(r[:,1],self.H,4)*A[:,None];act=np.clip((r[:,1]-tip)/max(4,self.H*.06),0,1);C=B*np.clip(s/(self.W*self.scale),-2,2)[:,None];D=B*act[:,None]
  if self.style=='env':
   # Same 8 enriched scalar bases as legacy; support center/scale independent.
   E=np.c_[D,D*np.clip(s/(self.W*self.scale),-2,2)[:,None]]
   if self.kind=='continuous':
    f=np.c_[F,E*np.tanh(d/max(1,self.W*self.transition))[:,None]];return f,f
   return np.c_[F,-E],np.c_[F,E]
  if self.kind=='continuous':
   f=np.c_[F,C,D*np.tanh(d/max(1,self.W*self.transition))[:,None]];return f,f
  return np.c_[F,C,-D],np.c_[F,C,D]

def make(a,bs,tr,c,w,tip,kind,block,style='dec',support=None,scale=.30):
 m=Decoupled(a,bs,tr,c,w,tip,kind,block,style=style,support=support,scale=scale);m.eval_c=np.asarray(c).copy();return m
