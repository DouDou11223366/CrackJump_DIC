"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from joint_motion import Curve, Family, Intervals, JointFamily
from forward_dic import grid

class SidedFamily(JointFamily):
    """Independent intercept and first transverse derivative on each lip.

    Corrections are attached to each reference material edge. A compact C1
    connection vanishes with zero derivative at the outer transverse support.
    The smooth alternatives keep exactly the same coefficients and replace
    only the side gate. Geometry is common across the loading sequence.
    """
    def __init__(self,shape,curve,intervals,width=0.,radius=None,parameters=None):
        super().__init__(shape,curve,intervals,width,background=7.6)
        self.radius=float(radius if radius is not None else (25. if not self.q4 else max(23.,.042*shape[1])))
        self.nodes=6 if not self.q4 else 8
        self.extra=self.nodes
        self.size=self.base+4*self.nodes
        self.parameters=np.zeros((self.size,2)) if parameters is None else np.asarray(parameters).copy()
        if self.parameters.shape!=(self.size,2):
            raise ValueError('Incorrect coefficient size for the side jets')
        self.penalty=np.zeros((self.size,self.size))
        self.penalty[:self.base,:self.base]=self.background_model.penalty
        second=np.diff(np.eye(self.nodes),n=2,axis=0)
        for i in range(4):
            q=slice(self.base+i*self.nodes,self.base+(i+1)*self.nodes)
            strength=(.000065,.00015)[i%2]
            self.penalty[q,q]=strength*np.eye(self.nodes)+(.00065 if i%2==0 else .0010)*second.T@second

    def basis(self,xy,side=None,derivative=False):
        y=xy[:,1]
        c,dc,gap,dg=self.geometry.sample(y)
        phi=xy[:,0]-c
        b=self.background_model.basis(xy,None,derivative)
        out=[b[0] if derivative else b]
        grad=[b[1]] if derivative else []
        s,ds=self.ordinates(y)
        a,da=self.interval.at(y)
        for sign in (-1,1):
            # The horizontal coordinate from the material edge is scaled by
            # the fixed support radius. Projection to physical normal/tangent
            # is applied when reporting the conditional contrast.
            d=sign*phi-.5*gap
            z=d/self.radius
            w=np.minimum(1.,np.abs(z))
            envelope=1-3*w*w+2*w*w*w
            ep=6*w*(w-1)*np.sign(z)/self.radius
            if self.width==0.:
                ss=np.where(phi>=0.,1,-1) if side is None else np.broadcast_to(side,len(phi))
                h=(ss==sign).astype(float)
                hp=np.zeros(len(phi))
            else:
                p=np.tanh(phi/self.continuous_width)
                h=.5*(1.+sign*p)
                hp=.5*sign*(1-p*p)/self.continuous_width
            for coeff,cp in ((envelope,ep),(envelope*z,ep*z+envelope/self.radius)):
                response=h*coeff
                out.append(s*(a*response)[:,None])
                if derivative:
                    dx=hp*coeff+h*cp*sign
                    dy=-dc*dx-.5*dg*h*cp
                    xx=s*(a*dx)[:,None]
                    yy=s*(a*dy+da*response)[:,None]+ds*(a*response)[:,None]
                    grad.append(np.stack((xx,yy),axis=-1))
        values=np.column_stack(out)
        return (values,np.concatenate(grad,axis=1)) if derivative else values

    def check_points(self):
        h,w=self.shape
        y=np.unique(np.clip(np.r_[np.linspace(1,h-2,31),self.interval.y,
                  np.asarray(self.interval.y)-.4*self.interval.taper,
                  np.asarray(self.interval.y)+.4*self.interval.taper],0,h-1))
        l,r=self.geometry.edges(y)
        sample=np.array([.015,.12,.6,1.5,3.5,7.5,14.,self.radius*.84])
        a=np.c_[np.r_[l[:,0,None]-sample,r[:,0,None]+sample].ravel(),
                np.broadcast_to(np.tile(y,2)[:,None],(2*len(y),len(sample))).ravel()]
        if self.width>0 and self.continuous_width<.6:
            c=self.geometry.sample(y)[0]
            dw=self.continuous_width*np.array([-4.,-1.5,-.5,0.,.5,1.5,4.])
            a=np.r_[a,np.c_[(c[:,None]+dw).ravel(),np.repeat(y,len(dw))]]
        return np.r_[a,grid(self.shape,max(8,min(self.shape)//14),6)]

    def legality(self):
        G=self.basis(self.check_points(),None,True)[1]
        return float(np.linalg.det(np.eye(2)+np.einsum('nki,kj->nji',G,self.parameters)).min())

    def describe(self):
        d=super().describe()
        d.update(radius=self.radius,representation='independent_sided_intercept_and_gradient',det_min=self.legality())
        return d
