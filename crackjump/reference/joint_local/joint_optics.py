"""Numerical kernel for reference-coordinate discontinuous DIC."""

import numpy as np
from model import OpticalIntegral
from forward_dic import Photometry
from aperture_curved import aperture_weight, contours, legendre_quadrature

class JointOptics:
    def __init__(self,xy,texture,near,sigma=(.69,.81),order=3,partition=True,keep_all_nodes=False):
        self.xy=np.asarray(xy)
        self.texture=texture
        self.sigma=sigma
        self.order=order
        self.keep_all_nodes=keep_all_nodes
        self.near=np.asarray(near,dtype=bool)&partition
        self.bulk=OpticalIntegral(self.xy[~self.near],texture,sigma,nodes=3)
        self.calls=0
        self.derivative_calls=0
        self.pixel_queries=0
        self.subpixel_queries=0

    def design(self,model,derivative=False):
        self.calls+=1
        self.derivative_calls+=int(derivative)
        self.pixel_queries+=len(self.xy)
        self.subpixel_queries+=len(self.bulk.points)
        design=np.zeros((len(self.xy),3))
        status=np.zeros_like(design)
        gs=np.zeros((len(self.xy),model.size,2)) if derivative else None
        gg=np.zeros_like(gs) if derivative else None
        if (~self.near).any():
            result=self.bulk.design(model,derivative)
            design[~self.near],status[~self.near]=result[0],result[-1]
            if derivative:
                gs[~self.near],gg[~self.near]=result[1]
        if not self.near.any():
            return (design,(gs,gg),status) if derivative else (design,status)
        branches=contours(model,.52)
        radius=3.8*np.asarray(self.sigma)+.5
        z,dz=legendre_quadrature(np.linspace(-radius[0],radius[0],4),self.order)
        z,dz=z.ravel(),dz.ravel()
        dz*=aperture_weight(z,self.sigma[0])
        xbase=np.linspace(-radius[1],radius[1],5)
        near=np.flatnonzero(self.near)
        for begin in range(0,len(near),9):
            ids=near[begin:begin+9]
            p=self.xy[ids]
            yy=p[:,1,None]+z
            cx=p[:,0,None]
            cuts=[np.broadcast_to(xbase,(*yy.shape,len(xbase)))]
            cuts += [np.clip(np.interp(yy,v,u)-cx,-radius[1],radius[1])[...,None] for v,u in branches]
            if self.keep_all_nodes:
                slots=(6 if model.width==0 or model.geometry.gap>0 else 0)+(7 if model.continuous_width else 0)
                cuts += [np.full((*yy.shape,1),-radius[1]) for _ in range(slots-len(branches))]
            xx,dx=legendre_quadrature(np.sort(np.concatenate(cuts,axis=2),axis=2),self.order)
            weight=dx*aperture_weight(xx,self.sigma[1])*dz[None,:,None,None]
            valid=np.ones_like(weight,dtype=bool) if self.keep_all_nodes else weight>2e-12
            sup_y=np.broadcast_to(yy[:,:,None,None],xx.shape)
            xx=xx+cx[:,:,None,None]
            k=np.broadcast_to(np.arange(len(ids))[:,None,None,None],xx.shape)[valid]
            w=weight[valid]
            self.subpixel_queries+=len(k)
            aperture=Photometry(np.c_[xx[valid],sup_y[valid]],self.texture,None)
            output=aperture.design(model,derivative)
            normalization=np.bincount(k,weights=w,minlength=len(ids))
            def combine(value):
                extra=value.shape[1:]
                value=value.reshape(len(k),-1)
                a=np.column_stack([np.bincount(k,weights=w*col,minlength=len(ids)) for col in value.T])
                return (a/normalization[:,None]).reshape(len(ids),*extra)
            design[ids]=combine(output[0])
            status[ids]=combine(output[-1])
            if derivative:
                gs[ids],gg[ids]=(combine(v) for v in output[1])
        return (design,(gs,gg),status) if derivative else (design,status)

    def counts(self):
        return dict(calls=self.calls,derivative_calls=self.derivative_calls,
                    pixel_queries=self.pixel_queries,subpixel_inverse_queries=self.subpixel_queries,
                    common_pixels=len(self.xy),partitioned_pixels=int(self.near.sum()),order=self.order)
