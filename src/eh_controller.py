"""Enhancement-only second controller: IDM + geometric Pure Pursuit.
Map-only path at initial state, no log future. A local geometric lane-chain is
not an authenticated AV2 route planner; missing connectivity is reported.
"""
import math
import numpy as np
from s3s4_closedloop import VEHICLES,wrap,clamp
from s12_road import footprint

class IDMPurePursuit:
    def __init__(self):self.path=None;self.initialized=False;self.route_status='UNINITIALIZED'
    def _route(self,w):
        e=w.agents['AV'];sm=w.static_map
        if sm is None or not sm.lanes:self.route_status='NO_MAP_LANE';return None
        def project(a,b,p):
            a,b,p=map(np.asarray,(a,b,p));v=b-a;t=float(np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-12),0,1));q=a+t*v;return float(np.linalg.norm(p-q)),q
        p=np.array([e.x,e.y]);eligible=[]
        for i,(a,b,theta,L) in enumerate(sm.lanes):
            d,q=project(a,b,p);ang=abs(wrap(theta-e.yaw))
            if d<=5 and ang<=.7:eligible.append((d+3*ang,i,q))
        if not eligible:self.route_status='NO_ALIGNED_LANE';return None
        _,i,q=min(eligible,key=lambda z:(z[0],z[1]));a,b,theta,L=sm.lanes[i];path=[q];used={i}
        if np.linalg.norm(np.array(b)-q)>.01:path.append(np.array(b))
        for _ in range(100):
            end=path[-1];cs=[]
            for j,(a,b,ang,L) in enumerate(sm.lanes):
                if j in used:continue
                d=float(np.linalg.norm(np.array(a)-end));turn=abs(wrap(ang-theta))
                if d<=1.5 and turn<=.8:cs.append((d+2*turn,j,ang,np.array(b)))
            if not cs:break
            _,j,theta,end=min(cs,key=lambda z:(z[0],z[1]));used.add(j)
            if np.linalg.norm(end-path[-1])>.1:path.append(end)
            if sum(np.linalg.norm(y-x) for x,y in zip(path,path[1:]))>=100:break
        if len(path)<2 or np.linalg.norm(path[1]-path[0])<.01:self.route_status='SHORT_LANE';return None
        self.route_status='LOCAL_MAP_CHAIN';return np.array(path)
    def _progress(self,p):
        a=self.path[:-1];v=self.path[1:]-a;L=np.linalg.norm(v,axis=1);s=np.r_[0,np.cumsum(L)];t=np.clip(((p-a)*v).sum(1)/np.maximum(L**2,1e-12),0,1);q=a+t[:,None]*v;i=int(np.argmin(np.linalg.norm(q-p,axis=1)));return float(s[i]+t[i]*L[i]),float(np.linalg.norm(q[i]-p)),s,L
    def decide(self,w,nominal):
        e=w.agents['AV'];p=np.array([e.x,e.y]);v=max(0.,e.v)
        if not self.initialized:self.path=self._route(w);self.initialized=True
        if self.path is None:return {'a':-1.5 if v>.1 else 0.,'omega':0.,'decision_branch':self.route_status}
        s,lat,ss,L=self._progress(p);total=float(ss[-1]);look=max(3.,min(12.,3.+.8*v));target=min(total,s+look);j=min(len(L)-1,int(np.searchsorted(ss,target,side='right')-1));pt=self.path[j]+(self.path[j+1]-self.path[j])*((target-ss[j])/max(L[j],1e-9));d=pt-p
        dist=max(.1,float(np.linalg.norm(d)));alpha=wrap(math.atan2(d[1],d[0])-e.yaw);omega=clamp(2*v*math.sin(alpha)/dist,-.65,.65)
        # Longitudinal target is observed desired speed and route-end stopping.
        desired=max(1.,min(20.,max(2.,e.v_des)));a0=1.5;b=2.;T=1.4;s0=2.;g=math.inf;dv=0.
        for aid,peer in w.agents.items():
            if aid=='AV' or peer.kind not in VEHICLES:continue
            r,off,_,_=self._progress(np.array([peer.x,peer.y]));gap=r-s-.5*(e.length+peer.length)
            if r>s and off<2.4 and gap<g:g=max(.1,gap);dv=v-peer.v*math.cos(wrap(peer.yaw-e.yaw))
        endgap=max(.1,total-s-1.)
        if endgap<g:g=endgap;dv=v
        star=s0+max(0.,v*T+v*dv/(2*math.sqrt(a0*b)));acc=a0*(1-(v/desired)**4-(star/g)**2)
        if lat>4:acc=min(acc,-1.5)
        return {'a':clamp(acc,-4.5,2.2),'omega':omega,'decision_branch':'IDM_PP_'+('ROUTE_END' if endgap==g else 'TRACK'),'route_progress_m':s,'route_lateral_error_m':lat}
