"""Numerical kernel for reference-coordinate discontinuous DIC."""

from taskdesign import BETA, R, augment_tracks, cv2, distance_transform_edt, encode_old, geom_candidates, masks, match, measure, merge, np, pool, reverse, set_real, setup, states, time, utility, weight
from forward_model import Forward, center, task_matrices
from scipy.spatial.distance import cdist

def pair_risk(m,sel):
 vals=[]
 for t,v in enumerate(sel):
  if len(v):
   # Exact forward observed endpoint residual in px on common heldout pairs.
   e=np.linalg.norm(v[:,:2]+m.displacement(t,v[:,:2])-v[:,2:4],axis=1);vals.append(np.average(np.minimum(e,30),weights=v[:,8]))
 return float(np.mean(vals)) if vals else 1e6

def loo_risk(m,sets,c0):
 vals=[]
 for t,v in enumerate(sets):
  if len(v)<5:continue
  B=m.B(v[:,:2]);e=v[:,:2]+B@m.p[t]-v[:,2:4];w=v[:,8]*np.minimum(1,2/np.maximum(np.linalg.norm(e,axis=1),.01));A=B.T@(w[:,None]*B)+.35*m.R.T@m.R+.25*np.eye(24);h=w*np.einsum('ij,jk,ik->i',B,np.linalg.inv(A),B);r=np.minimum(np.linalg.norm(e,axis=1)/np.maximum(1-h,.15),20);near=abs(v[:,0]-center(c0,v[:,1],m.H))<35;vals.append(float(.5*np.mean(r)+.5*np.mean(r[near])) if near.any() else float(np.mean(r)))
 return float(np.mean(vals)) if vals else 1e6

def bank(a,bs,sets,gs,c0,sel):
 H,W=a.shape;models=[];rows=[]
 for i,g in enumerate(gs):
  m=Forward(H,W,g['c'],g['w'],g['tip'],'curve').fit(sets);models.append(m);r=pair_risk(m,sel);loo=loo_risk(m,sets,c0);rows.append(dict(id=i,pair=r,loo=loo,**g))
 return models,rows

def pick(rows,rule='loo'):
 return min(range(len(rows)),key=lambda i:(rows[i][rule],i))

def adaptive(a,b,shift,train,inside,models,t,mode,budget,seed,base=None,base_meta=None,map_cap=None):
 start=time.perf_counter();H,W=a.shape;safe=inside&(cv2.erode(np.uint8(train),np.ones((2*R+5,2*R+5),np.uint8))>0);refok=inside;rad=60 if W<400 else 140;a=np.uint8(np.clip(a,0,1)*255);b=np.uint8(np.clip(b,0,1)*255);pf,qf=pool(a,refok,mode=='grid');pb,qb0=pool(b,safe,mode=='grid');P=np.r_[pf,pb];Q=np.r_[qf,qb0];dirs=np.r_[np.zeros(len(pf),int),np.ones(len(pb),int)];rng=np.random.default_rng(seed);p=P-(dirs==0)[:,None]*shift;X=p+shift;dist=distance_transform_edt(~safe);used=np.zeros(len(P),bool);rows=[] if base is None else list(base.copy());attempts=[];peaks=[];tasks=[];recip=0
 nbase=0 if base_meta is None else len(base_meta['attempts']);rbase=0 if base_meta is None else base_meta['reciprocal'];cost=nbase+rbase;succ=np.ones(2)*2;tried=np.ones(2)*3;# empirical directional yield, not a calibrated probability
 if base_meta is not None:
  for v in base_meta['attempts']:
   tried[int(v[2])]+=1;succ[int(v[2])]+=v[3]
  # do not repeat initial query in same direction
  for di in (0,1):
   old=base_meta['attempts'][base_meta['attempts'][:,2]==di,:2];ix=np.where(dirs==di)[0]
   if len(old) and len(ix):used[ix]=np.min(cdist(P[ix],old),axis=1)<.5
 # Candidate-conditioned model designs. Predicted endpoint for F; inverse reference for B.
 Blist=[];Vlist=[];MU=[];MJ=[];pred=[];legal=[];candidateX=[]
 for m in models:
  ref=X.copy();target=p.copy();fidx=dirs==0;bidx=~fidx;target[fidx]=P[fidx]+m.displacement(t,P[fidx]);dd,rt,vis=m.predict(t,P[bidx]);ref[bidx]=P[bidx]+dd;candidateX.append(ref)
  # Expected information computed from candidate-specific actual reference coordinate basis.
  B=m.B(ref);U,J=task_matrices(m);V=np.linalg.inv(.5*U+1e-6*np.eye(24));
  for v in rows:
   z=m.B(v[None,:2])[0];zz=V@z;V-=v[8]*np.outer(zz,zz)/(1+v[8]*(z@zz))
  Blist.append(B);Vlist.append(V);MU.append(U);MJ.append(J);pred.append(np.where(fidx[:,None],target,ref));ix=np.clip(np.rint(target[:,0]).astype(int),0,W-1);iy=np.clip(np.rint(target[:,1]).astype(int),0,H-1);legal.append(np.where(fidx,.025+.975*np.exp(-dist[iy,ix]/6),1.))
 pred=np.asarray(pred);qual=np.sqrt(Q)*np.mean(legal,0);ref=np.mean(candidateX,0);target=np.where((dirs==0)[:,None],np.mean(pred,0),P);points=[];U0=np.mean([np.trace(M@V) for M,V in zip(MU,Vlist)]);J0=np.mean([np.trace(M@V) for M,V in zip(MJ,Vlist)]);Gvar=np.mean(np.sum((pred-pred.mean(0))**2,axis=2),0)
 for j in range(max(0,budget-nbase)):
  if map_cap is not None and cost+2>map_cap:break
  U=np.mean([utility(B,V,M) for B,V,M in zip(Blist,Vlist,MU)],0);J=np.mean([utility(B,V,M) for B,V,M in zip(Blist,Vlist,MJ)],0);lev=np.mean([np.einsum('ij,jk,ik->i',B,V,B) for B,V in zip(Blist,Vlist)],0);G=Gvar/(1+lev)
  task=mode
  if mode in ('U','U_fixed'):v=U
  elif mode=='J':v=J
  elif mode=='G':v=G
  elif mode=='pair':
   m=models[0];d=ref[:,0]-center(m.c,ref[:,1],H);v=np.exp(-abs(abs(d)-14)/10)*np.where(d*(1 if j%2 else -1)>0,1,.025)
  elif mode in ('B','grid'):
   v=np.min(cdist(target,np.array(points)),1) if points else np.full(len(target),max(H,W));task='coverage'
  else:
   u=np.mean([np.trace(M@V) for M,V in zip(MU,Vlist)])/max(U0,1e-9);jj=np.mean([np.trace(M@V) for M,V in zip(MJ,Vlist)])/max(J0,1e-9);task='U' if j<budget//8 else 'G' if j%4==0 and Gvar.max()>.25 else 'J' if jj>u else 'U';v={'U':U,'J':J,'G':G}[task]
  score=v*qual*(succ/tried)[dirs];score[used]=-1
  if mode in ('B','grid','pair'):score[dirs==0]=-1
  if mode=='U_fixed':score[dirs!=j%2]=-1
  if rows and mode not in ('grid','B'):
   dd=np.min(cdist(target,np.array(rows)[:,2:4]),1);score*=np.minimum(1,.1+dd/5)
  if len(score)==0 or score.max()<=0:break
  k=int(np.argmax(score));used[k]=True;di=int(dirs[k]);points.append(target[k]);r,pk,nr=match(a,b,P[k],'B' if di else 'F',shift,refok,safe,rad);cost+=1+nr;recip+=nr;tried[di]+=1;attempts.append([*P[k],di,int(r is not None)]);tasks.append(task);peaks.extend([[len(attempts)-1,*v] for v in pk])
  if r is not None:
   succ[di]+=1;dupe=any(np.linalg.norm(z[:2]-r[:2])<1.5 and np.linalg.norm(z[2:4]-r[2:4])<1.5 for z in rows)
   if not dupe:
    rows.append(r)
    for i,m in enumerate(models):
     z=m.B(r[None,:2])[0];zz=Vlist[i]@z;Vlist[i]-=r[8]*np.outer(zz,zz)/(1+r[8]*(z@zz))
 rows,ml=merge(np.empty((0,10)),np.asarray(rows).reshape(-1,10),'quality');return rows,dict(attempts=np.asarray(attempts).reshape(-1,4),peaks=np.asarray(peaks).reshape(-1,6),task=tasks,base_attempts=nbase,primary=nbase+len(attempts),reciprocal=recip+rbase,maps=cost,wall=time.perf_counter()-start+(base_meta['wall'] if base_meta is not None else 0),accepted=len(rows),**ml)

def prepare(a,bs,block,real,budget):
 if real:set_real()
 G,z,c,w,tip=setup(a,bs,block,n=260 if real else 230);raw=states(G,z);ww=weight(G,z,BETA);sh=[np.median(v[:,:2]-v[:,2:4],0) if len(v) else np.zeros(2) for v in raw];gs=geom_candidates(a,bs,raw,ww,c,w,tip,block,real);train,val,test,inside=masks(a.shape,block,real);sel=[measure(a,b,sh[t],val,inside,'grid',60 if not real else 120,t,grid=True)[0] for t,b in enumerate(bs)];base=[];meta=[]
 for t,b in enumerate(bs):
  v,l=measure(a,b,sh[t],train,inside,'B',budget//3,t);base.append(merge(np.empty((0,10)),v,'quality')[0]);meta.append(l)
 prev=reverse(a,bs,block,sh,train);pt,pw=augment_tracks(G,z,prev);prior=[encode_old(v,k) for v,k in zip(pt,pw)]
 return dict(c=c,w=w,tip=tip,sh=sh,gs=gs,train=train,inside=inside,sel=sel,base=base,base_meta=meta,prior=prior)

def finite_profile(H,W,g,sets,c,sel):
 variants=[]
 for t in sorted(set([float(g['tip']),-.25*H,0.,.25*H,.5*H,.75*H])):
  gg=dict(g);gg['tip']=t;m=Forward(H,W,gg['c'],gg['w'],t,'curve').fit(sets);variants.append(dict(tip=t,loo=loo_risk(m,sets,c),pair=pair_risk(m,sel)))
 k=min(range(len(variants)),key=lambda i:variants[i]['loo']);gg=dict(g);gg['tip']=variants[k]['tip'];return gg,variants

def infer(a,bs,block=40,budget=96,real=False,modes=('info','B','grid','U_fixed','U','J','G','pair','joint'),map_cap=None,pre=None,oracle_geometry=None):
 start=time.perf_counter();pre=prepare(a,bs,block,real,budget) if pre is None else pre;H,W=a.shape;gs=pre['gs'];c=pre['c'];sel=pre['sel'];base=pre['base'];g0=dict(c=c,w=pre['w'],tip=pre['tip']);models0,r0=bank(a,bs,base,gs,c,sel);b0=pick(r0);ys=np.linspace(25,H-25,60);ids=[]
 for i in sorted(range(len(gs)),key=lambda i:r0[i]['loo']):
  if all(np.mean(abs(center(gs[i]['c'],ys,H)-center(gs[k]['c'],ys,H)))>max(5,W*.03) or abs(gs[i]['tip']-gs[k]['tip'])>.15*H for k in ids):ids.append(i)
  if len(ids)==3:break
 active=[models0[i] for i in ids]
 if oracle_geometry is not None:g0=oracle_geometry;active=[Forward(H,W,g0['c'],g0['w'],g0['tip'],'curve').fit(base)]
 out={};archives={};details={};geometry={};decisions={};modesets={}
 for mode in modes:
  sets=[];logs=[]
  for t,b in enumerate(bs):
   if mode=='prior_aug':
    v=pre['prior'][t];meta=dict(primary=None,reciprocal=None,maps=None,wall=None,accepted=len(v),attempts=np.empty((0,4)),peaks=np.empty((0,6)),task=[])
   elif mode=='info' and map_cap is None:
    v,l=measure(a,b,pre['sh'][t],pre['train'],pre['inside'],'info',budget,t,c=c);v,ml=merge(np.empty((0,10)),v,'quality');meta=dict(primary=len(l['attempts']),reciprocal=l['reciprocal'],maps=len(l['attempts'])+l['reciprocal'],wall=l['wall'],accepted=len(v),attempts=l['attempts'],peaks=l['peaks'],task=['U']*len(l['attempts']),**ml)
   else:
    control=mode in ('B','grid');v,meta=adaptive(a,b,pre['sh'][t],pre['train'],pre['inside'],active,t,'U_fixed' if mode=='info' else mode,budget,t,None if control else base[t],None if control else pre['base_meta'][t],map_cap)
   sets.append(v);archives[f'{mode}_pairs_{t}']=v;archives[f'{mode}_attempts_{t}']=meta.pop('attempts');archives[f'{mode}_peaks_{t}']=meta.pop('peaks');logs.append(meta)
  modesets[mode]=sets;details[mode]=logs
  mm,gr=bank(a,bs,sets,gs,c,sel);idx=pick(gr);pr=pick(gr,'pair');geometry[mode]=dict(loo=idx,pair=pr,candidates=gr);g=gs[idx];gf,tipprof=finite_profile(H,W,g,sets,c,sel);geometry[mode]['tip_profile']=tipprof;geometry[mode]['tip_selected']=gf['tip'];# visible geometry kept independently, no class certification.
  mset={}
  for tag,kind,geo in [('q48','q48',g0),('continuous','continuous',g0),('fixed','curve',g0),('reranked','curve',g),('finite','curve',gf),('gap','gap',gf)]:
   mset[tag]=Forward(H,W,geo['c'],geo['w'],geo['tip'],kind).fit(sets)
  scores={k:pair_risk(m,sel) for k,m in mset.items()};winner=min(scores,key=lambda k:(scores[k],k));out[mode]=mset;decisions[mode]=dict(selected=winner,scores=scores,geometry=idx,physical_class='UNKNOWN')
 # Equal accepted-count contrast reuses same observations, no new search.
 return dict(models=out,pre=pre,base_geometry=r0,base_selected=b0,active_ids=ids,branches=modesets,logs=details,geometry=geometry,decisions=decisions,archive=archives,wall=time.perf_counter()-start)
