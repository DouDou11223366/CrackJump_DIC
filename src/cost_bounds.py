"""Fixed-history utility bounds with a shared unknown speed for each target."""
import numpy as np
import math
from scipy.optimize import linprog

def max_difference(left,right):
 # J=max(0,max_i[1-c_i/2]). For each possible supporting affine form of J_left
 # maximize its gap to all right forms, then maximize over the finite left index.
 ids=sorted(set().union(*(x['unknown'].keys() for x in left+right)))
 def forms(rr):return [(0.,np.zeros(len(ids)))]+[(1-x['target_lb']/2,np.array([-.5*x['unknown'].get(k,0.) for k in ids])) for x in rr if x['target_lb']<2.]
 a,b=forms(left),forms(right)
 if not ids:return max(v for v,_ in a)-max(v for v,_ in b)
 val=-math.inf
 for alpha,u in a:
  sol=linprog([0.]*len(ids)+[-1.],A_ub=[list(v-u)+[1.] for _,v in b],b_ub=[alpha-beta for beta,_ in b],bounds=[(0,None)]*len(ids)+[(None,None)],method='highs')
  assert sol.success,sol.message
  val=max(val,-sol.fun)
 return val
