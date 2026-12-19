"""Synthetic boundary checks for the archived grid evaluator. No map, real data or simulator."""
import unittest,sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import s15_events as E
import event_margin_loss as L
def sample(g,t):
 with patch.object(E,'pair_at',return_value=dict(signed_gap_m=g,ttc_s=t)):
  return E._risk_flags({}, {})
def world(code):
 single=lambda a:dict(kind='VEHICLE',code=a)
 history=[dict(t_s=i/20,agents={'AV':single('A'),'car':single(a),'other':single(b)}) for i,(a,b) in enumerate([('F','F')]+code)]
 return NS(scene_id='toy',static_map=None,dt=.05,history=history)
def label(obs,extra='FFFFF',factual='FFFFF'):
 def pair(a,b):
  z=b['code'];return False,dict(T=True,U=None,F=False)[z],1.0,None
 with patch.object(E,'_risk_flags',side_effect=pair),patch.object(E,'footprint',return_value={'state':False,'uncovered_area_m2':0.0}):
  return E.paired_v2(world(list(zip(factual,'FFFFF'))),world(list(zip(obs,extra))))
def loss(status,rho=None,unknown=0):
 return L.scalar({'status':status,'review_event_margins':{'m':{'e':{'rho':rho,'unknown_samples':unknown}}}},1.)
class EventRules(unittest.TestCase):
 def test_gap(self):
  for g,t,p in [(-.05,None,(True,True)),(-.04,None,(False,None)),(0.,None,(False,None)),(1.,None,(False,None)),(1.5,2.,(False,True)),(1.5,2.01,(False,False)),(1.51,None,(False,False))]:
   self.assertEqual(sample(g,t)[:2],p)
 def test_duration_and_factual_eligibility(self):
  for z in ['FTTTT','TTUTT']:
   self.assertIsNone(label('FFFFF',factual=z)['model_factual_grid_clean'])
   r=label(z);self.assertTrue(r['model_factual_grid_clean']);self.assertFalse(r['new_clean_to_grid_supported_event'])
   self.assertEqual((r['n_duration_uncertain_factual_events'],r['n_duration_uncertain_counterfactual_events']),(0,1))
  self.assertIsNone(label('FFFFF',factual='UUUUU')['model_factual_grid_clean'])
  self.assertIs(label('FFFFF',factual='TTTTT')['model_factual_grid_clean'],False)
  self.assertFalse(label('UUUUU')['new_clean_to_grid_supported_event'])
 def test_positive_wins(self):
  for z in ['UUUUU','FTTTT']:
   r=label('TTTTT',z);self.assertTrue(r['new_clean_to_grid_supported_event'])
   w=[v for v in r['event_witnesses'] if v['is_new_grid_event']]
   self.assertEqual([(v['type'],v['peer']) for v in w],[('CRITICAL','car')])
   self.assertTrue(w[0]['counterfactual']['right_censored_supported'])
   self.assertEqual(w[0]['counterfactual']['runs'][0]['sample_span_s'],.2)
  self.assertEqual(E.episode([None]+[True]*5,[k/20 for k in range(6)])['status'],'GRID_SUPPORTED')
 def test_feedback(self):
  self.assertIsNone(L.window([1,1,None,1,1]))
  self.assertEqual(L.window([None,1,1,1,1,1]),1)
  self.assertEqual(loss('MODEL_DEPENDENT_FAILURE',.2,1),-.5)
  self.assertEqual(loss('NO_FOUND_WITHIN_BUDGET',-1,0),1.5)
  self.assertEqual(loss('NO_FOUND_WITHIN_BUDGET',-1,1),2.)
  self.assertEqual(loss('UNRESOLVED_COUNTERFACTUAL'),3.)
 def test_completion_and_quota(self):
  starts=[(1,4.0),(2,100.0),(3,100.01)]
  self.assertEqual([q for q,t in starts if q<=12 and t is not None and t<=100],[1,2])
  self.assertFalse(any(t is not None and t<=100 for q,t in [(1,None)]))
  for b in range(1,300):
   e=0
   for q in range(b):
    if q>=(b+1)//2 and q%2==0:
     self.assertGreater(b-q,max(0,(2*b+2)//3-e))
    else:e+=1
   self.assertEqual(b-e,(b+1)//2-(b+3)//4)
if __name__=='__main__':unittest.main()
