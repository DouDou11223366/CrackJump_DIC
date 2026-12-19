"""Tests on artificial inputs, independent of any external dataset."""
from pathlib import Path
import sys, unittest, json
D=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(D/'src'),str(D/'examples')]
from demo import run
from risk_audit import selection, minimum, utility, support_changes
from event_margin_loss import window, margin, scalar
from retention import joint
from cost_bounds import max_difference
class PaperTests(unittest.TestCase):
    def test_search(self):
        d=run()
        self.assertEqual(d['n'],12)
        self.assertEqual(d['local_slots'],[7,9,11])
        self.assertLessEqual(d['any_cost'],d['exact_cost'])
        self.assertLess(d['exact_cost'],d['all_levels_cost'])
        self.assertEqual(d['all_levels_cost'],d['anchor'])
    def test_no_positive(self):
        self.assertEqual(selection([], 'any')['J'],0.)
        self.assertIsNone(selection(None, 'any')['J'])
        self.assertEqual(selection([], 'exact')['state'],'no_comparable_anchor')
        self.assertEqual(utility(2.),0.)
    def test_equal_price(self):
        self.assertEqual(minimum([dict(q=4,c=1),dict(q=1,c=1)],'c')['q'],1)
    def test_missing_or_unstable(self):
        a={'q':1,'key':'a','road':True,'state':'positive','X':[('a','brake')],'K':[('m','e','p')]}
        self.assertEqual(joint([a],a,{})['state'],'missing_replay')
        q={level:dict(road='1',state='positive',witnesses=json.dumps(a['K'])) for level in ('0.9','1.0','1.1')}
        q['1.1']['road']='0'
        self.assertEqual(joint([a],a,dict(a=q))['state'],'anchor_unstable')
    def test_support_changes(self):
        d=support_changes([('m','e','A')],[('m','e','B')])
        self.assertEqual(d['lost_pairs'],[('e','A')])
        self.assertEqual(d['new_pairs'],[('e','B')])
    def test_event_margin(self):
        self.assertIsNone(window([.1,.2,None,.1,.2]))
        self.assertEqual(window([0.]*5),0.)
        self.assertEqual(margin((True,True,-.05,None),'OBB'),0.)
        self.assertEqual(scalar({'status':'UNKNOWN'},1.),3.)
    def test_price_bounds(self):
        a=[dict(unknown={'a':.25},target_lb=.5)]
        self.assertAlmostEqual(max_difference(a,a),0.)
        self.assertAlmostEqual(max_difference(a,[]),.75)
        self.assertAlmostEqual(max_difference([],a),0.)
if __name__=='__main__':unittest.main()
