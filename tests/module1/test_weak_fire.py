"""FRP boundaries, equal-workload decisions and day-level uncertainty."""

import unittest

import numpy as np

from module3 import fusion, report, weak_fire, weak_guard, weak_retention, weak_strength


def mask(*values):
    return np.asarray([values],bool)


class WeakFireTest(unittest.TestCase):
    def test_class_boundaries_and_unresolved_cells(self):
        c = {"window":{"row":0,"col":0}}
        a = dict(native=mask(1,1,1,1,1,0),positive=mask(1,1,1,0,0,1),
                 background=mask(0,0,0,1,0,0),weak=mask(1,1,0,0,0,0))
        labels = {str(i):{"frp_mw":v} for i,v in enumerate((2.99,3.,10.))}
        np.testing.assert_array_equal(weak_fire.targets(c,a,labels),[[1,2,3,0,-1,-1]])
        labels["1"]["frp_mw"] = 0.
        with self.assertRaises(ValueError):
            weak_fire.targets(c,a,labels)

    def test_consensus_respects_dissent_missing_history_and_adjacency(self):
        b = fusion.Budget(np.arange(4),np.array([.8,.7,.2,.1]),np.ones(4,bool),mask(1,1,1,1),2)
        first = np.array([0.,1.,3.,4.])
        second = np.array([0.,3.,4.,1.])
        t = np.zeros((8,1,4))
        t[0,0,2] = .5
        def result(rule):
            return weak_guard.exchange(b,first,second,t,rule)
        np.testing.assert_array_equal(result("agree"),mask(0,1,1,0))
        np.testing.assert_array_equal(result("persist"),mask(1,1,0,0))
        t[4,0,2] = 1
        np.testing.assert_array_equal(result("persist"),mask(0,1,1,0))
        np.testing.assert_array_equal(result("both"),mask(1,1,0,0))
        with self.assertRaises(ValueError):
            weak_fire.mix(b,np.array([0,1,2,np.nan]))

    def test_retention_does_not_treat_missing_as_cold(self):
        old,proposal = mask(1,1,0,0),mask(0,0,1,1)
        t = np.zeros((8,1,4))
        t[:2,0] = [[1,0,1,0],[1,0,0,1]]
        t[4:6,0] = [[1,0,1,1],[1,0,1,1]]
        np.testing.assert_array_equal(weak_retention.protect(old,proposal,t,"retain"),old)
        t[4,0,1] = 1
        for rule in weak_retention.RULES:
            np.testing.assert_array_equal(weak_retention.protect(old,proposal,t,rule),mask(1,0,1,0))
        with self.assertRaises(ValueError):
            weak_retention.protect(old,mask(0,0,0,1),t,"retain")

    def test_pool_and_full_differ_only_if_permitted(self):
        b = fusion.Budget(np.arange(3),np.array([.2,.1,.01]),np.array([1,1,0],bool),mask(1,1,1),1)
        scores = {head+"_"+band:np.array([1.,0.,4.]) for head in ("binary","priority")
                  for band in weak_guard.BANDS}
        flags = weak_strength.select(b,scores,np.zeros((8,1,3)))
        np.testing.assert_array_equal(flags["pure_guided"],mask(1,0,0))
        np.testing.assert_array_equal(flags["wide_guided"],mask(0,0,1))
        self.assertTrue(all(x.sum()==1 for x in flags.values()))
        zero = fusion.Budget(np.array([],int),np.empty(0),np.empty(0,bool),b.domain,0)
        self.assertTrue(all(not x.any() for x in weak_strength.select(zero,{},None).values()))

    def test_day_deletion_and_missing_reference(self):
        data = {k:[{"hit":v,"ref":4,"missing":0} for v in seq]
                for k,seq in (("native",(1,2,0)),("trial",(3,1,0)))}
        stats = report.effect({"native":-1,"trial":1},data,report.weights(3),
                              factors={"hit":"ref","missing":"missing"},leave_one_out=True)
        self.assertEqual(stats["hit_leave_min"],-1)
        self.assertEqual(stats["hit_leave_max"],2)
        self.assertEqual((stats["hit_up"],stats["hit_down"]),(1,1))
        self.assertIsNone(stats["missing_pp"])
        self.assertIsNone(stats["missing_lo"])
        self.assertEqual(stats["missing_draws"],0)
