import json
import unittest
from unittest.mock import patch

import numpy as np

from module1.observations import FULL_SIZE
from module3 import dense_evaluation, evaluation, target_cloud, target_metrics, weak_target


def cell(col):
    return 100 * FULL_SIZE + col


def record(powers, native, trial, start=100, control=None):
    cols = np.arange(start, start + len(powers))[None, :]
    shape = cols.shape
    pos = np.array([[frp is not False for frp in powers]])
    weak = np.array([[frp is not None and 0 < frp < 10 for frp in powers]])
    edge = pos & (cols == 101)
    domain = np.ones(shape, bool)
    flags = {"native": np.isin(cols, native), "trial": np.isin(cols, trial)}
    if control is not None:
        flags["other"] = np.isin(cols, control)
    arrays = dict(positive=pos, weak=weak, edge=edge, background=~pos,
                  modis=np.zeros(shape, bool), high=np.zeros(shape, bool),
                  close_time=pos, released=flags["native"],
                  lat=np.full(shape, 24.), lon=105 + .02 * (cols - 100))
    case = dict(window=dict(row=100, col=start), region="north", stage="development")
    return dense_evaluation.measure(case, arrays, "released", None, domain, np.flatnonzero(domain), flags)


def catalog(powers):
    labels, positions = {}, {}
    for col, frp in enumerate(powers, 100):
        if frp is not False:
            labels[str(cell(col))] = dict(frp_mw=frp, cloud_edge=col == 101)
            positions[str(cell(col))] = [24., 105 + .02 * (col - 100), True, False]
    return labels, positions


class TargetMetricsTest(unittest.TestCase):
    def test_pairing_keeps_heat_proposal_and_only_imports_rim_predictions(self):
        def score(a,band,guide,models,ids):
            values = {"excess":np.array([1.,2.])}
            if "robust" in models:
                values["excess"] = np.array([-1.,-2.])
            for head in models:
                for name in weak_target.BANDS:
                    values[head+"_"+name] = values["excess"]
            return values
        models = {"mix":None,"robust":None}
        with patch.object(weak_target,"evidence",side_effect=score):
            combined = target_cloud.paired({},None,None,models,np.arange(2))
        np.testing.assert_array_equal(combined["excess"],[1.,2.])
        np.testing.assert_array_equal(combined["mix_parent"],[1.,2.])
        np.testing.assert_array_equal(combined["robust_guided"],[-1.,-2.])

    def test_excess_is_signed_and_does_not_invent_a_background(self):
        t = np.full((17,17),290.)
        v = np.ones(t.shape,bool)
        e = np.zeros_like(v)
        t[8,8] = 294.
        s = np.full_like(t,285.)
        self.assertEqual(weak_target.equivalent(290.,290.),0.)
        self.assertLess(weak_target.equivalent(289.,290.),0.)
        for cloud in (False,True):
            z = weak_target.residuals(t,s,v,e,cloud)
            self.assertGreater(z[8,8,0],0.)
            isolated = np.zeros_like(v)
            isolated[8,8] = True
            zero = weak_target.residuals(t,s,isolated,e,cloud)
            self.assertAlmostEqual(zero[8,8,0],0.)

    def test_rim_routing_does_not_modify_clear_interior_scores(self):
        from module3.fusion import Budget
        b = Budget(np.arange(4),np.array([.32,.31,.18,.16]),np.array([1,1,1,0],bool),
                   np.ones((2,2),bool),2)
        edge = np.array([1,0,1,0],bool)
        scores = {head+"_"+band:np.arange(4,dtype=float) for head in
                  ("previous","context","instant","mix","robust") for band in weak_target.BANDS}
        scores.update(robust_guided=np.array([4.,3.,2.,1.]),excess=np.zeros(4))
        opts = weak_target.options(b,edge,scores,"cloud")
        np.testing.assert_array_equal(opts["edge_guided"][1][~edge],opts["mix_guided"][1][~edge])
        np.testing.assert_array_equal(opts["edge_guided"][1][edge],opts["robust_guided"][1][edge])
        for name,op in opts.items():
            self.assertEqual(int(weak_target.select(b,op)[0].sum()),2,name)
    def test_weak_matching_uses_whole_scan_and_its_own_reference_set(self):
        powers = (10, 2., 3., None, 0)
        labels, positions = catalog(powers)
        batch = [record(powers[:1], [100], []), record(powers[1:], [], [101], start=101)]
        batch[1]["methods"]["trial"]["counts"]["candidate_weak"] = np.int64(2)
        result = target_metrics.scan(batch, labels, positions)
        prior = evaluation.scan(batch, {int(k): v for k, v in positions.items()})
        self.assertEqual((result["faint"], result["low"], result["edge_weak"]),
                         ([cell(101)], [cell(102)], [cell(101)]))
        for name, method in result["methods"].items():
            self.assertEqual(method["km"], prior["methods"][name]["km"])
            self.assertEqual(method["counts"]["weak_near"], 1)
            self.assertEqual(set(method["weak_km"]), {cell(101)})
        self.assertEqual(set(result["methods"]["native"]["km"]), {cell(100)})
        self.assertEqual(result["methods"]["trial"]["counts"]["candidate_weak"], 2)
        self.assertEqual(target_metrics.scan(batch, labels)["methods"]["native"]["weak_km"], {})
        json.dumps(result, allow_nan=False)
        labels[str(cell(101))]["frp_mw"] = 10
        with self.assertRaisesRegex(ValueError, "FRP labels disagree"):
            target_metrics.scan(batch, labels)

    def test_daily_effects_turnover_and_paired_positions_survive_json(self):
        powers = (10, 2., 3., False, False)
        labels, positions = catalog(powers)
        a = target_metrics.scan([record(powers, [100], [101], control=[102])], labels, positions)
        b = target_metrics.scan([record(powers, [102], [104], control=[102])], labels, positions)
        scans = {"2024-03-20T01:00:00+02:00": a, "2024-03-19T23:30:00Z": a, "2024-03-20T03:00:00Z": b}
        total = target_metrics.summarize(scans, "trial")
        self.assertEqual((total["days"], total["weak_reference"], total["weak_exact"]), (2, 6, 2))
        self.assertEqual((total["weak_gained"], total["weak_lost"], total["weak_exact_delta"]), (2, 1, 1))
        self.assertEqual((total["weak_exact_up"], total["weak_exact_down"], total["weak_exact_leave_min"]), (1, 1, -1))
        self.assertEqual((total["weak_exact_lo"], total["weak_exact_hi"]), (-50., 50.))
        self.assertEqual(total["daily_2024-03-19_edge_weak_exact_delta"], 2)
        self.assertEqual(total["daily_2024-03-20_low_exact_delta"], -1)
        self.assertEqual((total["background_alerts_delta"], total["one_cell_delta"], total["weak_near_delta"]), (1, -1, -1))
        self.assertEqual((total["weak_matched"], total["weak_median_km"], total["weak_p90_km"]), (2, 0., 0.))
        self.assertGreater(total["native_weak_p90_km"], 2.)
        decoded = json.loads(json.dumps(scans, allow_nan=False))
        self.assertEqual(target_metrics.summarize(decoded, "trial"), total)
        against_other = target_metrics.summarize(decoded, "trial", "other")
        self.assertEqual((against_other["weak_exact_delta"], against_other["weak_matched"]), (-1, 2))
        night = target_metrics.scan([record(powers, [100], [101])], labels)
        unpaired = target_metrics.summarize({"2024-03-20T01:00:00Z": night}, "trial")
        self.assertEqual((unpaired["weak_matched"], unpaired["weak_median_km"], unpaired["native_weak_p90_km"]),
                         (0, None, None))
        json.dumps(total, allow_nan=False)
