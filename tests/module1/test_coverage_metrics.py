import json
import unittest

import numpy as np

from module3.coverage_metrics import evaluate


class PhaseRoutingTest(unittest.TestCase):
    def test_hybrid_does_not_use_cloud_edge_as_day_flag(self):
        import torch
        from module3 import coverage_models as models

        x = torch.zeros(2,20,24,24)
        x[:,:4] = 292.
        x[:,4] = 1.
        x[0,6] = 1.
        x[:,5,:12] = 1.
        z = models.features(x)
        self.assertTrue(torch.equal(z[:,7],x[:,6]))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            net = models.Head(12).eval()
            score = models.score(18,net,z)
            original = models.score(12,net,z)
            np.testing.assert_array_equal(score[0],original[0])
            self.assertFalse(np.array_equal(score[1],original[1]))


def record(col, powers, scores, official=(), stamp="2024-04-26T18:15:00+00:00"):
    score = np.array([scores], float)
    case = dict(phase="night", scan_utc=stamp, name=str(col), region="north",
                window=dict(row=100, col=col))
    frp = np.array([powers], float)
    domain = np.ones_like(score, bool)
    fhs = np.zeros_like(domain)
    fhs.flat[list(official)] = True
    arrays = dict(native=domain, common=domain.copy(), fhs=fhs, positive=np.isfinite(frp),
                  weak=(frp > 0) & (frp < 10), frp=frp, background=np.isnan(frp),
                  modis=np.zeros_like(domain), edge=np.zeros_like(domain),
                  temporal=np.zeros((8, *score.shape)))
    return case, arrays, score, 0.5


class JointFireTest(unittest.TestCase):
    def test_nested_f1_strong_fires_and_unknowns(self):
        from module3 import fire_f1 as f1, weak_fire
        from module1.observations import FULL_SIZE
        c, a, _, _ = record(0, [2.9, 3, 10, None, None], [1]*5)
        a["background"][0, 4] = False
        labels = {str(100*FULL_SIZE+i): {"frp_mw": v} for i,v in enumerate([2.9,3.,10.])}
        y = weak_fire.targets(c, a, labels).ravel()
        np.testing.assert_array_equal(y, [1, 2, 3, 0, -1])
        perfect = f1.counts(y, y > 0)
        self.assertEqual(f1.metrics(perfect)["joint"], 1.)
        counts = f1.counts(y, np.array([True, False, True, True, True]))
        strict = f1.metrics(counts)
        self.assertAlmostEqual(strict["joint"], .4 * 4/7 + .3 * 2/5 + .3 * 2/4)
        self.assertAlmostEqual(f1.metrics(counts, known=True)["faint_f1"], 2/3)
        self.assertIsNone(f1.metrics(f1.counts(y[1:], y[1:] > 0))["joint"])

    def test_joint_optimum_matches_all_tied_operating_points(self):
        from module3 import fire_f1 as f1
        y = np.array([3, 1, 0, -1, 2, 1, 0, 0, 3, 0])
        scores = np.array([1., .75, .75, .75, .4, .3, .2, .1, .1, .1])
        cut, score = f1.optimum(y, scores)
        exact = [(f1.metrics(f1.counts(y, scores >= t))["joint"], t) for t in set(scores)]
        expected_score, expected_cut = max(exact)
        self.assertEqual(cut, expected_cut)
        self.assertAlmostEqual(score, expected_score, places=14)
        with self.assertRaises(ValueError):
            f1.optimum(y, scores * np.nan)

    def test_training_ignores_unresolved_and_outside_cells(self):
        import torch
        from module3 import f1_train
        for kind in ("bce", "joint", "focal", "hard"):
            config = dict(loss=kind, positive=24., faint=1.8, mix=.7)
            y = torch.tensor([-2,-1,0,1,2,3])
            z = torch.zeros(6, requires_grad=True)
            f1_train.loss(z, y, config).backward()
            self.assertTrue(torch.equal(z.grad[:2], torch.zeros(2)))
            self.assertGreater(z.grad[2].item(), 0)
            self.assertTrue((z.grad[3:] < 0).all())

    def test_adaptive_progress_counts_cumulative_gain_without_failed_trials(self):
        from module3 import f1_train
        def record(day, night, ok=True):
            return dict(improved=ok, dev=dict(day=dict(joint=day, alerts=30),
                                               night=dict(joint=night, alerts=50)))
        history = [record(.1, .25) for _ in f1_train.TRIALS]
        history.extend([record(.106,.2),record(1.,1.,False),record(.09,.256)])
        good, stale, best = f1_train.progress(history)
        self.assertEqual((good,stale), (len(f1_train.TRIALS)+2,0))
        self.assertAlmostEqual(best,.181)
        self.assertIs(f1_train.candidates(history)["day"], history[-3])
        history.extend([record(.1,.25)]*5)
        self.assertEqual(f1_train.progress(history)[1],5)


class IsolatedFireTest(unittest.TestCase):
    def test_neighbors_cross_owned_boundaries_but_not_scans(self):
        from module3.isolated_fire import isolated
        cases = [record(0,[],[])[0], record(3,[],[])[0],record(3,[],[],stamp="later")[0]]
        labels = [np.array([[1,3,1]]), np.array([[2,0,0]]),np.array([[1,3,0]])]
        flags = isolated(cases,labels)
        self.assertFalse(flags[0].any())
        self.assertFalse(flags[1].any())
        self.assertTrue(flags[2][0,0])
        labels[0][0,0] = 0
        self.assertFalse(isolated(cases,labels)[0].any())
        labels[1][0,0] = 3
        self.assertTrue(isolated(cases,labels)[0][0,2])
        with self.assertRaises(ValueError):
            isolated(cases[:1]*2,labels[:1]*2)

    def test_isolation_threshold_must_keep_ties_and_reject_background_flood(self):
        from module3.isolated_train import operating_point
        y = np.array([3,1,1,2,-1,0,0,0])
        iso = np.array([False,True,False,False,False,False,False,False])
        s = np.array([.9,.8,.7,.6,.8,.1,.1,.1])
        gates,_,cut = operating_point(y,iso,s,dict(all_f1=.5,iso_tp=0,faint_tp=1,faint_ref=2))
        self.assertEqual((gates,cut),(3,.6))
        self.assertEqual((s>=cut).sum(),5)

    def test_auxiliary_head_masks_known_stronger_fires(self):
        import torch
        from module3.isolated_train import loss
        outputs = torch.zeros((5,2),requires_grad=True)
        y = torch.tensor([0,1,1,2,3])
        iso = torch.tensor([False,True,False,False,False])
        config = dict(positive=32.,boost=4.,focal=False,joint=.7,isolated_only=True)
        loss(outputs,y,iso,config).backward()
        self.assertTrue((outputs.grad[1:,0]<0).all())
        self.assertTrue((outputs.grad[2:,1]==0).all())
        self.assertLess(outputs.grad[1,1].item(),0)
        self.assertGreater(outputs.grad[0,1].item(),0)

    def test_new_routing_keeps_incumbent_if_global_f1_or_recall_falls(self):
        from module3.peak_boost import key
        base = dict(all_f1=.2, joint=.12, faint_tp=11, iso_tp=2, iso_f1=.025, alerts=90)
        def rank(**changes):
            return key(dict(base=base,dev={**base,**changes}))
        self.assertGreater(rank(all_f1=.21,iso_tp=3,faint_tp=12),rank())
        self.assertLess(rank(all_f1=.19,iso_tp=4,faint_tp=15,joint=.15),rank())
        self.assertLess(rank(all_f1=.23,iso_tp=1,faint_tp=15,joint=.15),rank())

    def test_equal_volume_honors_empty_tiles_and_strict_support(self):
        from module3.isolated_evaluation import evaluate_windows
        cases = [record(0,[],[])[0],record(8,[],[])[0]]
        y = [np.array([[1,0,-2]]),np.array([[1,-1,0]])]
        old = [np.array([[False,True,True]]),np.array([[False,False,False]])]
        new = [np.array([[True,False,False]]),np.array([[True,True,False]])]
        scores = [np.array([[2.,1.,9.]]),np.array([[3.,1.,0.]])]
        rows,_,pairs = evaluate_windows(cases,y,old,new,scores,[("test",)]*2)
        stats = {r["method"]:r for r in rows if r["phase"]=="night"}
        self.assertEqual(stats["same_count"]["alerts"],1)
        self.assertEqual(stats["same_count"]["iso_tp"],1)
        self.assertEqual(stats["isolated"]["unmatched"],1)
        self.assertEqual(stats["isolated"]["iso_recall"],1.)
        self.assertEqual(next(q["net"] for q in pairs if q["group"]=="isolated"),2)


class F1ProgressionTest(unittest.TestCase):
    @staticmethod
    def sample(hits, isolated=2):
        from module3.isolated_fire import statistics
        return statistics(dict(eligible=1000, alerts=200, bg=200-hits, unknown=0,
                               all_tp=hits, all_ref=200, weak_tp=hits, weak_ref=200,
                               faint_tp=hits, faint_ref=200, iso_tp=isolated, iso_ref=10))

    def test_gain_is_measured_against_the_last_accepted_pair(self):
        from module3.f1_progression import choose
        def heads(d,n):
            return {p:dict(dev=self.sample(h)) for p,h in zip(("day","night"),(d,n))}
        def option(d,n):
            return {p:[r] for p,r in heads(d,n).items()}
        start = heads(20,20)
        next_pair, exact = choose(start,option(21,21))
        self.assertTrue(exact["passed"])
        self.assertEqual(exact["delta"],.005)
        _,trial = choose(next_pair,option(22,21))
        self.assertFalse(trial["passed"])
        self.assertEqual(trial["retained"],.105)
        self.assertEqual(trial["threshold"],.11)

    def test_protects_isolation_and_rejects_a_changed_denominator(self):
        from module3.f1_progression import promote
        before = {p:self.sample(20) for p in ("day","night")}
        candidate = dict(before,day=self.sample(40,isolated=1))
        self.assertFalse(promote(before,candidate))
        candidate["day"]["faint_ref"] -= 1
        with self.assertRaises(ValueError):
            promote(before,candidate)

    def test_missing_lags_do_not_create_a_temporal_innovation(self):
        import torch
        from module3.thermal_residual import residuals
        z = torch.zeros((1,43,20,20))
        z[:,5] = 1
        z[:,14,10,10] = 2
        z[:,21:25] = 4
        features = residuals(z)
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue((features[:,26:40] == 0).all())


class BudgetFireTest(unittest.TestCase):
    def test_empty_core_cannot_borrow_alerts(self):
        from module3.budget_fire import select_budget
        score = np.array([3.,2.,1.,0.])
        peak = np.array([4.,1.,2.,3.])
        self.assertFalse(select_budget(np.zeros(4,bool),score,reserve=.5,peaks=peak).any())
        old = np.array([False,True,True,False])
        chosen = select_budget(old,score,reserve=.5,peaks=peak)
        np.testing.assert_array_equal(chosen,[True,False,False,True])
        self.assertEqual(select_budget(old,score,fraction=.5).sum(),1)
        with self.assertRaises(ValueError):
            select_budget(old,score,fraction=1.01)

    def test_tied_native_scores_are_ranked_before_comparison_mask(self):
        from module3.budget_fire import select_budget
        ref = np.array([False, True, False])
        common = np.array([False, True, True])
        selected = select_budget(ref,np.array([1.,1.,.5]))
        self.assertTrue(selected[0])
        self.assertFalse((selected & common).any())

    def test_missing_lags_have_no_effect_on_footprint(self):
        import torch
        from module3.budget_fire import footprint
        z = torch.zeros(1,43,20,20)
        z[:,5] = 1
        z[:,14,10,10] = 2
        before = footprint(z)
        z[:,21:25] = -4.
        torch.testing.assert_close(before,footprint(z))

    def test_sparse_specialist_exchanges_instead_of_adding(self):
        from module3.isolated_rank import exchange
        # One previous alert in a large valid area. A stronger specialist peak can replace it.
        chosen = np.zeros(400,bool)
        chosen[10] = True
        x = np.zeros((400,158))
        scores = np.zeros(400)
        specialist = np.zeros(400)
        specialist[60] = 1.
        result = exchange(x,scores,chosen,specialist,.025,.5)
        self.assertEqual(np.flatnonzero(result).tolist(),[60])
        self.assertFalse(exchange(x,scores,chosen & False,specialist,.025,.5).any())

    def test_budget_gate_rejects_extra_alerts_despite_score_increase(self):
        from module3.budget_train import route
        base = dict(F1ProgressionTest.sample(20),native_alerts=200)
        heads = {p:dict(dev=base) for p in ("day","night")}
        extra = dict(F1ProgressionTest.sample(40),native_alerts=201)
        _,decision = route(heads,dict(day=[dict(dev=extra)],night=[]))
        self.assertFalse(decision["passed"])
        self.assertEqual(decision["reason"],"budget")


class CoverageMetricsTest(unittest.TestCase):
    def test_night_gate_strict_and_cost_first(self):
        from module3.coverage_confirm import choose
        def row(i,recall,cost):
            night = dict(auto_recall=recall,auto_alerts=10*i)
            return dict(round=i,cost=cost,validation=dict(main=dict(night=night)))
        records = [row(1,.5,0),row(2,.8,20),row(3,.53,10)]
        self.assertEqual(choose(records)["round"],3)
        self.assertEqual(choose([records[0],row(4,.48,0)])["round"],1)

    def test_calibration_ties_and_unsupported(self):
        from module3.coverage_run import cutoff
        night = record(0,[1,2,4],[.7,.7,.1])
        day = record(0,[None,None,None],[.8,.8,.1],[0])
        day[0]["phase"] = "day"
        examples = [(c,a,None) for c,a,_,_ in (day,night)]
        scores = [day[2],night[2]]
        cuts = cutoff(examples,scores)
        self.assertGreater(cuts["day"],.8)
        self.assertEqual(cuts["night"],.7)
        night[1]["common"][:]=False
        with self.assertRaises(ValueError):
            cutoff(examples,scores)

    def test_spatial_gap_includes_halo(self):
        from module3.coverage_data import intersects
        def window(r):
            return dict(window=dict(row=r,col=0,height=160,width=160))
        self.assertTrue(intersects(window(175),window(0)))
        self.assertFalse(intersects(window(0),window(176)))

    def test_cluster_uncertainty_zero_support_and_repeated_dates(self):
        from module3.coverage_confirm import by_date
        days = [dict(phase="night",weak=2,auto_exact=1,matched_exact=1,fhs_exact=0)]*3
        self.assertIsNone(by_date(days,"day")["interval"])
        self.assertEqual(by_date(days,"night")["matched_minus_fhs"],[.5,.5])

    def test_pair_day_signs_include_ties(self):
        from module3.coverage_audit import monitor_differences
        data = [dict(phase="night",monitor=n,fhs=1) for n in (2,3,1)]
        out = monitor_differences(data,"night")
        self.assertEqual((out["positive"],out["negative"],out["added"]),(2,0,3))
        self.assertEqual(out["p_two_sided"],.5)

    def test_reweighting_excludes_only_unsupported_strata(self):
        from module3.coverage_audit import standardize
        groups = [dict(scope=s,factor="density",level=k,weak=n,exact=h,recall=h/n)
                  for s,k,n,h in [("march_other","A",2,1),("march_other","B",8,8),
                                  ("spatial","A",8,1),("spatial","B",2,2),("spatial","C",3,3)]]
        record = standardize(groups)["density"]
        self.assertEqual((record["covered"],record["excluded"]),(10,3))
        self.assertAlmostEqual(record["held"],.3)
        self.assertAlmostEqual(record["other_adjusted"],.6)

    def test_cross_core_matching_and_zero_budget(self):
        left = record(10, [1, 3], [.1, .5])
        right = record(12, [None], [.9], [0])
        result = evaluate([left, right])
        stats = result["main"]["night"]
        self.assertEqual((stats["weak"], stats["zero_k_weak"], stats["cap"]), (2, 2, 0))
        self.assertEqual((stats["matched_exact"], stats["matched_near"], stats["fhs_near"]), (0, 1, 1))
        self.assertEqual((stats["auto_at_zero"], stats["auto_recall"], stats["auto_excess"]), (1, .5, 1))
        self.assertEqual((stats["auto_near"], stats["auto_bg"]), (2, 1))
        self.assertEqual((stats["faint_ref"], stats["low_ref"], stats["auto_low"]), (1, 1, 1))
        self.assertEqual(result["cases"][0]["col"], 11)
        json.dumps(result, allow_nan=False)

    def test_native_threshold_and_stable_common_order(self):
        item = record(20, [1, 10, None], [.5, .5, .9], [1])
        a = item[1]
        a["common"][0, 2] = False
        a["edge"][0, 0] = a["modis"][0, 0] = True
        a["temporal"][4:6, 0, 0] = 1
        result = evaluate([item])
        stats = result["main"]["night"]
        self.assertEqual((stats["auto_native_alerts"], stats["auto_alerts"]), (3, 2))
        self.assertEqual((stats["matched_edge"], stats["matched_modis"], stats["fhs_all_exact"]), (1, 1, 1))
        self.assertEqual(stats["fhs_exact"], 0)
        self.assertEqual(next(r for r in result["strata"] if r["group"] == ">=2")["weak"], 1)

    def test_no_references(self):
        result = evaluate([record(10, [None], [.8])])
        stats = result["daily"][0]
        self.assertIsNone(stats["auto_recall"])
        self.assertIsNone(stats["auto_modis"])
        self.assertEqual(stats["auto_bg"], 1)
        self.assertEqual(stats["matched_near"], 0)
        json.dumps(result, allow_nan=False)

    def test_duplicate_ownership_and_distinct_scans(self):
        a = record(10, [2], [.8])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            evaluate([a, a])
        b = record(10, [None], [.9], [0], stamp="2024-04-26T18:30:00+00:00")
        result = evaluate([a, b])
        self.assertEqual(len(result["daily"]), 1)
        self.assertEqual(result["daily"][0]["fhs_near"], 0)

    def test_invalid_native_score(self):
        with self.assertRaises(ValueError):
            evaluate([record(10, [None], [np.nan])])

    def test_strict_weak_boundaries(self):
        item = record(10, [0, 10], [.8, .9])
        self.assertEqual(evaluate([item])["main"]["night"]["weak"], 0)
        item[1]["weak"][0, 0] = True
        with self.assertRaisesRegex(ValueError, "FRP"):
            evaluate([item])
