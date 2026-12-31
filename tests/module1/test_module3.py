"""Regression checks for equal budgets, finite fallbacks, paired statistics and real-scene crops."""

import csv
import itertools
from pathlib import Path
import unittest

import numpy as np

from module1 import consensus, shortlist
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module3 import burden, fusion, parent, protocol, report


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones((16,16),bool)
        self.valid[0,2] = False
        self.maps = {k:np.zeros(self.valid.shape) for k in consensus.SOURCES}
        self.now = np.full(self.valid.shape,295.)
        self.bg = np.full((8,8),285.)
        self.history = np.zeros((8,16,16))
        self.planes = {f"{band}_{name}":np.full(self.valid.shape,t)
                       for band,t in (("07",295.),("13",285.)) for name in (fusion.SR,"bicubic")}

    def features(self):
        return fusion.evidence(self.now,self.bg,self.valid,self.history,self.planes)[0]

    def test_native_ties_zero_and_saturation(self):
        field = self.features()
        for k in (0,1,3,int(self.valid.sum())):
            b = fusion.budget(self.maps,self.valid,k)
            ids,ranks = shortlist.propose(self.maps,self.valid,k)
            self.assertEqual(b.ids[b.pool].tolist(),ids.tolist())
            original = shortlist.top(ids,np.mean(k/(ranks+k),axis=1),k,self.valid)
            for name in ("native","bicubic","sr","sr_open","sr_time"):
                self.assertTrue(np.array_equal(original,fusion.selection(b,field,name,.36)[0]))
            for name in parent.ARMS:
                self.assertTrue(np.array_equal(original,parent.select(b,field,name,.36)[0]))

    def test_missing_and_sign(self):
        self.now[3,3] += 6
        self.planes["13_"+fusion.SR][3,3] -= 2
        field = self.features()
        self.assertGreater(field["res_sr"][3,3],0)
        self.assertGreater(field["bg_sr"][3,3],0)
        np.testing.assert_array_equal(field["sr"],field["res_sr"]+field["bg_sr"])
        np.testing.assert_array_equal(field["sr_time"],field["sr"])
        self.history[0] = np.nan
        np.testing.assert_array_equal(self.features()["sr_time"],field["sr"])
        self.planes["07_bicubic"][3,3] = np.nan
        self.assertEqual(self.features()["res_sr"][3,3],0)
        self.history[4,0,1] = 1
        with self.assertRaises(ValueError):
            self.features()

    def test_expansion_and_parent_conservation(self):
        b = fusion.budget(self.maps,self.valid,1)
        fields = self.features()
        fields["sr"][15,15] = 2.
        fixed = fusion.selection(b,fields,"sr",.36)[0]
        opened = fusion.selection(b,fields,"sr_open",.36)[0]
        self.assertTrue(fixed[0,0] and opened[15,15])
        # The sibling on row two is outside the tied top-eight list and cannot be promoted.
        fields["sr"][1,1] = 2.
        self.assertTrue(parent.select(b,fields,"parent_sr",.36)[0][0,0])
        fields["sr"][0,1] = 2.
        moved = parent.select(b,fields,"parent_sr",.36)[0]
        self.assertTrue(moved[0,1])
        self.assertEqual(moved.sum(),1)
        rng = np.random.default_rng(37)
        for k in (3,18,121):
            maps = {name:rng.normal(size=(16,16)) for name in self.maps}
            b = fusion.budget(maps,self.valid,k)
            fields["sr"] = rng.normal(size=(16,16))
            native = fusion.selection(b,fields,"native",.36)[0]
            corrected = parent.select(b,fields,"parent_sr",.36)[0]
            counts = lambda m:m.reshape(8,2,8,2).sum((1,3))
            np.testing.assert_array_equal(counts(native),counts(corrected))

    def test_same_strength_for_each_control_pair(self):
        t = {"native":{"background_alerts":3}}
        for key,limit in (("sr",.5),("bicubic",.125)):
            t[key] = {str(x):{"background_alerts":3+int(x>limit)} for x in burden.FRACTIONS}
        self.assertEqual(burden.joint_limit(t,"sr","bicubic"),.125)

    def test_day_resampling_matches_explicit_repetitions(self):
        values = np.array([9.,3.,1.,4.])
        dates = np.array([0,1,1,0])
        draws = np.array([np.bincount(z,minlength=3) for z in itertools.product(range(3),repeat=3)])
        obs = report.median_draws(values,dates,draws)
        expected = [np.median(np.repeat(values,w[dates])) if w[2]!=3 else np.nan for w in draws]
        np.testing.assert_allclose(obs,expected,equal_nan=True)

    def test_zero_weak_reference_and_interaction(self):
        terms = report.INTERACTIONS["sr_interaction"]
        totals = {k:[dict.fromkeys((*report.FACTORS,*report.FACTORS.values()),0)] for k in terms}
        for name,row in totals.items():
            row[0].update(reference=10,exact={"sr":6,"res_sr":4,"bg_sr":5,"native":2}[name])
        diff = report.effect(terms,totals,report.weights(1))
        self.assertEqual(diff["exact_delta"],-1)
        self.assertIsNone(diff["weak_exact_pp"])
        self.assertEqual(diff["weak_exact_draws"],0)


DATA = Path(__file__).resolve().parents[2]/"results/module3/data"


@unittest.skipUnless((DATA/"actual_wide/summary.json").exists(),"Requires the documented local AGRI replays")
class RecordedInference(unittest.TestCase):
    def test_label_free_scores_coordinates_and_crop(self):
        lock = read(DATA.parent/"lock.json")
        roster = read(DATA/"cores/march.json")["cases"]
        for case,arm in (("actual_wide","sr"),("actual_day","sr"),("parent_day","parent_sr"),
                         ("bicubic_wide","bicubic")):
            meta = read(DATA/case/"summary.json")
            with (DATA/case/"candidates.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(meta["alerts"],len(rows))
            expected = {}
            for tile in meta["tiles"]:
                c, = [c for c in roster if c["key"].startswith("NOAA-20") and
                      c["core"]==tile["core"] and c["scan_utc"]==meta["scan_utc"]]
                name = c["name"]+".npz"
                self.assertEqual(sha256(DATA/"cores"/name),c["sha256"])
                with np.load(DATA/"cores"/name,allow_pickle=False) as inc:
                    a = dict(inc)
                with np.load(DATA/"temperatures"/name,allow_pickle=False) as inc:
                    fields,_ = protocol.signals(a,dict(inc))
                b = protocol.proposal(a,a["native"],int(a["released"].sum()))
                selector = parent.select if arm in parent.ARMS else fusion.selection
                chosen,score,_ = selector(b,fields,arm,lock["gain"][c["phase"]])
                for y,x in zip(*np.where(chosen),strict=True):
                    expected[y+c["window"]["row"],x+c["window"]["col"]] = (
                        float(score[y,x]),round(float(a["lat"][y,x]),6),round(float(a["lon"][y,x]),6))
            found = {(int(v["row_2km"]),int(v["col_2km"])):tuple(float(v[k]) for k in ("score","latitude","longitude"))
                     for v in rows}
            self.assertEqual(len(found),len(rows))
            self.assertEqual(found,expected)
            if case=="actual_wide":
                with (DATA/"actual_crop/candidates.csv").open(encoding="utf-8-sig") as f:
                    cropped = list(csv.DictReader(f))
                self.assertEqual(cropped,[v for v in rows if 1696<=int(v["row_2km"])<1760
                                          and 2368<=int(v["col_2km"])<2496])
