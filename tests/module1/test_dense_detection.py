"""Tests for all-grid features, pooled scan quotas, and the exploratory point catalog."""

import csv
from pathlib import Path
import unittest

import numpy as np

from module1 import consensus
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module3 import dense, dense_evaluation as study


class FullGridTest(unittest.TestCase):
    def test_nonfire_ring_and_masked_time(self):
        valid = np.ones((16,16),bool)
        valid[5,7] = False
        history = np.zeros((8,16,16),dtype="f4")
        heat = np.full(valid.shape,300.)
        cold = np.full((8,8),290.)
        before,n = dense.design(heat,cold,valid,~valid,history)
        heat[5,7] = np.nan
        history[:4] = np.nan
        after,_ = dense.design(heat,cold,valid,~valid,history)
        np.testing.assert_allclose(before,after)
        self.assertEqual(len(before),valid.sum())
        self.assertEqual(n,16)
        self.assertTrue(np.isfinite(after).all())
        history[4,3,3] = 1
        with self.assertRaises(ValueError):
            dense.design(heat,cold,valid,~valid,history)

    def test_core_quota_and_reallocation_no_labels(self):
        def tile(col,k):
            key = dict(scan_utc="2024-03-20T15:30:00+00:00",key="S-NPP_night",window=dict(row=100,col=col))
            valid = np.ones((8,8),bool)
            release = np.zeros_like(valid)
            release[0,:k] = True
            x = {name:np.zeros_like(valid,dtype=float) for name in consensus.SOURCES}
            x.update(native=valid,released=release)
            return key,x,{"guard":np.zeros((8,8))},False
        a,b = tile(40,2),tile(10,0)
        result = study.allocate([a,b],"released",("guard",))
        for name in ("guard_scan","guard_quota"):
            self.assertEqual(result[0][name].sum(),0)
            self.assertEqual(np.flatnonzero(result[1][name]).tolist(),[0,1])
        b[2]["guard"][:] = -1
        result = study.allocate([a,b],"released",("guard",))
        self.assertEqual(result[0]["guard_scan"].sum(),2)
        with self.assertRaises(ValueError):
            study.allocate([a,a],"released",("guard",))
        b[0]["scan_utc"] = "2024-03-21T15:30:00+00:00"
        with self.assertRaises(ValueError):
            study.allocate([a,b],"released",("guard",))

    def test_fixed_threshold_does_not_take_official_quota(self):
        domain = np.ones((8,8),bool)
        a = {name:np.zeros((8,8)) for name in consensus.SOURCES}
        a.update(native=domain,common=domain.copy(),released=np.zeros_like(domain),fhs=np.zeros_like(domain))
        plane = np.ones((8,8))
        plane[3,5] = 2.
        scores = {name:plane for name in dense.MODES}
        cut = {"cutoff":dict.fromkeys(dense.MODES,1.)}
        _,flags,_ = study.decisions(a,scores,cut,"native","fhs")
        self.assertEqual(flags["blend"].sum(),0)
        self.assertEqual(flags["blend_fixed"].sum(),1)
        self.assertTrue(flags["blend_fixed"][3,5])
        a["fhs"][1,:4] = True
        _,other,_ = study.decisions(a,scores,cut,"native","fhs")
        np.testing.assert_array_equal(flags["blend_fixed"],other["blend_fixed"])
        self.assertEqual(other["blend"].sum(),4)


OUT = Path(__file__).resolve().parents[2]/"results/module3"


@unittest.skipUnless((OUT/"data/crossed.json").exists(),"Requires registered paired scans")
class FixedScanTest(unittest.TestCase):
    def test_catalog_and_paired_totals(self):
        file = OUT/"data/crossed.json"
        self.assertEqual(sha256(file),read(OUT/"crossed_summary.json")["data"])
        match = set()
        for panel,groups in read(file)["panels"].items():
            for mode,scans in groups.items():
                for stamp,row in scans.items():
                    methods = row["methods"]
                    self.assertEqual(len({len(v["alarms"]) for v in methods.values()}),1)
                    self.assertEqual(len({v["counts"]["reference"] for v in methods.values()}),1)
                    for v in methods.values():
                        self.assertEqual(v["counts"]["exact"],len(set(row["positive"]) & set(v["alarms"])))
                    if mode=="released":
                        match.update((stamp,v) for v in methods["both"]["alarms"])
        with (OUT/"crossed_2km.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(match),len(rows))
        self.assertEqual(match,{(s["scan_utc"],int(s["row_2km"])*FULL_SIZE+int(s["col_2km"])) for s in rows})
