"""Task SR should preserve parent radiance, native quotas and the original center coordinates."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from module1 import consensus
from module1.observations import FULL_SIZE, Window
from module1.reference import project_grid
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module3 import competition, fusion, product, task_rank, task_sr


class TestTask(unittest.TestCase):
    def test_projection_gradient_conservation_and_low_signal(self):
        coarse = torch.tensor([[.03,1.],[6.,10.]])
        raw = (torch.arange(16,dtype=torch.float32)/7).reshape(4,4).requires_grad_()
        full = task_sr.project(raw,coarse)
        projected = full.reshape(2,2,2,2).mean((1,3))
        torch.testing.assert_close(projected,coarse)
        self.assertGreaterEqual(float(full.min().detach()),-1e-6)
        self.assertLessEqual(float((full-coarse.repeat_interleave(2,0).repeat_interleave(2,1)).abs().max().detach()),
                             task_sr.DETAIL_LIMIT+1e-6)
        full[1,3].backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(raw.grad.abs().sum(),0.)

    def test_lut_and_competition(self):
        rad = torch.tensor([1.5,2.],requires_grad=True)
        value = task_sr.temperature(rad,-1.,3.,torch.tensor([330.,300.,290.,280.]))
        torch.testing.assert_close(value,torch.tensor([295.,300.]))
        value.sum().backward()
        self.assertEqual(float(rad.grad[0]),10.)
        shape = (16,16)
        a = dict(native=np.ones(shape,bool),positive=np.zeros(shape,bool),weak=np.zeros(shape,bool))
        a["positive"][4,5:7] = True
        a["weak"][4,5] = True
        i,j,w = task_sr.competition(dict(phase="night"),a,{})
        self.assertEqual(len(i),14)
        self.assertFalse(a["positive"].flat[j].any())
        self.assertEqual(set(w),{1.,3.})
        with self.assertRaises(ValueError):
            task_sr.sample(None,dict(stage="development"),a,{})

    def test_zero_scoring_and_finite_fallback(self):
        valid = np.ones((16,16),bool)
        maps = {k:np.ones(valid.shape) for k in consensus.SOURCES}
        planes = {k:np.full(valid.shape,np.nan) for k in task_rank.LEVELS}
        for k in (0,1,12,256):
            b = fusion.budget(maps,valid,k)
            e = task_rank.observe(b,maps,np.full(valid.shape,300.),np.full((8,8),290.),
                                  valid,np.zeros((8,*valid.shape)),~valid,planes)
            values = task_rank.score(e,{},band="task",strength=.12)
            native = fusion.selection(b,{},"native",0.)[0]
            self.assertTrue(np.array_equal(task_rank.select(e,b,values)[0],native))
            self.assertEqual(native.sum(),k)
            self.assertTrue(np.isfinite(competition.cues(b,e,valid)).all())

    def test_monotone_and_strict_fallback(self):
        x = np.ones((20,12))
        x[:,1] = -1.
        beta = competition.constrained(x,np.ones(20))
        self.assertTrue(np.all(np.asarray(beta)>=0.))
        self.assertAlmostEqual(sum(beta),1.)
        self.assertEqual(beta[1],0.)
        counts = {"0":dict(exact=7,weak_exact=3,one_cell=9,background_alerts=2),
                  "1":dict(exact=8,weak_exact=4,one_cell=9,background_alerts=3)}
        selected,allowed = competition.choose(counts,counts,"night")
        self.assertEqual(allowed,["0"])
        self.assertEqual(selected["mix"],0.)
        self.assertFalse(selected["use_c13"])

    def test_invalid_unseen_and_duplicate_cell(self):
        win = Window(0,0,16,16)
        grid = product.FireGrid(win)
        valid = np.zeros((16,16),bool)
        valid[3,4] = True
        off = np.zeros_like(valid)
        plane = np.zeros((16,16))
        def add():
            grid.append(win,"night",valid,off,off,plane,plane,plane,off,np.arange(16))
        add()
        self.assertEqual(grid.data["fire"][3,4],0)
        self.assertEqual(grid.data["fire"][0,0],255)
        with self.assertRaises(ValueError):
            add()
        with TemporaryDirectory() as tmp:
            info = grid.save(Path(tmp)/"grid.npz",[],"2024-03-25T19:00:00+00:00")
            self.assertEqual((info["alerts"],info["valid"],info["missing"]),(0,1,255))

    def test_threshold_can_issue_an_alert_in_a_zero_native_budget(self):
        win = Window(0,0,16,16)
        grid = product.FireGrid(win)
        native = np.zeros((16,16),bool)
        active = native.copy()
        active[0,1] = True
        plane = np.zeros((16,16))
        args = (win,"night",~native,active,native,plane,plane,plane,native,np.arange(16))
        with self.assertRaisesRegex(ValueError,"core budget"):
            grid.append(*args)
        grid.append(*args,match_native_budget=False)
        np.testing.assert_array_equal(grid.data["fire"],active)
        np.testing.assert_array_equal(grid.data["native_fire"],native)


OUT = Path(__file__).resolve().parents[2]/"results/module3"
DATA = OUT/"data"


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cells(rows):
    return {int(row["row_2km"])*FULL_SIZE+int(row["col_2km"]) for row in rows}


@unittest.skipUnless(all((DATA/("dense_"+phase)/"summary.json").exists() for phase in ("day","night")),
                     "Requires both local full-grid raw-scene smoke tests")
class TestDenseOutputs(unittest.TestCase):
    def test_matched_and_threshold_grids_match_registered_cells(self):
        panels = read(DATA/"dense_march.json")["panels"]
        lock = OUT/"dense_lock.json"
        cutoff = read(lock)["phases"]["night"]["calibration"]["cutoff"]["blend"]
        for phase,method,point in (("day","blend","native_k"),("night","blend_fixed","threshold")):
            with self.subTest(phase=phase):
                folder = DATA/("dense_"+phase)
                receipt = read(folder/"summary.json")
                summary,window = receipt["product"],receipt["window"]
                replay = panels["NOAA-20_"+phase]["released"][receipt["scan_utc"]]["methods"]
                self.assertEqual(summary["operating_point"],point)
                self.assertEqual(summary["dense_lock"],sha256(lock))
                rows = records(folder/"candidates.csv")
                self.assertEqual({r["cutoff"] for r in rows},{str(cutoff) if point=="threshold" else ""})
                if point=="threshold":
                    self.assertTrue(all(float(r["score"])>cutoff for r in rows))
                    self.assertNotEqual(summary["alerts"],summary["native_alerts"])
                raster = folder/"fire_2km.npz"
                self.assertEqual(sha256(raster),summary["sha256"])
                with np.load(raster,allow_pickle=False) as grid:
                    np.testing.assert_array_equal(grid["fire"]==255,grid["native_fire"]==255)
                    for key,layer in ((method,"fire"),("native","native_fire")):
                        y,x = np.nonzero(grid[layer]==1)
                        actual = set((y+window["row"])*FULL_SIZE+x+window["col"])
                        expected = {v for v in replay[key]["alarms"]
                                    if window["row"]<=v//FULL_SIZE<window["row"]+window["height"]
                                    and window["col"]<=v%FULL_SIZE<window["col"]+window["width"]}
                        self.assertEqual(actual,expected)
                        if layer=="fire":
                            self.assertEqual(cells(rows),expected)
                            self.assertEqual(len(rows),len(expected))


@unittest.skipUnless((DATA/"product_native/fire_2km.npz").exists(),"Requires the local raw-scene smoke tests")
class TestOutputs(unittest.TestCase):
    def test_label_free_against_scoring(self):
        for kind,settings in (
            ("task",{"product_day":"selected","product_night":"bg_task","selected_day":"selected",
                     "fine_day":"native","task_night":"rank_task","product_native":"native"}),
            ("competition",{"mono_night":"mono_uniform"})):
            panels = read(DATA/(kind+"_march.json"))["panels"]
            for name,method in settings.items():
                folder = DATA/name
                receipt = read(folder/"summary.json")
                rows = records(folder/"candidates.csv")
                scan = panels["NOAA-20_"+rows[0]["phase"]]["released"][receipt["scan_utc"]]
                w = receipt["window"]
                wanted = {v for v in scan["methods"][method]["alarms"]
                          if w["row"]<=v//FULL_SIZE<w["row"]+w["height"]
                          and w["col"]<=v%FULL_SIZE<w["col"]+w["width"]}
                self.assertEqual(cells(rows),wanted)
                self.assertEqual(len(wanted),len(rows))
                if name.startswith("product_"):
                    self.assertEqual(sha256(folder/"fire_2km.npz"),receipt["product"]["sha256"])
                    with np.load(folder/"fire_2km.npz",allow_pickle=False) as grid:
                        i,j = np.nonzero(grid["fire"]==1)
                        self.assertEqual(set((i+w["row"])*FULL_SIZE+j+w["col"]),wanted)
                        self.assertEqual(np.count_nonzero(grid["fire"]==255),receipt["product"]["missing"])
                        np.testing.assert_array_equal(grid["score"][i,j],[float(v["score"]) for v in rows])

    def test_offset_does_not_move_primary_detection(self):
        changed = records(DATA/"fine_day/candidates.csv")
        original = records(DATA/"product_native/candidates.csv")
        self.assertEqual(len(original),96)
        for raw,located in zip(original,changed,strict=True):
            for key in ("row_2km","col_2km","latitude","longitude","score","line_utc"):
                self.assertEqual(raw[key],located[key])
            self.assertLessEqual(max(abs(float(located[k])) for k in ("offset_row","offset_col")),.35)
        y,x = project_grid(np.array([float(v["estimated_longitude"]) for v in changed]),
                           np.array([float(v["estimated_latitude"]) for v in changed]),"1050")
        self.assertTrue(np.isfinite([y,x]).all())
        self.assertTrue(np.max(np.abs(y-np.array([int(v["row_2km"]) for v in changed])))<.5)
        self.assertTrue(np.max(np.abs(x-np.array([int(v["col_2km"]) for v in changed])))<.5)

    def test_cross_core_crop(self):
        with np.load(DATA/"product_night/fire_2km.npz") as full, np.load(DATA/"product_crop/fire_2km.npz") as sub:
            for field in ("fire","native_fire","score","latitude","longitude","line_time_s","cloud_edge","phase"):
                np.testing.assert_array_equal(full[field][32:96,64:192],sub[field])
        self.assertEqual(records(DATA/"product_crop/candidates.csv"),
            [row for row in records(DATA/"product_night/candidates.csv")
             if 1696<=int(row["row_2km"])<1760 and 2368<=int(row["col_2km"])<2496])

    def test_registered_catalog(self):
        meta = read(OUT/"product_2km.json")
        for name,expected in meta["files"].items():
            self.assertEqual(sha256((DATA if name.endswith(".npz") else OUT)/name),expected)
        with np.load(DATA/"fire_2km.npz",allow_pickle=False) as f:
            origin,times = f["origin"],f["scan_utc"]
            self.assertEqual(f["fire"].shape,(392,128,128))
            for name,layer in (("native_2km","native_fire"),("fire_2km","fire")):
                rows = records(OUT/(name+".csv"))
                table = {(s["scan_utc"],int(s["row_2km"]),int(s["col_2km"])) for s in rows}
                t,y,x = np.where(f[layer]==1)
                self.assertEqual(len(rows),len(table))
                self.assertEqual(len(t),len(rows))
                self.assertEqual(table,set(zip(times[t],y+origin[t,0],x+origin[t,1])))
            np.testing.assert_array_equal(f["native_fire"]==255,f["phase"]==0)
            np.testing.assert_array_equal(f["fire"]==255,f["phase"]==0)
