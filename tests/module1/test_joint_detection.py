"""Checks for the end-to-end detection gradient, release quotas and raw 2 km placement."""

import csv
from pathlib import Path
import unittest

import numpy as np
import torch

from module1 import consensus
from module1.observations import FULL_SIZE
from module1.viirs_clear_support import sha256
from module2.ranking_replay import read
from module3 import feature_path, fusion, joint, joint_study, quota


class JointTrainingTest(unittest.TestCase):
    def test_soft_budget_and_threshold_gradient(self):
        x = torch.tensor([-1.,-.4,.1,.2,.25,1.],dtype=torch.float64,requires_grad=True)
        for k in (0,1,3,6):
            p = quota.relaxed(x,k)
            self.assertAlmostEqual(float(p.sum().detach()),k,places=6)
            torch.testing.assert_close(quota.relaxed(x+4.,k),p,rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(torch.autograd.grad(p.sum(),x)[0].numpy(),0.,atol=1e-8)
        self.assertTrue(torch.autograd.gradcheck(lambda t:quota.relaxed(t,2),(x,),eps=1e-4,atol=1e-4))
        with self.assertRaises(ValueError):
            quota.relaxed(x,7)

    def test_detection_only_gradient_and_parent_conservation(self):
        torch.manual_seed(17)
        heat = torch.full((1,1,16,16),291.)
        heat[0,0,8,8] += 6.
        net = torch.nn.Conv2d(1,4,1,bias=False)
        with torch.no_grad():
            net.weight.copy_(torch.tensor([.99,1.,1.01,1.]).view_as(net.weight))
        coarse = torch.full((1,1,8,8),6.)
        raw = torch.pixel_shuffle(net(coarse),2)
        sr = joint.project(raw,coarse)
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(sr,2),coarse)
        yes = torch.ones_like(heat,dtype=torch.bool)
        truth = torch.zeros_like(yes)
        truth[:,:,8,8] = True
        fields = dict(heat=heat,parent=heat*0+290.,valid=yes,static=torch.randn(1,19,16,16),
                      skip=heat*0,pool=yes,truth=truth,weak=truth,bg=~truth,
                      lut=torch.linspace(300.,270.,31)[None],scale=torch.tensor([-.1]),offset=torch.tensor([7.]))
        temp = joint.to_bt(sr,fields)
        for detach in (True,False):
            head = joint.Detector()
            residual = head(fields,temp.detach() if detach else temp)
            loss = joint.objective(residual,fields,"joint")[1]
            g = torch.autograd.grad(loss,net.weight,allow_unused=True)[0]
            if detach:
                self.assertIsNone(g)
            else:
                self.assertTrue(torch.isfinite(g).all())
                self.assertGreater(float(g.norm()),0.)

    def test_zero_k_tie_order_and_native_fallback(self):
        valid = np.ones((8,12),bool)
        valid[0,0] = False
        maps = {k:np.zeros(valid.shape) for k in consensus.SOURCES}
        for k in (0,1,4,95):
            b = fusion.budget(maps,valid,k)
            native = joint.select(b,None,0.)[0]
            self.assertEqual(int(native.sum()),k)
            np.testing.assert_array_equal(native, fusion.selection(b,{},"native",0.)[0])
            self.assertFalse(native[0,0])
        t = {"native":dict(exact=3,weak_exact=2,one_cell=5,background_alerts=2),
             "joint":dict(exact=4,weak_exact=3,one_cell=5,background_alerts=3)}
        sel = joint_study.choose("night",t,t,{"native":("native",0.),"joint":("joint",1.)})
        self.assertEqual(sel["selected"],("native",0.))

    def test_centered_head_ignores_constant_shift_and_removes_hook(self):
        torch.manual_seed(9)
        head = feature_path.Detector()
        bt = torch.ones(1,1,12,12)*290
        fields = dict(parent=bt,heat=bt,static=torch.randn(1,19,12,12),valid=torch.ones_like(bt,dtype=torch.bool))
        h = torch.randn(1,64,12,12,requires_grad=True)
        y = head(fields,bt,h)
        with torch.no_grad():
            head.logit[-1].bias.add_(3.)
        torch.testing.assert_close(y,head(fields,bt,h),atol=2e-6,rtol=2e-5)
        self.assertGreater(float(torch.autograd.grad(y[0,0,4,6],h)[0].norm()),0.)
        self.assertFalse(head.logit._forward_hooks)


OUT = Path(__file__).resolve().parents[2]/"results/module3"
DATA = OUT/"data"


@unittest.skipUnless((DATA/"features_2km.npz").exists(),"Requires local joint replay products")
class JointProductsTest(unittest.TestCase):
    def test_gradient_and_fit_identities(self):
        fit = read(OUT/"joint_fit.json")
        self.assertEqual(len(set(t["init_head"] for t in fit["arms"].values())),1)
        self.assertEqual(len(fit["train"]),48)
        self.assertEqual(len({x["utc"][:10] for x in fit["train"]}),6)
        for method,row in fit["arms"].items():
            self.assertEqual(sha256(DATA/"joint"/(method+".pt")),row["weights"])
            for v in row["gradient_probe"]["classification_gradients"].values():
                self.assertEqual(v>0,method!="detached")
        self.assertEqual(read(OUT/"quota_lock.json")["arms"]["detached"]["quota_input_grad"],0.)
        self.assertGreater(read(OUT/"quota_lock.json")["arms"]["joint"]["quota_input_grad"],0.)
        self.assertEqual(read(OUT/"feature_lock.json")["arms"]["detached"]["classification_input_gradient"],0.)
        self.assertGreater(read(OUT/"feature_lock.json")["arms"]["joint"]["classification_input_gradient"],0.)

    def test_assembly_from_independent_raw_inference(self):
        for arm,names in (("joint",("joint_day",)),("features",("features_night","features_day","features_crop"))):
            receipt = read(OUT/(arm+"_product.json"))
            for file,digest in receipt["files"].items():
                self.assertEqual(sha256((DATA if file.endswith(".npz") else OUT)/file),digest)
            with np.load(DATA/(arm+"_2km.npz"),allow_pickle=False) as dataset:
                t,y,x = np.nonzero(dataset["fire"]==1)
                times,origins = dataset["scan_utc"],dataset["origin"]
                with (OUT/(arm+"_2km.csv")).open(encoding="utf8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows),len(t))
                self.assertEqual(set(zip(times[t],y+origins[t,0],x+origins[t,1])),
                                 {(v["scan_utc"],int(v["row_2km"]),int(v["col_2km"])) for v in rows})
                np.testing.assert_array_equal(dataset["fire"]==255,dataset["native_fire"]==255)
                for name in names:
                    with np.load(DATA/name/"fire_2km.npz",allow_pickle=False) as region:
                        y0,x0 = region["origin"]
                        h,w = region["fire"].shape
                        indices = [i for i,(y,x) in enumerate(origins) if times[i]==region["scan_utc"]
                                   and y0-128<y<y0+h and x0-128<x<x0+w]
                        for key in ("fire","native_fire","score","phase","cloud_edge","latitude","longitude","line_time_s"):
                            expected = np.empty((h,w),dtype=region[key].dtype)
                            count = 0
                            frames = dataset[key]
                            for i in indices:
                                dy,dx = origins[i]-(y0,x0)
                                u,v,r,s = max(dy,0),min(dy+128,h),max(dx,0),min(dx+128,w)
                                expected[u:v,r:s] = frames[i,u-dy:v-dy,r-dx:s-dx]
                                count += (v-u)*(s-r)
                            self.assertEqual(count,h*w)
                            np.testing.assert_array_equal(region[key],expected)

    def test_quota_output(self):
        panel = read(DATA/"quota_march.json")["panels"]["NOAA-20_night"]["released"]
        with np.load(DATA/"quota_night/fire_2km.npz",allow_pickle=False) as a:
            row,col = a["origin"]
            ny,nx = a["fire"].shape
            y,x = np.nonzero(a["fire"]==1)
            expected = panel[str(a["scan_utc"])]["methods"]["joint"]["alarms"]
            self.assertEqual(set((y+row)*FULL_SIZE+x+col),
                             {k for k in expected if row<=k//FULL_SIZE<row+ny and col<=k%FULL_SIZE<col+nx})
