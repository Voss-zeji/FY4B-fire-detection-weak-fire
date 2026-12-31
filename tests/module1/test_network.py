"""GPU checks for the Module 1 dual-scale architecture and Unknown mask."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from module1.learn import pu_risk
from module1.control_calibration import relative_scores
from module1.network import DualScaleFireNet, masked_focal_loss
from module1.native_models import METHODS, contrasts, learned_scores, signal_support
from module1.native_sampling import overlaps
from module1.native_validation import choose_candidate, choose_model, guarded_ranks, measure
from module1.observations import Window
from module1.rule import parse_utc
from module1.supervised import (ARCHITECTURE_ARMS, ARCHITECTURE_DEFAULT, LOSS_ARMS, TRAINING_DATA_ARMS,
                               Sample, assess, clm_edge_scores, draw_patches, encode_temporal_residuals, evaluate_weak_confirmation,
                               fine_with_temporal,
                               paired_architecture, paired_temporal_unet, paired_unet, patch_loss,
                               phase_weights, validate_regions)


class NetworkTests(unittest.TestCase):
    def test_ranking_never_forces_an_alarm_in_a_cold_scene(self):
        valid = np.ones((12, 12), bool)
        values = np.arange(valid.size, dtype="f4").reshape(valid.shape)
        relative = dict(relative_consensus=values, nearby_consensus=values, relative_peak=values)
        signal = np.ones_like(values)
        for field in guarded_ranks(relative, signal, valid).values():
            self.assertTrue(np.isneginf(field).all())
        signal[4, 5] = 4.
        signal[4, 6] = 2.
        valid[4, 6] = False
        for field in guarded_ranks(relative, signal, valid).values():
            self.assertEqual(np.isfinite(field).sum(), 1)
            self.assertTrue(np.isfinite(field[4, 5]))

    def test_scene_adjustment_ignores_invalid_cells_and_uses_current_phase(self):
        hot = np.arange(100, dtype="f4").reshape(10, 10)
        valid = hot > 4
        fields = dict(physical=-hot, cross=hot, logistic=hot, fusion=hot)
        base = relative_scores(fields, valid, "day")
        self.assertGreater(base["relative_peak"][9, 9], 0)
        self.assertLess(relative_scores(fields, valid, "night")["relative_peak"][9, 9], 0)
        altered = {k: np.where(valid, v, 10000.) for k, v in fields.items()}
        for key, score in relative_scores(altered, valid, "day").items():
            np.testing.assert_array_equal(score, base[key])
            self.assertTrue(np.isneginf(score[~valid]).all())

    def test_operating_point_is_chosen_on_fixed_support_and_budget(self):
        arms = {name: {"1000": {"cutoff": 1., "holdout": dict(positive=40, background=10000,
                                                            exact=5, one_cell=7, false_alerts=8)},
                       "5000": {"cutoff": .3}} for name in METHODS}
        arms["swin_unet"]["1000"]["holdout"].update(exact=30, one_cell=31, false_alerts=11)
        arms["temporal_unet"]["1000"]["holdout"].update(exact=6, one_cell=8, false_alerts=9)
        plan = choose_model(arms, "night", .6)
        self.assertEqual(plan["method"], "temporal_unet")
        self.assertEqual(plan["cutoffs"]["selected"], 1.)
        arms["swin_unet"]["500"] = {"cutoff": 1.5, "holdout": dict(positive=40, background=10000,
                                                                  exact=8, one_cell=12, false_alerts=9)}
        tuned = choose_model(arms, "night", .6)
        self.assertEqual((tuned["method"], tuned["calibration_ppm"]), ("swin_unet", 500))
        self.assertEqual(tuned["cutoffs"]["selected"], 1.5)
        self.assertEqual(tuned["cutoffs"]["swin_unet"], 1.)
        arms["forest"]["1000"]["holdout"]["positive"] -= 1
        with self.assertRaisesRegex(ValueError, "denominators differ"):
            choose_model(arms, "night", .6)

    def test_spatial_rank_uses_same_footprint_for_background_and_positives(self):
        field = np.zeros((8, 8), dtype="f4")
        field[2, 3] = 5
        pos = np.zeros_like(field, dtype=bool)
        pos[2, 2] = True
        controls = np.zeros_like(pos)
        controls[6:, 6:] = True
        diagnostic = signal_support(field, np.ones_like(pos), controls, {"fire": pos})
        self.assertEqual(diagnostic["center"]["reference"]["fire"]["mean_background_percentile"], .5)
        self.assertEqual(diagnostic["peak_3x3"]["reference"]["fire"]["mean_background_percentile"], 1.)
        field[5, 5] = 5
        diagnostic = signal_support(field, np.ones_like(pos), controls, {"fire": pos})
        self.assertEqual(diagnostic["peak_3x3"]["reference"]["fire"]["mean_background_percentile"], .875)

    def test_deployment_scoring_needs_no_catalog_fields(self):
        frame = SimpleNamespace(fine=np.ones((13, 16, 16), "f4"), coarse=np.ones((6, 8, 8), "f4"),
                                eligible=np.ones((16, 16), bool))
        temporal = np.zeros((8, 16, 16), "f4")
        self.assertFalse(contrasts(frame, temporal)[1].any())
        model = SimpleNamespace(predict_proba=lambda x: np.full((len(x), 2), .5))
        output = learned_scores(frame, temporal, {"weights": [0.] * 17, "bias": 1.}, {}, model)
        self.assertTrue((output["forest"] == .5).all())
        self.assertTrue((output["logistic"] == 1.).all())

    def test_spatial_supplement_excludes_intersecting_windows(self):
        base = Window(100, 200, 240, 240)
        self.assertTrue(overlaps(base, Window(338, 438, 192, 192)))
        self.assertFalse(overlaps(base, Window(340, 200, 192, 192)))

    def test_cloud_buffer_selection_obeys_budget_and_keeps_calibration_cutoff(self):
        def arm(exact, one_cell, alerts, cutoff):
            counts = dict(exact=exact, one_cell=one_cell, false_alerts=alerts,
                          background=10000, positive=100)
            return {"1000": {"cutoff": cutoff, "holdout": {"totals": counts}},
                    "5000": {"cutoff": cutoff - 1}, "existing_locked": {"cutoff": 0.}}

        arms = {"physical": arm(20, 27, 11, 2), "clm_edge_1": arm(14, 23, 10, 3),
                "clm_edge_2": arm(14, 23, 5, 4), "compact_peak": arm(14, 20, 8, 7),
                "rule_margin": arm(11, 12, 8, 8), "spatial": arm(15, 25, 4, 9)}
        plan = choose_candidate(arms, "day")
        self.assertEqual((plan["radius"], plan["cutoffs"]["selected"]), (1, 3))
        self.assertEqual(plan["cutoffs"]["cross"], 7)
        self.assertEqual(choose_candidate(arms, "night")["cutoffs"]["cross"], 8)
        for a in arms.values():
            a["1000"]["holdout"]["totals"]["false_alerts"] = 11
        plan = choose_candidate(arms, "night")
        self.assertFalse(plan["development_budget_met"])
        self.assertEqual(plan["radius"], 0)
        arms["clm_edge_1"]["1000"]["holdout"]["totals"]["positive"] -= 1
        with self.assertRaisesRegex(ValueError, "denominators"):
            choose_candidate(arms, "day")

    def test_independent_metrics_keep_suppressed_positives_and_empty_support(self):
        empty = np.zeros((4, 4), bool)
        fires = empty.copy()
        fires[1, 1:3] = True
        alert = empty.copy()
        alert[1, 1] = True
        result = measure(alert, ~fires, {"high": empty, "broad": fires})
        self.assertEqual(result["background"], 14)
        self.assertFalse(result["reference"]["high"]["supported"])
        self.assertEqual(result["reference"]["broad"]["one_cell"], 1)
        self.assertEqual(measure(empty, ~fires, {"high": fires})["reference"]["high"]["positive"], 2)
        self.assertIsNone(measure(alert, empty, {"high": fires})["background_rate"])

    def test_cloud_edge_buffer_projects_native_clm_cells_to_four_child_scores(self):
        score = np.full((14, 14), 2., dtype="f4")
        excluded = np.zeros((7, 7), dtype=bool)
        excluded[3, 3] = True
        methods = clm_edge_scores(score, excluded)
        for radius, width in ((1, 6), (2, 10)):
            finite = np.isfinite(methods[f"clm_edge_{radius}"])
            expected = np.ones((14, 14), dtype=bool)
            lower = (3 - radius) * 2
            expected[lower:lower + width, lower:lower + width] = False
            np.testing.assert_array_equal(finite, expected)
        np.testing.assert_array_equal(score, np.full((14, 14), 2.))
        with self.assertRaisesRegex(ValueError, "complete footprint"):
            clm_edge_scores(score[:13], excluded)

    def test_confirmation_uses_calibration_cutoffs_and_abstains_on_missing_prior(self):
        shape = (2, 600)
        positive = np.zeros(shape, bool)
        positive[0, 0] = True
        eligible = np.ones(shape, bool)

        def sample(stamp, score, preceding):
            frame = SimpleNamespace(scan=stamp, eligible=eligible, positive=positive,
                                    frp=np.full(shape, 5.), baseline={"physical": score})
            return Sample(frame, ~positive, ~positive, preceding_physical=preceding)

        empty_prior = np.full(shape, -np.inf, dtype="f4")
        calibration = sample("calibration", np.arange(1200, dtype="f4").reshape(shape), empty_prior)
        score = np.zeros(shape, dtype="f4")
        score[0, 0] = 1196
        supported = empty_prior.copy()
        supported[0, 0] = 1195
        result = evaluate_weak_confirmation([calibration], [sample("first", score, empty_prior),
                                                            sample("second", score, supported)])
        self.assertEqual(result["cutoffs"], {"weak": 1194., "strong": 1198.})
        policies = result["policies"]
        self.assertEqual(policies["weak_immediate"]["holdout"]["totals"]["exact"], 2)
        self.assertEqual([r["exact"] for r in policies["weak_two_frame"]["holdout"]["scans"]], [0, 1])
        self.assertEqual(policies["strong_only"]["holdout"]["totals"]["exact"], 0)

    def test_temporal_inputs_pair_initial_weights_and_preserve_missing_masks(self):
        fine = np.ones((13, 12, 12), dtype="f4")
        coarse = torch.ones(1, 6, 6, 6)
        residuals = np.zeros((4, 12, 12), dtype="f4")
        residuals[:, 0, 0] = [8., 0., np.nan, np.inf]
        temporal = encode_temporal_residuals(residuals)
        np.testing.assert_array_equal(temporal[:, 0, 0], [1, 0, 0, 0, 1, 1, 0, 0])
        sample = Sample(SimpleNamespace(fine=fine), np.zeros((12, 12), bool), np.zeros((12, 12), bool),
                        temporal_fine=temporal)
        appended = fine_with_temporal(sample, False)
        replaced = fine_with_temporal(sample, True)
        np.testing.assert_array_equal(replaced[4:6], 0.)
        np.testing.assert_array_equal(appended[:13], fine)
        np.testing.assert_array_equal(replaced[6:], appended[6:])
        np.testing.assert_array_equal(fine[4:6], 1.)

        base = paired_unet(913, False).eval()
        stack = paired_temporal_unet(913).eval()
        torch.testing.assert_close(stack.fine2[0].weight[:, :13], base.fine2[0].weight, rtol=0, atol=0)
        self.assertEqual(int(torch.count_nonzero(stack.fine2[0].weight[:, 13:])), 0)
        with torch.inference_mode():
            torch.testing.assert_close(stack(torch.from_numpy(appended[None]), coarse),
                                       base(torch.from_numpy(fine[None]), coarse))

    def test_vza_support_counts_include_hard_vetoed_references(self):
        positive = np.array([[True, False], [False, True]])
        background = ~positive
        high_view = np.array([[False, False], [True, True]])
        frame = SimpleNamespace(scan="scan", eligible=np.ones_like(positive), positive=positive,
                                frp=np.full((2, 2), 20.), baseline={"c13_hard": np.array([[1., 2.], [3., -np.inf]])})
        sample = Sample(frame, background, background, high_view=high_view)
        totals = assess([sample], "c13_hard", 0.)["totals"]
        self.assertEqual(totals["by_vza"], {
            "<45": {"positive": 1, "background": 1, "finite_score_positive": 1, "false_alerts": 1, "alerts": 2, "exact": 1},
            ">=45": {"positive": 1, "background": 1, "finite_score_positive": 0, "false_alerts": 1, "alerts": 1, "exact": 0},
        })
        self.assertEqual((totals["positive"], totals["exact"], totals["background"]), (2, 1, 2))

    def test_locked_vza_cutoffs_route_each_pixel_with_strict_exceedance(self):
        positive = np.array([[True, False], [False, True]])
        background = ~positive
        high_view = np.array([[False, False], [True, True]])
        frame = SimpleNamespace(scan="scan", eligible=np.ones_like(positive), positive=positive,
                                frp=np.full((2, 2), 20.), baseline={"physical": np.array([[2., 1.], [3., 2.]])})
        sample = Sample(frame, background, background, high_view=high_view)
        totals = assess([sample], "physical", (1., 2.))["totals"]
        self.assertEqual((totals["exact"], totals["false_alerts"]), (1, 1))
        self.assertEqual(totals["by_vza"]["<45"]["exact"], 1)
        self.assertEqual(totals["by_vza"][">=45"]["exact"], 0)

    def test_training_data_options_pair_ring_and_patch_center_draws(self):
        labels = np.zeros((256, 256), dtype="i1")
        points = np.array([[122, 123], [136, 134]])
        categories = tuple([(None, labels, points, points, points)] for _ in range(3))
        state = np.random.default_rng(913).bit_generator.state

        def origins(name):
            return [(i, j) for _, _, i, j in draw_patches(categories, state, 20, TRAINING_DATA_ARMS[name])]

        baseline = origins("unet")
        self.assertEqual(origins("unet_ring_full"), baseline)
        self.assertEqual(origins("unet_ring_soft"), baseline)
        self.assertEqual(origins("unet_patch128"), [(i - 32, j - 32) for i, j in baseline])

    def test_pixel_weights_scale_background_and_preserve_unknown_gradient(self):
        logits = torch.zeros(4, requires_grad=True)
        labels = torch.tensor([0, 0, -1, 0])
        hard = torch.tensor([False, True, True, True])
        weights = torch.tensor([1., .25, 9., 0.])
        masked_focal_loss(logits, labels, hard, gamma=0, pixel_weights=weights).backward()
        torch.testing.assert_close(logits.grad, torch.tensor([1/3, 1/6, 0., 0.]))
        with self.assertRaisesRegex(ValueError, "Pixel weights"):
            masked_focal_loss(logits, labels, pixel_weights=weights[:1])

    def test_architecture_arms_preserve_native_grid_and_pair_compatible_weights(self):
        baseline = paired_unet(913, False)
        reference = baseline.state_dict()
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), 815681)
        noise = torch.Generator().manual_seed(913)
        fine = torch.randn(1, 13, 22, 18, generator=noise)
        coarse = torch.randn(1, 6, 11, 9, generator=noise)
        initial_scores = {}
        for name, change in ARCHITECTURE_ARMS.items():
            with self.subTest(architecture=name):
                settings = ARCHITECTURE_DEFAULT | change
                native = paired_architecture(913, settings).eval()
                for key, value in native.state_dict().items():
                    if key in reference and value.shape == reference[key].shape:
                        torch.testing.assert_close(value, reference[key], rtol=0, atol=0)
                adapter = DualScaleFireNet(fine_stride=2, **settings).eval()
                adapter.load_state_dict(native.state_dict())
                with torch.inference_mode():
                    prediction = native(fine, coarse)
                    expanded = adapter(torch.zeros(1, 13, 44, 36), coarse)
                self.assertEqual(prediction.shape, (1, 1, 22, 18))
                self.assertEqual(expanded.shape, prediction.shape)
                self.assertTrue(bool(torch.isfinite(prediction).all() & torch.isfinite(expanded).all()))
                initial_scores[name] = prediction
        torch.testing.assert_close(initial_scores["unet_concat"], initial_scores["unet_film"], rtol=0, atol=0)

    def test_shared_and_separate_weights_train_on_identical_patches_per_phase(self):
        training = {}
        for phase, position in (("day", (30, 30)), ("night", (60, 60))):
            positive = np.zeros((96, 96), dtype=bool)
            positive[position] = True
            hard = np.zeros_like(positive)
            hard[:15, :15] = True
            training[phase] = [Sample(SimpleNamespace(positive=positive, scan=phase), ~positive, hard)]

        def record(patches, seed):
            centers = [(s.frame.scan, i, j) for s, _, i, j in patches]
            return centers, {"seed": seed}

        with patch("module1.supervised.train_patches", side_effect=record):
            arms, _ = phase_weights(training, 20, 913)
        self.assertEqual(len(arms["shared"]), 40)
        self.assertGreater(len(set(arms["day"])), 1)
        self.assertEqual(arms["shared"][::2], arms["day"])
        self.assertEqual(arms["shared"][1::2], arms["night"])

    def test_shared_design_guard_checks_split_gaps_across_phases(self):
        window = Window(0, 0, 96, 96)

        def case(day):
            return [(window, (parse_utc(f"2026-03-{day:02d}T00:00:00Z"),
                              parse_utc(f"2026-03-{day:02d}T00:15:00Z")))]

        design = {"day": {"train": case(13), "calibration": case(19), "holdout": case(22)},
                  "night": {"train": case(19), "calibration": case(22), "holdout": case(25)}}
        with self.assertRaisesRegex(ValueError, "combined design"):
            validate_regions(design)
        design["night"] = {"train": case(16), "calibration": case(19), "holdout": case(25)}
        self.assertEqual(len(validate_regions(design)), 6)

    def test_positive_patch_tversky_masks_unknown_and_rewards_correct_scores(self):
        logits = torch.tensor([0., 0., float("nan")], requires_grad=True)
        truth = torch.tensor([1, 0, -1])
        hard = torch.tensor([False, True, True])
        base, variant = LOSS_ARMS["unet"], LOSS_ARMS["unet_tversky"]
        extra = patch_loss(logits, truth, hard, variant) - patch_loss(logits, truth, hard, base)
        self.assertAlmostEqual(extra.item(), .125)
        extra.backward()
        self.assertAlmostEqual(logits.grad[0].item(), -.25 * .25 * .85)
        self.assertAlmostEqual(logits.grad[1].item(), .25 * .25 * .15)
        self.assertEqual(logits.grad[2].item(), 0.)
        for params in LOSS_ARMS.values():
            logits.grad = None
            patch_loss(logits, truth, hard, params).backward()
            self.assertEqual(logits.grad[2].item(), 0.)
        truth[0] = 0
        torch.testing.assert_close(patch_loss(logits, truth, hard, variant),
                                   patch_loss(logits, truth, hard, base))

    def test_auxiliary_ablation_starts_with_the_same_shared_network(self):
        base = paired_unet(913, False).eval()
        auxiliary = paired_unet(913, True).eval()
        for key, tensor in base.state_dict().items():
            actual = auxiliary.state_dict()[key]
            if key == "coarse4.0.weight":
                self.assertEqual(int(torch.count_nonzero(actual[:, 6:])), 0)
                actual = actual[:, :6]
            torch.testing.assert_close(actual, tensor)
        fine = torch.randn(1, 13, 12, 12)
        common = torch.randn(1, 6, 6, 6)
        external = torch.randn(1, 2, 6, 6)
        with torch.no_grad():
            torch.testing.assert_close(auxiliary(fine, torch.cat((common, external), dim=1)), base(fine, common))

    @unittest.skipUnless(torch.cuda.is_available(), "A CUDA device is required for the GPU replay")
    def test_cuda_native_forward_backward_and_optimizer_step(self):
        torch.manual_seed(913)
        model = DualScaleFireNet().to("cuda")
        size = sum(p.numel() for p in model.parameters())
        self.assertTrue(300_000 <= size <= 1_000_000)
        fine = torch.randn(2, 13, 64, 64, device="cuda")
        coarse = torch.randn(2, 6, 32, 32, device="cuda")
        labels = torch.zeros(2, 1, 64, 64, device="cuda")
        labels[:, :, 10, 11] = 1
        labels[:, :, 9, 10:13] = -1
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        previous = model.logits.weight.detach().clone()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = model(fine, coarse)
            output.retain_grad()
            loss = masked_focal_loss(output, labels)
        self.assertEqual(output.shape, labels.shape)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertEqual(torch.count_nonzero(output.grad[labels == -1]).item(), 0)
        self.assertGreater(torch.count_nonzero(model.fine2[0].weight.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(model.coarse4[0].weight.grad).item(), 0)
        optimizer.step()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(previous, model.logits.weight))
        print(f"CUDA {torch.cuda.get_device_name(0)} torch={torch.__version__} "
              f"parameters={size} loss={loss.item():.6f} "
              f"peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f}", flush=True)

    def test_stride_two_adapter_uses_same_two_km_head(self):
        native = DualScaleFireNet()
        super_res = DualScaleFireNet(fine_stride=2)
        super_res.load_state_dict(native.state_dict())
        with torch.no_grad():
            coarse = torch.randn(1, 6, 16, 16)
            native_shape = native(torch.randn(1, 13, 32, 32), coarse).shape
            super_shape = super_res(torch.randn(1, 13, 64, 64), coarse).shape
        self.assertEqual(native_shape, super_shape)
        with self.assertRaisesRegex(ValueError, "nested"):
            native(torch.randn(1, 13, 32, 31), coarse)

    def test_swin_option_preserves_default_initialization_state_and_output(self):
        torch.manual_seed(913)
        baseline = DualScaleFireNet().eval()
        torch.manual_seed(913)
        explicit_default = DualScaleFireNet(swin=False).eval()
        self.assertIsNone(explicit_default.swin)
        self.assertEqual(list(baseline.state_dict()), list(explicit_default.state_dict()))
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(explicit_default.state_dict()[name], value, rtol=0, atol=0)
        explicit_default.load_state_dict(baseline.state_dict(), strict=True)
        fine = torch.randn(1, 13, 32, 32)
        coarse = torch.randn(1, 6, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(explicit_default(fine, coarse), baseline(fine, coarse), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "depth=3"):
            DualScaleFireNet(depth=4, swin=True)

    def test_swin_hybrid_cpu_shapes_at_window_boundaries_and_padding(self):
        torch.manual_seed(913)
        for width_scale in (.5, 1.):
            model = DualScaleFireNet(width_scale=width_scale, swin=True).eval()
            for size in (64, 180, 240):
                with self.subTest(width_scale=width_scale, size=size):
                    fine = torch.randn(1, 13, size, size)
                    coarse = torch.randn(1, 6, size // 2, size // 2)
                    with torch.no_grad():
                        output = model(fine, coarse)
                    self.assertEqual(output.shape, (1, 1, size, size))
                    self.assertTrue(bool(torch.isfinite(output).all()))

    def test_swin_shifted_window_masks_wraparound_and_padding(self):
        block = DualScaleFireNet(width_scale=.5, swin=True).swin.blocks[1]
        captured = {}

        def capture_mask(module, args, output):
            captured["mask"] = args[1].detach()

        handle = block.attention.register_forward_hook(capture_mask)
        with torch.no_grad():
            output = block(torch.randn(1, 64, 15, 15))
        handle.remove()
        self.assertEqual(output.shape, (1, 64, 15, 15))
        mask = captured["mask"]
        self.assertEqual(mask.shape, (1, 4, 64, 64))
        token = lambda row, column: row * 8 + column
        bottom_left = mask[0, 2]
        self.assertEqual(bottom_left[token(0, 0), token(4, 0)].item(), -100.)
        self.assertEqual(bottom_left[token(4, 0), token(5, 0)].item(), 0.)
        self.assertTrue(bool((bottom_left[:, token(3, 0)] == -100.).all()))
        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_swin_hybrid_cpu_backward_has_finite_gradients_in_both_branches(self):
        torch.manual_seed(913)
        model = DualScaleFireNet(width_scale=.5, swin=True)
        fine = torch.randn(1, 13, 64, 64, requires_grad=True)
        coarse = torch.randn(1, 6, 32, 32, requires_grad=True)
        model(fine, coarse).square().mean().backward()
        for branch in (fine, coarse):
            self.assertTrue(bool(torch.isfinite(branch.grad).all()))
            self.assertGreater(torch.count_nonzero(branch.grad).item(), 0)
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
        for block in model.swin.blocks:
            self.assertGreater(torch.count_nonzero(block.attention.qkv.weight.grad).item(), 0)
            self.assertGreater(torch.count_nonzero(block.attention.relative_position_bias.grad).item(), 0)

    def test_pu_risk_keeps_unknowns_in_the_marginal(self):
        pos = torch.tensor([0.0], requires_grad=True)
        unlabeled = torch.tensor([0.0, 0.0], requires_grad=True)
        loss, negative = pu_risk(pos, unlabeled, .02)
        self.assertAlmostEqual(negative.item(), .49, places=6)
        self.assertAlmostEqual(loss.item(), .5, places=6)
        loss.backward()
        self.assertLess(pos.grad.item(), 0)
        self.assertTrue((unlabeled.grad > 0).all())
        loss, negative = pu_risk(torch.tensor([6.0]), torch.tensor([-6.0]), .02)
        self.assertLess(negative.item(), 0)
        self.assertAlmostEqual(loss.item(), -negative.item(), places=6)

    def test_all_unknown_is_zero_and_hard_background_weights_apply(self):
        score = torch.tensor([-.75, .5, 0.0], requires_grad=True)
        unknown = torch.full_like(score, -1.0)
        loss = masked_focal_loss(score, unknown)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(torch.count_nonzero(score.grad).item(), 0)
        labels = torch.tensor([0.0, 0.0, -1.0])
        hard = torch.tensor([False, True, True])
        self.assertGreater(masked_focal_loss(score, labels, hard).item(),
                           masked_focal_loss(score, labels).item())


if __name__ == "__main__":
    unittest.main()
