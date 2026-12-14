"""Train and compare positive–unlabeled fire ranking on actual AGRI tiles."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import binary_dilation, label, maximum_filter
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .compare import budget_threshold, interval, score_fields
from .network import DualScaleFireNet
from .observations import Bool, Float, Window, block_mean
from .rule import Decision, Thresholds, interior, replay


@dataclass
class Frame:
    scan: str
    fine: Float
    coarse: Float
    eligible: Bool
    positive: Bool
    frp: Float
    lag: Float
    baseline: dict[str, Float]


SCALAR_DELTA_CHANNELS = slice(4, 6)


def predictors(d: Decision) -> tuple[Float, Float]:
    f = d.features
    bt = f.data.c07.temperature
    bt13 = f.data.c13.temperature
    fine = ((bt - 295) / 20, d.space / 8, d.space_mad / 4, d.temporal / 8,
            d.delta15 / 6, d.delta30 / 6, d.days / 10, d.weather / 8,
            np.cos(np.deg2rad(f.sza)), f.vza / 80, f.glint / 180,
            f.eligible, (d.days >= 3) & np.isfinite(d.temporal))
    coarse = ((bt13 - 285) / 20, f.btd4 / 12, d.spectral / 6,
              np.isfinite(f.btd4), block_mean(f.background.astype("f4")),
              block_mean(d.days.astype("f4")) / 10)
    return tuple(np.nan_to_num(np.clip(np.stack(group), -12, 12)).astype("f4")
                 for group in (fine, coarse))


def get_frames(decisions: list[Decision], refs: list[dict[str, object]],
               bounds: Window) -> list[Frame]:
    frames: dict[str, Frame] = {}
    for d in decisions:
        scan = d.features.data.scan.start.isoformat()
        fine, coarse = predictors(d)
        valid = d.features.eligible & interior(d.space.shape)
        if not valid.any():
            continue
        scores = score_fields(d, Thresholds())
        frames[scan] = Frame(scan, fine, coarse, valid, np.zeros_like(valid),
                             np.full_like(d.space, np.nan), np.full_like(d.space, np.nan),
                             {name: scores[name] for name in ("rule_margin", "spatial", "compact_peak")})
    for ref in refs:
        if not ref["eligible"]:
            continue
        frame = frames[str(ref["scan_utc"])]
        row = int(ref["row_2km"]) - bounds.row
        col = int(ref["col_2km"]) - bounds.col
        frame.positive[row, col] = True
        if ref["frp_mw"] != "":
            frame.frp[row, col] = float(ref["frp_mw"])
        frame.lag[row, col] = float(ref["agri_line_offset_s"])
    return list(frames.values())


class PixelRanker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(19, 24, 1), nn.SiLU(), nn.Conv2d(24, 1, 1))

    def forward(self, fine: Tensor, coarse: Tensor) -> Tensor:
        coarse = F.interpolate(coarse, scale_factor=2, mode="nearest")
        return self.head(torch.cat((fine, coarse), dim=1))


def pu_risk(positive_logits: Tensor, marginal_logits: Tensor, prior: float) -> tuple[Tensor, Tensor]:
    """Non-negative PU risk using sigmoid loss, with Kiryo's negative-risk correction."""
    pos = torch.sigmoid(positive_logits.float())
    marginal = torch.sigmoid(marginal_logits.float())
    positive_risk = prior * (1 - pos).mean()
    negative_risk = marginal.mean() - prior * pos.mean()
    return torch.where(negative_risk < 0, -negative_risk, positive_risk + negative_risk), negative_risk


def predict(model: nn.Module, frame: Frame, coarse_override: Float | None = None) -> Tensor:
    fine = torch.from_numpy(frame.fine[None]).to("cuda")
    coarse_input = frame.coarse if coarse_override is None else coarse_override
    coarse = torch.from_numpy(coarse_input[None]).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        return model(fine, coarse)[0, 0].float()


def train_model(model: nn.Module, frames: list[Frame], steps: int,
                prior: float, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    pos_count = np.asarray([f.positive.sum() for f in frames])
    area = np.asarray([f.eligible.sum() for f in frames])
    optim = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-3)
    losses = []
    corrected = 0
    for step in range(steps):
        i = int(rng.choice(len(frames), p=pos_count / pos_count.sum()))
        j = int(rng.choice(len(frames), p=area / area.sum()))
        p, u = frames[i], frames[j]
        optim.zero_grad(set_to_none=True)
        p_logits = predict(model, p)
        u_logits = p_logits if i == j else predict(model, u)
        # U estimates the whole eligible marginal, including known positives.
        objective, neg_risk = pu_risk(p_logits[p.positive], u_logits[u.eligible], prior)
        if not torch.isfinite(objective).item():
            raise RuntimeError(f"Nonfinite loss in training step {step}")
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optim.step()
        losses.append(float(objective.detach()))
        corrected += int(neg_risk.detach().item() < 0)
        if (step + 1) % 40 == 0:
            print(f"{type(model).__name__} step {step+1} mean objective {np.mean(losses[-40:]):.5f}", flush=True)
    return {"steps": steps, "objective_first_20": float(np.mean(losses[:20])),
            "objective_last_20": float(np.mean(losses[-20:])), "corrected_steps": corrected}


def evaluate(frames: list[Frame], kind: str, locked: float, budget: float | None = None) -> dict[str, object]:
    totals: dict[str, int] = dict.fromkeys(
        ("eligible", "alarms", "positives", "hits", "neighbor_hits", "tight_n", "tight_hits",
         "weak_n", "weak_hits", "clusters", "cluster_hits"), 0)
    by_day: dict[str, dict[str, Bool]] = {}
    for f in frames:
        score = f.baseline[kind]
        eligible_n = int(f.eligible.sum())
        cutoff = locked
        if budget is not None:
            capacity = int(eligible_n * budget / 1e6)
            finite = np.isfinite(score[f.eligible]).any()
            cutoff = budget_threshold(score[f.eligible], capacity) if capacity and finite else np.inf
        alerts = f.eligible & (score > cutoff)
        neighbors = maximum_filter(alerts, size=3, mode="constant")
        day = by_day.setdefault(f.scan[:10], {"positive": np.zeros_like(f.positive),
                                             "detected": np.zeros_like(f.positive)})
        day["positive"] |= f.positive
        day["detected"] |= f.positive & neighbors
        tight = f.positive & (np.abs(f.lag) <= 300)
        weak = f.positive & (f.frp < 10)
        for key, count in {"eligible": eligible_n, "alarms": alerts.sum(), "positives": f.positive.sum(),
                           "hits": (alerts & f.positive).sum(),
                           "neighbor_hits": (neighbors & f.positive).sum(),
                           "tight_n": tight.sum(), "tight_hits": (tight & alerts).sum(),
                           "weak_n": weak.sum(), "weak_hits": (weak & alerts).sum()}.items():
            totals[key] += int(count)
    for day in by_day.values():
        mask, n = label(binary_dilation(day["positive"], structure=np.ones((3, 3))),
                        structure=np.ones((3, 3)))
        totals["clusters"] += n
        totals["cluster_hits"] += int(np.unique(mask[day["detected"] & (mask > 0)]).size)
    return {**totals, "alarms_per_million": totals["alarms"] * 1e6 / totals["eligible"],
            "point_recall": totals["hits"] / totals["positives"] if totals["positives"] else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=Path, nargs="+", required=True)
    parser.add_argument("--train-window", type=int, nargs=4, required=True)
    parser.add_argument("--holdout-window", type=int, nargs=4, required=True)
    parser.add_argument("--train", type=interval, nargs="+", required=True)
    parser.add_argument("--calibration", type=interval, nargs="+", required=True)
    parser.add_argument("--holdout", type=interval, nargs="+", required=True)
    parser.add_argument("--prior", type=float, default=.02)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=913)
    parser.add_argument("--budget", type=float, default=1300)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not (0 < args.prior < 1 and args.steps > 0 and 0 < args.budget < 1e6):
        parser.error("Invalid prior, training step count or alarm budget")
    if (max(b for _, b in args.train) + timedelta(hours=48) > min(a for a, _ in args.calibration)
            or max(b for _, b in args.calibration) + timedelta(hours=48) > min(a for a, _ in args.holdout)):
        parser.error("Cohort boundaries require at least 48 hours of separation")
    if not torch.cuda.is_available():
        raise RuntimeError("This comparison requires CUDA")
    torch.set_num_threads(4)
    train_window, holdout_window = Window(*args.train_window), Window(*args.holdout_window)
    inputs: dict[str, list[Frame]] = {}
    receipts = []
    with TemporaryDirectory(prefix="fy4b-pu-") as scratch:
        def collect(name: str, bounds: Window) -> list[Frame]:
            found: list[Frame] = []
            for i, (a, b) in enumerate(getattr(args, name)):
                def capture(ds: list[Decision], refs: list[dict[str, object]]) -> None:
                    found.extend(get_frames(ds, refs, bounds))
                print(name, a.isoformat(), b.isoformat(), flush=True)
                rep = replay(args.archive, Path(scratch) / f"{name}-{i}", bounds, a, b,
                             point_paths=args.points, confidence="nominal-high", diagnostic=True,
                             landcover=None, cloud_dir=None, history_days=10, score_observer=capture)
                receipts.append({"cohort": name, "start": a.isoformat(), "end": b.isoformat(),
                                 "sources": rep["source_sha256"], "read_pairs": len(rep["read_scan_pairs"])})
            if not found or not any(f.positive.any() for f in found):
                raise ValueError(f"No eligible frames or positive cells in {name}")
            inputs[name] = found
            return found
        train = collect("train", train_window)
        cal = collect("calibration", train_window)
        models: dict[str, nn.Module] = {}
        trainings = {}
        for key, architecture in (("pu_pixel", PixelRanker), ("pu_unet", DualScaleFireNet)):
            torch.manual_seed(args.seed)
            model = architecture().to("cuda")
            torch.cuda.reset_peak_memory_stats()
            trainings[key] = train_model(model, train, args.steps, args.prior, args.seed)
            trainings[key]["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            models[key] = model.eval()

        def score(frames: list[Frame]) -> None:
            with torch.inference_mode():
                for f in frames:
                    for name, model in models.items():
                        f.baseline[name] = predict(model, f).cpu().numpy()
        score(cal)
        budget = int(sum(int(f.eligible.sum()) for f in cal) * args.budget / 1e6)
        thresholds = {name: budget_threshold(np.concatenate([f.baseline[name][f.eligible] for f in cal]), budget)
                      for name in cal[0].baseline}
        hold = collect("holdout", holdout_window)
        score(hold)

    report = {"status": "diagnostic_positive_unlabeled_ranking",
              "prior_assumption": args.prior, "budget": args.budget, "seed": args.seed,
              "training_window": asdict(train_window), "holdout_window": asdict(holdout_window),
              "input_sources": [str(path) for path in args.points],
              "screening": "C13 cold-cloud proxy; no official CLM or verified negatives applied",
              "cluster_definition": "same UTC day; 8-connected components of 3x3 dilated reference cells; "
                                    "cluster hit if any reference cell has an alarm within 1 cell on its matched scan",
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "training": trainings, "cohorts": {k: {"frames": len(v),
                         "positive_cells": sum(int(f.positive.sum()) for f in v)} for k, v in inputs.items()},
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (Path(__file__), Path(__file__).with_name("network.py"),
                                 Path(__file__).with_name("compare.py"))},
              "replays": receipts,
              "results": {name: {"cutoff": cutoff, "calibration": evaluate(cal, name, cutoff),
                                 "holdout_locked": evaluate(hold, name, cutoff),
                                 "holdout_frame_budget": evaluate(hold, name, cutoff, args.budget)}
                          for name, cutoff in thresholds.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
