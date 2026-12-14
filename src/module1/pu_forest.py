"""A CPU benchmark that ranks known positives against subsampled unlabeled cells."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from sklearn.ensemble import RandomForestClassifier

from .learn import Frame
from .observations import Bool, Float


def pixel_features(frame: Frame, mask: Bool) -> Float:
    rows, cols = np.nonzero(mask)
    fine = frame.fine[:, rows, cols]
    coarse = frame.coarse[:, rows // 2, cols // 2]
    return np.concatenate((fine, coarse), axis=0).T


def train_forest(frames: list[Frame], *, seed: int = 913) -> tuple[list[RandomForestClassifier], dict[str, int]]:
    """Use bagged proxy labels for ranking, with buffers around known positives."""
    samples = []
    for frame in frames:
        positive = frame.positive & frame.eligible & (np.abs(frame.lag) <= 300)
        if positive.any():
            near = binary_dilation(frame.positive, structure=np.ones((3, 3)))
            unknown = frame.eligible & ~near
            if unknown.any():
                samples.append((pixel_features(frame, positive), pixel_features(frame, unknown)))
    if not samples:
        raise ValueError("No synchronized positive and unannotated training cells")
    positive = np.concatenate([p for p, _ in samples])
    random = np.random.default_rng(seed)
    models = []
    for bag in range(6):
        unknown = np.concatenate([u[random.choice(len(u), size=min(len(u), 8 * len(p)), replace=False)]
                                  for p, u in samples])
        labels = np.concatenate((np.ones(len(positive), dtype="u1"), np.zeros(len(unknown), dtype="u1")))
        model = RandomForestClassifier(n_estimators=40, max_depth=6, min_samples_leaf=5,
                                       class_weight="balanced", random_state=seed + bag, n_jobs=2)
        model.fit(np.concatenate((positive, unknown)), labels)
        models.append(model)
    return models, {"seed": seed, "training_frames": len(samples), "timely_positive_cells": len(positive),
                    "unannotated_draws_per_bag": len(unknown), "bags": len(models),
                    "trees_per_bag": 40, "max_depth": 6}


def score_forest(models: list[RandomForestClassifier], frame: Frame) -> Float:
    """Return an ensemble ranking on the common valid support."""
    scores = np.full(frame.eligible.shape, -np.inf, dtype="f4")
    if frame.eligible.any():
        pixels = pixel_features(frame, frame.eligible)
        scores[frame.eligible] = np.mean([m.predict_proba(pixels)[:, 1] for m in models], axis=0)
    return scores
