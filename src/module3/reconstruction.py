"""Apply the frozen single-band models to native 4 km C07 and C13 radiance."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from module1.observations import Band, lookup_temperature


_SELECTION = "results/sr/stage3-confirmation-20261009-v1/STAGE3_FINAL_SELECTION.json"
_SELECTION_SHA = "67a9add8d3f5a20a57d7d509054ac5cee471040801f8aea6dfbab5d7c44918c7"
_MULTIBAND = "results/multiband/REPRODUCIBILITY_INDEX.json"
_MULTIBAND_SHA = "a1c26e4e8a12630a20d2f57e219bea743ad2b40616499f91dda405f718342c80"


def _read(path: Path, expected_sha: str | None = None) -> dict:
    value = path.read_bytes()
    if expected_sha is not None and hashlib.sha256(value).hexdigest() != expected_sha:
        raise ValueError(f"Frozen metadata SHA-256 differs for {path.name}")
    return json.loads(value)


def _checkpoint_path(declared: str, root: Path) -> Path:
    original = Path(declared)
    if original.is_absolute() and not original.is_relative_to(root):
        # The frozen receipts use the original drive. Retain the path below the project root.
        original = Path(*original.parts[original.parts.index(root.name) + 1:])
    path = (root / original).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Frozen checkpoint lies outside its project")
    return path


@contextmanager
def _source_imports(source: Path, followup: Path):
    # Reuse the research implementation without running a job or writing bytecode to either project.
    paths = sys.path.copy()
    bytecode = sys.dont_write_bytecode
    sys.path.extend((str(source / "src"), str(followup)))
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = bytecode
        sys.path[:] = paths


def _import(name: str, path: Path):
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != path.resolve():
        raise ImportError(f"Unexpected source for frozen reconstruction dependency {name}")
    return module


def _temperature(radiance: np.ndarray, valid: np.ndarray, band: Band) -> np.ndarray:
    physical = np.where(valid & np.isfinite(radiance) & (radiance >= 0), radiance, np.nan)
    return lookup_temperature(physical, band)


def load(source: Path, followup: Path, device="cpu", methods=("edsr-s17",)):
    """Return an LR-only reconstructor and the verified, path-independent model identities."""
    import torch
    from scipy.ndimage import binary_erosion

    source, followup = Path(source).resolve(strict=True), Path(followup).resolve(strict=True)
    device = torch.device(device)
    selection = _read(source / _SELECTION, _SELECTION_SHA)
    frozen = {f"{row['method']}-s{row['seed']}": row for row in selection["checkpoints"]}
    methods = tuple(methods)
    if len(set(methods)) != len(methods) or set(methods) - frozen.keys():
        raise ValueError("Expected unique C07 methods from the frozen Stage 3 selection")
    lower, upper = selection["normalization_and_role_bindings"]["contract"]["normalization"]
    model_rows = []
    for method in methods:
        row = frozen[method]
        path = _checkpoint_path(row["checkpoint_path"], source)
        model_rows.append((f"07_{method}", path, row["best"], row["recipe_sha256"], lower, upper, _SELECTION_SHA))

    if "edsr-s17" in methods:
        row = _read(followup / _MULTIBAND, _MULTIBAND_SHA)["frozen_checkpoints"]["13"]
        path = _checkpoint_path(row["path"], followup)
        run = path.parents[2]
        identity = _read(run / "RUN_IDENTITY.json")
        complete = _read(path.parents[1] / "RUN_COMPLETE.json")
        receipt = _read(path.with_name(path.name + ".COMMITTED.json"))
        stats_sha = identity["data_binding"]["stats_sha256"]
        stats = _read(followup / "results/multiband/data/C13/BAND_STATS.json", stats_sha)
        if (identity["schema"] != "fy4.multiband.sr_training_run.v1"
                or tuple(identity[key] for key in ("channel", "method", "variant", "seed", "track"))
                != (13, "edsr", "B0", 17, "C")
                or stats["schema"] != "fy4.multiband.band_stats.v1" or stats["channel"] != 13
                or stats["role"] != "calibration" or complete["scientific_use"] is not True
                or complete["status"] != "complete" or complete["best_checkpoint"] != receipt["path"]
                or receipt["sha256"] != row["sha256"]
                or (stats["lower"], stats["upper"]) != tuple(identity["normalization"][k] for k in ("lower", "upper"))):
            raise ValueError("C13 normalization or checkpoint identity differs")
        model_rows.append(("13_edsr-s17", path, receipt, identity["recipe_sha256"],
                           stats["lower"], stats["upper"], stats_sha))

    models, bindings = {}, {}
    with _source_imports(source, followup):
        original = _import("fy4b_sr.sota_models", source / "src/fy4b_sr/sota_models.py")
        tiler = _import("stage4_full_disk", followup / "stage4_full_disk.py")
        controls = _import("stage4_fire", followup / "stage4_fire.py")
        code_sha = {}
        for module in (original, tiler, controls):
            implementation = Path(module.__file__)
            code_sha[implementation.name] = hashlib.sha256(implementation.read_bytes()).hexdigest()
        for arm, path, receipt, recipe_sha, lower, upper, norm_sha in model_rows:
            name, seed = arm[3:].split("-s")
            recipe = original.SOTARecipe(name, "B0", int(seed), "C")
            if recipe.sha256 != recipe_sha or _read(path.with_name(path.name + ".COMMITTED.json")) != receipt:
                raise ValueError(f"Frozen recipe or checkpoint receipt differs for {arm}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
                    raise ValueError(f"Frozen checkpoint SHA-256 differs for {arm}")
                stream.seek(0)
                # The immutable manifest binds this exact legacy payload, including its RNG state.
                payload = torch.load(stream, map_location="cpu", weights_only=False)
            if (payload["status"] not in {"epoch_calibrated", "complete"}
                    or payload["contract"] != receipt["contract"]
                    or payload["state"]["updates"] != receipt["updates"]
                    or payload["state"]["cursor"] != 0 or payload["state"]["pending_calibration"] is not False):
                raise ValueError(f"Frozen checkpoint payload differs for {arm}")
            # B0 does not use the quantization scale.
            model = original.build_sota_model(recipe, lower=lower, upper=upper, q=1.0)
            model.load_state_dict(payload["model"], strict=True)
            del payload
            models[arm] = (model.to(device).eval(), lower, upper)
            bindings[arm] = {"checkpoint_sha256": receipt["sha256"], "contract": receipt["contract"],
                             "updates": receipt["updates"], "recipe_sha256": recipe_sha,
                             "normalization_sha256": norm_sha, "normalization": [lower, upper],
                             "selection_sha256": _SELECTION_SHA if arm.startswith("07_") else _MULTIBAND_SHA,
                             "code_sha256": code_sha, "architecture_source": model.provenance,
                             "precision": model.precision, "device": str(device), "torch": str(torch.__version__)}

    def reconstruct(c07_band: Band, c13_band: Band) -> dict[str, np.ndarray]:
        if c07_band.radiance.shape != c13_band.radiance.shape:
            raise ValueError("Expected co-gridded native 4 km C07 and C13 radiance")
        outputs = {}
        with torch.inference_mode():
            for channel, band in (("07", c07_band), ("13", c13_band)):
                radiance = np.asarray(band.radiance, dtype=np.float32)
                valid = np.isfinite(radiance) & (radiance >= 0) & np.isfinite(band.temperature)
                bicubic, bicubic_valid = controls.bicubic_x2(radiance, valid)
                outputs[f"{channel}_bicubic"] = _temperature(bicubic, bicubic_valid, band)
                # Use a two-LR-cell guard around QA gaps, following the earlier C13 fire replay.
                # The outside of the input window uses the original model's tile boundary rules.
                supported = binary_erosion(valid, iterations=2, border_value=1).repeat(2, 0).repeat(2, 1)
                for arm, (model, lower, upper) in models.items():
                    if arm[:2] != channel:
                        continue
                    if not supported.any():
                        outputs[arm] = np.full(bicubic.shape, np.nan, dtype=np.float32)
                        continue

                    def predict(values, mask):
                        values, mask = values.to(device), mask.to(device)
                        if arm.startswith("07_hat-"):
                            return tiler.predict_with_window_padding(model, values, mask, multiple=16)
                        return model(values, mask)

                    physical, model_valid, _ = tiler.infer_tiled(
                        predict, radiance, valid, lower=lower, upper=upper, core=48, halo=8)
                    outputs[arm] = _temperature(physical, model_valid & supported, band)
        return outputs

    return reconstruct, bindings
