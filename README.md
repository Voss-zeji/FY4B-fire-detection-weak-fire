# CPST-Fire: Physics-Guided Causal Spatio-Temporal Active Fire Detection for FY-4B/AGRI

Public research repository accompanying the manuscript:

> **Physics-Guided Causal Spatio-Temporal Active Fire Detection from Geostationary FY-4B/AGRI Observations Across Diurnal Cycles**

- **Rewritten Bilingual Top-Journal Manuscript Draft (HTML, English / 中文)**: [`results/module3/manuscript/fy4b_causal_fire_manuscript.html`](results/module3/manuscript/fy4b_causal_fire_manuscript.html)
- **Publication Figures (600 DPI Helvetica PNG, 7 plates)**: [`results/module3/manuscript/figures/`](results/module3/manuscript/figures/)
- **Locked Benchmark & Ablation Tables**: [`results/module3/manuscript/data/`](results/module3/manuscript/data/) and [`results/module3/coverage/stage6_day_sharpen/`](results/module3/coverage/stage6_day_sharpen/)

## Overview

**CPST-Fire** is a zero-latency (0 min lag) causal active fire detection framework for 15-minute geostationary FY-4B/AGRI thermal observations (3.75 μm at 2 km, 10.8 μm at 4 km). It integrates four physical and deep spatio-temporal modules:

1. **SSB** — Self-supervised blind-spot background reconstruction and physically normalized 3.75 μm subpixel radiance residuals (reducing clear-sky 3.75 μm RMSE from 1.443 K to 0.768 K).
2. **CTA** — Strictly causal 5-frame (60-minute) temporal aggregation suppressing nighttime background false alarms by 59.9%–66.3% with zero future-frame latency.
3. **SD-SPS** — Daytime regional synchronous solar-warming detrending and 3×3 / 5×5 spatial Laplacian peak sharpening.
4. **Halo-Aware 2D+T Ensemble** — Five-fold ensemble of three complementary 2D+T architectures (Causal U-Net, Subpixel MSSTF, Causal ConvNeXt) trained with explicit 1-cell halo hard negatives and date-blocked 3×3 peak-contrast fusion.

## Key Benchmark Highlights (Synchronous VIIRS Reference, Fixed Real-Time Thresholds)

| Cohort | Method | Strict F1 | 1-Cell All F1 | Op F1 (≥3 MW) | Op F1 (≥10 MW) |
|---|---|---:|---:|---:|---:|
| Independent test (2026, Macro) | **CPST-Fire (Ours)** | **0.3787** | **0.5528** | **0.7552** | **0.8745** |
| Independent test (2026, Macro) | Best 2025–2026 SOTA (GUARD-Net) | 0.3450 | 0.4703 | 0.6807 | 0.8142 |
| Independent test (2026, Day / Night) | **CPST-Fire (Ours)** | **0.3779 / 0.3794** | **0.5680 / 0.5376** | **0.6981 / 0.8124** | **0.8462 / 0.9028** |
| March 2024 (312 windows, Macro) | **CPST-Fire (Ours)** | **0.2125** | **0.3500** | **0.5457** | **0.6763** |
| March 2024 (312 windows, Macro) | Best 2025–2026 SOTA (LEAP) | 0.1460 | 0.2755 | 0.3932 | 0.4840 |
| March 2024 (312 windows, Macro) | Official FY-4B FHS | 0.0426 | 0.0883 | 0.1202 | 0.3200 |

- **±1 h Multisensor Audit (VIIRS & MODIS, Independent 2026)**: **93.1%** audited precision (Day 95.3%, Night 91.2%; proxy F1 0.508).
- **Nighttime MODIS Overpass Windows (No Synchronous VIIRS)**: **89.1%** (confidence ≥30%) and **96.0%** (≥80%) 1-cell recall with 24.7% fewer alerts than the contextual baseline.

## Repository Layout

- `src/module1/` & `src/module3/` — Core FY-4B preprocessing, subpixel background inversion, causal multi-frame models, 2025–2026 literature baseline implementations, official FY-4B FHS benchmark (`manuscript_data.py`), and publication figure scripts (`manuscript_figures.py`).
- `tests/module1/` — Automated regression suite (`387 passed, 130 subtests passed, 0 failed, 0 skipped`).
- `results/module3/manuscript/` — Rewritten bilingual HTML manuscript, derived summary CSVs, and all 7 publication-ready 600 DPI figures (`fig01`–`fig07`).
- `results/module3/coverage/` — Cryptographically locked selection & evaluation manifests and summary tables.
- Raw FY-4B/AGRI L1/CLM/FHS archives and large model checkpoints are excluded from Git and obtainable from NSMC (`https://satellite.nsmc.org.cn/`) and NASA FIRMS (`https://firms.modaps.eosdis.nasa.gov/`).