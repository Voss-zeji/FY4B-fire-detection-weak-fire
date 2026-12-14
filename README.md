# FY-4B weak-fire detection

This repository documents an interpretable method for ranking weak active-fire candidates in FY-4B/AGRI imagery. The detector works on the nominal 2-km grid, uses the current scan and up to four previous 15-minute scans, and preserves the native number of alerts in each tile.

![Workflow for FY-4B weak-fire selection](results/module3/target_flow.png)

## Research results

The table uses March 2024 retrospective nighttime scenes and cell-level VIIRS references with positive fire radiative power below 10 MW. Methods use the same valid area and the native number of alerts in each tile.

| Metric | S-NPP Native → Proposed | NOAA-20 Native → Proposed |
| --- | ---: | ---: |
| Exact-cell hits | 127 → 127 | 107 → 112 |
| Hits within one native grid cell | 228 → 236 | 181 → 192 |
| Clear-interior exact-cell hits | 96 → 103 | 84 → 91 |
| Cloud-edge exact-cell hits | 31 → 24 | 23 → 21 |

The equivalent hot-component proxy explains how the estimated local background changes the ranking. Adding its features to the matched classifier gained three and five net exact hits. In a separate post hoc diagnostic, ranking by the proxy alone gained 15 and 16 net exact hits over a linear temperature residual at the same alert counts. The diagnostic and classifier comparison answer different questions.

At the FHS workload and common valid area, the native daytime branch matched 33 S-NPP weak-fire references to 27 for operational FHS. The comparison was specific to that sample. The experiment uses VIIRS as a reference at matched overpasses and a five-scan FY-4B sequence to illustrate additional observations between them.

In one cached nighttime window covering two 128 × 128 tiles and 24,239 eligible cells, median single-threaded CPU selection took 0.045 s for Native and 0.643 s for Proposed with the native comparison layer. [Timing receipt](results/module3/selection_timing.json). These measurements start after shared preprocessing. The 15-minute value is the nominal AGRI observation interval.

## Repository contents

| Path | Contents |
| --- | --- |
| `src/module1/` | Native AGRI reading, background features and scoring |
| `src/module2/` | Reference matching, study windows and replay inputs |
| `src/module3/` | Weak-fire scoring, matched comparisons, diagnostics and figure generation |
| `results/module3/target_counts.csv` | Stratified reference denominators, alert counts and matches |
| `results/module3/target_daily.csv` | Per-UTC-date counts for paired analyses |
| `results/module3/target_effects.csv` | Matched contrasts, changes in counts and date-paired intervals |
| `results/module3/target_diagnostics.csv` | Single-score tests, FHS comparisons and two-overpass summary |

The numerical tables are ready to inspect. Start with `stage=retrospective` and the `S-NPP_night` and `NOAA-20_night` panels in `target_counts.csv`. The budget label `released` fixes the native operating count. The label `fhs` uses official FHS counts and the common support. Compare `native` with `edge_cubic` for the nighttime method. A one-cell match allows a one-row and one-column offset, including diagonals, and is assigned one-to-one.

## Reproduction and data access

The Python modules run from `src`. The study used Python 3.12 with NumPy, SciPy, pandas, PyTorch, scikit-learn, h5py, pyproj, pyshp, Shapely, rasterio, joblib, Matplotlib and Pillow. The project does not yet provide a locked public environment. Inspect the command interfaces with:

```sh
PYTHONPATH=src python -m module1.temporal_inference --help
PYTHONPATH=src python -m module3.target_report --help
PYTHONPATH=src python -m module3.target_diagnostics --help
```

Re-running image-level experiments requires the FY-4B AGRI L1 observations, operational cloud and fire products, a navigation lookup table, ancillary masks, and project model artifacts. Obtain provider data from the [NSMC FY-4B catalogue](https://satellite.nsmc.org.cn/DataPortal/en/code/FY4B.html) and [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/). The archived comparison tables allow independent checking of the reported counts without those inputs. The proposed Zenodo companion additionally includes the two derived candidate-point products and an English data dictionary. A DOI will be listed once the archive is published.

The sensor data and external catalogues retain their providers' terms. Cite the originating products when using them. Repository and dataset licensing will be supplied with the release metadata.
