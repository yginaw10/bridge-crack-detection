# Stages 4a and 5: classical baseline and evaluation (Yassin)

| Script | What it does | Output |
|---|---|---|
| `scripts/baseline.py tune` | grid search of 192 settings on the validation split (objective: F1 with 2 px tolerance); `--per-zoom` tunes each GSD level | `results/baseline_params.json`, `results/baseline_tuning_log.csv` |
| `scripts/baseline.py run` | CLAHE, blur, black-hat, adaptive threshold, closing/opening, small and compact blob removal | `outputs/baseline/<zoom>/<image>.png` |
| `scripts/evaluate.py` | strict and 2 px tolerance precision, recall, F1 and IoU, per zoom and overall, for any method | `results/metrics_<tag>.csv`, `results/per_image_*.csv` |
| `scripts/crack_size.py` | skeleton length and distance-transform width in mm, per crack | `results/crack_sizes_<name>.csv` |
| `scripts/plot_results.py` | metrics table, F1-vs-GSD chart, crack-size error table, overlay figure | `figures/` |
| `scripts/egms_plot.py` | EGMS CSV to velocity map and displacement time series (with Ebenezer) | `figures/egms_bridge.png` |

Input: Toba's split lists, one CSV per split with columns `image,mask,zoom,gsd_mm`.
Predicted masks from any method go in `<folder>/<zoom>/<image name>.png`, 0 = background, 255 = crack.
The Colab notebook `notebooks/yassin_baseline_eval.ipynb` runs everything in order.
