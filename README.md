
Note: results/ holds the 27 November 2026 run (split 694/262/244, test F1 0.36). The final tuned run used in the group presentation will be added.

## Results added 16 December 2026
GSD values (from the group): x4 = 6.0, x8 = 3.0, x16 = 1.5 mm per pixel.

| File | Contents |
|---|---|
| results/crack_sizes_GT.csv, results/crack_sizes_Baseline.csv | Length and width of each crack in mm |
| figures/crack_size_table.md | Crack count, total length and median width per zoom |
| figures/f1_vs_gsd_metrics_test.png | F1 against GSD (strict and 2 px tolerance) |
| results/tol_6mm/ | F1 with a fixed 6 mm tolerance (1 px at x4, 2 px at x8, 4 px at x16) |

## U-Net (added 16 December 2026)
`scripts/train_unet.py` trains a U-Net (ResNet-34 encoder, ImageNet weights) on the same split and writes masks in the same layout as the baseline, so the same evaluation scripts score both methods.

| | Baseline | U-Net |
|---|---|---|
| Road test F1 (strict) | 0.362 | 0.769 |
| Road test F1, 6 mm tolerance (x4 / x8 / x16) | 0.50 / 0.54 / 0.51 | 0.87 / 0.90 / 0.89 |
| Bridge F1 (dacl10k, 250 photos) | 0.032 (default settings) | 0.243 |

Training log: results/unet_train_log.csv. The trained model (models/unet_resnet34.pt, about 100 MB) is not uploaded; run `python scripts/train_unet.py train --epochs 40` to recreate it.
