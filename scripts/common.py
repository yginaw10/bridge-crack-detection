"""Shared helpers: read the split lists from Role A (Toba) and load images / masks.

Split list format agreed with Toba (one CSV per split, e.g. splits/test.csv):
    image,mask,zoom,gsd_mm
    data/x4/img_001.png,data/x4/mask_001.png,x4,0.42
    ...
- image / mask : paths relative to the repo root (or absolute)
- zoom         : the resolution level name (x4, x8, x16, or a simulated height such as down2)
- gsd_mm       : ground sampling distance of that image in mm per pixel (from Toba's GSD table)
For bridge photos with no known GSD, leave gsd_mm empty: sizes are then reported in pixels only.
"""
import csv
from pathlib import Path

import cv2
import numpy as np


def read_split(csv_path, root="."):
    root = Path(root)
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["image"] = str(root / r["image"]) if not Path(r["image"]).is_absolute() else r["image"]
            r["mask"] = str(root / r["mask"]) if r.get("mask") and not Path(r["mask"]).is_absolute() else r.get("mask", "")
            r["gsd_mm"] = float(r["gsd_mm"]) if r.get("gsd_mm") not in (None, "") else None
            r["zoom"] = r.get("zoom") or "all"
            rows.append(r)
    return rows


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_mask(path):
    """Any non-zero pixel is crack (masks may be 0/1 or 0/255)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 0).astype(np.uint8)


def pred_path(pred_dir, row):
    """Where a method's predicted mask for this row is stored: <pred_dir>/<zoom>/<image name>.png"""
    return Path(pred_dir) / row["zoom"] / (Path(row["image"]).stem + ".png")
