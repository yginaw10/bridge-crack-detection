"""
Build a split list (image,mask,zoom,gsd_mm) from an images folder and a masks folder,
pairing files by name (dacl10k_v2_validation_0149.jpg <-> dacl10k_v2_validation_0149.png).
It also checks every mask, so a wrong mask format is caught before any scoring.

Bridge test set (dacl10k, no GSD known):
    python scripts/make_split.py --images "..\\images-20261126T215340Z-1-001\\images" --masks "..\\masks" --zoom bridge --out splits\\bridge.csv

A road set at one zoom level with a known GSD:
    python scripts/make_split.py --images data\\x4\\images --masks data\\x4\\masks --zoom x4 --gsd 0.42 --out splits\\test_x4.csv
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", default="", help="leave out if there are no masks yet (baseline can still run)")
    ap.add_argument("--zoom", required=True, help="level name written in the zoom column, e.g. x4 or bridge")
    ap.add_argument("--gsd", default="", help="mm per pixel; leave out when unknown (sizes then stay in px)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--append", action="store_true", help="add to an existing list (to combine zoom levels)")
    a = ap.parse_args()

    imgs = {p.stem: p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT}
    if not a.masks:                                   # photos only: write the list without masks
        out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
        new = not (a.append and out.exists())
        with open(out, "a" if a.append else "w", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["image", "mask", "zoom", "gsd_mm"])
            for s in sorted(imgs):
                w.writerow([imgs[s].resolve(), "", a.zoom, a.gsd])
        print(f"{len(imgs)} images, no masks: wrote {len(imgs)} rows to {out} (can run the baseline, not score it)")
        return
    masks = {p.stem: p for p in Path(a.masks).iterdir() if p.suffix.lower() in IMG_EXT}
    pairs = sorted(set(imgs) & set(masks))
    print(f"{len(imgs)} images, {len(masks)} masks, {len(pairs)} pairs")
    for name, n in (("images without a mask", sorted(set(imgs) - set(masks))),
                    ("masks without an image", sorted(set(masks) - set(imgs)))):
        if n:
            print(f"  {len(n)} {name}, e.g. {n[:3]}")

    values, bad_size, empty = Counter(), [], 0
    for s in pairs:
        m = cv2.imread(str(masks[s]), cv2.IMREAD_UNCHANGED)
        im = cv2.imread(str(imgs[s]), cv2.IMREAD_GRAYSCALE)
        if m.ndim == 3:
            m = m[..., 0]
        values.update(np.unique(m).tolist())
        if m.shape[:2] != im.shape[:2]:
            bad_size.append(s)
        empty += int(not m.any())
    print(f"mask pixel values seen: {sorted(values)[:10]}{' ...' if len(values) > 10 else ''}")
    if len(values) > 2:
        print("  WARNING: more than two values. If these are class labels (not just crack / background), "
              "ask Toba which value is crack before scoring - every non-zero pixel is treated as crack.")
    print(f"{empty} masks are empty (images with no crack: the method should predict nothing there)")
    if bad_size:
        print(f"  WARNING: {len(bad_size)} masks differ in size from their image, e.g. {bad_size[:3]}")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    new = not (a.append and out.exists())
    with open(out, "a" if a.append else "w", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["image", "mask", "zoom", "gsd_mm"])
        for s in pairs:
            w.writerow([imgs[s].resolve(), masks[s].resolve(), a.zoom, a.gsd])
    print(f"wrote {len(pairs)} rows to {out}")


if __name__ == "__main__":
    main()
