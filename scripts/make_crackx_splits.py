"""
Build train / validation / test lists for UAV-CrackX (Cityscapes-style folders):

    UAV-CrackX/leftImg8bit/train/UAV-CrackX4/<name>.jpg   photos
    UAV-CrackX/gtFine/train/UAV-CrackX4/<name>.png        crack masks (same name)
    UAV-CrackX/leftImg8bit/val/...                         photos with NO masks (listed separately)

Only the labelled 'train' photos can be scored, so they are split here. All tiles cut from the same
DJI photo (e.g. ..._0002_Z.JPG_1_z, _2_z, _4_z) go into the same split, so no part of a test photo
is seen while tuning or training. The split is made separately for each zoom level, with a fixed seed.

    python scripts/make_crackx_splits.py --root "..\\UAV-CrackX-Datasets-20261126T232331Z-1-001\\UAV-CrackX-Datasets\\UAV-CrackX"
    python scripts/make_crackx_splits.py --root ... --gsd x4=0.80 x8=0.40 x16=0.20      (once Toba has the GSD values)

If the masks hold more than one class (e.g. crack and lane marking), the script prints the values;
rerun with --crack-value N and it writes crack-only masks to data_masks/ and uses those.
"""
import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ZOOMS = {"UAV-CrackX4": "x4", "UAV-CrackX8": "x8", "UAV-CrackX16": "x16"}


def photo_id(stem):
    """Tiles of one DJI photo share everything before the tile number: <id>_DJI_<time>_<n>_Z.JPG"""
    return re.split(r"\.JPG_", stem, flags=re.I)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the UAV-CrackX folder that holds leftImg8bit and gtFine")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--val", type=float, default=0.2, help="share of photos for validation (tuning)")
    ap.add_argument("--test", type=float, default=0.2, help="share of photos for the test set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gsd", nargs="*", default=[], help="e.g. x4=0.8 x8=0.4 x16=0.2 (mm per pixel)")
    ap.add_argument("--crack-value", type=int, default=None, help="mask value that means crack, if masks have several classes")
    a = ap.parse_args()
    root = Path(a.root)
    gsd = dict(g.split("=") for g in a.gsd)
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows = defaultdict(list)          # split -> rows
    values = Counter()
    rng = random.Random(a.seed)

    for folder, zoom in ZOOMS.items():
        idir, mdir = root / "leftImg8bit" / "train" / folder, root / "gtFine" / "train" / folder
        if not idir.exists():
            print("missing", idir); continue
        imgs = {p.stem: p for p in idir.glob("*.jpg")}
        masks = {p.stem: p for p in mdir.glob("*.png")}
        pairs = sorted(set(imgs) & set(masks))
        if len(pairs) < len(imgs):
            print(f"  {zoom}: {len(imgs) - len(pairs)} photos have no mask")
        for s in pairs[:60]:                                   # check the mask format on a sample
            m = cv2.imread(str(masks[s]), cv2.IMREAD_UNCHANGED)
            m = m[..., :3].reshape(-1, min(m.shape[-1], 3)) if m.ndim == 3 else m.reshape(-1, 1)
            values.update(map(tuple, np.unique(m, axis=0).tolist()))
        if a.crack_value is not None:                           # crack-only copies
            cdir = Path("data_masks") / zoom; cdir.mkdir(parents=True, exist_ok=True)
            for s in pairs:
                m = cv2.imread(str(masks[s]), cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(str(cdir / (s + ".png")), (m == a.crack_value).astype(np.uint8) * 255)
                masks[s] = cdir / (s + ".png")
        photos = sorted({photo_id(s) for s in pairs})
        rng.shuffle(photos)
        n_t, n_v = round(len(photos) * a.test), round(len(photos) * a.val)
        which = {p: "test" for p in photos[:n_t]} | {p: "val" for p in photos[n_t:n_t + n_v]} | \
                {p: "train" for p in photos[n_t + n_v:]}
        counts = Counter()
        for s in pairs:
            sp = which[photo_id(s)]
            rows[sp].append([imgs[s].resolve(), Path(masks[s]).resolve(), zoom, gsd.get(zoom, "")])
            counts[sp] += 1
        print(f"{zoom}: {len(pairs)} labelled tiles from {len(photos)} DJI photos -> "
              f"train {counts['train']}, val {counts['val']}, test {counts['test']}")
        # official val photos have no masks: listed for prediction only
        vdir = root / "leftImg8bit" / "val" / folder
        for p in sorted(vdir.glob("*.jpg")):
            rows["unlabelled_val"].append([p.resolve(), "", zoom, gsd.get(zoom, "")])

    print("mask values seen (sample):", sorted(values)[:8], "..." if len(values) > 8 else "")
    if len(values) > 2 and a.crack_value is None:
        print("  WARNING: more than two values - the masks may hold several classes. Check the README for the crack value,\n"
              "  then rerun with --crack-value N. Until then every non-zero pixel counts as crack.")
    for sp, rs in rows.items():
        with open(out / f"crackx_{sp}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "mask", "zoom", "gsd_mm"]); w.writerows(rs)
        print(f"wrote {out / f'crackx_{sp}.csv'} ({len(rs)} rows)")
    if not gsd:
        print("No GSD given: sizes will be in pixels and the chart uses zoom order. Rerun with --gsd once Toba sends the values.")


if __name__ == "__main__":
    main()
