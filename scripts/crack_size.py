"""
Stage 5 - Crack size in millimetres, from a mask and the image's GSD.

For every connected crack (8-connected region):
    length (mm) = number of skeleton pixels x GSD            (diagonal steps counted as sqrt 2)
    width  (mm) = 2 x distance-transform value on the skeleton x GSD
                  -> mean width and max width per crack

Run it on the ground-truth masks and on each method's masks, so the size error can be reported:

    python scripts/crack_size.py --split splits/test.csv --masks gt         --name GroundTruth
    python scripts/crack_size.py --split splits/test.csv --masks outputs/baseline --name Baseline
    python scripts/crack_size.py --split splits/test.csv --masks outputs/unet     --name U-Net
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from common import load_mask, pred_path, read_split


def skeleton_length_px(skel):
    """Length along the skeleton: straight neighbour steps = 1, diagonal steps = sqrt 2."""
    s = skel.astype(np.uint8)
    straight = (s[:, 1:] & s[:, :-1]).sum() + (s[1:, :] & s[:-1, :]).sum()
    diag = (s[1:, 1:] & s[:-1, :-1]).sum() + (s[1:, :-1] & s[:-1, 1:]).sum()
    # a lone skeleton pixel still has length 1
    return max(float(straight + diag * np.sqrt(2)), float(s.sum() > 0))


def measure_cracks(mask, gsd_mm, min_px=10):
    dist = ndimage.distance_transform_edt(mask)           # distance to background, px
    lab = measure.label(mask, connectivity=2)
    out = []
    for reg in measure.regionprops(lab):
        if reg.area < min_px:
            continue
        r0, c0, r1, c1 = reg.bbox
        region = lab[r0:r1, c0:c1] == reg.label
        skel = morphology.skeletonize(region)
        if not skel.any():
            continue
        w = 2 * dist[r0:r1, c0:c1][skel]                   # local full width at each skeleton pixel
        L = skeleton_length_px(skel)
        k = gsd_mm if gsd_mm else 1.0
        out.append(dict(length=L * k, mean_width=float(w.mean()) * k, max_width=float(w.max()) * k,
                        area_px=int(reg.area)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--masks", required=True, help="'gt' for the label masks, or a prediction folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-px", type=int, default=10, help="ignore regions smaller than this")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    rows = read_split(a.split, a.root)
    recs = []
    for r in rows:
        path = r["mask"] if a.masks == "gt" else pred_path(a.masks, r)
        if not Path(path).exists():
            continue
        m = load_mask(path)
        unit = "mm" if r["gsd_mm"] else "px"
        for i, c in enumerate(measure_cracks(m, r["gsd_mm"], a.min_px)):
            recs.append(dict(source=a.name, zoom=r["zoom"], gsd_mm=r["gsd_mm"] or "", image=Path(r["image"]).name,
                             crack=i, unit=unit, **{k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()}))
    if not recs:
        print("no cracks found"); return
    f = Path(a.out) / f"crack_sizes_{a.name}.csv"
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    # summary per zoom level, for the results table
    print(f"{a.name}: {len(recs)} cracks -> {f}")
    print(f"{'zoom':6s} {'cracks':>6s} {'total length':>13s} {'median width':>13s} {'max width':>10s}")
    for z in sorted({x["zoom"] for x in recs}):
        rz = [x for x in recs if x["zoom"] == z]
        u = rz[0]["unit"]
        print(f"{z:6s} {len(rz):6d} {sum(x['length'] for x in rz):10.1f} {u} "
              f"{np.median([x['mean_width'] for x in rz]):10.2f} {u} {max(x['max_width'] for x in rz):7.2f} {u}")


if __name__ == "__main__":
    main()
