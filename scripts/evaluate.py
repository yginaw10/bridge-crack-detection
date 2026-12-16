"""
Stage 5 - Evaluation, used for BOTH methods (classical baseline and Gideon's U-Net).

Strict score    : pixel by pixel. TP = predicted crack pixel that is a true crack pixel.
Tolerance score : a predicted pixel counts as correct if a true crack pixel lies within TOL px,
                  and a true pixel counts as found if a predicted pixel lies within TOL px.
                  Cracks are only 1-3 px wide, so a 1 px offset in the label would otherwise
                  make a correct detection look wrong.

Centreline score: the true mask is thinned to its centre line first (skimage skeletonize), and
                  recall is the share of that line found within TOL px. Bridge labels (dacl10k)
                  are drawn as wide outlines, so a correct thin detection would otherwise look like
                  a partial miss.
Image level     : an image counts as "crack found" if more than --img-thr of its pixels are
                  predicted crack. Reported as the share of crack images found and the share of
                  crack-free images wrongly flagged (false-alarm rate) - what an inspector sees.

Scores are micro-averaged (pixel counts summed over all test images, then P/R/F1/IoU),
so large and small images weigh by their pixels. Per-image scores are saved too.

    python scripts/evaluate.py --split splits/test.csv --pred outputs/baseline --method Baseline
    python scripts/evaluate.py --split splits/test.csv --pred outputs/unet --method U-Net
    python scripts/evaluate.py --split splits/bridge.csv --pred outputs/unet_bridge --method U-Net --tag bridge
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from common import load_mask, pred_path, read_split


def counts(pred, gt, tol=2, d_gt=None):
    """Pixel counts for one image. pred, gt: 0/1 arrays of the same size.
    d_gt (distance to the nearest true crack) can be passed in when it is reused, e.g. while tuning."""
    pred = pred.astype(bool); gt = gt.astype(bool)
    c = dict(tp=int((pred & gt).sum()), fp=int((pred & ~gt).sum()), fn=int((~pred & gt).sum()))
    # distance (px) from every pixel to the nearest true / predicted crack pixel
    if d_gt is None:
        d_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
    d_pr = cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, 3)
    c["pred_near"] = int((pred & (d_gt <= tol)).sum())   # predicted pixels close to a true crack
    c["gt_found"] = int((gt & (d_pr <= tol)).sum())      # true pixels close to a prediction
    c["n_pred"], c["n_gt"] = int(pred.sum()), int(gt.sum())
    skel = skeletonize(gt) if gt.any() else gt
    c["n_cl"] = int(skel.sum())
    c["cl_found"] = int((skel & (d_pr <= tol)).sum())     # centre-line pixels near a prediction
    return c


def scores(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    pt = c["pred_near"] / c["n_pred"] if c["n_pred"] else 0.0
    rt = c["gt_found"] / c["n_gt"] if c["n_gt"] else 0.0
    f1t = 2 * pt * rt / (pt + rt) if pt + rt else 0.0
    rc = c.get("cl_found", 0) / c["n_cl"] if c.get("n_cl") else 0.0
    f1c = 2 * pt * rc / (pt + rc) if pt + rc else 0.0
    return dict(precision=p, recall=r, f1=f1, iou=iou, precision_tol=pt, recall_tol=rt, f1_tol=f1t,
                recall_cl=rc, f1_cl=f1c)


COLS = ["method", "zoom", "gsd_mm", "images", "precision", "recall", "f1", "iou",
        "precision_tol", "recall_tol", "f1_tol", "recall_cl", "f1_cl",
        "crack_images_found", "clean_images_flagged"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--pred", required=True, help="folder of predicted masks: <pred>/<zoom>/<image>.png")
    ap.add_argument("--method", required=True, help="name used in tables and charts")
    ap.add_argument("--tag", default="test", help="test or bridge")
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--img-thr", type=float, default=0.001, help="share of pixels for an image to count as flagged")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows = read_split(a.split, a.root)
    per_zoom = defaultdict(lambda: defaultdict(int))
    gsd_of = {}
    per_image = []
    img = defaultdict(lambda: [0, 0, 0, 0])   # zoom -> [crack imgs, found, clean imgs, flagged]
    for r in rows:
        gt = load_mask(r["mask"])
        pp = pred_path(a.pred, r)
        if not pp.exists():
            print("missing prediction:", pp); continue
        pr = load_mask(pp)
        if pr.shape != gt.shape:   # U-Net output may be resized: bring it back to the label size
            pr = cv2.resize(pr, gt.shape[::-1], interpolation=cv2.INTER_NEAREST)
        c = counts(pr, gt, a.tol)
        flagged = pr.mean() > a.img_thr
        for z in (r["zoom"], "ALL"):
            if gt.any():
                img[z][0] += 1; img[z][1] += flagged
            else:
                img[z][2] += 1; img[z][3] += flagged
        for k, v in c.items():
            per_zoom[r["zoom"]][k] += v; per_zoom["ALL"][k] += v
        gsd_of[r["zoom"]] = r["gsd_mm"]
        per_image.append(dict(method=a.method, zoom=r["zoom"], image=Path(r["image"]).name, **scores(c)))

    with open(out / f"per_image_{a.tag}_{a.method}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0])); w.writeheader(); w.writerows(per_image)
    summary = out / f"metrics_{a.tag}.csv"          # one file for all methods, rows appended
    if summary.exists() and open(summary).readline().strip().split(",") != COLS:
        summary.replace(summary.with_suffix(".old.csv"))   # written by an older version of this script
    new = not summary.exists()
    with open(summary, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        n_img = defaultdict(int)
        for p in per_image:
            n_img[p["zoom"]] += 1; n_img["ALL"] += 1
        for z, c in sorted(per_zoom.items(), key=lambda kv: (kv[0] == "ALL", gsd_of.get(kv[0]) or 0)):
            s = scores(c)
            ci, cf, ni, nf = img[z]
            found = cf / ci if ci else ""
            flag = nf / ni if ni else ""
            w.writerow([a.method, z, gsd_of.get(z, ""), n_img[z]] + [round(s[k], 4) for k in COLS[4:13]]
                       + [round(found, 3) if ci else "", round(flag, 3) if ni else ""])
            print(f"{a.method:10s} {z:6s} P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f} "
                  f"IoU {s['iou']:.3f} | tol{a.tol}px F1 {s['f1_tol']:.3f} | centreline R {s['recall_cl']:.3f} "
                  f"F1 {s['f1_cl']:.3f}")
            print(f"{'':17s} images: {cf}/{ci} crack images found"
                  + (f", {nf}/{ni} crack-free images wrongly flagged" if ni else ""))
    print("appended to", summary)


if __name__ == "__main__":
    main()
