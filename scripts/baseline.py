"""
Stage 4a - Classical crack segmentation baseline (OpenCV + scikit-image), no learning.

Steps (each parameter is in PARAMS and saved to results/baseline_params.json):
    1. CLAHE          local contrast, so cracks in shadow and in bright areas both stand out
    2. Gaussian blur  removes concrete / asphalt grain before thresholding
    3. Black-hat      (closing - image) keeps thin dark structures narrower than the kernel: cracks
    4. Threshold      adaptive mean threshold on the black-hat image  (or Canny edges, mode="canny")
    5. Morphology     closing joins broken crack segments, opening removes isolated specks
    6. Small blobs    connected regions under min_area px are removed, and so are compact
                      blobs (cracks are long and thin, so low elongation = not a crack)

Tune on the VALIDATION split only, then run once on the test split:
    python scripts/baseline.py tune --split splits/val.csv              # one setting for all GSDs
    python scripts/baseline.py tune --split splits/val.csv --per-zoom   # one setting per GSD level
    python scripts/baseline.py tune --split splits/val.csv --per-zoom --grid thr_c=-6,-9,-12 min_area=50,100,200
                                                                       # widen ranges whose best value sat on the edge
    python scripts/baseline.py run  --split splits/test.csv --out outputs/baseline
    python scripts/baseline.py run  --split splits/bridge.csv --out outputs/baseline_bridge
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from skimage import measure

from common import load_gray, load_mask, pred_path, read_split
from evaluate import counts, scores

PARAMS = dict(
    mode="threshold",        # threshold or canny
    clahe_clip=2.0, clahe_tile=8,
    blur_k=3,                # Gaussian kernel (odd); 1 = no blur
    blackhat_k=15,           # must be wider than the widest crack (px)
    thr_block=31, thr_c=-5,  # adaptive threshold window and offset (negative = stricter)
    canny_low=30, canny_high=90,
    close_k=3, open_k=1,     # morphology kernels (1 = skip)
    min_area=30,             # remove regions smaller than this (px)
    min_elong=3.0,           # keep regions at least this elongated (major / minor axis)
    work_width=1024,         # photos wider than this are shrunk before processing and the mask is
                             # scaled back, so kernel sizes mean the same on every photo (0 = off)
)


def enhance(gray, p):
    """Steps 1-3: CLAHE, blur, black-hat. Output is bright where the image has thin dark lines."""
    clahe = cv2.createCLAHE(clipLimit=p["clahe_clip"], tileGridSize=(p["clahe_tile"],) * 2).apply(gray)
    img = cv2.GaussianBlur(clahe, (p["blur_k"],) * 2, 0) if p["blur_k"] > 1 else clahe
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["blackhat_k"],) * 2)
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, k)


def binarise(bh, p):
    """Step 4: adaptive threshold (or Canny) on the black-hat image."""
    if p["mode"] == "canny":
        return (cv2.Canny(bh, p["canny_low"], p["canny_high"]) > 0).astype(np.uint8)
    m = cv2.adaptiveThreshold(bh, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, p["thr_block"], p["thr_c"])
    return ((m > 0) & (bh > 0)).astype(np.uint8)


def clean(m, p):
    """Steps 5-6: closing / opening, then drop small and compact regions."""
    if p["close_k"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((p["close_k"],) * 2, np.uint8))
    if p["open_k"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((p["open_k"],) * 2, np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = stats[:, cv2.CC_STAT_AREA] >= p["min_area"]       # fast area filter first
    ok[0] = False
    for reg in measure.regionprops(np.where(ok[lab], lab, 0)):   # elongation only for the survivors
        ok[reg.label] = reg.axis_major_length / max(reg.axis_minor_length, 1.0) >= p["min_elong"]
    return ok[lab].astype(np.uint8)


def segment(gray, p=PARAMS):
    h, w = gray.shape
    ww = p.get("work_width", 0)
    if ww and w > ww:
        small = cv2.resize(gray, (ww, round(h * ww / w)), interpolation=cv2.INTER_AREA)
        m = clean(binarise(enhance(small, p), p), p)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return clean(binarise(enhance(gray, p), p), p)


def cmd_tune(a):
    split = read_split(a.split, a.root)
    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    if not a.per_zoom:
        p, log = tune(split, a)
        json.dump(p, open(out / "baseline_params.json", "w"), indent=2)
    else:
        # sizes are in pixels, so the best kernel / area settings change with GSD: tune each level
        p, log = {}, []
        for z in sorted({r["zoom"] for r in split}):
            print(f"\n--- zoom {z} ---")
            p[z], lz = tune([r for r in split if r["zoom"] == z], a)
            log += [{"zoom": z, **x} for x in lz]
        json.dump(p, open(out / "baseline_params.json", "w"), indent=2)
    with open(out / "baseline_tuning_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print("Best parameters saved to", out / "baseline_params.json", "- full grid in baseline_tuning_log.csv")


def tune(split, a):
    rows = [(load_gray(r["image"]), load_mask(r["mask"])) for r in split]
    ww = PARAMS["work_width"]                       # tune at the same working size as the run
    rows = [(cv2.resize(g, (ww, round(g.shape[0] * ww / g.shape[1])), interpolation=cv2.INTER_AREA),
             cv2.resize(m, (ww, round(m.shape[0] * ww / m.shape[1])), interpolation=cv2.INTER_NEAREST))
            if ww and g.shape[1] > ww else (g, m) for g, m in rows]
    if a.max_images and len(rows) > a.max_images:
        rows = rows[::len(rows) // a.max_images][:a.max_images]
    # distance to the nearest true crack is fixed per image, so compute it once
    rows = [(g, gt, cv2.distanceTransform((1 - gt).astype(np.uint8), cv2.DIST_L2, 3)) for g, gt in rows]
    # 192 settings: widen a range only if the best value lands on its edge
    g_enh = dict(blur_k=[1, 3], blackhat_k=[11, 15, 21])
    g_bin = dict(thr_block=[21, 41], thr_c=[-3, -6])
    g_cln = dict(close_k=[1, 3], min_area=[20, 50], min_elong=[2.0, 3.0])
    for item in a.grid or []:                       # --grid thr_c=-6,-9,-12 min_area=50,100,200
        k, vals = item.split("=")
        vals = [float(v) if "." in v else int(v) for v in vals.split(",")]
        for g in (g_enh, g_bin, g_cln):
            if k in g:
                g[k] = vals
    n_set = np.prod([len(v) for g in (g_enh, g_bin, g_cln) for v in g.values()])
    print(f"{n_set} settings x {len(rows)} validation images (objective: F1 with {a.tol} px tolerance)")
    best, log, i = None, [], 0
    for ve in itertools.product(*g_enh.values()):           # stages are cached: enhance once per setting
        pe = {**PARAMS, "mode": a.mode, **dict(zip(g_enh, ve))}
        bhs = [enhance(g, pe) for g, _, _ in rows]   # rows are already at working size
        for vb in (itertools.product(*g_bin.values()) if a.mode == "threshold" else [()]):
            pb = {**pe, **dict(zip(g_bin, vb))}
            bins = [binarise(bh, pb) for bh in bhs]
            for vc in itertools.product(*g_cln.values()):
                p = {**pb, **dict(zip(g_cln, vc))}; i += 1
                tot = dict(tp=0, fp=0, fn=0, pred_near=0, gt_found=0, n_pred=0, n_gt=0)
                for b, (_, gt, dgt) in zip(bins, rows):
                    c = counts(clean(b, p), gt, a.tol, d_gt=dgt)
                    for k in tot:
                        tot[k] += c[k]
                s = scores(tot)
                setting = {k: p[k] for k in (*g_enh, *g_bin, *g_cln)}
                log.append({**setting, **{k: round(v, 4) for k, v in s.items()}})
                if best is None or s["f1_tol"] > best[1]["f1_tol"]:
                    best = (p, s)
                    print(f"[{i}/{n_set}] new best F1_tol {s['f1_tol']:.3f}  strict F1 {s['f1']:.3f}  {setting}")
    return best[0], log


def cmd_run(a):
    p = json.load(open(a.params)) if Path(a.params).exists() else PARAMS
    print("parameters:", p)
    rows = read_split(a.split, a.root)
    per_zoom = "mode" not in p                          # saved by tune --per-zoom
    for r in rows:
        pz = p.get(r["zoom"], next(iter(p.values()))) if per_zoom else p
        m = segment(load_gray(r["image"]), pz)
        dst = pred_path(a.out, r); dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), m * 255)
    print(f"{len(rows)} masks written to {a.out}/<zoom>/")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune"); t.add_argument("--split", required=True); t.add_argument("--mode", default="threshold", choices=["threshold", "canny"])
    t.add_argument("--per-zoom", action="store_true", help="tune a separate setting for each zoom / GSD level")
    t.add_argument("--grid", nargs="*", help="replace grid ranges, e.g. thr_c=-6,-9,-12 min_area=50,100,200")
    t.add_argument("--max-images", type=int, default=40, help="sample of validation images for speed (0 = all)")
    r = sub.add_parser("run"); r.add_argument("--split", required=True); r.add_argument("--out", default="outputs/baseline")
    r.add_argument("--params", default="results/baseline_params.json")
    for s in (t, r):
        s.add_argument("--root", default="."); s.add_argument("--tol", type=int, default=2)
        s.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    {"tune": cmd_tune, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
