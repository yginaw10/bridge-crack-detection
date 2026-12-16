"""
Stage 5 - Results table and F1-vs-GSD chart (one line per method), plus size-error table and
example overlays for the report.

    python scripts/plot_results.py --metrics results/metrics_test.csv
    python scripts/plot_results.py --metrics results/metrics_test.csv --sizes results/crack_sizes_GroundTruth.csv results/crack_sizes_Baseline.csv results/crack_sizes_U-Net.csv
    python scripts/plot_results.py --overlays --split splits/test.csv --pred outputs/baseline --n 4
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import load_gray, load_mask, pred_path, read_split

COLOURS = {"Baseline": "#e45756", "U-Net": "#4c78a8"}


def read_metrics(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    latest = {}
    for r in rows:                      # if a method was run twice, keep its latest rows
        latest[(r["method"], r["zoom"])] = r
    return list(latest.values())


def metrics_table(rows, out):
    hdr = ["Method", "Zoom", "GSD (mm/px)", "Images", "Precision", "Recall", "F1", "IoU", "F1 (2 px tol.)",
           "F1 (centreline)", "Crack images found", "Clean images flagged"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    fmt = lambda v: f"{float(v):.3f}" if v not in ("", None) else "-"
    for r in sorted(rows, key=lambda r: (r["method"], r["zoom"] == "ALL", float(r["gsd_mm"] or 0))):
        lines.append("| " + " | ".join([r["method"], r["zoom"], r["gsd_mm"] or "-", r["images"],
                                        *(fmt(r.get(k)) for k in ("precision", "recall", "f1", "iou", "f1_tol",
                                                                  "f1_cl", "crack_images_found", "clean_images_flagged"))]) + " |")
    text = "\n".join(lines)
    Path(out).write_text(text + "\n")
    print(text)


def f1_vs_gsd(rows, out):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    by = defaultdict(list)
    for r in rows:
        if r["zoom"] != "ALL" and r["gsd_mm"]:
            by[r["method"]].append((float(r["gsd_mm"]), float(r["f1"]), float(r["f1_tol"]), r["zoom"]))
    for m, pts in by.items():
        pts.sort()
        g = [p[0] for p in pts]
        col = COLOURS.get(m)
        ax.plot(g, [p[2] for p in pts], "o-", color=col, label=f"{m} (2 px tolerance)")
        ax.plot(g, [p[1] for p in pts], "o--", color=col, alpha=0.6, label=f"{m} (strict)")
        for x, _, y, z in pts:
            ax.annotate(z, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Ground sampling distance (mm per pixel)  ->  coarser")
    ax.set_ylabel("F1"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.set_title("Crack detection F1 against image resolution", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)
    print("chart:", out)


def size_table(files, out):
    """Total crack length and median width per zoom for ground truth and each method, with % error."""
    data = {}
    for f in files:
        with open(f, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            data[rows[0]["source"]] = rows
    gt = data.get("GroundTruth")
    lines = ["| Source | Zoom | Cracks | Total length | Length error | Median width | Width error |", "|---|---|---|---|---|---|---|"]
    for src, rows in data.items():
        for z in sorted({r["zoom"] for r in rows}):
            rz = [r for r in rows if r["zoom"] == z]
            L = sum(float(r["length"]) for r in rz); Wm = float(np.median([float(r["mean_width"]) for r in rz]))
            u = rz[0]["unit"]
            if gt and src != "GroundTruth":
                gz = [r for r in gt if r["zoom"] == z]
                GL = sum(float(r["length"]) for r in gz); GW = float(np.median([float(r["mean_width"]) for r in gz])) if gz else 0
                el = f"{(L - GL) / GL * 100:+.0f} %" if GL else "-"; ew = f"{(Wm - GW) / GW * 100:+.0f} %" if GW else "-"
            else:
                el = ew = "-"
            lines.append(f"| {src} | {z} | {len(rz)} | {L:.0f} {u} | {el} | {Wm:.2f} {u} | {ew} |")
    text = "\n".join(lines)
    Path(out).write_text(text + "\n"); print(text)


def overlays(split, pred_dir, n, out, zoom=None):
    """Image | ground truth | prediction, coloured: green = correct, red = false alarm, blue = missed."""
    rows = read_split(split)
    pick = rows[:: max(1, len(rows) // n)][:n]
    if zoom:
        pick = [r for r in rows if r["zoom"] == zoom][:: max(1, len([r for r in rows if r["zoom"] == zoom]) // n)][:n]
    tiles = []
    for r in pick:
        g = load_gray(r["image"])
        pr = load_mask(pred_path(pred_dir, r)).astype(bool)
        # no mask yet: show the prediction in red only, with an empty truth panel
        gt = load_mask(r["mask"]).astype(bool) if r["mask"] and Path(r["mask"]).is_file() else np.zeros_like(pr)
        col = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        ov = col.copy()
        ov[pr & gt] = (0, 200, 0); ov[pr & ~gt] = (0, 0, 255); ov[~pr & gt] = (255, 128, 0)
        h = 256
        row = [cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h), interpolation=cv2.INTER_NEAREST)
               for x in (col, cv2.cvtColor(gt.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR), ov)]
        tiles.append(np.hstack(row))
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 4, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(str(out), np.vstack(tiles)); print("overlay figure:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics_test.csv")
    ap.add_argument("--sizes", nargs="*", default=[])
    ap.add_argument("--overlays", action="store_true"); ap.add_argument("--split"); ap.add_argument("--pred")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--zoom", default=None, help="overlays from one zoom level only")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    if a.overlays:
        name = Path(a.pred).name
        tag = f"_{a.zoom}" if a.zoom else ""
        return overlays(a.split, a.pred, a.n, Path(a.out) / f"overlay_{name}{tag}.png", a.zoom)
    rows = read_metrics(a.metrics)
    tag = Path(a.metrics).stem
    metrics_table(rows, Path(a.out) / f"{tag}_table.md")
    f1_vs_gsd(rows, Path(a.out) / f"f1_vs_gsd_{tag}.png")
    if a.sizes:
        size_table(a.sizes, Path(a.out) / "crack_size_table.md")


if __name__ == "__main__":
    main()
