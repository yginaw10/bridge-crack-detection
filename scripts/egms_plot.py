"""
Stage 7 support (with Ebenezer) - map and time series from an EGMS Explorer CSV export.

EGMS point files have one row per measurement point: an id, coordinates (easting/northing in
EPSG:3035, or longitude/latitude), the mean velocity (mm/year) and one column per acquisition
date (e.g. 20190106) holding the displacement in mm. The script finds those columns itself.

    python scripts/egms_plot.py --csv data/egms_bridge.csv --title "Bridge name"
    python scripts/egms_plot.py --csv data/egms_bridge.csv --deck-ids 1234 1235 1240   # points on the deck only
"""
import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def find(cols, *names):
    low = {c.lower(): c for c in cols}
    for n in names:
        for lc, c in low.items():
            if lc == n or lc.startswith(n):
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--title", default="Bridge")
    ap.add_argument("--deck-ids", nargs="*", default=[], help="point ids on the bridge deck (default: all points)")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    with open(a.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0])
    date_cols = [c for c in cols if re.fullmatch(r"\d{8}", c.strip())]
    dates = [datetime.strptime(c.strip(), "%Y%m%d") for c in date_cols]
    pid = find(cols, "pid", "id", "point")
    x = find(cols, "easting", "longitude", "lon", "x")
    y = find(cols, "northing", "latitude", "lat", "y")
    vel = find(cols, "mean_velocity", "velocity", "vel")
    if not date_cols:
        raise SystemExit("No date columns (YYYYMMDD) found: check the export includes the time series.")
    if a.deck_ids:
        rows = [r for r in rows if r[pid] in set(a.deck_ids)]
    ts = np.array([[float(r[c]) if r[c] not in ("", None) else np.nan for c in date_cols] for r in rows])
    v = np.array([float(r[vel]) for r in rows]) if vel else np.nanmean(np.diff(ts, axis=1), axis=1) * 365 / 6
    Path(a.out).mkdir(exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    lim = max(abs(np.nanpercentile(v, 5)), abs(np.nanpercentile(v, 95)), 1)
    sc = ax1.scatter([float(r[x]) for r in rows], [float(r[y]) for r in rows], c=v, cmap="RdBu", vmin=-lim, vmax=lim, s=18, edgecolor="k", lw=0.2)
    fig.colorbar(sc, ax=ax1, label="Mean velocity (mm/yr, + towards satellite)")
    ax1.set_title(f"{a.title}: EGMS points ({len(rows)})", fontsize=10); ax1.set_xlabel(x); ax1.set_ylabel(y)
    ax1.set_aspect("equal", adjustable="datalim")
    for t in ts:
        ax2.plot(dates, t, color="0.8", lw=0.6)
    mean = np.nanmean(ts, axis=0)
    ax2.plot(dates, mean, color="#c8102e", lw=2, label="mean of points")
    d = np.array([(t - dates[0]).days for t in dates]) / 365.25
    good = ~np.isnan(mean)
    slope, icpt = np.polyfit(d[good], mean[good], 1)
    ax2.plot(dates, icpt + slope * d, "k--", lw=1, label=f"trend {slope:+.1f} mm/yr")
    ax2.set_ylabel("Displacement (mm)"); ax2.set_title("Displacement time series", fontsize=10); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(a.out) / "egms_bridge.png"
    fig.savefig(out, dpi=200)
    print(f"{len(rows)} points, {len(dates)} dates ({dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}), "
          f"mean trend {slope:+.2f} mm/yr, velocity range {np.nanmin(v):+.1f} to {np.nanmax(v):+.1f} mm/yr")
    print("figure:", out)


if __name__ == "__main__":
    main()
