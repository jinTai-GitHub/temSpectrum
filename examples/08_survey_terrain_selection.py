#!/usr/bin/env python
"""Survey layout / terrain / selected-station figure for the T6b paper.

WHEN TO RUN
-----------
After the full-survey standard table, the T6b subset, and the terrain grid
exist.  Re-run unchanged after reprocessing; only the input paths change.

WHAT IT PINS
------------
* full survey and T6b both come from the temSpectrum standard CSV;
* terrain is the ``# vfem-terrain 1`` grid used by octreeEM; ``--origin``
  is the UTM origin of that local grid;
* selected stations are the same every-N decimation used by the inversion
  export (``--stride``);
* the annotation counts are computed from the data, not hard-coded.

OUTPUT
------
``fig_survey_terrain_selection.png`` and ``.pdf``:
(a) full survey, colour = ground elevation, T6b box, selected stations;
(b) T6b terrain with all stations and selected stations;
(c) processing counts.

EXAMPLE
-------
python examples/08_survey_terrain_selection.py \
  --survey results/survey/spectrum_data.csv \
  --t6b D:/Documents/codes/octreeEM/experiments/t6b_salinas/data/spectrum_t6b_data.csv \
  --terrain D:/Documents/codes/octreeEM/experiments/t6b_salinas/cases/t6b_salinas_fine_tot/terrain.xyz \
  --origin 74002.329198 4069503.898718 \
  --bbox 74000 77000 4069500 4075500 --stride 3 \
  --outdir D:/Documents/codes/octreeEM/experiments/t6b_salinas/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PANEL = "abcdefghijklmnop"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Survey/terrain/selection figure")
    p.add_argument("--survey", required=True, help="full-survey standard CSV")
    p.add_argument("--t6b", required=True, help="T6b standard CSV")
    p.add_argument("--terrain", required=True, help="vfem-terrain grid")
    p.add_argument("--origin", nargs=2, type=float, required=True,
                   metavar=("X0", "Y0"), help="UTM origin of the terrain grid")
    p.add_argument("--bbox", nargs=4, type=float, required=True,
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--outdir", required=True)
    p.add_argument("--name", default="fig_survey_terrain_selection")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def read_terrain(path: Path, origin: tuple[float, float]):
    lines = path.read_text().splitlines()
    if not lines[0].startswith("# vfem-terrain"):
        raise SystemExit(f"{path} is not a vfem-terrain grid")
    nx, ny, x0, y0, dx, dy = lines[1].split()
    nx, ny = int(nx), int(ny)
    x0, y0, dx, dy = float(x0), float(y0), float(dx), float(dy)
    z = np.array([float(v) for v in " ".join(lines[2:]).split()]).reshape(ny, nx)
    x = origin[0] + x0 + dx * (np.arange(nx) + 0.5)
    y = origin[1] + y0 + dy * (np.arange(ny) + 0.5)
    return x, y, -z  # z is negative-down; return elevation


def main() -> None:
    args = parse_args()
    survey = pd.read_csv(args.survey)
    t6b = pd.read_csv(args.t6b)
    xmin, xmax, ymin, ymax = args.bbox
    sel = t6b.iloc[::max(int(args.stride), 1)].copy()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10.2, 4.1), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 0.72])

    # ---- (a) full survey -------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ux = survey["UTMX"].to_numpy(float) / 1000.0
    uy = survey["UTMY"].to_numpy(float) / 1000.0
    ev = survey["ELEVATION"].to_numpy(float)
    sca = ax.scatter(ux, uy, c=ev, s=1.2, cmap="terrain", linewidths=0,
                     rasterized=True)
    ax.scatter(sel["UTMX"].to_numpy(float) / 1000.0,
               sel["UTMY"].to_numpy(float) / 1000.0,
               s=5, c="red", linewidths=0, label="T6b selected", zorder=3)
    ax.add_patch(plt.Rectangle((xmin / 1000, ymin / 1000),
                               (xmax - xmin) / 1000, (ymax - ymin) / 1000,
                               fill=False, ec="red", lw=1.2, zorder=4))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Easting (km)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Full survey", fontsize=9)
    ax.text(0.02, 0.98, f"({PANEL[0]})", transform=ax.transAxes, va="top",
            ha="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    cb = fig.colorbar(sca, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("Ground elevation (m)", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # ---- (b) T6b terrain -------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    tx, ty, tz = read_terrain(Path(args.terrain), tuple(args.origin))
    mesh = ax.pcolormesh(tx / 1000, ty / 1000, tz, cmap="terrain",
                         shading="auto", rasterized=True)
    cs = ax.contour(tx / 1000, ty / 1000, tz, levels=np.arange(0, 60, 10),
                    colors="k", linewidths=0.35, alpha=0.6)
    ax.clabel(cs, inline=True, fontsize=5, fmt="%d")
    ax.scatter(t6b["UTMX"].to_numpy(float) / 1000.0,
               t6b["UTMY"].to_numpy(float) / 1000.0,
               s=2, c="0.25", linewidths=0, alpha=0.55, label="T6b stations")
    ax.scatter(sel["UTMX"].to_numpy(float) / 1000.0,
               sel["UTMY"].to_numpy(float) / 1000.0,
               s=7, c="red", linewidths=0, label="selected", zorder=3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(xmin / 1000, xmax / 1000)
    ax.set_ylim(ymin / 1000, ymax / 1000)
    ax.set_xlabel("Easting (km)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("T6b terrain and stations", fontsize=9)
    ax.text(0.02, 0.98, f"({PANEL[1]})", transform=ax.transAxes, va="top",
            ha="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    cb = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("Elevation (m)", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # ---- (c) counts ------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    n_full = len(survey)
    n_box = int(((survey["UTMX"] >= xmin) & (survey["UTMX"] <= xmax) &
                 (survey["UTMY"] >= ymin) & (survey["UTMY"] <= ymax)).sum())
    n_t6b = len(t6b)
    n_sel = len(sel)
    names = ["full survey", "in T6b box", "T6b QC", "selected"]
    vals = [n_full, n_box, n_t6b, n_sel]
    ypos = np.arange(len(vals))
    ax.barh(ypos, vals, color=["0.65", "0.5", "0.35", "C3"], height=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("station count (log)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Selection", fontsize=9)
    ax.text(0.02, 0.98, f"({PANEL[2]})", transform=ax.transAxes, va="top",
            ha="left", fontsize=10, fontweight="bold")
    for yy, v in zip(ypos, vals):
        ax.text(v * 1.08, yy, f"{v:d}", va="center", fontsize=7)
    ax.set_xlim(1, max(vals) * 2.5)

    fig.savefig(outdir / f"{args.name}.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{args.name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"full={n_full} box={n_box} t6b={n_t6b} selected={n_sel}")
    print(f"wrote {outdir / (args.name + '.png')}")


if __name__ == "__main__":
    main()
