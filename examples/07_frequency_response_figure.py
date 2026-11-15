#!/usr/bin/env python
"""Frequency-domain response figure for the T6b (or another) AEM survey.

WHEN TO RUN
-----------
Run after a standard ``spectrum_data.csv`` and ``spectrum_info.json`` exist
(the temSpectrum standard format).  Re-run it unchanged after the data are
reprocessed; the only things that change are the two input paths.

WHAT IT PINS
------------
* the input is the temSpectrum standard CSV, not the GEX/time-domain file;
* frequencies and column labels come from ``spectrum_info.json``;
* the spatial subset is a UTM box, and ``--stride`` is the same every-3
  decimation used by the T6b inversion export;
* amplitude is ``hypot(Re, Im)`` in T/A, plotted as ``log10``.

OUTPUT
------
``fig_frequency_response.png`` and ``.pdf`` in ``--outdir``:
five frequency maps plus a median amplitude-vs-frequency panel.

EXAMPLE (current T6b data)
--------------------------
python examples/07_frequency_response_figure.py \
  --data results/survey/spectrum_data.csv \
  --info results/survey/spectrum_info.json \
  --bbox 74000 77000 4069500 4075500 --stride 3 \
  --outdir D:/Documents/codes/octreeEM/experiments/t6b_salinas/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PANEL = "abcdefghijklmnop"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frequency-domain AEM response figure")
    p.add_argument("--data", required=True, help="spectrum_data.csv (standard format)")
    p.add_argument("--info", required=True, help="spectrum_info.json")
    p.add_argument("--outdir", required=True, help="output directory")
    p.add_argument("--bbox", nargs=4, type=float, metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                   default=None, help="UTM subset; default: all data")
    p.add_argument("--stride", type=int, default=1, help="keep every Nth row")
    p.add_argument("--freqs", nargs="*", type=float, default=None,
                   help="frequency subset in Hz; default: all frequencies in info")
    p.add_argument("--name", default="fig_frequency_response")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def load(info_path: Path, data_path: Path) -> tuple[pd.DataFrame, list[float], list[str]]:
    info = json.loads(info_path.read_text(encoding="utf-8"))
    freqs = [float(v) for v in info["frequencies_hz"]]
    labels = [str(v) for v in info["frequency_labels"]]
    df = pd.read_csv(data_path)
    need = {"UTMX", "UTMY", "LINE_NO", "RECORD"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{data_path} missing columns: {sorted(missing)}")
    return df, freqs, labels


def pick(df: pd.DataFrame, bbox, stride: int) -> pd.DataFrame:
    d = df
    if bbox is not None:
        xmin, xmax, ymin, ymax = bbox
        d = d[(d.UTMX >= xmin) & (d.UTMX <= xmax) &
              (d.UTMY >= ymin) & (d.UTMY <= ymax)]
    d = d.iloc[::max(int(stride), 1)].copy()
    return d


def main() -> None:
    args = parse_args()
    df_all, freqs, labels = load(Path(args.info), Path(args.data))
    df = pick(df_all, args.bbox, args.stride)
    if df.empty:
        raise SystemExit("empty selection: check --bbox/--stride")
    if args.freqs:
        keep = [i for i, f in enumerate(freqs) if any(abs(f - q) < 1e-6 for q in args.freqs)]
        freqs = [freqs[i] for i in keep]
        labels = [labels[i] for i in keep]
    if not freqs:
        raise SystemExit("no frequencies selected")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    amp = {}
    for f, lab in zip(freqs, labels):
        re = df[f"SPEC_DAT_RE_{lab}"].to_numpy(float)
        im = df[f"SPEC_DAT_IM_{lab}"].to_numpy(float)
        amp[f] = np.hypot(re, im)

    x = df["UTMX"].to_numpy(float) / 1000.0
    y = df["UTMY"].to_numpy(float) / 1000.0

    # ---- figure geometry: N frequency maps + one spectrum panel ----------
    n = len(freqs)
    ncols = 3
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.4, 2.35 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    vmin = min(np.nanpercentile(amp[f], 2) for f in freqs)
    vmax = max(np.nanpercentile(amp[f], 98) for f in freqs)
    vmin = max(vmin, 1e-15)
    vmax = max(vmax, vmin * 10)
    norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")

    sc = None
    for i, f in enumerate(freqs):
        ax = axes[i]
        a = amp[f]
        good = np.isfinite(a) & (a > 0)
        sc = ax.scatter(x[good], y[good], c=a[good], s=12, marker="s",
                        cmap=cmap, norm=norm, linewidths=0, rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{f:g} Hz", fontsize=9)
        ax.set_xlabel("Easting (km)", fontsize=8)
        ax.set_ylabel("Northing (km)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.text(0.02, 0.98, f"({PANEL[i]})", transform=ax.transAxes,
                va="top", ha="left", fontsize=10, fontweight="bold")

    # spectrum panel
    ax = axes[n]
    med = np.array([np.nanmedian(amp[f]) for f in freqs])
    lo = np.array([np.nanpercentile(amp[f], 10) for f in freqs])
    hi = np.array([np.nanpercentile(amp[f], 90) for f in freqs])
    ax.fill_between(freqs, lo, hi, color="0.75", alpha=0.5, lw=0,
                    label="p10–p90")
    ax.loglog(freqs, med, "o-", color="C0", ms=4, lw=1.2, label="median")
    ax.set_xlabel("Frequency (Hz)", fontsize=8)
    ax.set_ylabel(r"$|B|$ (T/A)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.text(0.02, 0.98, f"({PANEL[n]})", transform=ax.transAxes,
            va="top", ha="left", fontsize=10, fontweight="bold")
    ax.set_title(f"n = {len(df)} stations", fontsize=9)

    for ax in axes[n + 1:]:
        ax.set_visible(False)

    if sc is not None:
        cb = fig.colorbar(sc, ax=axes[:n].tolist(), shrink=0.85, pad=0.01)
        cb.set_label(r"$|B|$ (T/A)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    fig.savefig(outdir / f"{args.name}.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(outdir / f"{args.name}.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"selected {len(df)} / {len(df_all)} stations")
    for f in freqs:
        print(f"  {f:g} Hz  median |B| = {np.nanmedian(amp[f]):.4e} T/A")
    print(f"wrote {outdir / (args.name + '.png')}")
    print(f"wrote {outdir / (args.name + '.pdf')}")


if __name__ == "__main__":
    main()
