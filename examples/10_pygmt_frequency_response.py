#!/usr/bin/env python
"""PyGMT frequency-domain response figure for the paper.

Only the three frequencies used by the 3-D inversion (100, 400, 1600 Hz) are
shown.  The irregular station values are triangulated with GMT ``triangulate``
and drawn as a filled grid (the PyGMT equivalent of a triangulated filled
contour), with thin contour lines.  No raw station scatter is drawn.

ENVIRONMENT
-----------
    conda run -n pygmt python examples/10_pygmt_frequency_response.py ...
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pygmt
import xarray as xr
from pygmt.params import Position

PANEL = "abcdefghij"
USE_FREQS = (100.0, 400.0, 1600.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PyGMT frequency-domain figure")
    p.add_argument("--data", required=True)
    p.add_argument("--info", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--bbox", nargs=4, type=float,
                   metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--name", default="fig2_frequency_response_pygmt")
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    info = json.loads(Path(args.info).read_text(encoding="utf-8"))
    all_freqs = [float(v) for v in info["frequencies_hz"]]
    all_labels = [str(v) for v in info["frequency_labels"]]
    keep = [i for i, f in enumerate(all_freqs)
            if any(abs(f - q) < 1e-6 for q in USE_FREQS)]
    freqs = [all_freqs[i] for i in keep]
    labels = [all_labels[i] for i in keep]
    if len(freqs) != 3:
        raise SystemExit(f"need 100/400/1600 Hz in info, got {freqs}")

    df = pd.read_csv(args.data)
    if args.bbox is not None:
        xmin, xmax, ymin, ymax = args.bbox
        df = df[(df.UTMX >= xmin) & (df.UTMX <= xmax) &
                (df.UTMY >= ymin) & (df.UTMY <= ymax)]
    df = df.iloc[:: max(int(args.stride), 1)].copy()
    if df.empty:
        raise SystemExit("empty selection")

    x = df["UTMX"].to_numpy(float) / 1000.0
    y = df["UTMY"].to_numpy(float) / 1000.0
    amp = {}
    for lab in labels:
        re = df[f"SPEC_DAT_RE_{lab}"].to_numpy(float)
        im = df[f"SPEC_DAT_IM_{lab}"].to_numpy(float)
        amp[lab] = np.hypot(re, im)
    logs = {lab: np.log10(np.maximum(amp[lab], 1e-30)) for lab in labels}
    vals = np.concatenate([logs[lab][np.isfinite(logs[lab])] for lab in labels])
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    center = float(np.nanmedian(vals))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pygmt.config(
        FONT="Times-Roman",
        FONT_ANNOT_PRIMARY="8p",
        FONT_LABEL="8p",
        FONT_TITLE="9p",
        FONT_HEADING="9p",
        PS_CHAR_ENCODING="Standard+",
        MAP_FRAME_TYPE="plain",
        MAP_TICK_PEN_PRIMARY="0.4p,black",
        MAP_FRAME_PEN="0.6p,black",
        FORMAT_GEO_MAP="+ddd",
    )

    reg = [74, 77, 4069.5, 4075.5]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cpt = td / "amp.cpt"
        pygmt.makecpt(cmap="vik", series=[vmin, vmax], output=cpt)

        fig = pygmt.Figure()
        w, h = 4.7, 9.4
        dx = 5.25
        fig.shift_origin(yshift="1.0c")
        for i, lab in enumerate(labels):
            if i:
                fig.shift_origin(xshift=f"{dx:.2f}c")
            grid = td / f"f{i}.nc"
            data = np.c_[x, y, logs[lab]]
            pygmt.triangulate.regular_grid(
                data=data,
                region=reg,
                spacing="0.05",
                outgrid=grid,
            )
            # remove any degree/units metadata so GMT keeps a Cartesian axis
            ds = xr.open_dataset(grid).load()
            ds.close()
            ds.x.attrs = {}
            ds.y.attrs = {}
            ds.to_netcdf(grid)
            if i == 0:
                frame = [f"WSne+t{freqs[i]:g} Hz", "xaf+lEasting (km)",
                         "yaf+lNorthing (km)"]
            else:
                frame = [f"S+t{freqs[i]:g} Hz", "xaf+lEasting (km)"]
            fig.grdimage(
                grid=grid,
                region=reg,
                projection=f"X{w}c/{h}c",
                cmap=cpt,
                nan_transparent=True,
                frame=frame,
            )
            if i > 0:
                fig.plot(
                    x=[reg[0], reg[1], reg[1], reg[0], reg[0]],
                    y=[reg[2], reg[2], reg[3], reg[3], reg[2]],
                    pen="0.45p,black",
                )
            fig.grdcontour(
                grid=grid,
                levels=np.arange(vmin, vmax + 1e-9, 0.2),
                pen="0.15p,gray25",
            )
            fig.text(text=f"({PANEL[i]})", position="TL",
                     offset=("0.2c", "-0.2c"), font="9p,Times-Bold,black",
                     justify="TL", fill="white@25%", pen="0.2p,black")

        with pygmt.config(FONT_ANNOT_PRIMARY="14p", FONT_LABEL="14p"):
            fig.colorbar(
                cmap=cpt,
                position=Position("MR", cstype="outside", offset=(0.3, 0)),
                length="8c", width="0.32c", orientation="vertical",
                frame="af+llog@-10@- |B| (T/A)",
            )

        fig.savefig(outdir / f"{args.name}.png", dpi=args.dpi)
        fig.savefig(outdir / f"{args.name}.pdf")

    print(f"selected {len(df)} stations; freqs={freqs}")
    print(f"wrote {outdir / (args.name + '.png')}")
    print(f"wrote {outdir / (args.name + '.pdf')}")


if __name__ == "__main__":
    main()
