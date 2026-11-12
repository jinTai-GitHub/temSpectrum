# -*- coding: utf-8 -*-
"""Example 4 -- extract the spectrum of every station in a SkyTEM survey.

    python examples/04_survey_dataset.py
    python examples/04_survey_dataset.py --max-stations 200
    python examples/04_survey_dataset.py --frequencies 25,100,400,1600,6400

Produces the survey-level standard dataset:

    results/survey/spectrum_info.json    frequencies, reference, model, settings
    results/survey/spectrum_data.csv     one row per station, spectrum + std
    results/survey/spectrum_qc.csv       per-station QC
    results/survey/reference_model.json  cached layered reference model

The single-station extraction is reused for every sounding; missing gates
are handled by NaN masks, so partial stations are kept automatically.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

import temspectrum as ts
from plot_style import COLORS, label, save_all, style, thesis_rc

DATA_DIR = Path(
    os.environ.get(
        "SKYTEM_DATA_DIR",
        ROOT.parent / "segns-2024-tutorial" / "data",
    )
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gex", default=str(DATA_DIR / "20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex"))
    parser.add_argument("--xyz", default=str(DATA_DIR / "MCWD3_dat.xyz"))
    parser.add_argument("--out", default=str(ROOT / "results" / "survey"))
    parser.add_argument("--frequencies", default="25,100,400,1600,6400")
    parser.add_argument("--lines", default="", help="comma-separated LINE_NO filter")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--max-stations", type=int, default=None)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    frequencies = tuple(float(v) for v in args.frequencies.split(",") if v.strip())
    lines = tuple(int(v) for v in args.lines.split(",") if v.strip()) or None
    config = ts.WorkflowConfig(
        gex_path=args.gex,
        xyz_path=args.xyz,
        out_dir=args.out,
        dataset_name="SEG-NS 2024 SkyTEM Salinas Valley (MCWD3)",
        frequencies=frequencies,
        reference_line=206301,
        reference_record=5590,
        refit_reference=args.refit,
        lines=lines,
        every=args.every,
        max_stations=args.max_stations,
        export_octreeem=False,
    )
    result = ts.run_skytem_workflow(config)
    print(
        f"\n{result.n_stations} stations extracted: {result.n_ok} ok, "
        f"{result.n_flag1} insufficient gates, {result.n_flag2} failed"
    )
    print(f"info: {result.info_path}")
    print(f"data: {result.data_path}")
    print(f"qc:   {result.qc_path}")

    if args.no_figure:
        return
    dataset = ts.read_standard(result.info_path, result.data_path)
    f_target = 400.0
    idx = int(np.argmin(np.abs(dataset.frequencies - f_target)))
    xs, ys, values = [], [], []
    for station in dataset.stations:
        if station.flag != 0 or station.spectrum is None:
            continue
        amp = abs(station.spectrum.complex[idx])
        if not np.isfinite(amp) or amp <= 0:
            continue
        xs.append(station.utmx)
        ys.append(station.utmy)
        values.append(np.log10(amp))
    if not xs:
        return
    with style():
        thesis_rc()
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        fig.subplots_adjust(left=0.10, right=0.99, bottom=0.10, top=0.97)
        sc = ax.scatter(xs, ys, c=values, s=4, cmap="viridis", linewidths=0)
        ax.set_aspect("equal", adjustable="box")
        label(ax, "UTM X (m)", "UTM Y (m)")
        cb = fig.colorbar(sc, ax=ax, pad=0.015)
        cb.set_label(rf"$\log_{{10}}|B|$ at {dataset.frequencies[idx]:g} Hz  (T/A)",
                     fontfamily="Times New Roman", fontsize=9)
        for text in cb.ax.get_yticklabels():
            text.set_fontfamily("Times New Roman")
        save_all(fig, result.out_dir, "survey_map")
    print(f"map:  {result.out_dir / 'survey_map.png'}")


if __name__ == "__main__":
    main()
