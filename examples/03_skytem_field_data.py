# -*- coding: utf-8 -*-
"""Example 3 -- extract the spectrum of a real SkyTEM sounding.

The dataset is the public SEG-NS 2024 tutorial dataset (Salinas Valley,
California): a SkyTEM dual-moment system over a conductive aquifer.

    python examples/03_skytem_field_data.py
    python examples/03_skytem_field_data.py --line 206301 --record 5590
    python examples/03_skytem_field_data.py --refit          # re-fit the reference

The reference spectrum is obtained by fitting a few-layer model to the
same gates with :func:`temspectrum.fit.fit_layered_model`; the result is
cached in ``results/03_skytem_5590/reference_model.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt

import temspectrum as ts
from plot_style import COLORS, label, legend, save_all, style, thesis_rc

DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "SKYTEM_DATA_DIR",
        ROOT.parent / "segns-2024-tutorial" / "data",
    )
)
DEFAULT_GEX = "20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex"
DEFAULT_XYZ = "MCWD3_dat.xyz"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gex", default=str(DEFAULT_DATA_DIR / DEFAULT_GEX))
    parser.add_argument("--xyz", default=str(DEFAULT_DATA_DIR / DEFAULT_XYZ))
    parser.add_argument("--line", type=int, default=206301)
    parser.add_argument("--record", type=int, default=5590)
    parser.add_argument("--out", default=None, help="output directory (default: results/03_skytem_<record>)")
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--lambda-factor", type=float, default=1e2)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--refit", action="store_true", help="ignore the cached reference model")
    parser.add_argument(
        "--mgda",
        action="store_true",
        help="use MGDA (unit-normalised) instead of fixed equal data weights",
    )
    return parser.parse_args()


def load_or_fit_reference(operator, data, rel, measurements, config, args, out_dir):
    cache = out_dir / "reference_model.json"
    height = measurements["altitude"]
    rx_offset = (config.rx_offset[0], config.rx_offset[1], -config.rx_offset[2])
    if cache.exists() and not args.refit:
        payload = json.loads(cache.read_text(encoding="utf-8"))
        same_station = (
            payload.get("line") == int(measurements["line_no"])
            and payload.get("record") == int(measurements["record"])
        )
        if same_station:
            model = ts.LoopModel(
                resistivity=payload["resistivity"],
                depth=payload["depth"],
                height=payload["height"],
                radius=payload["radius"],
                rx_offset=payload["rx_offset"],
            )
            print(f"loaded reference model from {cache}")
            return model, payload
        print(f"cached reference belongs to another station ({payload.get('line')}/"
              f"{payload.get('record')}); refitting")
    fit = ts.fit.fit_layered_model(
        operator,
        data,
        rel,
        n_layers=args.n_layers,
        height=height,
        radius=config.radius,
        rx_offset=rx_offset,
        verbose=True,
    )
    payload = fit.parameters_dict()
    payload["n_layers"] = args.n_layers
    payload["line"] = int(measurements["line_no"])
    payload["record"] = int(measurements["record"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "fitted reference: rho = "
        + ", ".join(f"{v:.1f}" for v in fit.model.resistivity[1:])
        + " Ohm m; thickness = "
        + ", ".join(f"{v:.1f}" for v in np.diff(fit.model.depth))
        + " m"
    )
    return fit.model, payload


def main():
    args = parse_args()
    out_dir = Path(args.out) if args.out else ROOT / "results" / f"03_skytem_{args.record}"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = ts.skytem.parse_gex(args.gex)
    frame = ts.skytem.read_xyz(args.xyz)
    row = ts.skytem.select_station(frame, args.line, args.record)
    measurements = ts.skytem.station_measurements(config, row)
    channels, data, rel = ts.skytem.make_channels(config, measurements)
    operator = ts.build_operator(channels)
    print(operator)

    model, model_payload = load_or_fit_reference(
        operator, data, rel, measurements, config, args, out_dir
    )
    reference = ts.loop_spectrum(operator.frequencies, model)

    extraction_kwargs = dict(
        obj_weights=None if args.mgda else [1, 1],
        mgda_norm="unit" if args.mgda else "raw",
        lambda_factor=args.lambda_factor,
        max_iter=args.max_iter,
    )
    result = ts.extract_spectrum(
        operator,
        data,
        reference,
        relative_error=rel,
        verbose=True,
        **extraction_kwargs,
    )
    print(result.summary())
    for name, branch in result.branches.items():
        per_channel = {
            channel.name: f"{misfit:.2%}"
            for channel, misfit in zip(operator.channels, branch.relative_misfit)
        }
        print(f"{name} branch relative misfit: {per_channel}")
    for target in (25.0, 100.0, 400.0, 1600.0, 6400.0):
        j = int(np.argmin(np.abs(result.frequency - target)))
        print(
            f"sigma/|B| at {result.frequency[j]:7.1f} Hz: "
            f"real {result.branches['real'].relative_std[j]:6.2%}, "
            f"imag {result.branches['imag'].relative_std[j]:6.2%}"
        )

    # -----------------------------------------------------------------------
    # Save tabular results
    # -----------------------------------------------------------------------
    table = np.column_stack(
        [
            result.frequency,
            result.real,
            result.imag,
            result.std_real,
            result.std_imag,
            result.amplitude,
            result.amplitude_std,
            result.phase,
            reference.real,
            reference.imag,
        ]
    )
    header = (
        "frequency_Hz,B_real_T_per_A,B_imag_T_per_A,"
        "std_real_T_per_A,std_imag_T_per_A,amplitude,amplitude_std,phase_rad,"
        "ref_real,ref_imag"
    )
    np.savetxt(
        out_dir / "spectrum.csv",
        table,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.8e",
    )

    summary = {
        "dataset": "SEG-NS 2024 SkyTEM tutorial (Salinas Valley, MCWD3)",
        "line": int(measurements["line_no"]),
        "record": int(measurements["record"]),
        "utm": [measurements["UTMX"], measurements["UTMY"]],
        "altitude_m": measurements["altitude"],
        "loop_area_m2": config.area,
        "equivalent_radius_m": config.radius,
        "rx_offset_m": config.rx_offset.tolist(),
        "n_gates": {c.name: int(c.n_gates) for c in operator.channels},
        "gate_times_s": {c.name: c.times.tolist() for c in operator.channels},
        "relative_error": {c.name: rel[j].tolist() for j, c in enumerate(operator.channels)},
        "reference_model": model_payload,
        "inversion": {
            "weights": "MGDA (unit)" if args.mgda else "fixed equal",
            "lambda_factor": args.lambda_factor,
            "iterations": {
                name: branch.solver.iterations for name, branch in result.branches.items()
            },
            "solver_rms": {
                name: branch.solver.rms for name, branch in result.branches.items()
            },
            "relative_misfit": {
                name: list(branch.relative_misfit) for name, branch in result.branches.items()
            },
        },
        "versions": {"temspectrum": ts.__version__, "numpy": np.__version__},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    arrays = {
        "frequency": result.frequency,
        "real": result.real,
        "imag": result.imag,
        "reference": reference,
    }
    for j, channel in enumerate(operator.channels):
        arrays[f"observed_{channel.name}"] = data[j]
        arrays[f"predicted_real_{channel.name}"] = result.branches["real"].predicted[j]
        arrays[f"predicted_imag_{channel.name}"] = result.branches["imag"].predicted[j]
    np.savez(out_dir / "spectrum.npz", **arrays)

    # -----------------------------------------------------------------------
    # Figure
    # -----------------------------------------------------------------------
    band = (result.frequency > 20.0) & (result.frequency < 2.0e4)
    colors = {"LM": COLORS["blue"], "HM": COLORS["red"]}
    markers = {"LM": "o", "HM": "s"}
    predicted = result.branches["real"].predicted

    with style():
        thesis_rc()
        fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.2))
        fig.subplots_adjust(hspace=0.42, wspace=0.38, left=0.075, right=0.985, bottom=0.10, top=0.96)

        # (a) reference layered model
        ax = axes[0, 0]
        rho = model.resistivity[1:]
        depth = model.depth
        edges = np.r_[depth, depth[-1] + max(50.0, 0.5 * depth[-1])]
        x_step = np.repeat(rho, 2)
        y_step = np.repeat(edges, 2)[1:-1]
        ax.plot(x_step, y_step, color=COLORS["blue"], lw=1.6)
        for z in depth[1:]:
            ax.axhline(z, color=COLORS["grey"], lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1.0, 500.0)
        ax.set_ylim(edges[-1], 0.0)
        label(ax, r"resistivity ($\Omega$ m)", "depth (m)")
        ax.text(
            0.04,
            0.94,
            "3-layer reference\nfit RMS = %.2f" % model_payload.get("rms", float("nan")),
            transform=ax.transAxes,
            fontsize=8,
            fontfamily="Times New Roman",
            va="top",
        )

        # (b) observed and predicted decays
        ax = axes[0, 1]
        for j, channel in enumerate(operator.channels):
            ax.loglog(
                channel.times,
                data[j],
                color=colors[channel.name],
                marker=markers[channel.name],
                ms=3.2,
                lw=0,
                mfc="none",
                label=f"{channel.name} obs",
            )
            ax.loglog(channel.times, predicted[j], color=colors[channel.name], lw=1.2)
        label(ax, "time (s)", r"$|dB_z/dt|$  (T/s)")
        legend(ax, loc="lower left")

        # (c) residuals
        ax = axes[0, 2]
        for j, channel in enumerate(operator.channels):
            res = (predicted[j] - data[j]) / data[j] * 100.0
            ax.semilogx(
                channel.times,
                res,
                color=colors[channel.name],
                marker=markers[channel.name],
                ms=3.2,
                lw=1.0,
                mfc="none",
                label=channel.name,
            )
        ax.axhline(0.0, color=COLORS["grey"], lw=0.7)
        label(ax, "time (s)", "residual (%)")
        ax.set_ylim(-12, 12)
        legend(ax, loc="upper left", ncol=2)

        # (d) amplitude with 1-sigma posterior band
        ax = axes[1, 0]
        ax.loglog(result.frequency, np.abs(reference), color=COLORS["grey"], lw=1.5, ls="--", label="reference")
        amp = result.amplitude
        amp_std = result.amplitude_std
        ax.fill_between(
            result.frequency,
            np.maximum(amp - amp_std, 1e-30),
            amp + amp_std,
            color=COLORS["green"],
            alpha=0.18,
            lw=0,
            label=r"extracted $\pm1\sigma$",
        )
        ax.loglog(result.frequency, amp, color=COLORS["green"], lw=1.5)
        ax.axvspan(result.frequency[band][0], result.frequency[band][-1], color=COLORS["blue"], alpha=0.06, lw=0)
        label(ax, "frequency (Hz)", r"$|B|$  (T/A)")
        deviation = np.abs(result.complex - reference) / np.abs(reference)
        ax.text(
            0.34,
            0.10,
            r"max dev. %.1f%%" % (100.0 * deviation.max()),
            transform=ax.transAxes,
            fontsize=8,
            fontfamily="Times New Roman",
        )
        legend(ax, loc="lower right")

        # (e) phase
        ax = axes[1, 1]
        ax.semilogx(result.frequency, np.angle(reference), color=COLORS["grey"], lw=1.5, ls="--")
        ax.semilogx(result.frequency, result.phase, color=COLORS["green"], lw=1.5)
        ax.axvspan(result.frequency[band][0], result.frequency[band][-1], color=COLORS["blue"], alpha=0.06, lw=0)
        label(ax, "frequency (Hz)", "phase (rad)")
        ax.set_ylim(-np.pi, 0.1)

        # (f) real and imaginary parts (with 1-sigma bands)
        ax = axes[1, 2]
        neg_re = -result.real
        neg_im = -result.imag
        ax.fill_between(
            result.frequency,
            np.maximum(neg_re - result.std_real, 1e-30),
            neg_re + result.std_real,
            color=COLORS["blue"],
            alpha=0.16,
            lw=0,
        )
        ax.fill_between(
            result.frequency,
            np.maximum(neg_im - result.std_imag, 1e-30),
            neg_im + result.std_imag,
            color=COLORS["red"],
            alpha=0.16,
            lw=0,
        )
        ax.loglog(result.frequency, neg_re, color=COLORS["blue"], lw=1.4, label=r"$-{\rm Re}(B)$")
        ax.loglog(result.frequency, neg_im, color=COLORS["red"], lw=1.4, label=r"$-{\rm Im}(B)$")
        ax.loglog(result.frequency, -reference.real, color=COLORS["blue"], lw=1.0, ls=":", alpha=0.8)
        ax.loglog(result.frequency, -reference.imag, color=COLORS["red"], lw=1.0, ls=":", alpha=0.8)
        label(ax, "frequency (Hz)", r"$-{\rm Re}(B),\;-{\rm Im}(B)$  (T/A)")
        legend(ax, loc="lower right")

        save_all(fig, out_dir, "skytem_spectrum")

    print(f"\nstation {args.line}/{args.record}: {operator.channels[0].n_gates} LM + "
          f"{operator.channels[1].n_gates} HM gates")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
