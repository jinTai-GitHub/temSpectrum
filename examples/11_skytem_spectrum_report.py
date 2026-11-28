# -*- coding: utf-8 -*-
"""Example 11 -- presentation ("report") version of the SkyTEM extraction figure.

This script does not re-run the extraction.  It reads the cached output of
example 03 in ``results/03_skytem_5590`` and redraws it for a slide:

* larger fonts (axis labels 15 pt, ticks 12.5 pt, legends 11-12 pt), white
  background, heavier lines and markers, sized for a 16:9 page;
* the data band (~20 Hz to ~20 kHz) is drawn explicitly and labelled in the
  three spectral panels, instead of being an unlabelled wash;
* the 1-sigma estimate is made readable.  On a 7-decade log axis a +/-2% band
  is a couple of pixels wide, so the amplitude panel gets a secondary axis
  with the *relative* uncertainty sigma/|B| (%), and a dedicated companion
  figure shows sigma/|B| over the full band plus bars at the five frequencies
  exported to octreeEM.  The bars are coded by fill pattern (diagonal hatch
  for Re, cross hatch for Im) so the two branches stay distinguishable
  without colour.

    python examples/11_skytem_spectrum_report.py
    python examples/11_skytem_spectrum_report.py --result-dir results/03_skytem_5590

Outputs (in the result directory):
    skytem_spectrum_report.png / .pdf      six panels, slide version
    skytem_uncertainty_report.png / .pdf   uncertainty close-up
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plot_style import COLORS, style, thesis_rc  # noqa: E402

FONT = "Times New Roman"

#: Data band of the SkyTEM dual-moment system (gate window 1e-5 - 1e-2 s).
BAND_HZ = (20.0, 2.0e4)
#: Frequencies exported to octreeEM (see temspectrum.sampling).
EXPORT_HZ = (25.0, 100.0, 400.0, 1600.0, 6400.0)

#: One colour for "uncertainty" in every panel of both figures.
SIGMA_COLOR = COLORS["orange"]

FS = dict(label=15.0, tick=12.5, legend=11.5, annot=12.5)
LW = 2.0
MS = 6.0
GRID_REPORT = dict(which="both", ls="--", lw=0.35, alpha=0.40)


def report_rc() -> None:
    """Scienceplots preset + thesis font, then presentation font sizes."""
    thesis_rc()
    plt.rcParams.update(
        {
            "font.size": 12.5,
            "axes.labelsize": FS["label"],
            "xtick.labelsize": FS["tick"],
            "ytick.labelsize": FS["tick"],
            "legend.fontsize": FS["legend"],
            "axes.linewidth": 1.1,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "hatch.linewidth": 1.9,
            "axes.unicode_minus": False,
        }
    )


def rlabel(ax, xlabel=None, ylabel=None):
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontfamily=FONT, fontsize=FS["label"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontfamily=FONT, fontsize=FS["label"])
    ax.tick_params(labelsize=FS["tick"], width=1.0, length=4.5)
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontfamily(FONT)
    ax.grid(True, **GRID_REPORT)


def rlegend(ax, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", FS["legend"])
    kwargs.setdefault("handlelength", 1.6)
    kwargs.setdefault("borderpad", 0.2)
    leg = ax.legend(**kwargs)
    for text in leg.get_texts():
        text.set_fontfamily(FONT)
    return leg


def band_span(ax, freq, alpha=0.12, label=None):
    """Shade the data band; optionally label it inside the axes."""
    inside = freq[(freq > BAND_HZ[0]) & (freq < BAND_HZ[1])]
    lo, hi = inside[0], inside[-1]
    ax.axvspan(lo, hi, color=COLORS["blue"], alpha=alpha, lw=0, zorder=0)
    if label:
        x0, x1 = ax.get_xlim()
        frac = (np.log10(np.sqrt(lo * hi)) - np.log10(x0)) / (np.log10(x1) - np.log10(x0))
        ax.text(
            frac,
            0.992,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=FS["annot"] - 2.0,
            color=COLORS["blue"],
            fontfamily=FONT,
            linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.88),
        )
    return lo, hi


def export_ticks(ax, freq, values, color, ms=6.5, zorder=6):
    """Mark the five frequencies exported to octreeEM."""
    idx = [int(np.argmin(np.abs(freq - target))) for target in EXPORT_HZ]
    ax.plot(
        freq[idx],
        values[idx],
        "o",
        ls="none",
        ms=ms,
        mfc="white",
        mec=color,
        mew=1.6,
        zorder=zorder,
    )
    return idx


def save_report(fig, outdir: Path, stem: str, dpi: int = 300):
    paths = []
    for suffix in (".png", ".pdf"):
        path = outdir / (stem + suffix)
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", transparent=False)
        paths.append(path)
    plt.close(fig)
    return paths


def load(result_dir: Path):
    csv = np.genfromtxt(result_dir / "spectrum.csv", delimiter=",", names=True)
    npz = dict(np.load(result_dir / "spectrum.npz"))
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
    return csv, npz, summary


def spectrum_figure(csv, npz, summary, result_dir: Path):
    """Six-panel slide version."""
    freq = csv["frequency_Hz"]
    real = csv["B_real_T_per_A"]
    imag = csv["B_imag_T_per_A"]
    std_real = csv["std_real_T_per_A"]
    std_imag = csv["std_imag_T_per_A"]
    amp = csv["amplitude"]
    amp_std = csv["amplitude_std"]
    ref = csv["ref_real"] + 1j * csv["ref_imag"]
    model = summary["reference_model"]

    colors = {"LM": COLORS["blue"], "HM": COLORS["red"]}
    markers = {"LM": "o", "HM": "s"}

    with style():
        report_rc()
        fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.4))
        fig.subplots_adjust(
            hspace=0.46, wspace=0.42, left=0.065, right=0.985, bottom=0.095, top=0.965
        )

        # (a) reference layered model ------------------------------------
        ax = axes[0, 0]
        rho = model["resistivity"][1:]
        depth = model["depth"]
        edges = np.r_[depth, depth[-1] + max(50.0, 0.5 * depth[-1])]
        ax.plot(
            np.repeat(rho, 2),
            np.repeat(edges, 2)[1:-1],
            color=COLORS["blue"],
            lw=LW + 0.2,
        )
        for z in depth[1:]:
            ax.axhline(z, color=COLORS["grey"], lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1.0, 500.0)
        ax.set_ylim(edges[-1], 0.0)
        rlabel(ax, r"resistivity ($\Omega$ m)", "depth (m)")
        ax.text(
            0.035,
            0.985,
            "3-layer reference\nfit RMS = %.2f" % model.get("rms", float("nan")),
            transform=ax.transAxes,
            fontsize=FS["annot"] - 0.5,
            fontfamily=FONT,
            va="top",
            linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85),
        )

        # (b) observed and predicted decays ------------------------------
        ax = axes[0, 1]
        for name in ("LM", "HM"):
            times = np.asarray(summary["gate_times_s"][name])
            data = npz[f"observed_{name}"]
            predicted = npz[f"predicted_real_{name}"]
            ax.loglog(
                times,
                data,
                color=colors[name],
                marker=markers[name],
                ms=MS,
                lw=0,
                mfc="none",
                mew=1.4,
                label=f"{name} obs",
            )
            ax.loglog(times, predicted, color=colors[name], lw=LW, label=f"{name} fit")
        rlabel(ax, "time (s)", r"$|dB_z/dt|$  (T/s)")
        rlegend(ax, loc="lower left", ncol=2, columnspacing=1.0)

        # (c) residuals ---------------------------------------------------
        ax = axes[0, 2]
        for name in ("LM", "HM"):
            times = np.asarray(summary["gate_times_s"][name])
            data = npz[f"observed_{name}"]
            predicted = npz[f"predicted_real_{name}"]
            res = (predicted - data) / data * 100.0
            ax.semilogx(
                times,
                res,
                color=colors[name],
                marker=markers[name],
                ms=MS - 0.5,
                lw=1.6,
                mfc="none",
                mew=1.3,
                label=name,
            )
        ax.axhline(0.0, color=COLORS["grey"], lw=0.9)
        rlabel(ax, "time (s)", "residual (%)")
        ax.set_ylim(-12, 12)
        ax.set_yticks([-10, -5, 0, 5, 10])
        rlegend(ax, loc="upper left", ncol=2, columnspacing=1.0)

        # (d) amplitude + relative uncertainty on a twin axis -------------
        ax = axes[1, 0]
        ax.loglog(
            freq,
            np.abs(ref),
            color=COLORS["grey"],
            lw=LW - 0.2,
            ls="--",
            label="reference",
        )
        ax.fill_between(
            freq,
            np.maximum(amp - amp_std, 1e-30),
            amp + amp_std,
            color=COLORS["green"],
            alpha=0.35,
            lw=0,
            label=r"extracted $\pm1\sigma$",
        )
        ax.loglog(freq, amp, color=COLORS["green"], lw=LW + 0.2)
        band_span(ax, freq, label="data band (20 Hz – 20 kHz)")
        rlabel(ax, "frequency (Hz)", r"$|B|$  (T/A)")

        rel_amp = amp_std / amp * 100.0
        deviation = np.abs(real + 1j * imag - ref) / np.abs(ref)
        band_sel = (freq > BAND_HZ[0]) & (freq < BAND_HZ[1])
        handles = [
            Line2D([], [], color=COLORS["grey"], ls="--", lw=LW - 0.2, label="reference"),
            Line2D([], [], color=COLORS["green"], lw=LW + 0.2, label="extracted"),
            Patch(facecolor=COLORS["green"], alpha=0.45, label=r"$\pm1\sigma$"),
        ]
        leg = rlegend(
            ax,
            handles=handles,
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.92,
            title="max dev. %.1f%%\n$\\sigma/|B|$ = %.1f–%.1f%%"
            % (
                100.0 * deviation.max(),
                rel_amp[band_sel].min(),
                rel_amp[band_sel].max(),
            ),
            title_fontsize=FS["legend"] - 0.5,
        )
        leg.get_title().set_fontfamily(FONT)

        # (e) phase --------------------------------------------------------
        ax = axes[1, 1]
        ax.semilogx(freq, np.angle(ref), color=COLORS["grey"], lw=LW - 0.2, ls="--")
        ax.semilogx(freq, csv["phase_rad"], color=COLORS["green"], lw=LW + 0.2)
        band_span(ax, freq, alpha=0.10)
        rlabel(ax, "frequency (Hz)", "phase (rad)")
        ax.set_ylim(-np.pi, 0.1)

        # (f) real and imaginary parts ------------------------------------
        ax = axes[1, 2]
        neg_re = -real
        neg_im = -imag
        for values, std, color, label in (
            (neg_re, std_real, COLORS["blue"], r"$-{\rm Re}(B)$"),
            (neg_im, std_imag, COLORS["red"], r"$-{\rm Im}(B)$"),
        ):
            ax.fill_between(
                freq,
                np.maximum(values - std, 1e-30),
                values + std,
                color=color,
                alpha=0.30,
                lw=0,
            )
            ax.loglog(freq, values, color=color, lw=LW, label=label)
            ref_values = -np.real(ref) if color == COLORS["blue"] else -np.imag(ref)
            ax.loglog(freq, ref_values, color=COLORS["grey"], lw=1.1, ls=":", alpha=0.95)
        band_span(ax, freq, label="data band (20 Hz – 20 kHz)")
        rlabel(ax, "frequency (Hz)", r"$-{\rm Re}(B),\;-{\rm Im}(B)$  (T/A)")
        handles = [
            Line2D([], [], color=COLORS["blue"], lw=LW, label=r"$-{\rm Re}(B)$"),
            Line2D([], [], color=COLORS["red"], lw=LW, label=r"$-{\rm Im}(B)$"),
            Patch(facecolor=COLORS["grey"], alpha=0.45, label=r"$\pm1\sigma$"),
            Line2D([], [], color=COLORS["grey"], lw=1.0, ls=":", label="reference"),
        ]
        rlegend(ax, handles=handles, loc="lower right")

    return save_report(fig, result_dir, "skytem_spectrum_report")


def uncertainty_figure(csv, result_dir: Path):
    """sigma/|B| over the whole grid, plus bars at the exported frequencies."""
    freq = csv["frequency_Hz"]
    real = csv["B_real_T_per_A"]
    imag = csv["B_imag_T_per_A"]
    std_real = csv["std_real_T_per_A"]
    std_imag = csv["std_imag_T_per_A"]
    mag = np.hypot(real, imag)
    rel_real = std_real / mag * 100.0
    rel_imag = std_imag / mag * 100.0
    band = (freq > BAND_HZ[0]) & (freq < BAND_HZ[1])

    with style():
        report_rc()
        fig, (ax, axb) = plt.subplots(
            1,
            2,
            figsize=(12.2, 4.9),
            gridspec_kw=dict(width_ratios=[1.65, 1.0], wspace=0.30),
        )
        fig.subplots_adjust(left=0.065, right=0.985, bottom=0.28, top=0.96)

        # left: relative uncertainty over the full grid
        ax.loglog(freq, rel_real, color=COLORS["blue"], lw=LW + 0.2)
        ax.loglog(freq, rel_imag, color=COLORS["red"], lw=LW + 0.2)
        band_span(ax, freq, alpha=0.13, label="data band\n20 Hz – 20 kHz")
        export_ticks(ax, freq, rel_real, COLORS["blue"], ms=MS)
        export_ticks(ax, freq, rel_imag, COLORS["red"], ms=MS)
        ax.set_xlim(freq[0], freq[-1])
        ax.set_ylim(0.4, 45.0)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20])
        ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
        rlabel(ax, "frequency (Hz)", r"$\sigma/|B|$  (%)")
        ax.text(
            0.03,
            0.98,
            "in band: %.1f – %.1f%%"
            % (min(rel_real[band].min(), rel_imag[band].min()),
               max(rel_real[band].max(), rel_imag[band].max())),
            transform=ax.transAxes,
            fontsize=FS["annot"] - 0.5,
            fontfamily=FONT,
            va="top",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85),
        )

        # right: bars at the exported frequencies, coded by fill pattern so the
        # branches stay distinguishable without colour
        idx = [int(np.argmin(np.abs(freq - target))) for target in EXPORT_HZ]
        x = np.arange(len(EXPORT_HZ))
        width = 0.38
        vals_re = rel_real[idx]
        vals_im = rel_imag[idx]
        hatch_re, hatch_im = "//", "xx"
        bars_re = axb.bar(
            x - width / 2,
            vals_re,
            width,
            facecolor=COLORS["blue"],
            edgecolor="white",
            linewidth=0.9,
            hatch=hatch_re,
            zorder=3,
        )
        bars_im = axb.bar(
            x + width / 2,
            vals_im,
            width,
            facecolor=COLORS["red"],
            edgecolor="white",
            linewidth=0.9,
            hatch=hatch_im,
            zorder=3,
        )
        for bars, values in ((bars_re, vals_re), (bars_im, vals_im)):
            for bar, value in zip(bars, values):
                axb.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.18,
                    "%.1f" % value,
                    ha="center",
                    va="bottom",
                    fontsize=FS["annot"] - 1.5,
                    fontfamily=FONT,
                )
        axb.axhline(1.0, color=COLORS["grey"], lw=0.9, ls=(0, (1.5, 2.0)), zorder=2)
        axb.set_xticks(x)
        axb.set_xticklabels(["25", "100", "400", "1600", "6400"])
        axb.set_ylim(0.0, 6.5)
        axb.set_yticks([0, 2, 4, 6])
        axb.grid(True, axis="y", ls="--", lw=0.35, alpha=0.40)
        axb.set_xlabel("exported frequency (Hz)", fontfamily=FONT, fontsize=FS["label"] - 1.0)
        axb.tick_params(labelsize=FS["tick"], width=1.0, length=4.5)
        for text in axb.get_xticklabels() + axb.get_yticklabels():
            text.set_fontfamily(FONT)
        axb.set_ylabel(r"$\sigma/|B|$  (%)", fontfamily=FONT, fontsize=FS["label"])

        # one shared legend under both panels
        line_re = Line2D([], [], color=COLORS["blue"], lw=LW + 0.6)
        line_im = Line2D([], [], color=COLORS["red"], lw=LW + 0.6)
        patch_re = Patch(facecolor=COLORS["blue"], edgecolor="white", hatch=hatch_re, lw=0)
        patch_im = Patch(facecolor=COLORS["red"], edgecolor="white", hatch=hatch_im, lw=0)
        exported = Line2D(
            [],
            [],
            color=COLORS["blue"],
            marker="o",
            ls="none",
            ms=MS - 0.5,
            mfc="white",
            mew=1.5,
        )
        reference = Line2D([], [], color=COLORS["grey"], lw=1.2, ls=(0, (1.5, 2.0)))
        leg = fig.legend(
            [(line_re, patch_re), (line_im, patch_im), exported, reference],
            [r"${\rm Re}(B)$", r"${\rm Im}(B)$", "exported frequencies", "1 % reference"],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.006),
            ncol=4,
            columnspacing=2.4,
            handlelength=3.0,
            handleheight=1.9,
            handletextpad=0.7,
            frameon=False,
            fontsize=FS["legend"],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
        )
        for text in leg.get_texts():
            text.set_fontfamily(FONT)

    return save_report(fig, result_dir, "skytem_uncertainty_report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        default=str(ROOT / "results" / "03_skytem_5590"),
        help="directory holding spectrum.csv / spectrum.npz / summary.json",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    for name in ("spectrum.csv", "spectrum.npz", "summary.json"):
        if not (result_dir / name).exists():
            raise SystemExit(
                f"missing {name} in {result_dir}; run examples/03_skytem_field_data.py first"
            )
    csv, npz, summary = load(result_dir)

    band = (csv["frequency_Hz"] > BAND_HZ[0]) & (csv["frequency_Hz"] < BAND_HZ[1])
    print(
        f"grid: {len(csv['frequency_Hz'])} points, "
        f"{csv['frequency_Hz'][0]:.2e} – {csv['frequency_Hz'][-1]:.2e} Hz; "
        f"band {csv['frequency_Hz'][band][0]:.1f} – {csv['frequency_Hz'][band][-1]:.1f} Hz "
        f"({band.sum()} points)"
    )

    for path in spectrum_figure(csv, npz, summary, result_dir):
        print("wrote", path)
    for path in uncertainty_figure(csv, result_dir):
        print("wrote", path)


if __name__ == "__main__":
    main()
