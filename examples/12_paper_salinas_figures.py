# -*- coding: utf-8 -*-
"""Example 12 -- paper (thesis) versions of the Salinas SkyTEM figures.

The two figures are drawn for a station that is actually part of the 451
stations used by the 3-D inversion (the used set is every third station of
the QC-filtered table, i.e. ``spectrum_t6b_data.csv[::3]``).  The example
station is the used station whose sigma/|B| curves are closest to the
population medians, restricted to stations whose extracted spectrum departs
from the reference by less than 10%.

``skytem_spectrum_paper.{png,pdf}``
    Six panels: layered reference model, observed/fitted decays, residuals,
    amplitude with 1-sigma band, phase, and real/imaginary parts.  The three
    inversion frequencies (100, 400, 1600 Hz) are marked.

``skytem_uncertainty_paper.{png,pdf}``
    (a) median sigma/|B| over all 451 inversion stations with the 16--84 %
    band, over the full frequency range shared by every station; (b) median
    sigma/|B| at the three inversion frequencies with 16--84 % whiskers,
    bars coded by fill pattern.

Population statistics (451 stations x 100 frequencies) are cached in
``results/03_skytem_5590/population_sigma.npz``.

    python examples/12_paper_salinas_figures.py
    python examples/12_paper_salinas_figures.py --recompute-population
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

import temspectrum as ts
from plot_style import COLORS, style, thesis_rc  # noqa: E402

FONT = "Times New Roman"

RESULT_DIR = ROOT / "results" / "03_skytem_5590"
DEFAULT_DATA_DIR = Path(
    os.environ.get("SKYTEM_DATA_DIR", ROOT.parent / "segns-2024-tutorial" / "data")
)
DEFAULT_TABLE = Path(
    r"D:\Documents\codes\octreeEM\experiments\t6b_salinas\data\spectrum_t6b_data.csv"
)
DEFAULT_GEX = "20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex"
DEFAULT_XYZ = "MCWD3_dat.xyz"
#: Station analysed in example 03; the paper station is the closest used one.
ANCHOR_STATION = (206301, 5590)

#: Data band of the SkyTEM dual-moment system.
BAND_HZ = (20.0, 2.0e4)
#: Frequencies actually handed to the 3-D inversion.
INVERSION_HZ = (100.0, 400.0, 1600.0)

FS = dict(label=10.5, tick=9.0, legend=8.2, annot=8.2, panel=10.5)
LW = 1.3
MS = 3.8


# ----------------------------------------------------------------------------
# style helpers
# ----------------------------------------------------------------------------
def paper_rc() -> None:
    thesis_rc()
    mpl.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": FS["label"],
            "xtick.labelsize": FS["tick"],
            "ytick.labelsize": FS["tick"],
            "legend.fontsize": FS["legend"],
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "hatch.linewidth": 1.1,
            "axes.unicode_minus": False,
        }
    )


def rlabel(ax, xlabel=None, ylabel=None):
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontfamily=FONT, fontsize=FS["label"])
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontfamily=FONT, fontsize=FS["label"])
    ax.tick_params(labelsize=FS["tick"], width=0.7, length=3.0)
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontfamily(FONT)
    ax.grid(True, which="both", ls="--", lw=0.25, alpha=0.40)


def rlegend(ax, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", FS["legend"])
    kwargs.setdefault("handlelength", 1.5)
    kwargs.setdefault("borderpad", 0.15)
    kwargs.setdefault("labelspacing", 0.25)
    leg = ax.legend(**kwargs)
    for text in leg.get_texts():
        text.set_fontfamily(FONT)
    return leg


def panel_letter(ax, letter):
    ax.text(
        0.0,
        1.035,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FS["panel"],
        fontfamily=FONT,
    )


def band_span(ax, freq, alpha=0.12, label=None, label_y=0.985, label_va="top"):
    inside = freq[(freq > BAND_HZ[0]) & (freq < BAND_HZ[1])]
    lo, hi = inside[0], inside[-1]
    ax.axvspan(lo, hi, color=COLORS["blue"], alpha=alpha, lw=0, zorder=0)
    if label:
        x0, x1 = ax.get_xlim()
        frac = (np.log10(np.sqrt(lo * hi)) - np.log10(x0)) / (np.log10(x1) - np.log10(x0))
        ax.text(
            frac,
            label_y,
            label,
            transform=ax.transAxes,
            ha="center",
            va=label_va,
            fontsize=FS["annot"] - 0.5,
            color=COLORS["blue"],
            fontfamily=FONT,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )


def inversion_marks(ax):
    for target in INVERSION_HZ:
        ax.axvline(
            target, color=COLORS["grey"], lw=0.5, ls=(0, (1.2, 1.8)), alpha=0.55, zorder=1
        )


def save_paper(fig, stem, dpi=300):
    paths = []
    for suffix in (".png", ".pdf"):
        path = RESULT_DIR / (stem + suffix)
        fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", transparent=False)
        paths.append(path)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------
def load_station_table(path: Path) -> dict:
    """QC-filtered station table; the inversion used every third row."""
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return dict(
        line=table["LINE_NO"].astype(int),
        record=table["RECORD"].astype(int),
        utmx=table["UTMX"].astype(float),
        utmy=table["UTMY"].astype(float),
    )


def used_stations(table: dict) -> list[tuple[int, int]]:
    line, record = table["line"][::3], table["record"][::3]
    return [(int(a), int(b)) for a, b in zip(line, record)]


def pick_station(table: dict, used, anchor=ANCHOR_STATION):
    """Used station closest to the station analysed in example 03."""
    line, record, utmx, utmy = table["line"], table["record"], table["utmx"], table["utmy"]
    j = int(np.argmin((line != anchor[0]) * 1e9 + np.abs(record - anchor[1])))
    x0, y0 = float(utmx[j]), float(utmy[j])
    best, best_d = None, np.inf
    for a, b in used:
        k = int(np.argmin((line != a) * 1e9 + np.abs(record - b)))
        d = np.hypot(float(utmx[k]) - x0, float(utmy[k]) - y0)
        if d < best_d:
            best, best_d = (a, b), d
    return best


class SkyTEMData:
    """Config, station frame and reference model shared by all stations."""

    def __init__(self, data_dir: Path):
        self.config = ts.skytem.parse_gex(str(data_dir / DEFAULT_GEX))
        self.frame = ts.skytem.read_xyz(str(data_dir / DEFAULT_XYZ))
        payload = json.loads(
            (ROOT / "results" / "survey" / "reference_model.json").read_text(encoding="utf-8")
        )
        self.payload = payload
        self.model = ts.LoopModel(
            resistivity=payload["resistivity"],
            depth=payload["depth"],
            height=payload["height"],
            radius=payload["radius"],
            rx_offset=payload["rx_offset"],
        )
        self.frequency = None
        self.reference = None

    def station(self, line: int, record: int, *, want_prediction: bool = False) -> dict:
        row = ts.skytem.select_station(self.frame, line, record)
        meas = ts.skytem.station_measurements(self.config, row)
        channels, data, rel = ts.skytem.make_channels(self.config, meas)
        operator = ts.build_operator(channels)
        # the DLF grid follows the gate set, so each station has its own frequencies
        frequency = operator.frequencies
        reference = ts.loop_spectrum(frequency, self.model)
        result = ts.extract_spectrum(
            operator,
            data,
            reference,
            relative_error=rel,
            obj_weights=(1,) * len(channels),
            mgda_norm="unit",
            lambda_factor=1e2,
            max_iter=100,
            verbose=False,
        )
        amplitude = np.abs(result.real + 1j * result.imag)
        out = dict(
            line=line,
            record=record,
            frequency=frequency,
            real=result.real,
            imag=result.imag,
            std_real=result.std_real,
            std_imag=result.std_imag,
            amplitude=amplitude,
            amplitude_std=0.5
            * np.sqrt(
                (result.std_real * result.real / np.maximum(amplitude, 1e-300)) ** 2
                + (result.std_imag * result.imag / np.maximum(amplitude, 1e-300)) ** 2
            )
            * 2.0,
            phase=np.angle(result.real + 1j * result.imag),
            reference=reference,
            rel_real=result.std_real / amplitude * 100.0,
            rel_imag=result.std_imag / amplitude * 100.0,
        )
        if want_prediction:
            out["observed"] = [np.asarray(d, dtype=float) for d in data]
            out["predicted"] = [np.asarray(p, dtype=float) for p in result.branches["real"].predicted]
            out["relative_error"] = [np.asarray(r, dtype=float) for r in rel]
            out["gate_times"] = [np.asarray(c.times, dtype=float) for c in operator.channels]
            out["channel_names"] = [c.name for c in operator.channels]
        return out


def compute_population(stations, data: SkyTEMData, out_npz: Path, n_grid: int = 100):
    """sigma/|B| of every used station, resampled onto one common frequency grid.

    The per-station DLF grids differ in length and extent (the gate set changes
    from station to station), so the common grid is the intersection of all
    per-station ranges -- in practice about 1.6e-2 Hz to 2e7 Hz, i.e. the whole
    usable part of the 1.4e-3 - 1.8e8 Hz display range.
    """
    curves, failed = [], 0
    for line, record in stations:
        try:
            st = data.station(line, record)
        except Exception:
            failed += 1
            continue
        dev = np.abs(st["real"] + 1j * st["imag"] - st["reference"]) / np.abs(st["reference"])
        curves.append(
            (st["frequency"], st["rel_real"], st["rel_imag"], float(dev.max()), line, record)
        )

    lo = max(c[0][0] for c in curves)
    hi = min(c[0][-1] for c in curves)
    grid = np.logspace(np.log10(lo), np.log10(hi), n_grid)
    log_grid = np.log10(grid)

    rel_real, rel_imag, max_dev, kept = [], [], [], []
    for frequency, rr, ri, dev, line, record in curves:
        rel_real.append(np.interp(log_grid, np.log10(frequency), rr))
        rel_imag.append(np.interp(log_grid, np.log10(frequency), ri))
        max_dev.append(dev)
        kept.append((line, record))

    payload = dict(
        frequency=grid,
        rel_real=np.asarray(rel_real),
        rel_imag=np.asarray(rel_imag),
        max_dev=np.asarray(max_dev),
        line=np.array([k[0] for k in kept]),
        record=np.array([k[1] for k in kept]),
    )
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    print("population: %d stations kept, %d failed, grid %.3g - %.3g Hz"
          % (len(kept), failed, grid[0], grid[-1]))
    return payload


def median_station(population, max_dev_limit=0.10):
    """Used station whose sigma curves are closest to the population medians.

    Stations whose extracted spectrum departs from the reference by more than
    ``max_dev_limit`` are excluded: they are not a fair illustration of the
    extraction, even if their uncertainty curve looks typical.
    """
    freq = np.asarray(population["frequency"])
    rel_real = np.asarray(population["rel_real"])
    rel_imag = np.asarray(population["rel_imag"])
    in_band = (freq > BAND_HZ[0]) & (freq < BAND_HZ[1])
    med_re = np.median(rel_real[:, in_band], axis=0)
    med_im = np.median(rel_imag[:, in_band], axis=0)
    dist = np.mean(
        np.abs(np.log10(rel_real[:, in_band]) - np.log10(med_re))
        + np.abs(np.log10(rel_imag[:, in_band]) - np.log10(med_im)),
        axis=1,
    )
    if "max_dev" in population:
        dist = np.where(np.asarray(population["max_dev"]) <= max_dev_limit, dist, np.inf)
    j = int(np.argmin(dist))
    return int(population["line"][j]), int(population["record"][j])


# ----------------------------------------------------------------------------
# figure 1: six-panel spectrum
# ----------------------------------------------------------------------------
def spectrum_figure(station, model):
    freq = station["frequency"]
    real, imag = station["real"], station["imag"]
    std_real, std_imag = station["std_real"], station["std_imag"]
    amp, amp_std = station["amplitude"], station["amplitude_std"]
    ref = station["reference"]
    names = station["channel_names"]
    colors = {"LM": COLORS["blue"], "HM": COLORS["red"]}
    markers = {"LM": "o", "HM": "s"}

    with style():
        paper_rc()
        fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.95))
        fig.subplots_adjust(
            hspace=0.52, wspace=0.52, left=0.085, right=0.985, bottom=0.115, top=0.935
        )

        # (a) layered reference model
        ax = axes[0, 0]
        rho = model["resistivity"][1:]
        depth = model["depth"]
        edges = np.r_[depth, depth[-1] + max(50.0, 0.5 * depth[-1])]
        ax.plot(np.repeat(rho, 2), np.repeat(edges, 2)[1:-1], color=COLORS["blue"], lw=LW + 0.2)
        for z in depth[1:]:
            ax.axhline(z, color=COLORS["grey"], lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1.0, 500.0)
        ax.set_ylim(edges[-1], 0.0)
        rlabel(ax, r"resistivity ($\Omega$ m)", "depth (m)")
        ax.text(
            0.04,
            0.95,
            "3-layer reference\nRMS = %.2f" % model.get("rms", float("nan")),
            transform=ax.transAxes,
            fontsize=FS["annot"] - 0.5,
            fontfamily=FONT,
            va="top",
            linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
        panel_letter(ax, "a")

        # (b) observed and fitted decays
        ax = axes[0, 1]
        for j, name in enumerate(names):
            times = station["gate_times"][j]
            ax.loglog(
                times, station["observed"][j], color=colors[name], marker=markers[name],
                ms=MS, lw=0, mfc="none", mew=0.9, label=f"{name} obs",
            )
            ax.loglog(times, station["predicted"][j], color=colors[name], lw=LW, label=f"{name} fit")
        rlabel(ax, "time (s)", r"$|dB_z/dt|$  (T/s)")
        rlegend(ax, loc="lower left", ncol=1)
        panel_letter(ax, "b")

        # (c) residuals
        ax = axes[0, 2]
        for j, name in enumerate(names):
            times = station["gate_times"][j]
            obs = station["observed"][j]
            pred = station["predicted"][j]
            ax.semilogx(
                times, (pred - obs) / obs * 100.0, color=colors[name], marker=markers[name],
                ms=MS - 0.6, lw=0.9, mfc="none", mew=0.9, label=name,
            )
        ax.axhline(0.0, color=COLORS["grey"], lw=0.6)
        rlabel(ax, "time (s)", "residual (%)")
        ax.set_ylim(-12, 12)
        ax.set_yticks([-10, -5, 0, 5, 10])
        rlegend(ax, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3)
        panel_letter(ax, "c")

        # (d) amplitude with 1-sigma band
        ax = axes[1, 0]
        ax.loglog(freq, np.abs(ref), color=COLORS["grey"], lw=LW - 0.2, ls="--", label="reference")
        ax.fill_between(
            freq, np.maximum(amp - amp_std, 1e-30), amp + amp_std,
            color=COLORS["green"], alpha=0.32, lw=0, label=r"extracted $\pm1\sigma$",
        )
        ax.loglog(freq, amp, color=COLORS["green"], lw=LW + 0.2)
        band_span(ax, freq)
        inversion_marks(ax)
        rlabel(ax, "frequency (Hz)", r"$|B|$  (T/A)")
        deviation = np.abs(real + 1j * imag - ref) / np.abs(ref)
        ax.text(
            0.04, 0.95, "max dev. %.1f%%" % (100.0 * deviation.max()),
            transform=ax.transAxes, fontsize=FS["annot"] - 0.5, fontfamily=FONT, va="top",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        )
        rlegend(ax, loc="lower right")
        panel_letter(ax, "d")

        # (e) phase
        ax = axes[1, 1]
        ax.semilogx(freq, np.angle(ref), color=COLORS["grey"], lw=LW - 0.2, ls="--")
        ax.semilogx(freq, station["phase"], color=COLORS["green"], lw=LW + 0.2)
        band_span(ax, freq, alpha=0.10)
        inversion_marks(ax)
        rlabel(ax, "frequency (Hz)", "phase (rad)")
        ax.set_ylim(-np.pi, 0.1)
        panel_letter(ax, "e")

        # (f) real and imaginary parts
        ax = axes[1, 2]
        for values, std, color, label in (
            (-real, std_real, COLORS["blue"], r"$-{\rm Re}(B)$"),
            (-imag, std_imag, COLORS["red"], r"$-{\rm Im}(B)$"),
        ):
            ax.fill_between(freq, np.maximum(values - std, 1e-30), values + std,
                            color=color, alpha=0.28, lw=0)
            ax.loglog(freq, values, color=color, lw=LW + 0.1, label=label)
            ref_values = -np.real(ref) if color == COLORS["blue"] else -np.imag(ref)
            ax.loglog(freq, ref_values, color=COLORS["grey"], lw=0.7, ls=":", alpha=0.9)
        band_span(ax, freq)
        inversion_marks(ax)
        rlabel(ax, "frequency (Hz)", r"$-{\rm Re}(B),\;-{\rm Im}(B)$  (T/A)")
        handles = [
            Line2D([], [], color=COLORS["blue"], lw=LW + 0.1, label=r"$-{\rm Re}(B)$"),
            Line2D([], [], color=COLORS["red"], lw=LW + 0.1, label=r"$-{\rm Im}(B)$"),
            Patch(facecolor=COLORS["grey"], alpha=0.45, label=r"$\pm1\sigma$"),
            Line2D([], [], color=COLORS["grey"], lw=0.7, ls=":", label="reference"),
        ]
        rlegend(ax, handles=handles, loc="lower right")
        panel_letter(ax, "f")

    return save_paper(fig, "skytem_spectrum_paper")


# ----------------------------------------------------------------------------
# figure 2: uncertainty, single station + population statistics
# ----------------------------------------------------------------------------
def uncertainty_figure(station, population):
    freq = station["frequency"]
    rel_real, rel_imag = station["rel_real"], station["rel_imag"]

    pop_freq = np.asarray(population["frequency"])
    pop_re = np.asarray(population["rel_real"])
    pop_im = np.asarray(population["rel_imag"])
    p16_re, p50_re, p84_re = np.percentile(pop_re, [16, 50, 84], axis=0)
    p16_im, p50_im, p84_im = np.percentile(pop_im, [16, 50, 84], axis=0)
    n_station = pop_re.shape[0]
    log_pop = np.log10(pop_freq)
    log_inv = np.log10(INVERSION_HZ)

    with style():
        paper_rc()
        fig, (ax, axb) = plt.subplots(
            1, 2, figsize=(7.0, 3.05),
            gridspec_kw=dict(width_ratios=[1.62, 1.0], wspace=0.34),
        )
        fig.subplots_adjust(left=0.095, right=0.985, bottom=0.28, top=0.90)

        # (a) population median + 16-84 % band
        ax.fill_between(pop_freq, p16_re, p84_re, color=COLORS["blue"], alpha=0.16, lw=0)
        ax.fill_between(pop_freq, p16_im, p84_im, color=COLORS["red"], alpha=0.16, lw=0)
        ax.loglog(pop_freq, p50_re, color=COLORS["blue"], lw=LW + 0.6, zorder=5)
        ax.loglog(pop_freq, p50_im, color=COLORS["red"], lw=LW + 0.6, zorder=5)
        for color, p50 in ((COLORS["blue"], p50_re), (COLORS["red"], p50_im)):
            ax.loglog(
                INVERSION_HZ,
                np.interp(log_inv, log_pop, p50),
                "o",
                ls="none",
                ms=MS + 0.4,
                mfc="white",
                mec=color,
                mew=1.5,
                zorder=6,
            )
        band_span(ax, freq, alpha=0.10, label="data band")
        ax.set_xlim(freq[0], freq[-1])
        ax.set_ylim(0.4, 80.0)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
        ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        rlabel(ax, "frequency (Hz)", r"$\sigma/|B|$  (%)")
        panel_letter(ax, "a")

        # (b) median at the three inversion frequencies, with 16-84 % whiskers
        x = np.arange(len(INVERSION_HZ))
        width = 0.38
        med_re = np.interp(log_inv, log_pop, p50_re)
        med_im = np.interp(log_inv, log_pop, p50_im)
        err_re = np.vstack(
            [
                med_re - np.interp(log_inv, log_pop, p16_re),
                np.interp(log_inv, log_pop, p84_re) - med_re,
            ]
        )
        err_im = np.vstack(
            [
                med_im - np.interp(log_inv, log_pop, p16_im),
                np.interp(log_inv, log_pop, p84_im) - med_im,
            ]
        )
        axb.bar(
            x - width / 2, med_re, width, facecolor=COLORS["blue"], edgecolor="white",
            linewidth=0.6, hatch="//", zorder=3,
        )
        axb.bar(
            x + width / 2, med_im, width, facecolor=COLORS["red"], edgecolor="white",
            linewidth=0.6, hatch="xx", zorder=3,
        )
        axb.errorbar(
            x - width / 2, med_re, yerr=err_re, fmt="none", ecolor="0.25",
            elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=4,
        )
        axb.errorbar(
            x + width / 2, med_im, yerr=err_im, fmt="none", ecolor="0.25",
            elinewidth=0.8, capsize=2.2, capthick=0.8, zorder=4,
        )
        axb.set_xticks(x)
        axb.set_xticklabels(["100", "400", "1600"])
        axb.set_ylim(0.0, 4.2)
        axb.set_yticks([0, 1, 2, 3, 4])
        rlabel(axb, "frequency (Hz)", r"$\sigma/|B|$  (%)")
        axb.grid(True, axis="y", ls="--", lw=0.25, alpha=0.40)
        panel_letter(axb, "b")

        patch_re = Patch(facecolor=COLORS["blue"], edgecolor="white", hatch="//", lw=0)
        patch_im = Patch(facecolor=COLORS["red"], edgecolor="white", hatch="xx", lw=0)
        patch_band = Patch(facecolor=COLORS["grey"], alpha=0.35)
        line_re = Line2D([], [], color=COLORS["blue"], lw=LW + 0.4)
        line_im = Line2D([], [], color=COLORS["red"], lw=LW + 0.4)
        marker = Line2D(
            [], [], marker="o", ls="none", ms=MS + 0.4, mfc="white", mec="0.25", mew=1.4
        )
        # Curves / band / marker: separate legend at the bottom.
        leg_curve = fig.legend(
            [line_re, line_im, patch_band, marker],
            [
                r"${\rm Re}(B)$",
                r"${\rm Im}(B)$",
                "16–84%%, n = %d" % n_station,
                "inversion frequencies",
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.012),
            ncol=4,
            columnspacing=1.8,
            handlelength=3.0,
            handleheight=1.2,
            frameon=False,
            fontsize=FS["legend"],
        )
        for text in leg_curve.get_texts():
            text.set_fontfamily(FONT)

        # Bar hatching: its own legend inside panel (b), with large swatches.
        leg_bar = axb.legend(
            [patch_re, patch_im],
            [r"${\rm Re}(B)$", r"${\rm Im}(B)$"],
            loc="upper right",
            frameon=False,
            fontsize=FS["legend"] - 0.2,
            handlelength=2.4,
            handleheight=1.6,
            borderpad=0.2,
            labelspacing=0.35,
            handletextpad=0.45,
        )
        for text in leg_bar.get_texts():
            text.set_fontfamily(FONT)

    return save_paper(fig, "skytem_uncertainty_paper")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default=str(DEFAULT_TABLE))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--recompute-population", action="store_true")
    args = parser.parse_args()

    table = load_station_table(Path(args.table))
    used = used_stations(table)
    data = SkyTEMData(Path(args.data_dir))

    npz = RESULT_DIR / "population_sigma.npz"
    if npz.exists() and not args.recompute_population:
        population = dict(np.load(npz))
    else:
        population = compute_population(used, data, npz)
    print(
        "population: %d stations x %d frequencies"
        % (population["rel_real"].shape[0], population["rel_real"].shape[1])
    )

    # the example station is the one closest to the population medians, so the
    # single-station curves are representative rather than an arbitrary pick
    station_id = median_station(population)
    station = data.station(*station_id, want_prediction=True)
    print("paper station (median-like): %d/%d" % station_id)

    for target in INVERSION_HZ:
        j = int(np.argmin(np.abs(population["frequency"] - target)))
        print(
            "  %6.0f Hz  sigma/|B| median Re %.2f%% Im %.2f%%"
            % (
                population["frequency"][j],
                np.median(population["rel_real"][:, j]),
                np.median(population["rel_imag"][:, j]),
            )
        )

    for path in spectrum_figure(station, data.payload):
        print("wrote", path)
    for path in uncertainty_figure(station, population):
        print("wrote", path)


if __name__ == "__main__":
    main()








