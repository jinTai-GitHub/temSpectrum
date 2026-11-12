# -*- coding: utf-8 -*-
"""Shared figure style for the examples (thesis style: Times + scienceplots)."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

import scienceplots  # noqa: F401  (registers the 'science' style)

FONT = "Times New Roman"
COLORS = {
    "blue": "#0D47A1",
    "green": "#117A65",
    "red": "#B71C1C",
    "orange": "#E65100",
    "grey": "#4D4D4D",
    "purple": "#6A1B9A",
}
MARKERS = ("o", "s", "D", "^", "v")
GRID = dict(which="both", ls="--", lw=0.25, alpha=0.45)


def thesis_rc() -> None:
    """Times + Computer-Modern math, as in the thesis figure library."""
    plt.rc("font", family=FONT, size=9)
    plt.rcParams["axes.unicode_minus"] = False
    mpl.rcParams["mathtext.fontset"] = "cm"
    mpl.rcParams["mathtext.rm"] = FONT
    mpl.rcParams["mathtext.it"] = FONT + ":italic"
    mpl.rcParams["mathtext.bf"] = FONT + ":bold"
    mpl.rcParams["mathtext.sf"] = FONT


def style():
    """Context manager: scienceplots presets followed by the thesis font."""
    return plt.style.context(["science", "no-latex"])


def label(ax, xlabel=None, ylabel=None, title=None):
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontfamily=FONT, fontsize=10)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontfamily=FONT, fontsize=10)
    if title is not None:
        ax.set_title(title, fontfamily=FONT, fontsize=10)
    ax.tick_params(labelsize=8.5)
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontfamily(FONT)
    ax.grid(True, **GRID)


def legend(ax, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("fontsize", 8)
    leg = ax.legend(**kwargs)
    for text in leg.get_texts():
        text.set_fontfamily(FONT)
    return leg


def save_all(fig, outdir, stem, dpi=1200, preview_dpi=150):
    """PNG (1200 dpi, transparent) + PDF + 150 dpi preview."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for suffix, dpi_ in ((".png", dpi), (".pdf", dpi), ("_preview.png", preview_dpi)):
        path = os.path.join(outdir, stem + suffix)
        fig.savefig(path, dpi=dpi_, transparent=True, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths
