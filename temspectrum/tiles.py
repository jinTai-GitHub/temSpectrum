# -*- coding: utf-8 -*-
"""Tile extraction and terrain-grid helpers for survey-scale inversions.

This module is intentionally small: it clips a :class:`StandardDataset`
to a local rectangle, applies an optional QC mask, and turns the station
``ELEVATION`` values into a regular terrain grid that the octreeEM v4
``terrain`` entity can read.

The terrain grid file is::

    # vfem-terrain 1
    nx ny x0 y0 dx dy
    z00 z10 ... (row-major, y outer, x inner)

Coordinates are the same local coordinates as the octreeEM case
(``UTMX - origin_x``, ``UTMY - origin_y``); ``z`` is positive downwards,
i.e. ``z = -ELEVATION``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .standard import StandardDataset, StationSpectrum

__all__ = [
    "TerrainGrid",
    "clip_standard",
    "terrain_grid",
    "write_terrain_grid",
    "terrain_recipe",
]


@dataclass
class TerrainGrid:
    """A regular grid of terrain heights ``z = height(x, y)``."""

    x0: float
    y0: float
    dx: float
    dy: float
    nx: int
    ny: int
    z: np.ndarray  # shape (ny, nx), z positive down

    def height(self, x: float, y: float) -> float:
        """Bilinear interpolation, clamped at the grid edges."""
        fx = (float(x) - self.x0) / self.dx
        fy = (float(y) - self.y0) / self.dy
        fx = min(max(fx, 0.0), float(self.nx - 1))
        fy = min(max(fy, 0.0), float(self.ny - 1))
        ix = min(int(fx), self.nx - 2)
        iy = min(int(fy), self.ny - 2)
        tx = fx - ix
        ty = fy - iy
        z00 = self.z[iy, ix]
        z10 = self.z[iy, ix + 1]
        z01 = self.z[iy + 1, ix]
        z11 = self.z[iy + 1, ix + 1]
        return float(
            (1.0 - ty) * ((1.0 - tx) * z00 + tx * z10)
            + ty * ((1.0 - tx) * z01 + tx * z11)
        )


def _relative_sigma(station: StationSpectrum, frequencies, rel_frequency_indices):
    """Max ``sigma/|B|`` over the requested frequency indices."""
    spec = station.spectrum
    if spec is None or spec.real is None or spec.imag is None:
        return float("inf")
    if spec.std_real is None or spec.std_imag is None:
        return float("inf")
    indices = (
        list(range(len(frequencies)))
        if rel_frequency_indices is None
        else list(rel_frequency_indices)
    )
    worst = 0.0
    for j in indices:
        re = float(spec.real[j])
        im = float(spec.imag[j])
        sr = float(spec.std_real[j])
        si = float(spec.std_imag[j])
        amp = math.hypot(re, im)
        if amp == 0.0 or not all(map(math.isfinite, (re, im, sr, si))):
            return float("inf")
        sigma = math.hypot(re / amp * sr, im / amp * si)
        worst = max(worst, sigma / amp)
    return worst


def _read_qc(qc_csv) -> dict[tuple[int, int], dict]:
    path = Path(qc_csv)
    out: dict[tuple[int, int], dict] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (int(float(row["LINE_NO"])), int(float(row["RECORD"])))
            except (KeyError, TypeError, ValueError):
                continue
            out[key] = row
    return out


def clip_standard(
    dataset: StandardDataset,
    bbox,
    *,
    qc_csv=None,
    max_rms: float | None = 0.10,
    max_rel_sigma: float | None = 0.50,
    rel_frequencies=(100.0, 400.0, 1600.0),
) -> tuple[StandardDataset, dict]:
    """Clip a standard dataset by a local UTM rectangle and QC.

    Parameters
    ----------
    bbox : (xmin, xmax, ymin, ymax)
        Local coordinates as stored in the standard CSV.
    qc_csv : path, optional
        ``spectrum_qc.csv``; when given, its ``FLAG/RMS_REAL/RMS_IMAG``
        values override the station fields (``read_standard`` does not read
        the QC file).
    max_rms, max_rel_sigma : float or None
        Drop a station when ``max(RMS_REAL, RMS_IMAG)`` or the maximum
        ``sigma/|B|`` over ``rel_frequencies`` exceeds the threshold.
        ``None`` disables that test.
    """
    xmin, xmax, ymin, ymax = (float(v) for v in bbox)
    if xmin > xmax or ymin > ymax:
        raise ValueError("bbox must be (xmin, xmax, ymin, ymax)")

    qc = _read_qc(qc_csv) if qc_csv is not None else {}
    freq = np.asarray(dataset.frequencies, dtype=float)
    if rel_frequencies is None:
        rel_idx = None
    else:
        rel_idx = []
        for value in rel_frequencies:
            j = int(np.argmin(np.abs(freq - float(value))))
            if abs(freq[j] - float(value)) > 1e-6 * float(value):
                raise ValueError(f"rel frequency {value:g} Hz not in dataset")
            rel_idx.append(j)

    kept: list[StationSpectrum] = []
    n_bbox = 0
    n_qc_rule = 0
    n_bad_qc_flag = 0
    n_nonfinite = 0
    for station in dataset.stations:
        if not (xmin <= station.utmx <= xmax and ymin <= station.utmy <= ymax):
            continue
        n_bbox += 1
        flag = int(station.flag)
        rms_real = float(station.rms_real)
        rms_imag = float(station.rms_imag)
        if qc:
            row = qc.get((int(station.line_no), int(station.record)))
            if row is not None:
                try:
                    flag = int(float(row.get("FLAG", flag)))
                    rms_real = float(row.get("RMS_REAL", rms_real))
                    rms_imag = float(row.get("RMS_IMAG", rms_imag))
                except (TypeError, ValueError):
                    pass
        if flag != 0:
            n_bad_qc_flag += 1
            continue
        if not np.all(np.isfinite(station.spectrum.real if station.spectrum else [])):
            n_nonfinite += 1
            continue
        if max_rms is not None and max(rms_real, rms_imag) > float(max_rms):
            n_qc_rule += 1
            continue
        if max_rel_sigma is not None:
            rel = _relative_sigma(station, freq, rel_idx)
            if rel > float(max_rel_sigma):
                n_qc_rule += 1
                continue
        kept.append(
            replace(
                station,
                flag=flag,
                rms_real=rms_real,
                rms_imag=rms_imag,
            )
        )

    if not kept:
        raise ValueError("no stations left after bbox/QC filtering")

    clipped = StandardDataset(
        frequencies=dataset.frequencies.copy(),
        stations=kept,
        reference=None if dataset.reference is None else dataset.reference.copy(),
        reference_model=dict(dataset.reference_model),
        settings=dict(dataset.settings),
        dataset=dataset.dataset,
        crs=dataset.crs,
        origin=dataset.origin,
        created=dataset.created,
    )
    stats = {
        "n_input": len(dataset.stations),
        "n_in_bbox": n_bbox,
        "n_kept": len(kept),
        "n_dropped_qc_flag": n_bad_qc_flag,
        "n_dropped_qc_rule": n_qc_rule,
        "n_dropped_nonfinite": n_nonfinite,
        "bbox": [xmin, xmax, ymin, ymax],
        "max_rms": max_rms,
        "max_rel_sigma": max_rel_sigma,
    }
    return clipped, stats


def terrain_grid(
    stations,
    *,
    spacing: float = 50.0,
    margin: float = 500.0,
    origin=None,
) -> TerrainGrid:
    """Build a regular ``z=-ELEVATION`` grid from station elevations.

    ``stations`` may be any iterable of objects with ``utmx/utmy/elevation``.
    ``origin`` is the octreeEM local origin ``(x, y)``; when omitted, the
    minimum station coordinates are used.
    """
    stations = list(stations)
    if not stations:
        raise ValueError("no stations for terrain grid")
    xs = np.asarray([s.utmx for s in stations], dtype=float)
    ys = np.asarray([s.utmy for s in stations], dtype=float)
    zs = -np.asarray([s.elevation for s in stations], dtype=float)
    if origin is None:
        origin_x, origin_y = float(xs.min()), float(ys.min())
    else:
        origin_x, origin_y = float(origin[0]), float(origin[1])
    xs = xs - origin_x
    ys = ys - origin_y
    x0 = float(xs.min() - margin)
    x1 = float(xs.max() + margin)
    y0 = float(ys.min() - margin)
    y1 = float(ys.max() + margin)
    nx = max(3, int(round((x1 - x0) / spacing)) + 1)
    ny = max(3, int(round((y1 - y0) / spacing)) + 1)
    dx = (x1 - x0) / (nx - 1)
    dy = (y1 - y0) / (ny - 1)
    gx = x0 + np.arange(nx) * dx
    gy = y0 + np.arange(ny) * dy
    gxx, gyy = np.meshgrid(gx, gy)
    try:
        from scipy.interpolate import griddata
    except ImportError as exc:  # pragma: no cover
        raise ImportError("scipy is required for the terrain grid") from exc
    points = np.column_stack([xs, ys])
    linear = griddata(points, zs, (gxx, gyy), method="linear")
    nearest = griddata(points, zs, (gxx, gyy), method="nearest")
    linear = np.where(np.isfinite(linear), linear, nearest)
    if not np.all(np.isfinite(linear)):
        raise ValueError("terrain interpolation left non-finite nodes")
    return TerrainGrid(x0=x0, y0=y0, dx=dx, dy=dy, nx=nx, ny=ny, z=linear)


def write_terrain_grid(path, grid: TerrainGrid) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# vfem-terrain 1\n")
        handle.write(
            f"{grid.nx} {grid.ny} {grid.x0:.6f} {grid.y0:.6f} "
            f"{grid.dx:.6f} {grid.dy:.6f}\n"
        )
        for iy in range(grid.ny):
            handle.write(" ".join(f"{value:.6f}" for value in grid.z[iy]) + "\n")
    return path


def terrain_recipe(
    lo,
    hi,
    *,
    terrain_file,
    terrain_refine_depth: int = 7,
    min_depth: int = 4,
    max_depth: int = 7,
    inv_region=None,
    inv_boundary_depth: int = 6,
    inv_inside_depth: int = 5,
    inv_top_offset: float | None = None,
    terrain_following: bool = False,
    inv_thickness: float | None = None,
    sigma_background: float = 0.01,
    sigma_air: float = 1e-8,
):
    """Build a v4 mesh recipe with a real terrain entity.

    ``inv_region`` is ``(lo, hi)`` for the inversion box or ``None`` for a
    forward-only recipe.  ``terrain_following=True`` replaces the box with a
    ``terrainLayer`` entity: the inversion domain follows ``z=h(x,y)`` down
    by ``inv_thickness`` metres, so the shallow terrain wedge is inverted
    instead of being fixed background.  The terrain entity must come after
    ``base`` and before any box/layer; the terrain file path is written
    verbatim (absolute).
    """
    entities = [
        {"name": "air", "kind": "base"},
        {
            "name": "earth",
            "kind": "terrain",
            "file": str(Path(terrain_file).resolve()),
            "refineDepth": int(terrain_refine_depth),
        },
    ]
    materials = [
        {"domain": "air", "sigma": float(sigma_air)},
        {"domain": "earth", "sigma": float(sigma_background)},
    ]
    domain = [
        {"name": "earth", "boundaryDepth": int(terrain_refine_depth)},
    ]
    if inv_region is not None:
        inv_lo, inv_hi = inv_region
        if terrain_following:
            if inv_thickness is None or float(inv_thickness) <= 0:
                raise ValueError("terrain_following requires a positive inv_thickness")
            if inv_top_offset is None:
                # half of the z cell at the layer boundary depth
                inv_top_offset = 0.5 * (float(hi[2]) - float(lo[2])) / (2.0 ** int(inv_boundary_depth))
            entities.append(
                {
                    "name": "inv_region",
                    "kind": "terrainLayer",
                    "file": str(Path(terrain_file).resolve()),
                    "thickness": float(inv_thickness),
                    "refineDepth": int(inv_boundary_depth),
                    "topOffset": float(inv_top_offset),
                    "lo": [float(inv_lo[0]), float(inv_lo[1]), 0.0],
                    "hi": [float(inv_hi[0]), float(inv_hi[1]), 0.0],
                }
            )
        else:
            entities.append(
                {
                    "name": "inv_region",
                    "kind": "box",
                    "lo": [float(v) for v in inv_lo],
                    "hi": [float(v) for v in inv_hi],
                }
            )
        domain.append(
            {
                "name": "inv_region",
                "boundaryDepth": int(inv_boundary_depth),
                "insideDepth": int(inv_inside_depth),
            }
        )
        materials.append(
            {"domain": "inv_region", "sigma": float(sigma_background)}
        )
    return {
        "geometry": {
            "lo": [float(v) for v in lo],
            "hi": [float(v) for v in hi],
            "minDepth": int(min_depth),
            "maxDepth": int(max_depth),
            "entities": entities,
        },
        "mesh": {"domain": domain, "surface": [], "point": []},
        "materials": materials,
    }
