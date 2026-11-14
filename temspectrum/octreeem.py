# -*- coding: utf-8 -*-
"""Export a standard spectrum dataset to octreeEM's AEM input format.

octreeEM reads AEM observed data as a ``vfem-obs v2`` table
(``src/core/obs_io.h``):

    # vfem-obs v2 | sourceType=aem-moving | units: length=m freq=Hz moment=A*m^2 field=A/m
    srcKey srcX srcY srcZ srcDirX srcDirY srcDirZ srcMom freq recKey recX recY recZ recDirX recDirY recDirZ re im

One row = one (station, frequency) measurement.  The extracted spectrum is
``B = mu0*H`` (T/A); octreeEM expects ``H`` in A/m.  The AEM synthetic
baseline in ``cases/survey441`` uses the conjugate phase relative to the
1-D loop reference, so the default export writes ``im = -H.imag``;
pass ``conjugate=False`` if your octreeEM case uses the other convention.

The exporter also writes a ready-to-run ``case.json`` (survey + data +
simple halfspace mesh recipe) and an ``export.json`` sidecar with the local
coordinate origin and the conversion settings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .standard import StandardDataset
from .tiles import terrain_recipe

__all__ = ["OctreeEMExport", "select_frequencies", "export_octreeem"]

MU0 = 4e-7 * np.pi

OBS_HEADER = (
    "srcKey srcX srcY srcZ srcDirX srcDirY srcDirZ srcMom freq recKey "
    "recX recY recZ recDirX recDirY recDirZ re im"
)
OBS_META = (
    "# vfem-obs v2 | sourceType=aem-moving | "
    "units: length=m freq=Hz moment=A*m^2 field=A/m"
)


@dataclass
class OctreeEMExport:
    """Paths and summary of an octreeEM export."""

    obs_path: Path
    case_path: Path | None
    sidecar_path: Path
    origin: tuple[float, float, float]
    frequencies: np.ndarray
    n_stations: int
    n_rows: int
    std_path: Path | None = None


def select_frequencies(dataset: StandardDataset, requested=None) -> tuple[np.ndarray, np.ndarray]:
    """Match requested frequencies to the standard dataset.

    Returns ``(frequencies, indices)``.  A requested value must match a
    stored frequency to a relative tolerance of 1e-6.
    """
    if requested is None:
        return dataset.frequencies.copy(), np.arange(dataset.n_frequencies)
    requested = np.asarray(requested, dtype=float).ravel()
    if requested.size == 0 or np.any(requested <= 0):
        raise ValueError("requested frequencies must be positive")
    idx = []
    for value in requested:
        j = int(np.argmin(np.abs(dataset.frequencies - value)))
        if abs(dataset.frequencies[j] - value) > 1e-6 * value:
            raise ValueError(
                f"frequency {value:g} Hz is not in the standard dataset "
                f"(available: {dataset.frequencies.tolist()})"
            )
        if j in idx:
            raise ValueError(f"duplicate frequency {value:g} Hz")
        idx.append(j)
    order = np.argsort(requested)
    return requested[order], np.asarray(idx, dtype=int)[order]


def _select_stations(dataset: StandardDataset, lines, every, max_stations, bbox=None):
    stations = [
        s for s in dataset.sorted_stations() if s.flag == 0 and s.spectrum is not None
    ]
    if bbox is not None:
        xmin, xmax, ymin, ymax = (float(v) for v in bbox)
        stations = [
            s
            for s in stations
            if xmin <= s.utmx <= xmax and ymin <= s.utmy <= ymax
        ]
    if lines is not None:
        wanted = {int(v) for v in lines}
        stations = [s for s in stations if int(s.line_no) in wanted]
    if every and int(every) > 1:
        stations = stations[:: int(every)]
    if max_stations is not None:
        stations = stations[: int(max_stations)]
    return stations


def _recipe(lo, hi, depth, inv_region: bool, sigma_bg: float):
    entities = [
        {"name": "air", "kind": "base"},
        {"name": "terrain", "kind": "plane", "point": [0, 0, 0], "normal": [0, 0, 1], "thickness": 0},
        {"name": "earth", "kind": "cut", "target": "air", "surface": "terrain", "side": "positive"},
    ]
    materials = [
        {"domain": "air", "sigma": 1e-8},
        {"domain": "earth", "sigma": sigma_bg},
    ]
    mesh_domain = [{"name": "earth", "boundaryDepth": 4}]
    if inv_region:
        entities.append(
            {
                "name": "inv_region",
                "kind": "box",
                "lo": [lo[0], lo[1], 0.0],
                "hi": [hi[0], hi[1], float(depth)],
            }
        )
        mesh_domain.append(
            {"name": "inv_region", "boundaryDepth": 7, "insideDepth": 6}
        )
        materials.append({"domain": "inv_region", "sigma": sigma_bg})
    return {
        "geometry": {
            "lo": [float(lo[0]), float(lo[1]), float(lo[2])],
            "hi": [float(hi[0]), float(hi[1]), float(hi[2])],
            "minDepth": 4,
            "maxDepth": 8,
            "entities": entities,
        },
        "mesh": {"domain": mesh_domain, "surface": [], "point": []},
        "materials": materials,
    }


def export_octreeem(
    dataset: StandardDataset,
    out_dir,
    *,
    frequencies=None,
    lines=None,
    bbox=None,
    every: int = 1,
    max_stations: int | None = None,
    conjugate: bool = True,
    z_mode: str = "agl",
    use_row_std: bool = False,
    origin=None,
    terrain_file=None,
    terrain_refine_depth: int = 7,
    terrain_following: bool = False,
    max_depth: int = 7,
    inv_top_z: float | None = None,
    inv_bottom_z: float | None = None,
    inv_boundary_depth: int = 6,
    inv_inside_depth: int = 5,
    inv_top_offset: float | None = None,
    rx_offset=None,
    loop_area: float | None = None,
    moment: float | None = None,
    source_key: str = "AEM",
    case_name: str = "temspectrum_aem",
    obs_name: str = "octreeem_obs.txt",
    write_case: bool = True,
    sigma_background: float = 0.02,
    depth_m: float = 800.0,
    margin_m: float = 800.0,
    verbose: bool = True,
) -> OctreeEMExport:
    """Write an octreeEM AEM observation table and a case template.

    Parameters
    ----------
    dataset : StandardDataset
        Output of :func:`temspectrum.standard.read_standard`.
    out_dir : path
        Destination directory.
    frequencies : sequence, optional
        Subset of the standard frequencies to export (3-5 is typical);
        default = all.
    lines : sequence, optional
        Keep only these ``LINE_NO`` values.
    every, max_stations : optional
        Decimate / truncate the station list (useful for a first run).
    conjugate : bool
        Write ``im = -H.imag`` (default, matches octreeEM's AEM
        ``survey441`` baseline phase).
    z_mode : {'agl', 'absolute'}
        ``agl``: receiver z = -INVALT (flat ground at z=0).
        ``absolute``: z = -(ELEVATION + INVALT).
    rx_offset : tuple
        GEX receiver offset ``(x, y, dz)`` in the z-up frame (default the
        SkyTEM value).  The source (loop centre) is the station point.
    loop_area : float
        Transmitter area (m^2); the case nominal moment is
        ``loop_area * 1 A``.
    moment : float, optional
        Override the case ``moment`` (A*m^2).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acquisition = dataset.settings.get("acquisition", {}) if dataset.settings else {}
    if loop_area is None:
        loop_area = float(acquisition.get("loop_area_m2", 337.04))
    if rx_offset is None:
        rx_offset = tuple(acquisition.get("rx_offset_m", (-13.25, 0.0, -2.0)))
    freq, freq_idx = select_frequencies(dataset, frequencies)
    stations = _select_stations(dataset, lines, every, max_stations, bbox=bbox)
    if not stations:
        raise ValueError("no usable stations after filtering")

    if origin is None:
        origin_x = float(min(s.utmx for s in stations))
        origin_y = float(min(s.utmy for s in stations))
    else:
        origin_x = float(origin[0])
        origin_y = float(origin[1])
    origin = (origin_x, origin_y, 0.0)
    rx = tuple(float(v) for v in rx_offset)
    src_offset = (-rx[0], -rx[1], rx[2])  # source - receiver, z down
    moment_value = float(loop_area if moment is None else moment)
    if terrain_file is not None:
        # A terrain surface is only meaningful with absolute z.
        z_mode = "absolute"

    rows, positions, rec_keys = [], [], []
    sigma_rows: list[float] = []
    for i, station in enumerate(stations, start=1):
        spec = station.spectrum
        values = []
        for j in freq_idx:
            b = complex(spec.real[j], spec.imag[j]) if spec.real is not None else complex(np.nan, np.nan)
            if not np.isfinite(b.real) or not np.isfinite(b.imag):
                raise ValueError(f"non-finite spectrum at station {station.line_no}/{station.record}")
            h = b / MU0
            im = -h.imag if conjugate else h.imag
            values.append((float(h.real), float(im)))

        x = float(station.utmx) - origin_x
        y = float(station.utmy) - origin_y
        if z_mode == "agl":
            z = -float(station.invalt)
        elif z_mode == "absolute":
            z = -(float(station.elevation) + float(station.invalt))
        else:
            raise ValueError("z_mode must be 'agl' or 'absolute'")
        src = (x, y, z)
        rec = (x + rx[0], y + rx[1], z - rx[2])  # GEX z-up offset -> z-down
        rec_key = f"rec{len(positions) + 1:04d}"
        positions.append([rec[0], rec[1], rec[2]])
        rec_keys.append(rec_key)
        for j, (f, (re, im)) in enumerate(zip(freq, values)):
            rows.append(
                [
                    source_key,
                    f"{src[0]:.6f}", f"{src[1]:.6f}", f"{src[2]:.6f}",
                    "0", "0", "1", "1",
                    f"{float(f):.6f}",
                    rec_key,
                    f"{rec[0]:.6f}", f"{rec[1]:.6f}", f"{rec[2]:.6f}",
                    "0", "0", "1",
                    f"{re:.12e}", f"{im:.12e}",
                ]
            )
            if use_row_std:
                if spec.std_real is None or spec.std_imag is None:
                    raise ValueError("use_row_std requires spectrum std_real/std_imag")
                sr = float(spec.std_real[j])
                si = float(spec.std_imag[j])
                # one sigma per complex AEM row: rms of the two components
                sigma_rows.append(float(np.hypot(sr, si) / np.sqrt(2.0) / MU0))

    if not rows:
        raise ValueError("no station had finite spectra at the selected frequencies")

    obs_path = out_dir / obs_name
    lines_out = [OBS_META, OBS_HEADER] + [" ".join(r) for r in rows]
    obs_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    std_path = None
    if use_row_std:
        if len(sigma_rows) != len(rows):
            raise ValueError("row sigma count does not match observation rows")
        std_path = out_dir / "row_sigma.txt"
        std_path.write_text(
            "# sigma per vfem-obs row, A/m (H); one value per line\n"
            + "\n".join(f"{v:.12e}" for v in sigma_rows)
            + "\n",
            encoding="utf-8",
        )

    # ---- survey / case --------------------------------------------------
    freqs = [float(v) for v in freq]
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    elevations = [float(s.elevation) for s in stations]
    elev_max, elev_min = max(elevations), min(elevations)
    if terrain_file is not None:
        z_air = -elev_max - 200.0
        z_bottom = -elev_min + max(float(depth_m), 200.0) + 200.0
        # z is positive downwards.  A single axis-aligned inversion box
        # cannot follow the terrain; put its top at the *lowest* ground
        # (max h = -min(elevation)) so the box contains earth only.  The
        # 0-~50 m wedge under higher terrain stays as fixed background.
        # Placing the top at the highest terrain would include air above
        # the lower ground, which is worse.
        inv_top = (-elev_min) if inv_top_z is None else float(inv_top_z)
        inv_bottom = (
            -elev_min + float(depth_m) if inv_bottom_z is None else float(inv_bottom_z)
        )
        if inv_bottom <= inv_top:
            raise ValueError("inv_bottom_z must be greater than inv_top_z")
        inv_region = (
            (xmin, ymin, inv_top),
            (xmax, ymax, inv_bottom),
        )
    else:
        z_air = min(zs) - 200.0
        z_bottom = max(float(depth_m), 200.0) + 200.0
        inv_region = None
    lo = (xmin - margin_m, ymin - margin_m, z_air)
    hi = (xmax + margin_m, ymax + margin_m, z_bottom)
    if terrain_file is not None:
        forward_recipe = terrain_recipe(
            lo,
            hi,
            terrain_file=terrain_file,
            terrain_refine_depth=terrain_refine_depth,
            max_depth=max_depth,
            inv_region=None,
            sigma_background=sigma_background,
        )
        inversion_recipe = terrain_recipe(
            lo,
            hi,
            terrain_file=terrain_file,
            terrain_refine_depth=terrain_refine_depth,
            max_depth=max_depth,
            inv_region=inv_region,
            inv_boundary_depth=inv_boundary_depth,
            inv_inside_depth=inv_inside_depth,
            inv_top_offset=inv_top_offset,
            terrain_following=terrain_following,
            inv_thickness=float(depth_m),
            sigma_background=sigma_background,
        )
    else:
        forward_recipe = _recipe(lo, hi, depth_m, inv_region=False, sigma_bg=sigma_background)
        inversion_recipe = _recipe(lo, hi, depth_m, inv_region=True, sigma_bg=sigma_background)

    source = {
        "srcKey": source_key,
        "type": "movingDipole",
        "geometry": "point",
        "moment": moment_value,
        "momentUnit": "A*m^2",
        "defaultDir": [0, 0, 1],
        "offset": [float(src_offset[0]), float(src_offset[1]), float(src_offset[2])],
        "freqs": freqs,
    }
    receiver = {
        "positions": positions,
        "keys": rec_keys,
        "fieldTypes": [0, 0, 0, 0, 0, 1],
        "forSrcKey": source_key,
        "method": {
            "ieBox": {
                "lo": [-600.0, -600.0, -600.0],
                "hi": [600.0, 600.0, 600.0],
                "perReceiver": True,
            }
        },
    }
    survey = {"sources": [source], "receivers": [receiver]}
    method = {
        "LmethodDefault": "LiemLayered",
        "LstorageDefault": "mmap",
        "ieBoxDefault": {
            "lo": [-600.0, -600.0, -600.0],
            "hi": [600.0, 600.0, 600.0],
            "perReceiver": True,
        },
        "background": {
            "FEM": {"layered": {"sigma": [1e-8, float(sigma_background)], "depth": [0]}},
            "IEM": {"sigmaGreen": 1e-8},
        },
        "solver": {
            "blrMode": 0, "blrRelax": 0, "oocMode": 0, "oocBudgetMB": 0,
            "oocAutoN": 500000, "oocAutoNnz": 10000000, "oocAutoMB": 2048,
        },
    }
    case = {
        "version": 4,
        "name": case_name,
        "description": (
            "TEM spectrum inversion input generated by temSpectrum. "
            f"origin=({origin_x:.3f}, {origin_y:.3f}) m; "
            f"{len(positions)} stations; freqs={freqs} Hz; "
            f"spectrum converted B=mu0*H, im {'conjugated' if conjugate else 'not conjugated'}; "
            f"terrain={'DEM ' + str(Path(terrain_file).name) if terrain_file else 'flat'}."
        ),
        "forward": {
            "model": {"recipe": forward_recipe, "modelFile": ""},
            "survey": survey,
            "method": method,
            "data": {"synthetic": {"enabled": False, "noisePct": 0.01,
                                    "seed": 20260905, "floorRel": 0.001}},
        },
        "inversion": {
            "model": {"recipe": inversion_recipe},
            "survey": survey,
            "method": method,
            "inverse": {
                "initialModel": {"sigmaGround": float(sigma_background)},
                "parametrization": {
                    "type": "boundedLogit", "ecMin": 1e-4, "ecMax": 1.0,
                },
                "regularization": {
                    "smallestModel": False, "smallestWeight": 1,
                    "smoothX": 1, "smoothY": 1, "smoothZ": 2,
                },
                "gn": {
                    "maxIterations": 20,
                    "lambda0": 1,
                    "lambdaCooling": 0.3,
                    "lambdaMin": 1e-12,
                    "rmsTarget": 1.2,
                    "direction": "verticalSmw",
                    "precisionSwitchRms": 0,
                    "blockFeed": {
                        "baseRows": 0, "growth": 1, "stopDirectionChange": 0,
                        "maxBlocks": 0, "compensate": False,
                    },
                },
            },
            "data": {
                "dataWeights": {
                    "mode": "relativeNoise", "noisePct": 0.03, "floorRel": 0.001,
                },
                "obsData": str(obs_path.resolve()),
            },
        },
        "run": {
            "workDir": "",
            "farmGroups": 4,
            "maxItersOverride": 0,
            "resume": -1,
            "fieldCacheMmap": "auto",
            "fieldCacheMmapAutoMB": 4096,
            "smwStoreMmap": "auto",
            "smwStoreMmapAutoMB": 4096,
            "jacMaxCols": 750,
            "fwdRHSBatchCols": 750,
            "fwdRHSBatchMB": 4096,
            "jacGroupFreqMerge": True,
            "rowOrder": "freq-spatial",
            "mumpsRhsSparseRatio": 0.1,
        },
    }
    if terrain_file is not None:
        # Field-data defaults: a little more conservative than the synthetic
        # ch5 cases, but the same solver/regularisation pattern.
        inv = case["inversion"]["inverse"]
        inv["gn"].update(
            {
                "maxIterations": 30,
                "rmsTarget": 1.0,
                "lambda0": 1,
                "lambdaCooling": 0.3,
                "lambdaMin": 1e-12,
                "direction": "verticalSmw",
                "blockFeed": {
                    "baseRows": 750,
                    "growth": 1,
                    "stopDirectionChange": 0,
                    "maxBlocks": 0,
                    "compensate": False,
                },
            }
        )
        case["inversion"]["data"]["dataWeights"].update({"noisePct": 0.03, "floorRel": 1e-3})
        case["run"].update({"farmGroups": 4, "jacMaxCols": 750})
    if use_row_std:
        if std_path is None:
            raise ValueError("use_row_std requires a written std_path")
        case["inversion"]["data"]["dataWeights"] = {
            "mode": "stdFile",
            "stdFile": str(std_path.resolve()),
            "noisePct": 0.03,
            "floorRel": 0.001,
        }
    case_path = out_dir / "case.json" if write_case else None
    if case_path is not None:
        case_path.write_text(json.dumps(case, indent=1, ensure_ascii=False), encoding="utf-8")

    sidecar = {
        "format": "temspectrum-octreeem-v1",
        "origin_m": [origin_x, origin_y, 0.0],
        "frequencies_hz": freqs,
        "n_stations": len(positions),
        "n_rows": len(rows),
        "row_std_file": None if std_path is None else str(std_path.resolve()),
        "conjugate_imag": bool(conjugate),
        "z_mode": z_mode,
        "bbox": None if bbox is None else [float(v) for v in bbox],
        "terrain_file": None if terrain_file is None else str(Path(terrain_file).resolve()),
        "terrain_refine_depth": int(terrain_refine_depth) if terrain_file else None,
        "terrain_following": bool(terrain_following) if terrain_file else False,
        "inv_thickness_m": float(depth_m) if terrain_following else None,
        "inv_top_offset_m": inv_top_offset if terrain_following else None,
        "inv_region": None if inv_region is None else [list(inv_region[0]), list(inv_region[1])],
        "rx_offset_m": list(rx),
        "source_offset_m": list(src_offset),
        "case_moment_A_m2": moment_value,
        "units": {"obs": "H (A/m)", "case_moment": "A*m^2"},
        "obs_path": str(obs_path.resolve()),
        "case_path": None if case_path is None else str(case_path.resolve()),
        "notes": (
            "case.json is a runnable template: check the mesh recipe, IE boxes "
            "and inversion parameters for your survey before a long run. "
            "octreeEM's dataWeights are global relative-noise; the per-point "
            "standard deviations are in the standard data file."
        ),
    }
    sidecar_path = out_dir / "export.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(
            f"octreeEM export: {len(positions)} stations, {len(rows)} rows, "
            f"{len(freqs)} freqs -> {out_dir}"
        )
    return OctreeEMExport(
        obs_path=obs_path,
        case_path=case_path,
        sidecar_path=sidecar_path,
        origin=origin,
        frequencies=freq,
        n_stations=len(positions),
        n_rows=len(rows),
        std_path=std_path,
    )
