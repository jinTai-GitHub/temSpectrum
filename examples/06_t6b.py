# -*- coding: utf-8 -*-
"""Example 6 -- build the T6b Salinas 3-D inversion input for octreeEM.

    python examples/06_t6b.py

Produces, in ``D:\\Documents\\codes\\octreeEM\\experiments\\t6b_salinas``:

    data/spectrum_t6b_info.json      clipped standard info (5 frequencies)
    data/spectrum_t6b_data.csv       one row per station
    data/qc.csv                      QC of the kept stations
    cases/t6b_salinas/octreeem_obs.txt   vfem-obs v2 AEM table (3 frequencies)
    cases/t6b_salinas/terrain.xyz        regular 50 m DEM (z positive down)
    cases/t6b_salinas/case.json          v4 case with a real terrain entity
    summary.json                     counts, origin, QC, terrain range

The case is validated with ``mesh_backend --validate`` by default.
"""

from __future__ import annotations

import argparse
import json
import locale
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import temspectrum as ts

OCTREEEM_ROOT = Path(os.environ.get("OCTREEEM_ROOT", r"D:\Documents\codes\octreeEM"))
T6B_BBOX = (74000.0, 77000.0, 4069500.0, 4075500.0)  # xmin, xmax, ymin, ymax
FREQUENCIES = (100.0, 400.0, 1600.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--info", default=str(ROOT / "results" / "survey" / "spectrum_info.json"))
    parser.add_argument("--data", default=str(ROOT / "results" / "survey" / "spectrum_data.csv"))
    parser.add_argument("--qc", default=str(ROOT / "results" / "survey" / "spectrum_qc.csv"))
    parser.add_argument(
        "--out",
        default=str(OCTREEEM_ROOT / "experiments" / "t6b_salinas"),
        help="root output directory (default: octreeEM experiments/t6b_salinas)",
    )
    parser.add_argument("--every", type=int, default=3,
                        help="station decimation for the exported case (default 3)")
    parser.add_argument("--spacing", type=float, default=50.0, help="terrain grid spacing (m)")
    parser.add_argument("--margin", type=float, default=500.0, help="mesh/terrain margin (m)")
    parser.add_argument("--depth", type=float, default=400.0, help="inversion depth below lowest ground (m)")
    parser.add_argument("--row-std", action="store_true", help="use per-row SPEC_STD as data weights")
    parser.add_argument("--no-validate", action="store_true")
    return parser.parse_args()


def validate_case(case_path: Path):
    exe = OCTREEEM_ROOT / "apps" / "backends" / "mesh_backend.exe"
    if not exe.exists():
        print(f"skip validation: {exe} not found (set OCTREEEM_ROOT)")
        return None
    command = [
        "cmd",
        "/c",
        "call",
        "setEnv.bat",
        "&&",
        "apps\\backends\\mesh_backend.exe",
        "--case",
        str(case_path),
        "--validate",
    ]
    proc = subprocess.run(
        command,
        cwd=str(OCTREEEM_ROOT),
        capture_output=True,
        text=True,
        encoding=locale.getpreferredencoding(False),
        errors="replace",
    )
    output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    print(output.encode("ascii", errors="replace").decode("ascii"))
    print(f"validation exit code: {proc.returncode}")
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return proc.returncode


def main():
    args = parse_args()
    out_root = Path(args.out).resolve()
    data_dir = out_root / "data"
    case_dir = out_root / "cases" / "t6b_salinas"
    data_dir.mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)

    dataset = ts.read_standard(args.info, args.data)
    # All stations in the box, including bad ones: used only for the terrain
    # surface (elevation is independent of the spectrum QC).
    all_t6b, _ = ts.clip_standard(
        dataset,
        T6B_BBOX,
        qc_csv=args.qc,
        max_rms=None,
        max_rel_sigma=None,
        rel_frequencies=FREQUENCIES,
    )
    kept, qc_stats = ts.clip_standard(
        dataset,
        T6B_BBOX,
        qc_csv=args.qc,
        max_rms=0.10,
        max_rel_sigma=0.50,
        rel_frequencies=FREQUENCIES,
    )
    if not kept.stations:
        raise SystemExit("T6b QC left no stations")

    # One local origin for the station table, the case and the terrain grid.
    origin = (
        float(min(s.utmx for s in all_t6b.stations)),
        float(min(s.utmy for s in all_t6b.stations)),
    )
    grid = ts.terrain_grid(
        all_t6b.stations,
        spacing=args.spacing,
        margin=args.margin,
        origin=origin,
    )
    terrain_path = ts.write_terrain_grid(case_dir / "terrain.xyz", grid)
    elev = np.asarray([s.elevation for s in all_t6b.stations], dtype=float)
    print(
        f"T6b: all={len(all_t6b.stations)} kept={len(kept.stations)} "
        f"origin=({origin[0]:.1f},{origin[1]:.1f}) "
        f"terrain z=[{-elev.max():.1f},{-elev.min():.1f}] "
        f"grid={grid.nx}x{grid.ny}"
    )

    # Standard sub-dataset (5 frequencies, kept stations) for the record.
    info_path, data_path, qc_path = ts.write_standard(
        kept,
        data_dir / "spectrum_t6b_info.json",
        data_dir / "spectrum_t6b_data.csv",
        qc_path=data_dir / "qc.csv",
    )

    export = ts.export_octreeem(
        kept,
        case_dir,
        frequencies=FREQUENCIES,
        bbox=T6B_BBOX,
        every=args.every,
        origin=origin,
        z_mode="absolute",
        terrain_file=terrain_path,
        terrain_refine_depth=6,
        terrain_following=True,
        max_depth=6,
        inv_boundary_depth=5,
        inv_inside_depth=5,
        sigma_background=0.01,
        depth_m=args.depth,
        margin_m=args.margin,
        case_name="t6b_salinas",
        conjugate=False,
        use_row_std=args.row_std,
    )
    if export.case_path is None:
        raise SystemExit("export did not write a case (write_case=False)")

    # The exporter already applies the terrain-specific field-data defaults;
    # keep a machine-readable record of the effective settings.
    case = json.loads(export.case_path.read_text(encoding="utf-8"))
    inv = case["inversion"]
    summary = {
        "region": "T6b (north of Salinas River / A-A' corridor)",
        "bbox_utm_local": list(T6B_BBOX),
        "origin": [origin[0], origin[1], 0.0],
        "frequencies_hz": list(FREQUENCIES),
        "every": int(args.every),
        "n_stations_all_in_bbox": len(all_t6b.stations),
        "n_stations_after_qc": len(kept.stations),
        "n_stations_exported": int(export.n_stations),
        "n_rows": int(export.n_rows),
        "qc": qc_stats,
        "terrain": {
            "file": str(terrain_path),
            "spacing_m": float(args.spacing),
            "margin_m": float(args.margin),
            "refine_depth": 6,
            "elevation_min_m": float(elev.min()),
            "elevation_max_m": float(elev.max()),
            "grid_nx": int(grid.nx),
            "grid_ny": int(grid.ny),
        },
        "mesh": {
            "min_depth": 4,
            "max_depth": 6,
            "inv_boundary_depth": 5,
            "inv_inside_depth": 5,
            "terrain_following": True,
            "inv_thickness_m": float(args.depth),
            "depth_m": float(args.depth),
        },
        "inversion": {
            "max_iterations": inv["inverse"]["gn"]["maxIterations"],
            "rms_target": inv["inverse"]["gn"]["rmsTarget"],
            "noise_pct": case["inversion"]["data"]["dataWeights"]["noisePct"],
            "weights_mode": case["inversion"]["data"]["dataWeights"].get("mode"),
            "row_std": bool(args.row_std),
            "farm_groups": case["run"]["farmGroups"],
        },
        "paths": {
            "info": str(info_path),
            "data": str(data_path),
            "qc": str(qc_path),
            "obs": str(export.obs_path),
            "case": str(export.case_path),
            "sidecar": str(export.sidecar_path),
        },
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not args.no_validate:
        validate_case(export.case_path)


if __name__ == "__main__":
    main()
