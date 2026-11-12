# -*- coding: utf-8 -*-
"""Example 5 -- convert the standard survey dataset to octreeEM input.

    # one flight line, three frequencies (a runnable first case)
    python examples/05_octreeem_export.py

    # all stations, observation table only (no case template)
    python examples/05_octreeem_export.py --all-stations --no-case

    # five frequencies, another line, validate the case
    python examples/05_octreeem_export.py --frequencies 25,100,400,1600,6400 \\
        --lines 100101 --validate

The converter writes:
    octreeem_obs.txt   vfem-obs v2 AEM table (H in A/m, 18 columns)
    case.json          survey + data + simple halfspace mesh recipe
    export.json        local origin, frequencies, sign convention, paths

AEM data are ``H = B / mu0``.  The default ``--conjugate`` writes
``im = -H.imag`` to match the phase convention of octreeEM's
``cases/survey441`` baseline; use ``--no-conjugate`` if your case uses the
opposite convention.
"""

from __future__ import annotations

import argparse
import locale
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import temspectrum as ts

OCTREEEM_ROOT = Path(os.environ.get("OCTREEEM_ROOT", r"D:\Documents\codes\octreeEM"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--info", default=str(ROOT / "results" / "survey" / "spectrum_info.json"))
    parser.add_argument("--data", default=str(ROOT / "results" / "survey" / "spectrum_data.csv"))
    parser.add_argument("--out", default=str(ROOT / "results" / "survey" / "octreeem_line206301"))
    parser.add_argument("--frequencies", default="100,400,1600")
    parser.add_argument("--lines", default="206301", help="comma-separated LINE_NO filter")
    parser.add_argument("--all-stations", action="store_true", help="ignore --lines")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--max-stations", type=int, default=None)
    parser.add_argument("--no-case", action="store_true", help="write only the observation table")
    parser.add_argument("--no-conjugate", action="store_true")
    parser.add_argument("--loop-area", type=float, default=None,
                        help="override the loop area from the standard info file")
    parser.add_argument("--validate", action="store_true", help="run mesh_backend --validate")
    return parser.parse_args()


def validate_case(case_path: Path):
    exe = OCTREEEM_ROOT / "apps" / "backends" / "mesh_backend.exe"
    if not exe.exists():
        print(f"skip validation: {exe} not found (set OCTREEEM_ROOT)")
        return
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
    # the Windows backend prints localized text; keep the console print ASCII-safe
    output = output.encode("ascii", errors="replace").decode("ascii")
    print(output)
    print(f"validation exit code: {proc.returncode}")
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    args = parse_args()
    frequencies = tuple(float(v) for v in args.frequencies.split(",") if v.strip())
    lines = None if args.all_stations else tuple(
        int(v) for v in args.lines.split(",") if v.strip()
    )
    dataset = ts.read_standard(args.info, args.data)
    export = ts.export_octreeem(
        dataset,
        args.out,
        frequencies=frequencies,
        lines=lines,
        every=args.every,
        max_stations=args.max_stations,
        conjugate=not args.no_conjugate,
        loop_area=args.loop_area,
        write_case=not args.no_case,
    )
    print(export)
    print(f"observation table: {export.obs_path}")
    if export.case_path is not None:
        print(f"case template:    {export.case_path}")
    print(f"sidecar:          {export.sidecar_path}")
    if args.validate and export.case_path is not None:
        validate_case(export.case_path)


if __name__ == "__main__":
    main()
