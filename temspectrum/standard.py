# -*- coding: utf-8 -*-
"""Standard survey-level spectrum format (info file + tabular data file).

This is the exchange format used by the rest of the workflow.  It mirrors
the SkyTEM ``.gex`` + ``.xyz`` split:

* **info file** (JSON): frequencies, reference spectrum, reference model,
  extraction settings, column map, units, QC summary;
* **data file** (CSV): one row per station, the SkyTEM basic fields
  followed by ``SPEC_DAT_RE_01, SPEC_STD_RE_01, ...`` and
  ``SPEC_DAT_IM_01, SPEC_STD_IM_01, ...``.

The uncertainty columns are the posterior standard deviations of the
spectrum (T/A); see :mod:`temspectrum.extract`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .sampling import SampledSpectrum

__all__ = [
    "BASE_COLUMNS",
    "StationSpectrum",
    "StandardDataset",
    "write_standard",
    "read_standard",
    "reference_model_dict",
    "spectrum_columns",
]

BASE_COLUMNS = (
    "LINE_NO",
    "RECORD",
    "UTMX",
    "UTMY",
    "TIMESTAMP",
    "ELEVATION",
    "ALT",
    "INVALT",
    "INVALTSTD",
)

FORMAT_NAME = "temspectrum-standard-v1"


def spectrum_columns(n_freq: int) -> tuple[list[str], list[str]]:
    """Return the real and imaginary spectrum column names.

    Real block: ``SPEC_DAT_RE_01, SPEC_STD_RE_01, SPEC_DAT_RE_02, ...``;
    imaginary block uses the same layout with ``IM``.
    """
    real, imag = [], []
    for i in range(1, int(n_freq) + 1):
        real.extend([f"SPEC_DAT_RE_{i:02d}", f"SPEC_STD_RE_{i:02d}"])
        imag.extend([f"SPEC_DAT_IM_{i:02d}", f"SPEC_STD_IM_{i:02d}"])
    return real, imag


def reference_model_dict(model) -> dict:
    """Serialise a :class:`temspectrum.reference.LoopModel` to a dict."""
    if model is None:
        return {}
    return {
        "resistivity_ohm_m": np.asarray(model.resistivity, dtype=float).tolist(),
        "depth_m": np.asarray(model.depth, dtype=float).tolist(),
        "height_m": float(model.height),
        "radius_m": float(model.radius),
        "n_turns": float(model.n_turns),
        "rx_offset_m": list(model.rx_offset),
    }


@dataclass
class StationSpectrum:
    """One station's metadata plus its sampled spectrum."""

    line_no: int
    record: int
    utmx: float
    utmy: float
    timestamp: float
    elevation: float
    alt: float
    invalt: float
    invaltstd: float
    spectrum: SampledSpectrum
    flag: int = 0
    rms_real: float = float("nan")
    rms_imag: float = float("nan")
    n_lm: int = 0
    n_hm: int = 0
    note: str = ""


@dataclass
class StandardDataset:
    """A survey-level spectrum dataset."""

    frequencies: np.ndarray
    stations: list[StationSpectrum] = field(default_factory=list)
    reference: np.ndarray | None = None
    reference_model: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    dataset: str = ""
    crs: str = "UTM"
    origin: tuple[float, float, float] | None = None
    created: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def __post_init__(self) -> None:
        self.frequencies = np.asarray(self.frequencies, dtype=float)
        if self.frequencies.ndim != 1 or np.any(self.frequencies <= 0):
            raise ValueError("frequencies must be a positive 1-D array")
        if self.reference is not None:
            self.reference = np.asarray(self.reference, dtype=complex)
            if self.reference.shape != self.frequencies.shape:
                raise ValueError("reference must match the frequency array")

    @property
    def n_frequencies(self) -> int:
        return self.frequencies.size

    def sorted_stations(self) -> list[StationSpectrum]:
        return sorted(self.stations, key=lambda s: (s.line_no, s.record))


def write_standard(
    dataset: StandardDataset,
    info_path,
    data_path,
    *,
    qc_path=None,
) -> tuple[Path, Path, Path | None]:
    """Write the info JSON, data CSV and (optionally) the QC CSV."""
    info_path = Path(info_path)
    data_path = Path(data_path)
    qc_path = Path(qc_path) if qc_path is not None else None
    for path in (info_path, data_path, qc_path):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    n_freq = dataset.n_frequencies
    real_cols, imag_cols = spectrum_columns(n_freq)
    labels = [f"{i:02d}" for i in range(1, n_freq + 1)]
    stations = dataset.sorted_stations()

    # ---- info file -----------------------------------------------------
    ok = [s.flag == 0 for s in stations]
    info = {
        "format": FORMAT_NAME,
        "created": dataset.created,
        "dataset": dataset.dataset,
        "crs": dataset.crs,
        "origin": list(dataset.origin) if dataset.origin is not None else None,
        "n_stations": len(stations),
        "n_stations_ok": int(np.count_nonzero(ok)),
        "frequencies_hz": dataset.frequencies.tolist(),
        "frequency_labels": labels,
        "base_columns": list(BASE_COLUMNS),
        "spectrum_columns": {"real": real_cols, "imag": imag_cols},
        "units": {
            "frequency": "Hz",
            "spectrum": "T/A (per unit current, single-turn equivalent)",
            "spectrum_std": "T/A (posterior 1-sigma)",
        },
        "reference": {
            "model": dataset.reference_model,
            "height_m": dataset.settings.get("reference_height_m"),
            "frequency_hz": dataset.frequencies.tolist(),
            "spectrum_real": (
                None if dataset.reference is None else dataset.reference.real.tolist()
            ),
            "spectrum_imag": (
                None if dataset.reference is None else dataset.reference.imag.tolist()
            ),
        },
        "settings": dataset.settings,
        "qc": {
            "flag_meaning": {"0": "ok", "1": "insufficient gates", "2": "extraction failed"},
            "n_flag_0": int(np.count_nonzero([s.flag == 0 for s in stations])),
            "n_flag_1": int(np.count_nonzero([s.flag == 1 for s in stations])),
            "n_flag_2": int(np.count_nonzero([s.flag == 2 for s in stations])),
        },
    }
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- data file -----------------------------------------------------
    header = list(BASE_COLUMNS) + real_cols + imag_cols
    lines = [",".join(header)]
    for station in stations:
        base = [
            str(int(station.line_no)),
            str(int(station.record)),
            f"{station.utmx:.6f}",
            f"{station.utmy:.6f}",
            f"{station.timestamp:.8f}",
            f"{station.elevation:.4f}",
            f"{station.alt:.4f}",
            f"{station.invalt:.4f}",
            f"{station.invaltstd:.6f}",
        ]
        spec = station.spectrum
        values = []
        for i in range(n_freq):
            if (
                spec is None
                or spec.real is None
                or spec.std_real is None
                or np.isnan(spec.real[i])
                or np.isnan(spec.std_real[i])
            ):
                values.extend(["nan", "nan"])
            else:
                values.extend([f"{spec.real[i]:.10e}", f"{spec.std_real[i]:.10e}"])
        for i in range(n_freq):
            if (
                spec is None
                or spec.imag is None
                or spec.std_imag is None
                or np.isnan(spec.imag[i])
                or np.isnan(spec.std_imag[i])
            ):
                values.extend(["nan", "nan"])
            else:
                values.extend([f"{spec.imag[i]:.10e}", f"{spec.std_imag[i]:.10e}"])
        lines.append(",".join(base + values))
    data_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- QC file -------------------------------------------------------
    if qc_path is not None:
        qc_header = [
            "LINE_NO", "RECORD", "FLAG", "N_LM", "N_HM",
            "RMS_REAL", "RMS_IMAG", "NOTE",
        ]
        qc_lines = [",".join(qc_header)]
        for station in stations:
            qc_lines.append(
                ",".join(
                    [
                        str(int(station.line_no)),
                        str(int(station.record)),
                        str(int(station.flag)),
                        str(int(station.n_lm)),
                        str(int(station.n_hm)),
                        f"{station.rms_real:.6f}",
                        f"{station.rms_imag:.6f}",
                        station.note.replace(",", ";"),
                    ]
                )
            )
        qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    return info_path, data_path, qc_path


def _parse_pair_columns(columns, prefix: str, n_freq: int):
    dat, std = [], []
    for i in range(1, n_freq + 1):
        d = f"SPEC_DAT_{prefix}_{i:02d}"
        s = f"SPEC_STD_{prefix}_{i:02d}"
        if d not in columns or s not in columns:
            raise ValueError(f"missing spectrum columns {d!r} / {s!r}")
        dat.append(d)
        std.append(s)
    return dat, std


def read_standard(info_path, data_path) -> StandardDataset:
    """Read a standard dataset written by :func:`write_standard`."""
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    if info.get("format") != FORMAT_NAME:
        raise ValueError(f"unsupported format {info.get('format')!r}")
    n_freq = len(info["frequencies_hz"])
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required to read the standard data file") from exc
    frame = pd.read_csv(data_path)
    real_dat, real_std = _parse_pair_columns(frame.columns, "RE", n_freq)
    imag_dat, imag_std = _parse_pair_columns(frame.columns, "IM", n_freq)

    freq = np.asarray(info["frequencies_hz"], dtype=float)
    stations = []
    for _, row in frame.iterrows():
        real = row[real_dat].to_numpy(dtype=float)
        imag = row[imag_dat].to_numpy(dtype=float)
        sr = row[real_std].to_numpy(dtype=float)
        si = row[imag_std].to_numpy(dtype=float)
        sampled = SampledSpectrum(
            frequency=freq,
            real=real,
            imag=imag,
            std_real=sr,
            std_imag=si,
            reference=None,
            source_frequency=None,
        )
        stations.append(
            StationSpectrum(
                line_no=int(row["LINE_NO"]),
                record=int(row["RECORD"]),
                utmx=float(row["UTMX"]),
                utmy=float(row["UTMY"]),
                timestamp=float(row["TIMESTAMP"]),
                elevation=float(row["ELEVATION"]),
                alt=float(row["ALT"]),
                invalt=float(row["INVALT"]),
                invaltstd=float(row["INVALTSTD"]),
                spectrum=sampled,
                flag=0 if np.all(np.isfinite(real)) else 1,
            )
        )

    reference = None
    ref = info.get("reference", {})
    if ref.get("spectrum_real") is not None:
        reference = np.asarray(ref["spectrum_real"]) + 1j * np.asarray(ref["spectrum_imag"])
    return StandardDataset(
        frequencies=freq,
        stations=stations,
        reference=reference,
        reference_model=ref.get("model", {}),
        settings=info.get("settings", {}),
        dataset=info.get("dataset", ""),
        crs=info.get("crs", "UTM"),
        origin=tuple(info["origin"]) if info.get("origin") else None,
        created=info.get("created", ""),
    )
