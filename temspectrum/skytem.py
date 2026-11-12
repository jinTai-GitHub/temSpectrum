# -*- coding: utf-8 -*-
"""Reader for SkyTEM ``.gex`` configuration files and ``.xyz`` data files.

The field example in ``examples/03_skytem_field_data.py`` uses the public
SEG-NS 2024 tutorial dataset (Salinas Valley, California):

* ``20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex``
* ``MCWD3_dat.xyz``

The ``.xyz`` data are already normalised by transmitter current and loop
area.  Multiplying a gate value by the loop area therefore gives the
response of a **single-turn, 1 A** loop, which is exactly what the operator
uses (the GEX waveforms are normalised to unit peak current).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .forward import Channel
from .waveform import Waveform

__all__ = [
    "GateInfo",
    "SkyTEMConfig",
    "parse_gex",
    "read_xyz",
    "select_station",
    "station_measurements",
    "make_channels",
]


@dataclass(frozen=True)
class GateInfo:
    """Gate timing and moment description of one channel."""

    number: int
    shift: float
    delay: float
    first_gate: int
    last_gate: int
    moment: str
    current: float
    turns: float

    @property
    def n_gates(self) -> int:
        """Number of usable gates stored in the ``.xyz`` file."""
        return int(self.last_gate - self.first_gate)

    def times(self, gate_centers) -> np.ndarray:
        centers = np.asarray(gate_centers, dtype=float)
        return centers[self.first_gate:self.last_gate] + self.shift + self.delay


@dataclass
class SkyTEMConfig:
    """Contents of a SkyTEM ``.gex`` file needed by this package."""

    path: str
    area: float
    turns_lm: float
    turns_hm: float
    loop_points: np.ndarray
    rx_offset: np.ndarray
    gate_centers: np.ndarray
    gate_start: np.ndarray
    gate_end: np.ndarray
    waveforms: dict[str, Waveform]
    channels: dict[int, GateInfo]

    @property
    def radius(self) -> float:
        """Equivalent radius of the transmitter loop (same area)."""
        return float(np.sqrt(self.area / np.pi))


def _to_float(value: str) -> float:
    return float(value.strip())


def parse_gex(path) -> SkyTEMConfig:
    """Parse the subset of a SkyTEM ``.gex`` file used by this package."""
    path = str(path)
    general: dict[str, object] = {}
    channel_raw: dict[int, dict[str, object]] = {}
    loop_points, waveform_lm, waveform_hm, gate_rows = [], [], [], []

    section = None
    channel_id = None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("[General]"):
                section = "general"
                continue
            if line.startswith("[Channel"):
                match = re.search(r"\d+", line)
                channel_id = int(match.group()) if match else None
                section = "channel"
                if channel_id is not None:
                    channel_raw.setdefault(channel_id, {})
                continue
            if "=" not in line:
                continue
            key, value = [part.strip() for part in line.split("=", 1)]
            if section == "general":
                if key.startswith("TxLoopPoint"):
                    loop_points.append([_to_float(v) for v in value.split()])
                elif key.startswith("WaveformLMPoint"):
                    waveform_lm.append([_to_float(v) for v in value.split()])
                elif key.startswith("WaveformHMPoint"):
                    waveform_hm.append([_to_float(v) for v in value.split()])
                elif key.startswith("GateTime"):
                    gate_rows.append([_to_float(v) for v in value.split()])
                else:
                    nums = value.split()
                    try:
                        parsed = np.asarray(nums, dtype=float)
                        general[key] = parsed if parsed.size > 1 else float(parsed[0])
                    except (ValueError, TypeError):
                        general[key] = value
            elif section == "channel" and channel_id is not None:
                nums = value.split()
                try:
                    parsed = np.asarray(nums, dtype=float)
                    channel_raw[channel_id][key] = parsed if parsed.size > 1 else float(parsed[0])
                except (ValueError, TypeError):
                    channel_raw[channel_id][key] = value

    waveforms = {}
    if waveform_lm:
        arr = np.asarray(waveform_lm, dtype=float)
        waveforms["LM"] = Waveform(arr[:, 0], arr[:, 1], "LM")
    if waveform_hm:
        arr = np.asarray(waveform_hm, dtype=float)
        waveforms["HM"] = Waveform(arr[:, 0], arr[:, 1], "HM")

    gates = np.asarray(gate_rows, dtype=float)
    if gates.size == 0:
        raise ValueError(f"no GateTime entries found in {path}")
    channels = {}
    for number, info in channel_raw.items():
        moment = str(info.get("TransmitterMoment", "LM")).upper()
        turns = float(info.get("NumberOfTurns" + moment, general.get("NumberOfTurns" + moment, 1.0)))
        channels[number] = GateInfo(
            number=number,
            shift=float(info.get("GateTimeShift", 0.0)),
            delay=float(info.get("MeaTimeDelay", 0.0)),
            first_gate=int(info["RemoveInitialGates"]),
            last_gate=int(info["NoGates"]),
            moment=moment,
            current=float(info.get("TxApproximateCurrent", 1.0)),
            turns=turns,
        )

    return SkyTEMConfig(
        path=path,
        area=float(general["TxLoopArea"]),
        turns_lm=float(general.get("NumberOfTurnsLM", 1.0)),
        turns_hm=float(general.get("NumberOfTurnsHM", 1.0)),
        loop_points=np.asarray(loop_points, dtype=float),
        rx_offset=np.asarray(general["RxCoilPosition1"], dtype=float),
        gate_centers=gates[:, 0],
        gate_start=gates[:, 1],
        gate_end=gates[:, 2],
        waveforms=waveforms,
        channels=channels,
    )


def read_xyz(path):
    """Read a SkyTEM ``.xyz`` file and turn ``9999`` into ``NaN``."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pandas is required to read SkyTEM .xyz files") from exc
    frame = pd.read_csv(path)
    frame = frame.replace(9999.0, np.nan)
    return frame


def select_station(frame, line_no: int, record: int):
    """Return the single row of ``RECORD`` on flight line ``line_no``."""
    rows = frame[(frame["LINE_NO"] == line_no) & (frame["RECORD"] == record)]
    if rows.empty:
        raise KeyError(f"station line={line_no}, record={record} not found")
    return rows.iloc[0]


def station_measurements(config: SkyTEMConfig, row) -> dict:
    """Extract LM/HM gate data and relative errors from one station row.

    Returns a dict with one entry per moment; each entry contains ``times``,
    ``data`` (normalised by current and area), ``relative_error``, a
    ``valid`` mask, and the station geometry (UTM coordinates and altitude).
    """
    lm_info = config.channels[1]
    hm_info = config.channels[2]
    n_lm, n_hm = lm_info.n_gates, hm_info.n_gates
    n_cols = len(row)
    if n_cols < 9 + 2 * n_lm + 2 * n_hm:
        raise ValueError(
            f"station row has {n_cols} columns, expected at least "
            f"{9 + 2 * n_lm + 2 * n_hm} for {n_lm} LM + {n_hm} HM gates"
        )

    def block(start, count):
        return np.asarray(row.iloc[start:start + count], dtype=float)

    lm_data = block(9, n_lm)
    lm_rel = block(9 + n_lm, n_lm)
    hm_data = block(9 + 2 * n_lm, n_hm)
    hm_rel = block(9 + 2 * n_lm + n_hm, n_hm)

    def clean(times, data, rel):
        valid = np.isfinite(times) & np.isfinite(data) & np.isfinite(rel)
        valid &= (data > 0) & (rel > 0)
        return times[valid], data[valid], rel[valid], valid

    lm_times = lm_info.times(config.gate_centers)
    hm_times = hm_info.times(config.gate_centers)
    lm_t, lm_d, lm_r, lm_valid = clean(lm_times, lm_data, lm_rel)
    hm_t, hm_d, hm_r, hm_valid = clean(hm_times, hm_data, hm_rel)

    return {
        "LM": {
            "times": lm_t,
            "data": lm_d,
            "relative_error": lm_r,
            "valid": lm_valid,
            "time_all": lm_times,
            "data_all": lm_data,
            "error_all": lm_rel,
        },
        "HM": {
            "times": hm_t,
            "data": hm_d,
            "relative_error": hm_r,
            "valid": hm_valid,
            "time_all": hm_times,
            "data_all": hm_data,
            "error_all": hm_rel,
        },
        "UTMX": float(row["UTMX"]),
        "UTMY": float(row["UTMY"]),
        "altitude": float(row["INVALT"]),
        "line_no": int(row["LINE_NO"]) if np.isfinite(row["LINE_NO"]) else -1,
        "record": int(row["RECORD"]) if np.isfinite(row["RECORD"]) else -1,
    }


def make_channels(
    config: SkyTEMConfig,
    measurements: dict,
    *,
    data_sign: float = 1.0,
):
    """Build operator channels and matching data for one station.

    The gate data are multiplied by the loop area, so the returned
    ``data`` are in T/s for a unit-peak (1 A) waveform.  ``data_sign``
    flips the observed decay if a dataset uses the opposite polarity to
    the reference spectrum.

    Returns
    -------
    channels : list[Channel]
    data : list[ndarray]
    relative_error : list[ndarray]
    """
    channels, data, rel = [], [], []
    for moment in ("LM", "HM"):
        info = config.channels[1 if moment == "LM" else 2]
        measurement = measurements[moment]
        if measurement["times"].size < 2:
            continue
        waveform = config.waveforms[moment]
        channels.append(Channel(moment, measurement["times"], waveform))
        data.append(data_sign * measurement["data"] * config.area)
        rel.append(measurement["relative_error"])
    if not channels:
        raise ValueError("station has no usable gates")
    return channels, data, rel
