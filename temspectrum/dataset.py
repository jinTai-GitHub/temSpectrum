# -*- coding: utf-8 -*-
"""Survey-level processing: read SkyTEM stations and extract every sounding.

The expensive parts are shared across stations:

* one **full-gate** forward operator (all LM/HM gates) is built once;
* one **reference spectrum** (from a regional layered model) is used for
  the whole survey;
* stations with missing gates are handled by NaN masks in
  :func:`temspectrum.extract.extract_spectrum`.

Per-sounding work is then only the small Gauss-Newton solve plus the
optional resampling, which makes a 10k-station survey feasible on a
laptop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .extract import extract_spectrum
from .fit import fit_layered_model
from .forward import Channel, ForwardOperator, build_operator
from .reference import LoopModel, loop_spectrum
from .sampling import SampledSpectrum, resample_spectrum
from .skytem import (
    SkyTEMConfig,
    make_channels,
    parse_gex,
    read_xyz,
    select_station,
    station_measurements,
)
from .standard import StationSpectrum, StandardDataset, reference_model_dict

__all__ = [
    "SkyTEMSurvey",
    "load_skytem_survey",
    "build_full_operator",
    "fit_station_reference",
    "reference_from_model",
    "extract_station",
    "extract_survey",
]


def _version() -> str:
    from . import __version__

    return __version__


@dataclass
class SkyTEMSurvey:
    """A parsed SkyTEM survey (configuration + station table)."""

    config: SkyTEMConfig
    frame: object
    gex_path: str
    xyz_path: str
    gate_times: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.gate_times = {
            moment: self.config.channels[1 if moment == "LM" else 2].times(
                self.config.gate_centers
            )
            for moment in ("LM", "HM")
        }

    @property
    def n_stations(self) -> int:
        return len(self.frame)

    def __repr__(self) -> str:  # keep survey prints short
        return (
            f"SkyTEMSurvey(n_stations={self.n_stations}, "
            f"area={self.config.area:g} m^2, radius={self.config.radius:.2f} m)"
        )

    def row(self, index: int):
        return self.frame.iloc[int(index)]

    def station_row(self, line_no: int, record: int):
        return select_station(self.frame, line_no, record)


def load_skytem_survey(gex_path, xyz_path) -> SkyTEMSurvey:
    """Parse the GEX configuration and the XYZ station table."""
    config = parse_gex(gex_path)
    frame = read_xyz(xyz_path)
    return SkyTEMSurvey(config=config, frame=frame, gex_path=str(gex_path), xyz_path=str(xyz_path))


def build_full_operator(survey: SkyTEMSurvey) -> ForwardOperator:
    """One operator with every LM/HM gate (NaN stations are masked later)."""
    config = survey.config
    channels = [
        Channel("LM", survey.gate_times["LM"], config.waveforms["LM"]),
        Channel("HM", survey.gate_times["HM"], config.waveforms["HM"]),
    ]
    return build_operator(channels)


def fit_station_reference(
    survey: SkyTEMSurvey,
    line_no: int,
    record: int,
    *,
    n_layers: int = 3,
    **fit_kwargs,
):
    """Fit a layered reference model to one representative station."""
    row = survey.station_row(line_no, record)
    measurements = station_measurements(survey.config, row)
    channels, data, rel = make_channels(survey.config, measurements)
    operator = build_operator(channels)
    fit = fit_layered_model(
        operator,
        data,
        rel,
        n_layers=n_layers,
        height=measurements["altitude"],
        radius=survey.config.radius,
        rx_offset=(
            survey.config.rx_offset[0],
            survey.config.rx_offset[1],
            -survey.config.rx_offset[2],
        ),
        **fit_kwargs,
    )
    return fit


def reference_from_model(
    operator: ForwardOperator,
    model: LoopModel,
    *,
    height: float | None = None,
) -> np.ndarray:
    """Reference spectrum on ``operator.frequencies`` for a layered model.

    If ``height`` is given it overrides ``model.height`` (useful for using
    a regional model at the survey median altitude).
    """
    if height is None:
        return loop_spectrum(operator.frequencies, model)
    shifted = LoopModel(
        resistivity=model.resistivity,
        depth=model.depth,
        height=float(height),
        radius=model.radius,
        n_turns=model.n_turns,
        rx_offset=model.rx_offset,
    )
    return loop_spectrum(operator.frequencies, shifted)


def _station_arrays(survey: SkyTEMSurvey, row):
    """Full-gate data/error arrays (NaN where the gate is missing)."""
    m = station_measurements(survey.config, row)
    area = survey.config.area
    data = [
        np.asarray(m["LM"]["data_all"], dtype=float) * area,
        np.asarray(m["HM"]["data_all"], dtype=float) * area,
    ]
    rel = [
        np.asarray(m["LM"]["error_all"], dtype=float),
        np.asarray(m["HM"]["error_all"], dtype=float),
    ]
    return m, data, rel


def extract_station(
    operator: ForwardOperator,
    survey: SkyTEMSurvey,
    row,
    reference: np.ndarray,
    frequencies,
    *,
    lambda_factor: float = 1e2,
    max_iter: int = 100,
    rms_tol: float = 1.0,
    obj_weights=(1, 1),
    mgda_norm: str = "unit",
) -> StationSpectrum:
    """Extract and resample one station (NaN gates are ignored)."""
    measurements, data, rel = _station_arrays(survey, row)
    n_lm = int(np.count_nonzero(np.isfinite(data[0])))
    n_hm = int(np.count_nonzero(np.isfinite(data[1])))
    base = dict(
        line_no=int(row["LINE_NO"]),
        record=int(row["RECORD"]),
        utmx=float(row["UTMX"]),
        utmy=float(row["UTMY"]),
        timestamp=float(row["TIMESTAMP"]),
        elevation=float(row["ELEVATION"]),
        alt=float(row["ALT"]),
        invalt=float(row["INVALT"]),
        invaltstd=float(row["INVALTSTD"]),
        n_lm=n_lm,
        n_hm=n_hm,
    )
    if n_lm < 2 and n_hm < 2:
        return StationSpectrum(
            **base,
            spectrum=SampledSpectrum(
                frequency=np.asarray(frequencies, dtype=float),
                real=None,
                imag=None,
                std_real=None,
                std_imag=None,
            ),
            flag=1,
            note="fewer than two valid gates",
        )

    try:
        result = extract_spectrum(
            operator,
            data,
            reference,
            relative_error=rel,
            obj_weights=obj_weights,
            lambda_factor=lambda_factor,
            max_iter=max_iter,
            rms_tol=rms_tol,
            mgda_norm=mgda_norm,
            verbose=False,
        )
        sampled = resample_spectrum(result, frequencies)
        rms_real = float(np.nanmean(result.branches["real"].relative_misfit))
        rms_imag = float(np.nanmean(result.branches["imag"].relative_misfit))
        return StationSpectrum(
            **base,
            spectrum=sampled,
            flag=0,
            rms_real=rms_real,
            rms_imag=rms_imag,
            note="",
        )
    except Exception as exc:  # keep the survey running; record the reason
        return StationSpectrum(
            **base,
            spectrum=SampledSpectrum(
                frequency=np.asarray(frequencies, dtype=float),
                real=None,
                imag=None,
                std_real=None,
                std_imag=None,
            ),
            flag=2,
            note=f"{type(exc).__name__}: {exc}",
        )


def extract_survey(
    survey: SkyTEMSurvey,
    operator: ForwardOperator,
    reference: np.ndarray,
    frequencies,
    *,
    lambda_factor: float = 1e2,
    max_iter: int = 100,
    rms_tol: float = 1.0,
    obj_weights=(1, 1),
    mgda_norm: str = "unit",
    lines=None,
    every: int = 1,
    max_stations: int | None = None,
    dataset_name: str = "",
    settings: dict | None = None,
    reference_model: LoopModel | None = None,
    reference_height: float | None = None,
    progress: bool = True,
) -> StandardDataset:
    """Extract every (selected) station and return a standard dataset."""
    frame = survey.frame
    if lines is not None:
        frame = frame[frame["LINE_NO"].isin(list(lines))]
    n_input = len(frame)
    meta_ok = (
        np.isfinite(frame["LINE_NO"])
        & np.isfinite(frame["RECORD"])
        & np.isfinite(frame["UTMX"])
        & np.isfinite(frame["UTMY"])
    )
    n_dropped_meta = int(np.count_nonzero(~meta_ok))
    if n_dropped_meta:
        frame = frame[meta_ok]
        if progress:
            print(f"  skipped {n_dropped_meta} station(s) with missing line/record/coordinates")
    if every and int(every) > 1:
        frame = frame.iloc[:: int(every)]
    if max_stations is not None:
        frame = frame.iloc[: int(max_stations)]
    if frame.empty:
        raise ValueError("no stations selected")

    stations = []
    n_total = len(frame)
    for i, (_, row) in enumerate(frame.iterrows(), start=1):
        stations.append(
            extract_station(
                operator,
                survey,
                row,
                reference,
                frequencies,
                lambda_factor=lambda_factor,
                max_iter=max_iter,
                rms_tol=rms_tol,
                obj_weights=obj_weights,
                mgda_norm=mgda_norm,
            )
        )
        if progress and (i % 200 == 0 or i == n_total):
            n_ok = sum(1 for s in stations if s.flag == 0)
            print(f"  {i}/{n_total} stations processed ({n_ok} ok)")

    ref_at_target = None
    try:
        from .sampling import resample_spectrum as _resample

        # build a tiny SpectrumResult-like wrapper for the reference
        class _Ref:
            pass

        wrapper = _Ref()
        wrapper.frequency = operator.frequencies
        wrapper.real = reference.real
        wrapper.imag = reference.imag
        wrapper.std_real = None
        wrapper.std_imag = None
        wrapper.reference = None
        ref_at_target = _resample(wrapper, frequencies).complex
    except Exception:
        ref_at_target = None

    info_settings = {
        "lambda_factor": lambda_factor,
        "max_iter": max_iter,
        "rms_tol": rms_tol,
        "obj_weights": list(obj_weights) if obj_weights is not None else None,
        "mgda_norm": mgda_norm,
        "reference_height_m": reference_height,
        "n_frequencies_full": int(operator.n_frequencies),
        "frequency_band_hz": [
            float(operator.frequencies[0]),
            float(operator.frequencies[-1]),
        ],
        "channels": [c.name for c in operator.channels],
        "n_gates": {c.name: int(c.n_gates) for c in operator.channels},
        "n_input_stations": int(n_input),
        "n_selected_stations": int(len(frame)),
        "n_skipped_missing_metadata": int(n_dropped_meta),
        "software_version": _version(),
        "notes": (
            "Spectrum is B = mu0*H per unit current (single-turn equivalent). "
            "Standard deviations are posterior (regularised) 1-sigma from the "
            "Gauss-Newton inverse Hessian, propagated to B."
        ),
    }
    if settings:
        info_settings.update(settings)

    return StandardDataset(
        frequencies=np.asarray(frequencies, dtype=float),
        stations=stations,
        reference=ref_at_target,
        reference_model=reference_model_dict(reference_model),
        settings=info_settings,
        dataset=dataset_name,
    )
