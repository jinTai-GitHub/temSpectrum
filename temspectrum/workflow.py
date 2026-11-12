# -*- coding: utf-8 -*-
"""End-to-end workflow: input -> extraction -> sampling -> standard output
-> optional octreeEM export.

The steps are also exposed individually, so this module is only a thin
convenience wrapper:

    load_skytem_survey -> build_full_operator -> fit_station_reference
    -> reference_from_model -> extract_survey -> write_standard
    -> export_octreeem
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dataset import (
    build_full_operator,
    extract_survey,
    fit_station_reference,
    load_skytem_survey,
    reference_from_model,
)
from .octreeem import export_octreeem
from .sampling import DEFAULT_AEM_FREQUENCIES, DEFAULT_AEM_FREQUENCIES_3
from .standard import reference_model_dict, write_standard

__all__ = ["WorkflowConfig", "WorkflowResult", "run_skytem_workflow"]


@dataclass
class WorkflowConfig:
    """Settings for :func:`run_skytem_workflow`."""

    gex_path: str
    xyz_path: str
    out_dir: str
    dataset_name: str = "SkyTEM survey"

    # --- extraction ------------------------------------------------------
    frequencies: tuple[float, ...] = DEFAULT_AEM_FREQUENCIES
    lambda_factor: float = 1e2
    max_iter: int = 100
    rms_tol: float = 1.0
    obj_weights: tuple[float, ...] | None = (1, 1)
    mgda_norm: str = "unit"

    # --- reference model -------------------------------------------------
    reference_line: int = 206301
    reference_record: int = 5590
    n_layers: int = 3
    refit_reference: bool = False

    # --- station selection ----------------------------------------------
    lines: tuple[int, ...] | None = None
    every: int = 1
    max_stations: int | None = None

    # --- octreeEM export -------------------------------------------------
    export_octreeem: bool = True
    octreeem_frequencies: tuple[float, ...] | None = DEFAULT_AEM_FREQUENCIES_3
    octreeem_lines: tuple[int, ...] | None = None
    octreeem_every: int = 1
    octreeem_max_stations: int | None = None
    octreeem_conjugate: bool = True
    octreeem_sigma_background: float = 0.02
    octreeem_depth_m: float = 800.0

    # --- misc ------------------------------------------------------------
    progress: bool = True


@dataclass
class WorkflowResult:
    """Paths and counts produced by the workflow."""

    out_dir: Path
    info_path: Path | None = None
    data_path: Path | None = None
    qc_path: Path | None = None
    reference_model_path: Path | None = None
    octreeem: object | None = None
    n_stations: int = 0
    n_ok: int = 0
    n_flag1: int = 0
    n_flag2: int = 0
    summary: dict = field(default_factory=dict)


def _load_or_fit_reference(survey, config: WorkflowConfig, out_dir: Path):
    cache = out_dir / "reference_model.json"
    if cache.exists() and not config.refit_reference:
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if (
            payload.get("line") == int(config.reference_line)
            and payload.get("record") == int(config.reference_record)
        ):
            from .reference import LoopModel

            model = LoopModel(
                resistivity=payload["resistivity"],
                depth=payload["depth"],
                height=payload["height"],
                radius=payload["radius"],
                rx_offset=payload["rx_offset"],
            )
            if config.progress:
                print(f"loaded reference model from {cache}")
            return model, payload
    fit = fit_station_reference(
        survey,
        config.reference_line,
        config.reference_record,
        n_layers=config.n_layers,
        verbose=config.progress,
    )
    payload = fit.parameters_dict()
    payload.update(
        {
            "line": int(config.reference_line),
            "record": int(config.reference_record),
            "n_layers": int(config.n_layers),
            "rms": float(fit.rms),
            "relative_misfit": list(fit.relative_misfit),
        }
    )
    cache.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if config.progress:
        print(
            "fitted reference: rho = "
            + ", ".join(f"{v:.1f}" for v in fit.model.resistivity[1:])
            + " Ohm m; thickness = "
            + ", ".join(f"{v:.1f}" for v in np.diff(fit.model.depth))
            + " m"
        )
    return fit.model, payload


def run_skytem_workflow(config: WorkflowConfig) -> WorkflowResult:
    """Run input -> extraction -> standard output -> optional octreeEM."""
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    survey = load_skytem_survey(config.gex_path, config.xyz_path)
    operator = build_full_operator(survey)
    if config.progress:
        print(survey)
        print(operator)

    model, model_payload = _load_or_fit_reference(survey, config, out_dir)
    height = float(np.median(survey.frame["INVALT"]))
    reference = reference_from_model(operator, model, height=height)

    dataset = extract_survey(
        survey,
        operator,
        reference,
        config.frequencies,
        lambda_factor=config.lambda_factor,
        max_iter=config.max_iter,
        rms_tol=config.rms_tol,
        obj_weights=config.obj_weights,
        mgda_norm=config.mgda_norm,
        lines=config.lines,
        every=config.every,
        max_stations=config.max_stations,
        dataset_name=config.dataset_name,
        reference_model=model,
        reference_height=height,
        settings={"reference_model_file": str(out_dir / "reference_model.json")},
        progress=config.progress,
    )
    dataset.settings["acquisition"] = {
        "loop_area_m2": float(survey.config.area),
        "rx_offset_m": np.asarray(survey.config.rx_offset, dtype=float).tolist(),
        "n_turns_lm": float(survey.config.turns_lm),
        "n_turns_hm": float(survey.config.turns_hm),
        "gate_times_s": {k: v.tolist() for k, v in survey.gate_times.items()},
    }

    info_path, data_path, qc_path = write_standard(
        dataset,
        out_dir / "spectrum_info.json",
        out_dir / "spectrum_data.csv",
        qc_path=out_dir / "spectrum_qc.csv",
    )

    octreeem_export = None
    if config.export_octreeem:
        octreeem_export = export_octreeem(
            dataset,
            out_dir / "octreeem",
            frequencies=config.octreeem_frequencies,
            lines=config.octreeem_lines,
            every=config.octreeem_every,
            max_stations=config.octreeem_max_stations,
            conjugate=config.octreeem_conjugate,
            loop_area=survey.config.area,
            rx_offset=tuple(survey.config.rx_offset),
            sigma_background=config.octreeem_sigma_background,
            depth_m=config.octreeem_depth_m,
        )

    n_ok = sum(1 for s in dataset.stations if s.flag == 0)
    n_flag1 = sum(1 for s in dataset.stations if s.flag == 1)
    n_flag2 = sum(1 for s in dataset.stations if s.flag == 2)
    summary = {
        "dataset": config.dataset_name,
        "n_stations": len(dataset.stations),
        "n_input_stations": dataset.settings.get("n_input_stations", len(dataset.stations)),
        "n_skipped_missing_metadata": dataset.settings.get(
            "n_skipped_missing_metadata", 0
        ),
        "n_ok": n_ok,
        "n_flag1": n_flag1,
        "n_flag2": n_flag2,
        "frequencies_hz": dataset.frequencies.tolist(),
        "reference_model": reference_model_dict(model),
        "reference_height_m": height,
        "paths": {
            "info": str(info_path),
            "data": str(data_path),
            "qc": str(qc_path),
            "reference_model": str(out_dir / "reference_model.json"),
            "octreeem_obs": None if octreeem_export is None else str(octreeem_export.obs_path),
            "octreeem_case": None if octreeem_export is None else str(octreeem_export.case_path),
        },
        "settings": {
            "lambda_factor": config.lambda_factor,
            "max_iter": config.max_iter,
            "rms_tol": config.rms_tol,
            "obj_weights": list(config.obj_weights) if config.obj_weights else None,
            "mgda_norm": config.mgda_norm,
            "reference_line": config.reference_line,
            "reference_record": config.reference_record,
            "reference_model_payload": model_payload,
        },
    }
    (out_dir / "workflow_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return WorkflowResult(
        out_dir=out_dir,
        info_path=info_path,
        data_path=data_path,
        qc_path=qc_path,
        reference_model_path=out_dir / "reference_model.json",
        octreeem=octreeem_export,
        n_stations=len(dataset.stations),
        n_ok=n_ok,
        n_flag1=n_flag1,
        n_flag2=n_flag2,
        summary=summary,
    )
