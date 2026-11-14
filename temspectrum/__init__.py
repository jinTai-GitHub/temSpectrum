# -*- coding: utf-8 -*-
"""Forward operator and spectrum extraction for arbitrary-waveform TEM data.

Core stages (compose them freely):

    temspectrum.skytem / dataset   input (SkyTEM .gex + .xyz)
    temspectrum.forward            build_operator / ForwardOperator
    temspectrum.extract            extract_spectrum (spectrum + std)
    temspectrum.sampling           resample_spectrum (optional)
    temspectrum.standard           write_standard / read_standard
    temspectrum.octreeem           export_octreeem (converter)
    temspectrum.workflow           run_skytem_workflow (one-call pipeline)
"""

__version__ = "0.2.0"

from .dlf import (
    DLF,
    convolution_matrix,
    frequency_to_impulse_matrix,
    lagged_frequency_grid,
    lagrange_interp_matrix,
    load_dlf,
    required_step_times,
)
from .extract import BranchResult, SpectrumResult, extract_spectrum
from .forward import Channel, ForwardOperator, build_operator
from .inversion import GNResult, difference_matrix, solve_smw
from .reference import LoopModel, equivalent_radius, halfspace_spectrum, loop_spectrum
from .waveform import Waveform, half_sine, step_off, trapezoid, triangle
from .fit import LayeredFitResult, fit_layered_model
from .sampling import (
    DEFAULT_AEM_FREQUENCIES,
    DEFAULT_AEM_FREQUENCIES_3,
    SampledSpectrum,
    resample_spectrum,
)
from .standard import (
    StationSpectrum,
    StandardDataset,
    read_standard,
    write_standard,
)
from .dataset import (
    SkyTEMSurvey,
    build_full_operator,
    extract_station,
    extract_survey,
    fit_station_reference,
    load_skytem_survey,
    reference_from_model,
)
from .octreeem import OctreeEMExport, export_octreeem
from .tiles import TerrainGrid, clip_standard, terrain_grid, write_terrain_grid
from .workflow import WorkflowConfig, WorkflowResult, run_skytem_workflow
from . import dataset, fit, octreeem, sampling, skytem, standard, tiles, workflow

__all__ = [
    "DLF",
    "load_dlf",
    "required_step_times",
    "lagged_frequency_grid",
    "frequency_to_impulse_matrix",
    "lagrange_interp_matrix",
    "convolution_matrix",
    "Waveform",
    "step_off",
    "trapezoid",
    "triangle",
    "half_sine",
    "Channel",
    "ForwardOperator",
    "build_operator",
    "extract_spectrum",
    "SpectrumResult",
    "BranchResult",
    "GNResult",
    "difference_matrix",
    "solve_smw",
    "LoopModel",
    "equivalent_radius",
    "loop_spectrum",
    "halfspace_spectrum",
    "LayeredFitResult",
    "fit_layered_model",
    "SampledSpectrum",
    "resample_spectrum",
    "DEFAULT_AEM_FREQUENCIES",
    "DEFAULT_AEM_FREQUENCIES_3",
    "StationSpectrum",
    "StandardDataset",
    "write_standard",
    "read_standard",
    "TerrainGrid",
    "clip_standard",
    "terrain_grid",
    "write_terrain_grid",
    "SkyTEMSurvey",
    "load_skytem_survey",
    "build_full_operator",
    "fit_station_reference",
    "reference_from_model",
    "extract_station",
    "extract_survey",
    "OctreeEMExport",
    "export_octreeem",
    "WorkflowConfig",
    "WorkflowResult",
    "run_skytem_workflow",
    "dataset",
    "fit",
    "octreeem",
    "sampling",
    "skytem",
    "standard",
    "workflow",
]
