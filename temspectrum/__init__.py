# -*- coding: utf-8 -*-
"""Minimal, dependency-light extraction of TEM spectra from any waveform."""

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
from . import fit, skytem

__version__ = "0.1.0"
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
    "fit",
    "skytem",
]
