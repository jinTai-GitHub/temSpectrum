# -*- coding: utf-8 -*-
"""Core numerical tests (run with ``python -m unittest discover -s tests``)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import temspectrum as ts

DATA_DIR = Path(
    os.environ.get(
        "SKYTEM_DATA_DIR",
        r"D:\Documents\PhDMine\codes\segns-2024-tutorial\data",
    )
)


def make_operator():
    channels = [
        ts.Channel("LM", np.logspace(-5, -3, 21), ts.triangle(-1.5e-3, -1.0e-3, -1e-10, 1.0)),
        ts.Channel("HM", np.logspace(-4, -2, 25), ts.trapezoid([-4e-3, -2e-3], [-0.3e-3, -1e-10], 1.0)),
    ]
    return ts.build_operator(channels)


class TestDLF(unittest.TestCase):
    def test_bundled_filter(self):
        dlf = ts.load_dlf()
        self.assertEqual(dlf.length, 81)
        self.assertAlmostEqual(dlf.base[1] / dlf.base[0], dlf.factor, places=10)

    def test_lagged_grid_shapes(self):
        dlf = ts.load_dlf()
        steps = np.logspace(-6, -2, 30)
        freqs, steps_ext = ts.lagged_frequency_grid(dlf, steps)
        self.assertEqual(len(freqs), len(steps_ext) + dlf.length - 1)
        self.assertTrue(np.all(np.diff(freqs) > 0))
        self.assertTrue(np.allclose(np.diff(np.log(steps_ext)), dlf.log_step, atol=1e-10))

    def test_difference_matrix_shapes(self):
        self.assertEqual(ts.difference_matrix(10, 1).shape, (9, 10))
        self.assertEqual(ts.difference_matrix(10, 2).shape, (8, 10))


class TestOperator(unittest.TestCase):
    def test_shapes(self):
        op = make_operator()
        self.assertEqual(op.n_frequencies, len(op.frequencies))
        self.assertEqual(op.matrix("LM", "real").shape, (21, op.n_frequencies))
        self.assertEqual(op.matrix("HM", "imag").shape, (25, op.n_frequencies))
        self.assertEqual(op.step_matrix("real").shape, (op.n_steps, op.n_frequencies))
        self.assertTrue(np.all(np.diff(op.frequencies) > 0))
        self.assertTrue(np.all(np.diff(op.step_times) > 0))

    def test_real_imag_identity(self):
        """The cosine and sine representations must give the same response."""
        op = make_operator()
        B = ts.halfspace_spectrum(op.frequencies, 30.0, height=35.0, radius=12.0)
        y_real = op.synthesize("real", B.real)
        y_imag = op.synthesize("imag", B.imag)
        for yr, yi in zip(y_real, y_imag):
            rel = np.max(np.abs(yr - yi) / np.abs(yr))
            self.assertLess(rel, 1e-4)

    def test_spectrum_roundtrip(self):
        """With the true spectrum as reference, the inversion recovers it."""
        op = make_operator()
        truth = ts.LoopModel(
            resistivity=[1e20, 120.0, 8.0, 60.0],
            depth=[0.0, 60.0, 160.0],
            height=35.0,
            radius=12.0,
        )
        B = ts.loop_spectrum(op.frequencies, truth)
        y = op.synthesize("real", B.real)
        rel = [np.full(c.n_gates, 1e-3) for c in op.channels]
        result = ts.extract_spectrum(
            op,
            y,
            B,
            relative_error=rel,
            obj_weights=[1, 1],
            lambda_factor=1e2,
            max_iter=50,
            rms_tol=1e-3,
            verbose=False,
        )
        for branch in result.branches.values():
            self.assertLess(max(branch.relative_misfit), 5e-3)
        well = (op.frequencies > 2) & (op.frequencies < 2e4)
        error = np.abs(result.complex - B)[well] / np.abs(B[well])
        self.assertLess(np.median(error), 1e-2)


@unittest.skipUnless((DATA_DIR / "MCWD3_dat.xyz").exists(), "SkyTEM tutorial data not available")
class TestSkyTEM(unittest.TestCase):
    def test_parse_and_station(self):
        cfg = ts.skytem.parse_gex(
            DATA_DIR / "20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex"
        )
        self.assertAlmostEqual(cfg.area, 337.04, places=4)
        self.assertEqual(cfg.channels[1].n_gates, 21)
        self.assertEqual(cfg.channels[2].n_gates, 28)
        frame = ts.skytem.read_xyz(DATA_DIR / "MCWD3_dat.xyz")
        row = ts.skytem.select_station(frame, 206301, 5590)
        measurements = ts.skytem.station_measurements(cfg, row)
        self.assertEqual(measurements["LM"]["times"].size, 20)  # one NaN gate removed
        self.assertEqual(measurements["HM"]["times"].size, 27)
        channels, data, rel = ts.skytem.make_channels(cfg, measurements)
        self.assertTrue(all(np.all(d > 0) for d in data))
        self.assertTrue(all(np.all(r > 0) for r in rel))
        op = ts.build_operator(channels)
        self.assertEqual(op.matrices["real"][0].shape, (20, op.n_frequencies))


if __name__ == "__main__":
    unittest.main()
