# -*- coding: utf-8 -*-
"""Tests for uncertainty, sampling, standard output and octreeEM export."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import temspectrum as ts


def make_synthetic():
    channels = [
        ts.Channel("LM", np.logspace(-5, -3, 15), ts.triangle(-1.5e-3, -1.0e-3, -1e-10, 1.0)),
        ts.Channel("HM", np.logspace(-4, -2, 18), ts.trapezoid([-4e-3, -2e-3], [-0.3e-3, -1e-10], 1.0)),
    ]
    operator = ts.build_operator(channels)
    truth = ts.LoopModel(
        resistivity=[1e20, 120.0, 8.0, 60.0],
        depth=[0.0, 60.0, 160.0],
        height=35.0,
        radius=12.0,
    )
    B = ts.loop_spectrum(operator.frequencies, truth)
    y = operator.synthesize("real", B.real)
    reference = ts.halfspace_spectrum(operator.frequencies, 30.0, height=35.0, radius=12.0)
    return operator, B, y, reference


class TestUncertainty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.operator, cls.B, cls.y, cls.reference = make_synthetic()

    def test_std_finite_and_positive(self):
        rng = np.random.default_rng(1)
        rel = [np.full(c.n_gates, 0.02) for c in self.operator.channels]
        data = [y * (1 + rng.normal(0, 0.02, size=y.size)) for y in self.y]
        result = ts.extract_spectrum(
            self.operator, data, self.reference, relative_error=rel,
            obj_weights=[1, 1], lambda_factor=1e2, max_iter=50, verbose=False,
        )
        for branch in result.branches.values():
            self.assertEqual(branch.std.shape, branch.spectrum.shape)
            self.assertTrue(np.all(np.isfinite(branch.std)))
            self.assertTrue(np.all(branch.std >= 0))
            self.assertTrue(np.all(branch.std > 0))

    def test_std_scales_with_noise(self):
        band = (self.operator.frequencies > 50) & (self.operator.frequencies < 5000)
        medians = []
        for scale in (0.01, 0.02):
            rng = np.random.default_rng(2)
            rel = [np.full(c.n_gates, scale) for c in self.operator.channels]
            data = [y * (1 + rng.normal(0, scale, size=y.size)) for y in self.y]
            result = ts.extract_spectrum(
                self.operator, data, self.reference, relative_error=rel,
                obj_weights=[1, 1], lambda_factor=1e2, max_iter=50, verbose=False,
            )
            medians.append(np.median(result.branches["real"].std[band]))
        ratio = medians[1] / medians[0]
        self.assertGreater(ratio, 1.3)
        self.assertLess(ratio, 3.2)

    def test_nan_gates_are_ignored(self):
        data = [np.array(y, copy=True) for y in self.y]
        data[0][3] = np.nan
        rel = [np.full(c.n_gates, 0.02) for c in self.operator.channels]
        result = ts.extract_spectrum(
            self.operator, data, self.reference, relative_error=rel,
            obj_weights=[1, 1], lambda_factor=1e2, max_iter=50, verbose=False,
        )
        branch = result.branches["real"]
        self.assertEqual(int(branch.valid[0].sum()), self.operator.channels[0].n_gates - 1)
        self.assertFalse(branch.valid[0][3])
        self.assertFalse(np.isfinite(branch.predicted[0][3]))
        self.assertTrue(np.all(np.isfinite(branch.spectrum)))


class TestSampling(unittest.TestCase):
    def test_smooth_function(self):
        f = np.logspace(0, 4, 60)
        real = f ** 2
        imag = 3.0 * f ** 2
        fake = types.SimpleNamespace(
            frequency=f,
            real=real,
            imag=imag,
            std_real=0.1 * real,
            std_imag=0.1 * imag,
            reference=(1 + 1j) * f ** 2,
        )
        target = np.array([10.0, 100.0, 1000.0])
        sampled = ts.resample_spectrum(fake, target)
        truth = target ** 2
        self.assertLess(np.max(np.abs(sampled.real - truth) / truth), 1e-3)
        self.assertLess(np.max(np.abs(sampled.imag - 3 * truth) / (3 * truth)), 1e-3)
        self.assertTrue(np.allclose(sampled.std_real, 0.1 * truth, rtol=1e-3))


class TestStandardFormat(unittest.TestCase):
    def _dataset(self):
        freq = np.array([100.0, 400.0])
        spec = ts.SampledSpectrum(
            frequency=freq,
            real=np.array([-1e-11, -2e-11]),
            imag=np.array([-3e-11, -4e-11]),
            std_real=np.array([1e-12, 2e-12]),
            std_imag=np.array([3e-12, 4e-12]),
            reference=np.array([-1e-11 - 3e-11j, -2e-11 - 4e-11j]),
        )
        stations = [
            ts.StationSpectrum(
                line_no=100101, record=1, utmx=73000.0, utmy=4082000.0,
                timestamp=42873.1, elevation=3.8, alt=36.0, invalt=33.0,
                invaltstd=0.02, spectrum=spec,
            ),
            ts.StationSpectrum(
                line_no=100101, record=2, utmx=73020.0, utmy=4082010.0,
                timestamp=42873.2, elevation=3.7, alt=37.0, invalt=34.0,
                invaltstd=0.03, spectrum=spec,
            ),
        ]
        return ts.StandardDataset(
            frequencies=freq,
            stations=stations,
            reference=np.array([-1e-11 - 3e-11j, -2e-11 - 4e-11j]),
            reference_model={"resistivity_ohm_m": [1e20, 100.0], "depth_m": [0.0]},
            settings={"lambda_factor": 100.0},
            dataset="unit-test",
        )

    def test_roundtrip(self):
        dataset = self._dataset()
        with tempfile.TemporaryDirectory() as tmp:
            info, data, qc = ts.write_standard(
                dataset,
                Path(tmp) / "info.json",
                Path(tmp) / "data.csv",
                qc_path=Path(tmp) / "qc.csv",
            )
            header = data.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("SPEC_DAT_RE_01,SPEC_STD_RE_01", header)
            self.assertIn("SPEC_DAT_IM_02,SPEC_STD_IM_02", header)
            again = ts.read_standard(info, data)
            self.assertEqual(len(again.stations), 2)
            self.assertTrue(np.allclose(again.frequencies, dataset.frequencies))
            self.assertTrue(np.allclose(again.reference, dataset.reference))
            self.assertTrue(np.allclose(again.stations[0].spectrum.std_imag, [3e-12, 4e-12]))
            self.assertTrue(qc.exists())


class TestOctreeEMExport(unittest.TestCase):
    def test_obs_and_case(self):
        freq = np.array([100.0, 400.0])
        spec = ts.SampledSpectrum(
            frequency=freq,
            real=np.array([-1e-11, -2e-11]),
            imag=np.array([-3e-11, -4e-11]),
            std_real=np.array([1e-12, 2e-12]),
            std_imag=np.array([3e-12, 4e-12]),
        )
        stations = [
            ts.StationSpectrum(
                line_no=100101, record=1, utmx=73000.0, utmy=4082000.0,
                timestamp=42873.1, elevation=3.8, alt=36.0, invalt=33.0,
                invaltstd=0.02, spectrum=spec,
            )
        ]
        dataset = ts.StandardDataset(frequencies=freq, stations=stations)
        with tempfile.TemporaryDirectory() as tmp:
            export = ts.export_octreeem(
                dataset, tmp, frequencies=freq, conjugate=True,
                loop_area=337.04, rx_offset=(-13.25, 0.0, -2.0),
            )
            lines = export.obs_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("sourceType=aem-moving", lines[0])
            self.assertTrue(lines[1].startswith("srcKey srcX"))
            rows = [line.split() for line in lines[2:]]
            self.assertEqual(len(rows), 2)  # 1 station x 2 freqs
            case = json.loads(export.case_path.read_text(encoding="utf-8"))
            source = case["inversion"]["survey"]["sources"][0]
            receiver = case["inversion"]["survey"]["receivers"][0]
            self.assertAlmostEqual(source["moment"], 337.04)
            self.assertEqual(source["offset"][0], 13.25)
            self.assertEqual(len(receiver["positions"]), 1)
            rec_key = receiver["keys"][0]
            for row in rows:
                self.assertEqual(row[0], "AEM")
                self.assertAlmostEqual(float(row[7]), 1.0, places=5)
                self.assertEqual(row[9], rec_key)
                self.assertAlmostEqual(float(row[1]) - float(row[10]), 13.25, places=5)
                self.assertAlmostEqual(float(row[3]) - float(row[12]), -2.0, places=5)
            # H = B/mu0, im conjugated
            mu0 = 4e-7 * np.pi
            h = (-1e-11 - 3e-11j) / mu0
            self.assertAlmostEqual(float(rows[0][16]), h.real, places=12)
            self.assertAlmostEqual(float(rows[0][17]), -h.imag, places=12)


class TestTileAndTerrain(unittest.TestCase):
    def _dataset(self):
        freq = np.array([100.0, 400.0, 1600.0])
        spec = ts.SampledSpectrum(
            frequency=freq,
            real=np.array([-1e-11, -2e-11, -3e-11]),
            imag=np.array([-3e-11, -4e-11, -5e-11]),
            std_real=np.array([1e-12, 2e-12, 3e-12]),
            std_imag=np.array([3e-12, 4e-12, 5e-12]),
        )
        stations = []
        for i, (x, y, z) in enumerate(
            [(74000.0, 4069500.0, 10.0), (75000.0, 4070000.0, 30.0),
             (76000.0, 4071000.0, 20.0), (80000.0, 4071000.0, 5.0)]
        ):
            stations.append(
                ts.StationSpectrum(
                    line_no=206301, record=i + 1, utmx=x, utmy=y,
                    timestamp=42873.1 + i, elevation=z, alt=40.0,
                    invalt=40.0 - z, invaltstd=0.02, spectrum=spec,
                )
            )
        return ts.StandardDataset(frequencies=freq, stations=stations)

    def test_clip_and_terrain(self):
        dataset = self._dataset()
        bbox = (73900.0, 76100.0, 4069400.0, 4071100.0)
        kept, stats = ts.clip_standard(
            dataset, bbox, max_rms=None, max_rel_sigma=None,
            rel_frequencies=(100.0, 400.0, 1600.0),
        )
        self.assertEqual(stats["n_in_bbox"], 3)
        self.assertEqual(stats["n_kept"], 3)
        grid = ts.terrain_grid(kept.stations, spacing=100.0, margin=100.0,
                               origin=(73900.0, 4069400.0))
        self.assertGreaterEqual(grid.nx, 3)
        self.assertGreaterEqual(grid.ny, 3)
        self.assertAlmostEqual(grid.height(74000.0 - 73900.0, 4069500.0 - 4069400.0),
                               -10.0, delta=2.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = ts.write_terrain_grid(Path(tmp) / "terrain.xyz", grid)
            text = path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(text[0].startswith("# vfem-terrain"))
            self.assertEqual(len(text), 2 + grid.ny)

    def test_terrain_case(self):
        dataset = self._dataset()
        bbox = (73900.0, 76100.0, 4069400.0, 4071100.0)
        kept, _ = ts.clip_standard(dataset, bbox, max_rms=None,
                                  max_rel_sigma=None,
                                  rel_frequencies=(100.0, 400.0, 1600.0))
        grid = ts.terrain_grid(kept.stations, spacing=100.0, margin=100.0,
                               origin=(73900.0, 4069400.0))
        with tempfile.TemporaryDirectory() as tmp:
            terrain = ts.write_terrain_grid(Path(tmp) / "terrain.xyz", grid)
            export = ts.export_octreeem(
                kept, Path(tmp), frequencies=(100.0, 400.0, 1600.0),
                bbox=bbox, origin=(73900.0, 4069400.0),
                terrain_file=terrain, depth_m=300.0, margin_m=200.0,
            )
            case = json.loads(export.case_path.read_text(encoding="utf-8"))
            for seg in ("forward", "inversion"):
                ents = case[seg]["model"]["recipe"]["geometry"]["entities"]
                self.assertEqual(ents[0]["kind"], "base")
                self.assertEqual(ents[1]["kind"], "terrain")
                self.assertTrue(Path(ents[1]["file"]).exists())
            inv = [e for e in case["inversion"]["model"]["recipe"]["geometry"]["entities"]
                   if e["name"] == "inv_region"][0]
            self.assertAlmostEqual(inv["lo"][2], -10.0, delta=1e-6)
            self.assertGreater(inv["hi"][2], 0.0)
            self.assertEqual(case["inversion"]["data"]["dataWeights"]["noisePct"], 0.03)

    def test_terrain_following_layer(self):
        dataset = self._dataset()
        bbox = (73900.0, 76100.0, 4069400.0, 4071100.0)
        kept, _ = ts.clip_standard(dataset, bbox, max_rms=None,
                                  max_rel_sigma=None,
                                  rel_frequencies=(100.0, 400.0, 1600.0))
        grid = ts.terrain_grid(kept.stations, spacing=100.0, margin=100.0,
                               origin=(73900.0, 4069400.0))
        with tempfile.TemporaryDirectory() as tmp:
            terrain = ts.write_terrain_grid(Path(tmp) / "terrain.xyz", grid)
            export = ts.export_octreeem(
                kept, Path(tmp), frequencies=(100.0, 400.0, 1600.0),
                bbox=bbox, origin=(73900.0, 4069400.0),
                terrain_file=terrain, terrain_following=True,
                depth_m=300.0, margin_m=200.0,
                inv_boundary_depth=5, inv_inside_depth=5,
            )
            case = json.loads(export.case_path.read_text(encoding="utf-8"))
            ents = case["inversion"]["model"]["recipe"]["geometry"]["entities"]
            layer = [e for e in ents if e["name"] == "inv_region"][0]
            self.assertEqual(layer["kind"], "terrainLayer")
            self.assertAlmostEqual(layer["thickness"], 300.0)
            domain = [d for d in case["inversion"]["model"]["recipe"]["mesh"]["domain"]
                      if d["name"] == "inv_region"][0]
            self.assertEqual(domain["boundaryDepth"], 5)
            self.assertEqual(domain["insideDepth"], 5)


if __name__ == "__main__":
    unittest.main()
