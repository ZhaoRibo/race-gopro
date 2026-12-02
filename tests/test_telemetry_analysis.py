"""圈时、GPS 平移和重算发布回归。可运行 python -m tests.test_telemetry_analysis。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rapp import analysis, demo, imu, laps, serve


class AnalysisTests(unittest.TestCase):
    def test_timing(self):
        tel = demo.make().telemetry
        ls = laps.compute_lapset(tel, verbose=False)
        gate = ls.gate
        edges = laps._crossings(tel, gate.x, gate.y, gate.direction)
        for lap, start, end in zip(ls.laps, edges[:-1], edges[1:]):
            self.assertEqual((start, end), (lap.t_start, lap.t_end))
            self.assertAlmostEqual(lap.duration, lap.time[-1])
            self.assertAlmostEqual(lap.duration, sum(lap.sectors))
            np.testing.assert_allclose(np.cumsum(lap.sectors)[:-1],
                                       np.interp(ls.sector_bounds, lap.grid, lap.time))
        t = np.array([0., 1., 4.])
        self.assertAlmostEqual(laps._positive_time_pct(t, np.array([-1., 1., 1.]), 0, 4), 87.5)

    def test_weak_direction(self):
        t = np.arange(0, 10, 0.01)
        gravity = np.tile([0., 0., imu.G0], (len(t), 1))
        acc = gravity.copy()
        acc[:, 0] = 4
        zeros = np.zeros_like(t)
        lon, lat = imu.velocity_frame_g(acc, t, gravity, t, zeros, zeros)
        np.testing.assert_allclose([lon, lat], 0, atol=1e-9)

    def test_sustained_braking(self):
        # IMU 模长存在偏差时，持续刹车的积分应仍与速度变化一致。
        t = np.arange(0, 12, 0.01)
        ref = np.full_like(t, -0.25)
        gravity = np.tile([0., 0., imu.G0], (len(t), 1))
        acc = gravity.copy()
        acc[:, 0] = 1.4 * 0.25 * imu.G0
        lon, _ = imu.velocity_frame_g(acc, t, gravity, t, ref, np.zeros_like(t))
        np.testing.assert_allclose(lon, ref, atol=1e-6)

    def test_translation_and_local_deviation(self):
        angle = np.linspace(0, 2 * np.pi, 240)
        curve = np.column_stack((30*np.cos(angle), 20*np.sin(angle)))
        tracks = [curve.copy() for _ in range(5)]
        tracks[-1] += [4, -3]
        tracks[0][30:50, 0] += 3
        obj = SimpleNamespace(laps=[SimpleNamespace(gx=a[:, 0], gy=a[:, 1], valid=True, index=i)
                                    for i, a in enumerate(tracks)])
        shifts = analysis.lap_translations(obj)
        self.assertEqual(set(shifts), {4})
        np.testing.assert_allclose(shifts[4], [4, -3], atol=1e-8)
        np.testing.assert_allclose(tracks[0][30:50, 0] - curve[30:50, 0], 3)

    def test_failed_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "stage"
            stage.mkdir()
            for name in ("a", "b"):
                (root / name).write_text("旧")
                (stage / name).write_text("新")
            replace = Path.replace
            published = []
            def fail_second(source, target):
                if source.parent == stage:
                    if published:
                        raise OSError("模拟发布失败")
                    published.append(target)
                return replace(source, target)
            with patch.object(Path, "replace", fail_second), self.assertRaises(OSError):
                serve._publish_files(stage, root)
            for name in ("a", "b"):
                self.assertEqual((root / name).read_text(), "旧")


if __name__ == "__main__":
    unittest.main()
