"""Tests for dashboard_v2/export.py (the browser reads what it writes).

Run from the repository root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_v2", ROOT / "dashboard_v2" / "export.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class TestExportV2(unittest.TestCase):
    def test_paths_as_int16_decimetres(self):
        fut = np.array([[[1.04, -2.0], [np.nan, np.nan]]])
        gru = np.array([[[1.0, -2.06], [5000.0, 3.0]]])
        with tempfile.TemporaryDirectory() as d:
            series = export.export_paths({"fut": fut, "GRU": gru}, ["GRU"], Path(d) / "p.bin")
            raw = np.fromfile(Path(d) / "p.bin", dtype="<i2").reshape(1, 2, 2, 2)
        self.assertEqual(series, ["fut", "GRU"])
        np.testing.assert_array_equal(raw[0, 0, 0], [10, -20])
        np.testing.assert_array_equal(raw[0, 0, 1], [export.NO_VALUE, export.NO_VALUE])   # missing future stays missing
        np.testing.assert_array_equal(raw[0, 1, 1], [32000, 30])                           # far predictions are clipped

    def test_tracks_offsets_per_frame(self):
        tracks = pd.DataFrame({"trackId": [2, 1, 1], "t_s": [0.4, 0.4, 0.0], "xCenter": 0.0, "yCenter": 0.0, "heading": 0.0,
                               "length": 4.0, "width": 2.0, "class": ["car", "truck_bus", "truck_bus"], "speed_kmh": np.nan, "acc_mps2": 0.0})
        out = export.export_tracks(tracks, 5)
        self.assertEqual(out["offsets"], [0, 1, 1, 3])          # frame 0: one row, frame 1: none, frame 2: two rows
        self.assertEqual(out["id"], [1, 1, 2])
        self.assertEqual(out["cls"], [1, 1, 0])
        self.assertEqual(out["speed"], [None, None, None])

    def test_box_heading_held_while_standing(self):
        tracks = pd.DataFrame({"trackId": [1, 1, 1, 1, 2], "t_s": [0.0, 0.2, 0.4, 0.6, 0.0],
                               "heading": [80.0, 10.0, 90.0, 200.0, 45.0], "speed_kmh": [1.0, 20.0, 1.0, 2.0, 0.5]})
        # track 1 starts standing (takes the first moving heading) and stops again (keeps it); track 2 never moves
        np.testing.assert_allclose(export.box_heading(tracks), [10.0, 10.0, 10.0, 10.0, 45.0])

    def test_box_heading_smoothed_as_axis(self):
        # a 180° flip in the middle is the same axis and changes nothing; the result lies in [0, 180)
        tracks = pd.DataFrame({"trackId": 1, "t_s": np.arange(7) * 0.2, "speed_kmh": 30.0,
                               "heading": [350.0, 350.0, 350.0, 170.0, 350.0, 350.0, 350.0]})
        np.testing.assert_allclose(export.box_heading(tracks), 170.0)

    def test_level2_aligned_to_t0(self):
        level2 = pd.DataFrame({"variant": "reference", "horizon_s": 5, "arm": 0, "t0_s": [15, 17], "flow_veh_h": [1.0, 2.0],
                               "density_veh_km": [0.0, np.nan], "speed_kmh": [30.04, 40.0]})
        level2 = pd.concat([level2, level2.iloc[:1].assign(arm=1, t0_s=16)])
        out = export.export_level2(level2)
        self.assertEqual(out["t0_s"], [15, 16, 17])
        self.assertEqual(out["data"]["reference"]["5"]["0"]["density"], [0.0, None, None])
        self.assertEqual(out["data"]["reference"]["5"]["0"]["speed"], [30.0, None, 40.0])

    def test_duplicate_zone_names_get_index(self):
        self.assertEqual(export.zone_labels([{"name": "NW"}, {"name": "NW"}, {"name": "SE"}]), ["NW (0)", "NW (1)", "SE"])


if __name__ == "__main__":
    unittest.main()
