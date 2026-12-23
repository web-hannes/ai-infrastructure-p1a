"""Regression tests against the actual notebook and dashboard code.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.path import Path as PolyPath

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "inD_prediction_notebook.ipynb"
DASHBOARD_PATH = ROOT / "dashboard" / "app.py"


def _cell_source(cell: dict) -> str:
    src = cell["source"]
    return src if isinstance(src, str) else "".join(src)


def _exec_selected_nodes(source: str, filename: str, ns: dict, *, keep_assigns: set[str] | None = None,
                         keep_funcs: set[str] | None = None, keep_classes: set[str] | None = None) -> None:
    tree = ast.parse(source, filename=filename)
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and keep_funcs and node.name in keep_funcs:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and keep_classes and node.name in keep_classes:
            selected.append(node)
        elif isinstance(node, ast.Assign) and keep_assigns:
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if names and set(names).issubset(keep_assigns):
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, filename, "exec"), ns)


def _find_code_cell(nb: dict, marker: str) -> tuple[int, dict]:
    matches = [(i, c) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and marker in _cell_source(c)]
    if len(matches) != 1:
        raise AssertionError(f"Expected 1 code cell containing {marker!r}, found {len(matches)}")
    return matches[0]


def load_notebook_namespace() -> tuple[dict, dict]:
    """Extract and execute actual definitions from inD_prediction_notebook.ipynb without external data."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    ns: dict = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "nn": nn,
        "PolyPath": PolyPath,
        "device": torch.device("cpu"),
    }

    setup_idx, setup_cell = _find_code_cell(nb, "ARMS = {")
    samples_idx, samples_cell = _find_code_cell(nb, "def make_samples(")
    models_idx, models_cell = _find_code_cell(nb, "def predict_ca(")
    level2_idx, level2_cell = _find_code_cell(nb, "def inside_zone(")

    # Setup cell: constants and fixed arm/zone geometry
    _exec_selected_nodes(
        _cell_source(setup_cell),
        f"inD_prediction_notebook.ipynb#cell{setup_idx}",
        ns,
        keep_assigns={
            "RANDOM_STATE", "VEHICLE_CLASSES", "CLASS_MAP", "RATE_HZ", "DT",
            "HIST_STEPS", "FUT_STEPS", "HORIZONS_S", "SPLIT",
            "INFLOW_LOOKBACK_S", "INFLOW_ERROR_WINDOW_S", "WARMUP_S", "ARMS", "OTHER_ARMS",
        },
    )
    # Sample builder
    _exec_selected_nodes(
        _cell_source(samples_cell),
        f"inD_prediction_notebook.ipynb#cell{samples_idx}",
        ns,
        keep_funcs={"make_samples"},
    )
    # Full models cell (CV, CA, RNNPredictor, predict_rnn)
    exec(compile(_cell_source(models_cell), f"inD_prediction_notebook.ipynb#cell{models_idx}", "exec"), ns)
    # Level 2 zone scoring functions
    _exec_selected_nodes(
        _cell_source(level2_cell),
        f"inD_prediction_notebook.ipynb#cell{level2_idx}",
        ns,
        keep_funcs={
            "inside_zone", "path_heading", "reference_sums", "seen_sums", "inflow_estimate",
            "to_variables", "level2_recording", "level2", "mae",
        },
    )
    return nb, ns


class _StubFigure:
    def __init__(self) -> None:
        self.traces: list[dict] = []
        self.data = self.traces          # plotly name of the trace list
        self.layout_images: list[dict] = []

    def add_layout_image(self, **kwargs) -> None:
        self.layout_images.append(kwargs)

    def add_trace(self, trace: dict) -> None:
        self.traces.append(trace)

    def update_xaxes(self, **kwargs) -> None:
        pass

    def update_yaxes(self, **kwargs) -> None:
        pass

    def update_layout(self, **kwargs) -> None:
        pass


class _StubGO:
    Figure = _StubFigure

    @staticmethod
    def Scatter(**kwargs) -> dict:
        return kwargs

    @staticmethod
    def Frame(**kwargs) -> dict:
        return kwargs


def load_dashboard_namespace() -> tuple[str, dict]:
    """Extract and execute actual constants and helpers from dashboard/app.py without Streamlit runtime."""
    src = DASHBOARD_PATH.read_text(encoding="utf-8")
    ns: dict = {
        "np": np,
        "pd": pd,
        "go": _StubGO,
        "PolyPath": PolyPath,
        "background_url": lambda _key, _src: None,
    }
    _exec_selected_nodes(
        src,
        str(DASHBOARD_PATH),
        ns,
        keep_assigns={"MAIN", "LABELS", "ORDER", "COLORS", "ACTUAL_PATH", "CLASSES", "VALUES", "MAE", "PLAY_MS"},
        keep_funcs={"lines", "boxes", "zone_labels", "zone_summary_table", "wape", "label_position", "zone_of", "moment_traces", "map_figure"},
    )
    return src, ns


class TestPredictCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nb, cls.ns = load_notebook_namespace()

    def test_all_notebook_code_cells_compile(self) -> None:
        code_cells = [c for c in self.nb["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code_cells), 0)
        for i, cell in enumerate(code_cells):
            compile(_cell_source(cell), f"inD_prediction_notebook.ipynb#code{i}", "exec")

    def test_constant_velocity_exact_all_horizons(self) -> None:
        dt = self.ns["DT"]
        rate_hz = self.ns["RATE_HZ"]
        t_fut = self.ns["T_FUT"]
        predict_cv = self.ns["predict_cv"]
        predict_ca = self.ns["predict_ca"]

        p0 = np.array([12.5, -34.0])
        v0 = np.array([8.0, -3.5])
        t_hist = np.array([-2 * dt, -dt, 0.0])
        hist = (p0 + t_hist[:, None] * v0)[None, :, :]
        expected = (p0 + t_fut[:, None] * v0)[None, :, :]

        pred_ca = predict_ca(hist)
        pred_cv = predict_cv(hist)
        # Second-difference amplification at T=15 s is T^2 / (2 * DT^2) = 2812.5x float64 ulp (~2e-11 m)
        np.testing.assert_allclose(pred_ca, expected, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(pred_ca, pred_cv, rtol=0.0, atol=1e-9)
        for h in self.ns["HORIZONS_S"]:
            np.testing.assert_allclose(pred_ca[0, h * rate_hz - 1], p0 + v0 * h, rtol=0.0, atol=1e-9)

    def test_constant_acceleration_supplied_example_45m_at_5s(self) -> None:
        """Supplied analytical check: x(t) = 4t + t^2 (v0=4 m/s, a=2 m/s^2) -> 45 m (not 44 m) at 5 s."""
        dt = self.ns["DT"]
        rate_hz = self.ns["RATE_HZ"]
        t_fut = self.ns["T_FUT"]
        predict_ca = self.ns["predict_ca"]

        t_hist = np.array([-2 * dt, -dt, 0.0])
        x_hist = 4.0 * t_hist + 0.5 * 2.0 * t_hist**2
        hist = np.stack([x_hist, np.zeros_like(x_hist)], axis=-1)[None, :, :]

        pred = predict_ca(hist)
        expected_x = 4.0 * t_fut + 0.5 * 2.0 * t_fut**2

        # Exact check at 5 s (must be 45 m, not the old buggy 44 m)
        x_at_5s = pred[0, 5 * rate_hz - 1, 0]
        self.assertAlmostEqual(float(x_at_5s), 45.0, places=10)
        self.assertNotAlmostEqual(float(x_at_5s), 44.0, places=2)

        # Exact match across all 5 evaluation horizons and all 75 future steps
        expected_at_horizons = {1: 5.0, 3: 21.0, 5: 45.0, 10: 140.0, 15: 285.0}
        for h, exp_x in expected_at_horizons.items():
            self.assertAlmostEqual(float(pred[0, h * rate_hz - 1, 0]), exp_x, places=9)
            self.assertAlmostEqual(float(pred[0, h * rate_hz - 1, 1]), 0.0, places=11)
        np.testing.assert_allclose(pred[0, :, 0], expected_x, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(pred[0, :, 1], 0.0, rtol=0.0, atol=1e-11)

    def test_constant_acceleration_2d_batched_float32_and_float64(self) -> None:
        dt = self.ns["DT"]
        t_fut = self.ns["T_FUT"]
        predict_ca = self.ns["predict_ca"]

        p0 = np.array([[10.0, -20.0], [150.0, -50.0], [0.0, 5.0]])
        v0 = np.array([[4.0, -2.0], [12.0, 3.0], [-6.0, 1.5]])
        a = np.array([[2.0, -0.5], [-1.5, 0.8], [0.0, -1.2]])

        t_hist = np.array([-2 * dt, -dt, 0.0])
        hist64 = p0[:, None, :] + v0[:, None, :] * t_hist[None, :, None] + 0.5 * a[:, None, :] * t_hist[None, :, None] ** 2
        expected = p0[:, None, :] + v0[:, None, :] * t_fut[None, :, None] + 0.5 * a[:, None, :] * t_fut[None, :, None] ** 2

        np.testing.assert_allclose(predict_ca(hist64), expected, rtol=0.0, atol=1e-9)
        # float32 ulp at |x|=150 m is ~1.5e-5 m; amplified by T^2/(2*DT^2)=2812.5 at T=15 s -> ~0.043 m
        pred32 = predict_ca(hist64.astype(np.float32))
        np.testing.assert_allclose(pred32[:, :5 * self.ns["RATE_HZ"]], expected[:, :5 * self.ns["RATE_HZ"]], rtol=0.0, atol=1e-2)
        np.testing.assert_allclose(pred32, expected, rtol=0.0, atol=5e-2)


class TestDashboardDuplicateZones(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.nb_ns = load_notebook_namespace()
        cls.dash_src, cls.dash_ns = load_dashboard_namespace()
        cls.exid_arms = cls.nb_ns["OTHER_ARMS"][("exiD", 1)]
        cls.ind_arms = cls.nb_ns["ARMS"][4]

    def test_dashboard_compiles(self) -> None:
        compile(self.dash_src, str(DASHBOARD_PATH), "exec")

    def test_zone_labels_disambiguates_duplicates_and_preserves_unique_names(self) -> None:
        zone_labels = self.dash_ns["zone_labels"]
        self.assertEqual([a["name"] for a in self.exid_arms], ["NW", "NW", "SE"])
        self.assertEqual(zone_labels(self.exid_arms), {0: "NW (0)", 1: "NW (1)", 2: "SE"})
        self.assertEqual(zone_labels(self.ind_arms), {0: "E", 1: "N", 2: "SW"})

        # Collision safeguard when another arm already carries a suffixed label
        tricky = [{"name": "NW"}, {"name": "NW"}, {"name": "NW (0)"}]
        tricky_labels = zone_labels(tricky)
        self.assertEqual(len(set(tricky_labels.values())), 3)

    def test_exid_summary_table_keeps_both_nw_zones_under_correct_ids(self) -> None:
        zone_summary_table = self.dash_ns["zone_summary_table"]
        main_label = self.dash_ns["MAIN"]

        # Distinct values for arm 0 (NW), arm 1 (NW), arm 2 (SE), intentionally shuffled row order
        w = pd.DataFrame([
            {"label": main_label, "arm": 1, "density_veh_km": 44.2, "flow_veh_h": 440.1, "speed_kmh": 41.3},
            {"label": main_label, "arm": 0, "density_veh_km": 11.4, "flow_veh_h": 1100.2, "speed_kmh": 81.1},
            {"label": main_label, "arm": 2, "density_veh_km": 77.0, "flow_veh_h": 770.0, "speed_kmh": np.nan},
            {"label": "actual", "arm": 2, "density_veh_km": 88.0, "flow_veh_h": 880.0, "speed_kmh": 92.4},
            {"label": "actual", "arm": 0, "density_veh_km": 12.1, "flow_veh_h": 1200.4, "speed_kmh": 82.2},
            {"label": "actual", "arm": 1, "density_veh_km": 55.3, "flow_veh_h": 550.2, "speed_kmh": 42.1},
        ])

        tbl = zone_summary_table(w, self.exid_arms)
        self.assertEqual(list(tbl.columns), ["NW (0)", "NW (1)", "SE"])

        # Verify exact values per arm ID (catches both silent column loss and arm-0/arm-1 value swaps)
        self.assertEqual(tbl.loc["density predicted [veh/km]", "NW (0)"], "11")
        self.assertEqual(tbl.loc["density actual [veh/km]", "NW (0)"], "12")
        self.assertEqual(tbl.loc["flow predicted [veh/h]", "NW (0)"], "1100")
        self.assertEqual(tbl.loc["flow actual [veh/h]", "NW (0)"], "1200")
        self.assertEqual(tbl.loc["speed predicted [km/h]", "NW (0)"], "81")
        self.assertEqual(tbl.loc["speed actual [km/h]", "NW (0)"], "82")

        self.assertEqual(tbl.loc["density predicted [veh/km]", "NW (1)"], "44")
        self.assertEqual(tbl.loc["density actual [veh/km]", "NW (1)"], "55")
        self.assertEqual(tbl.loc["flow predicted [veh/h]", "NW (1)"], "440")
        self.assertEqual(tbl.loc["flow actual [veh/h]", "NW (1)"], "550")
        self.assertEqual(tbl.loc["speed predicted [km/h]", "NW (1)"], "41")
        self.assertEqual(tbl.loc["speed actual [km/h]", "NW (1)"], "42")

        self.assertEqual(tbl.loc["density predicted [veh/km]", "SE"], "77")
        self.assertEqual(tbl.loc["density actual [veh/km]", "SE"], "88")
        self.assertEqual(tbl.loc["speed predicted [km/h]", "SE"], "–")
        self.assertEqual(tbl.loc["speed actual [km/h]", "SE"], "92")

    def test_map_figure_and_ui_sites_use_distinct_labels(self) -> None:
        map_figure = self.dash_ns["map_figure"]
        info = {
            "dataset": "exiD",
            "recording": 20,
            "background": "nonexistent.png",
            "extent": [0.0, 600.0, -420.0, 0.0],
            "y_down": False,
            "arms": self.exid_arms,
            "horizons_s": [1, 3, 5, 10, 15],
            "rate_hz": 5,
        }
        tracks = pd.DataFrame({
            "trackId": [1, 1],
            "t_s": [14.8, 15.0],
            "xCenter": [340.0, 342.0],
            "yCenter": [-110.0, -112.0],
            "heading": [0.0, 0.0],
            "length": [4.5, 4.5],
            "width": [1.9, 1.9],
            "class": ["car", "car"],
            "speed_kmh": [36.0, 36.0],
        })
        samples = pd.DataFrame({"trackId": [1], "t0_s": [15]})
        paths = {
            "hist": np.zeros((1, 3, 2), dtype=np.float32),
            "fut": np.zeros((1, 75, 2), dtype=np.float32),
            "GRU": np.zeros((1, 75, 2), dtype=np.float32),
        }
        fig = map_figure("exiD_20", info, tracks, samples, paths, [15], 5, ["GRU"], 0)
        fill_texts = [t["text"] for t in fig.traces if t.get("hoveron") == "fills"]
        marker_trace = next(t for t in fig.traces if t.get("name") == "zone (click)")
        line_texts = marker_trace["text"]

        self.assertEqual(fill_texts, [
            "zone NW (0): click the yellow dot for its values",
            "zone NW (1): click the yellow dot for its values",
            "zone SE: click the yellow dot for its values",
        ])
        self.assertEqual(line_texts, ["NW (0)", "NW (1)", "SE"])
        self.assertEqual(marker_trace["hovertext"], [
            "zone NW (0): click for its values",
            "zone NW (1): click for its values",
            "zone SE: click for its values",
        ])
        self.assertEqual(list(marker_trace["customdata"]), [["zone", 0, 15], ["zone", 1, 15], ["zone", 2, 15]])
        # click dots sit at the start of the counting line (zone corner), not in the zone centre
        np.testing.assert_array_equal(np.c_[marker_trace["x"], marker_trace["y"]], [arm["line"][0] for arm in self.exid_arms])

        # Verify selector, side panel and summary table call sites do not use raw arm["name"]
        self.assertNotIn('info["arms"][a]["name"]', self.dash_src)
        self.assertNotIn('info["arms"][sel]["name"]', self.dash_src)
        self.assertIn("format_func=lambda a: labels[a]", self.dash_src)
        self.assertIn("zone_panel(c_card, labels[sel],", self.dash_src)
        self.assertIn("zone_summary_table(w, info[\"arms\"])", self.dash_src)


class TestDashboardBoxes(unittest.TestCase):
    def test_box_corners_follow_heading_and_skip_vehicles_without_size(self) -> None:
        _, ns = load_dashboard_namespace()
        v = pd.DataFrame({"xCenter": [10.0, 0.0, 5.0], "yCenter": [20.0, 0.0, 5.0], "heading": [90.0, 0.0, 0.0],
                          "length": [4.0, 0.0, np.nan], "width": [2.0, 1.0, 2.0]})
        xs, ys = ns["boxes"](v)
        # one closed rectangle (5 points + gap); heading 90° = pointing along +y, so 4 m along y and 2 m along x
        self.assertEqual(len(xs), 6)
        self.assertIsNone(xs[-1])
        np.testing.assert_allclose(xs[:5], [9.0, 11.0, 11.0, 9.0, 9.0], atol=1e-9)
        np.testing.assert_allclose(ys[:5], [22.0, 22.0, 18.0, 18.0, 22.0], atol=1e-9)


class TestDashboardVehicleZone(unittest.TestCase):
    def test_zone_of_needs_inside_and_inbound(self) -> None:
        _, ns = load_dashboard_namespace()
        arms = load_notebook_namespace()[1]["ARMS"][4]
        zone_of = ns["zone_of"]
        centre = np.mean(arms[2]["zone"], axis=0)
        inbound = float(np.degrees(np.arctan2(arms[2]["dir_in"][1], arms[2]["dir_in"][0])))
        self.assertEqual(zone_of(arms, *centre, inbound), 2)
        self.assertIsNone(zone_of(arms, *centre, inbound + 180))      # leaving the intersection: not counted
        self.assertIsNone(zone_of(arms, 0.0, 0.0, inbound))           # outside every zone


class TestDashboardWape(unittest.TestCase):
    def test_wape_weights_by_actual_and_skips_missing_windows(self) -> None:
        _, ns = load_dashboard_namespace()
        main = ns["MAIN"]
        history = pd.DataFrame({"t0_s": [15, 15, 16, 16, 17, 17, 18],
                                "label": [main, "actual", main, "actual", main, "actual", main],
                                "speed_kmh": [30.0, 40.0, 5.0, 0.0, np.nan, 20.0, 50.0]})
        # windows 15 and 16 count (|30-40| + |5-0|) / (40 + 0); 17 has no prediction, 18 no actual value
        self.assertAlmostEqual(ns["wape"](history, "speed_kmh"), 100 * 15 / 40)
        self.assertTrue(np.isnan(ns["wape"](history[history.t0_s == 16], "speed_kmh")))   # actual sum 0


class TestInflowEstimate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.ns = load_notebook_namespace()

    def brute_force(self, gap, h, t0s):
        L, W = self.ns["INFLOW_LOOKBACK_S"], self.ns["INFLOW_ERROR_WINDOW_S"]
        mean = lambda a, s: gap[a, max(s - L, 0):s - h + 1].mean()
        last = lambda a, s: gap[a, s - h]
        out = np.zeros((len(gap), len(t0s)))
        for a in range(len(gap)):
            for j, t0 in enumerate(t0s):
                past = [s for s in range(max(t0 - h - W + 1, 0), t0 - h + 1) if s - h >= 0]   # windows finished by t0, rules defined
                e_mean = np.mean([abs(mean(a, s) - gap[a, s]) for s in past]) if past else 0.0
                e_last = np.mean([abs(last(a, s) - gap[a, s]) for s in past]) if past else 0.0
                w = e_mean / (e_mean + e_last) if e_mean + e_last > 0 else 0.0
                out[a, j] = w * last(a, t0) + (1 - w) * mean(a, t0)
        return out

    def test_matches_brute_force_and_uses_only_finished_windows(self) -> None:
        rng = np.random.default_rng(0)
        gap = rng.poisson(0.7, (2, 400)).astype(float)
        gap[1, 200:] += 3.0                                              # a queue: the last window predicts better
        for h in (1, 5, 15):
            t0s = np.arange(15, 400 - h)
            got = self.ns["inflow_estimate"](gap, h, t0s)
            np.testing.assert_allclose(got, self.brute_force(gap, h, t0s), atol=1e-9)
            changed = gap.copy(); changed[:, 300 - h + 1:] = 99.0        # windows not finished at t0 = 300 must not matter
            j = int(np.flatnonzero(t0s == 300)[0])
            np.testing.assert_allclose(self.ns["inflow_estimate"](changed, h, t0s)[:, j], got[:, j])

    def test_steady_arrivals_give_the_mean(self) -> None:
        gap = np.full((1, 200), 2.0)
        np.testing.assert_allclose(self.ns["inflow_estimate"](gap, 5, np.arange(15, 190)), 2.0)


class TestForecastCausalityWithinFixedCohort(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.ns = load_notebook_namespace()

    def _make_inbound_track(self, track_id: int, arm: dict, k_start: int, k_end: int, speed_mps: float = 1.0,
                            vehicle_class: str = "car") -> pd.DataFrame:
        """Create a continuous 5 Hz inbound track starting at the counting-line midpoint and moving into the zone."""
        dt = self.ns["DT"]
        (x0, y0), (x1, y1) = arm["line"]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dx, dy = arm["dir_in"]
        heading = float(np.degrees(np.arctan2(dy, dx)) % 360.0)
        ks = np.arange(k_start, k_end + 1, dtype=int)
        dist = (ks - k_start) * dt * speed_mps + 0.5  # start 0.5 m inside the zone polygon
        return pd.DataFrame({
            "recordingId": 0,
            "locationId": 4,
            "trackId": track_id,
            "k": ks,
            "t_s": ks * dt,
            "xCenter": cx + dist * dx,
            "yCenter": cy + dist * dy,
            "heading": heading,
            "class": vehicle_class,
        })

    def _build_scene(self) -> tuple[pd.DataFrame, float, int]:
        rate_hz = self.ns["RATE_HZ"]
        arm0 = self.ns["ARMS"][4][0]  # length 23.5 m
        arm1 = self.ns["ARMS"][4][1]  # length 20.7 m
        duration = 40.0
        t0_check = 24

        tracks = []
        tid = 1
        # Frequent newly appearing vehicles before t0_check so the historical inflow
        # AND naive persistence are strictly positive at t0_check across all horizons.
        for start_s in range(1, t0_check):
            tracks.append(self._make_inbound_track(
                tid, arm0, start_s * rate_hz + 1, min((start_s + 2) * rate_hz, t0_check * rate_hz), speed_mps=2.0,
            ))
            tid += 1

        # Vehicle visible BEFORE and THROUGH t0_check -> stays inside arm0 for the entire (t0_check, t0_check+15]
        tracks.append(self._make_inbound_track(
            tid, arm0, (t0_check - 2) * rate_hz, int(duration * rate_hz), speed_mps=1.0, vehicle_class="car",
        ))
        tid += 1

        # Second vehicle visible at t0_check on arm1 (truck_bus) -> stays inside arm1 through t0_check+15
        tracks.append(self._make_inbound_track(
            tid, arm1, (t0_check - 2) * rate_hz, int(duration * rate_hz), speed_mps=0.9, vehicle_class="truck_bus",
        ))
        tid += 1

        # Vehicle appearing strictly AFTER t0_check inside arm0 (contributes to reference after t0_check)
        tracks.append(self._make_inbound_track(
            tid, arm0, t0_check * rate_hz + 2, int(duration * rate_hz), speed_mps=1.2,
        ))

        pts = pd.concat(tracks, ignore_index=True).sort_values(["recordingId", "trackId", "k"], ignore_index=True)
        return pts, duration, t0_check

    def test_post_cutoff_perturbation_changes_reference_only(self) -> None:
        make_samples = self.ns["make_samples"]
        predict_cv = self.ns["predict_cv"]
        predict_ca = self.ns["predict_ca"]
        predict_rnn = self.ns["predict_rnn"]
        RNNPredictor = self.ns["RNNPredictor"]
        level2 = self.ns["level2"]
        arms_of = lambda m: self.ns["ARMS"][int(m.locationId.iat[0])]
        rate_hz = self.ns["RATE_HZ"]

        pts_base, duration, t0_check = self._build_scene()
        pts_pert = pts_base.copy()
        after = pts_pert["k"] > t0_check * rate_hz
        # Strong post-cutoff perturbation: move all post-cutoff positions out of every zone and flip heading
        pts_pert.loc[after, "xCenter"] += 500.0
        pts_pert.loc[after, "yCenter"] -= 500.0
        pts_pert.loc[after, "heading"] = (pts_pert.loc[after, "heading"] + 180.0) % 360.0

        # Fixed deterministic model weights (shared across both runs)
        torch.manual_seed(42)
        gru = RNNPredictor("gru").eval()
        torch.manual_seed(43)
        lstm = RNNPredictor("lstm").eval()

        def run_pipeline(pts: pd.DataFrame):
            meta, hist, fut = make_samples(pts)
            preds = {
                "CV": predict_cv(hist),
                "CA": predict_ca(hist),
                "GRU": predict_rnn(gru, hist, meta),
                "LSTM": predict_rnn(lstm, hist, meta),
            }
            l2 = level2(meta, hist, fut, preds, pts, arms_of, {0: duration})
            return meta, hist, preds, l2

        m_a, h_a, p_a, l2_a = run_pipeline(pts_base)
        m_b, h_b, p_b, l2_b = run_pipeline(pts_pert)

        # 1. Inputs at t0_check must be identical
        idx_a = (m_a["t0_s"] == t0_check).to_numpy()
        idx_b = (m_b["t0_s"] == t0_check).to_numpy()
        self.assertGreater(int(idx_a.sum()), 0)
        pd.testing.assert_frame_equal(
            m_a.loc[idx_a, ["recordingId", "trackId", "locationId", "t0_s", "heading0_deg", "truck"]].reset_index(drop=True),
            m_b.loc[idx_b, ["recordingId", "trackId", "locationId", "t0_s", "heading0_deg", "truck"]].reset_index(drop=True),
        )
        np.testing.assert_array_equal(h_a[idx_a], h_b[idx_b])

        # 2. Trajectory predictions at t0_check must be identical for every model
        for name in ("CV", "CA", "GRU", "LSTM"):
            np.testing.assert_array_equal(p_a[name][idx_a], p_b[name][idx_b])

        # 3. Non-triviality check: scored reference at t0_check MUST differ at every horizon
        cut_a = l2_a[l2_a["t0_s"] == t0_check].sort_values(["variant", "horizon_s", "arm"]).reset_index(drop=True)
        cut_b = l2_b[l2_b["t0_s"] == t0_check].sort_values(["variant", "horizon_s", "arm"]).reset_index(drop=True)
        ref_a = cut_a[cut_a["variant"] == "reference"].reset_index(drop=True)
        ref_b = cut_b[cut_b["variant"] == "reference"].reset_index(drop=True)
        for h in self.ns["HORIZONS_S"]:
            ra = ref_a[ref_a["horizon_s"] == h]
            rb = ref_b[ref_b["horizon_s"] == h]
            self.assertGreater(float((ra["density_veh_km"] - rb["density_veh_km"]).abs().sum()), 0.0,
                               f"Reference density did not change at horizon {h} s")
            self.assertGreater(float((ra["flow_veh_h"] - rb["flow_veh_h"]).abs().sum()), 0.0,
                               f"Reference flow did not change at horizon {h} s")

        # 4. Non-triviality check: persistence and inflow are strictly positive at EVERY horizon (not 0 == 0)
        naive_a = cut_a[cut_a["variant"] == "naive"]
        gru_only = cut_a[cut_a["variant"] == "GRU"].set_index(["horizon_s", "arm"])
        gru_plus = cut_a[cut_a["variant"] == "GRU+inflow"].set_index(["horizon_s", "arm"])
        for h in self.ns["HORIZONS_S"]:
            nh = naive_a[naive_a["horizon_s"] == h]
            self.assertGreater(float(nh["density_veh_km"].sum()), 0.0,
                               f"Persistence density must be positive at horizon {h} s")
            self.assertGreater(float(nh["flow_veh_h"].sum()), 0.0,
                               f"Persistence flow must be positive at horizon {h} s")
            inflow_dens_h = float((gru_plus.loc[h, "density_veh_km"] - gru_only.loc[h, "density_veh_km"]).sum())
            inflow_flow_h = float((gru_plus.loc[h, "flow_veh_h"] - gru_only.loc[h, "flow_veh_h"]).sum())
            self.assertGreater(inflow_dens_h, 0.0,
                               f"Inflow density must be positive at horizon {h} s")
            self.assertGreater(inflow_flow_h, 0.0,
                               f"Inflow flow must be positive at horizon {h} s")

        # 5. All forecast variants and persistence at t0_check must be unchanged
        causal_variants = [
            "naive", "CV", "CA", "GRU", "LSTM",
            "CV+inflow", "CA+inflow", "GRU+inflow", "LSTM+inflow",
        ]
        for variant in causal_variants:
            va = cut_a[cut_a["variant"] == variant].reset_index(drop=True)
            vb = cut_b[cut_b["variant"] == variant].reset_index(drop=True)
            for col in ("flow_veh_h", "density_veh_km", "speed_kmh"):
                np.testing.assert_array_equal(
                    va[col].to_numpy(),
                    vb[col].to_numpy(),
                    err_msg=f"{variant} changed in {col} after post-cutoff perturbation",
                )


if __name__ == "__main__":
    unittest.main()
