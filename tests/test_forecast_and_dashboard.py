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
