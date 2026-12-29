"""Converts what Section 10 of `inD_prediction_notebook.ipynb` writes to `prediction_outputs/dashboard/` into files the
browser reads directly (JSON, and the paths as 16-bit integers). Writes to dashboard/data/ (gitignored: levelX data
may not be shared). Run from the repository root, then serve the folder:

    uv run python dashboard/export.py
    uv run python -m http.server 8000 --bind 127.0.0.1 -d dashboard
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "prediction_outputs" / "dashboard"
OUT = Path(__file__).resolve().parent / "data"
ORDER = ["inD", "highD", "exiD", "uniD", "CVUTD"]
MODELS = ["GRU", "LSTM", "CA", "CV"]
CLASSES = ["car", "truck_bus"]
MAX_IMAGE_PX = 3000                     # exiD images are ~6000 px wide
NO_VALUE = -32768                       # int16 marker for missing path points
VALUES = {"density": "density_veh_km", "flow": "flow_veh_h", "speed": "speed_kmh"}
TRANSFER = ("exiD", "uniD", "CVUTD")    # models trained on another dataset
HOLD_BELOW_KMH = 3                      # box orientation is held below this speed (detector yaw is noise when standing)
SMOOTH_FRAMES = 5                       # and smoothed over 1 s (5 Hz), centred


def column(s: pd.Series, digits: int) -> list:
    """Rounded values with None for NaN (JSON has no NaN)."""
    s = s.astype(float).round(digits)
    return [None if np.isnan(v) else (int(v) if digits == 0 else v) for v in s]


def zone_labels(arms: list[dict]) -> list[str]:
    """Distinct label per zone; duplicate names (e.g. exiD NW) get their index."""
    names = [arm["name"] for arm in arms]
    return [f"{n} ({a})" if names.count(n) > 1 else n for a, n in enumerate(names)]


def background(info: dict, dst: Path) -> list[int] | None:
    """Aerial image in greyscale, at most MAX_IMAGE_PX wide; returns its size."""
    src = (ROOT / info["background"]).resolve()
    if not src.exists():
        return None
    img = Image.open(src)
    if img.mode in ("RGBA", "LA", "P"):                  # transparent parts become white, not black
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img.convert("RGBA"))
    img = img.convert("L")
    if img.width > MAX_IMAGE_PX:
        img = img.resize((MAX_IMAGE_PX, round(img.height * MAX_IMAGE_PX / img.width)))
    img.save(dst, quality=88)
    return [img.width, img.height]


def box_heading(tracks: pd.DataFrame) -> pd.Series:
    """Orientation of the drawn box: the heading of the last moment the vehicle moved (the first one for a track that
    starts standing; the raw heading for one that never moves), smoothed over 1 s. Only the axis matters for a
    rectangle, so the mean is taken over doubled angles (a 180° flip does not count) and the result lies in [0, 180).
    The raw heading stays for the zone check."""
    t = tracks.sort_values(["trackId", "t_s"])
    moving = t.heading.where(~(t.speed_kmh < HOLD_BELOW_KMH))
    held = moving.groupby(t.trackId).transform(lambda s: s.ffill().bfill()).fillna(t.heading)
    doubled = np.deg2rad(2 * held)
    mean = lambda v: v.groupby(t.trackId).transform(lambda s: s.rolling(SMOOTH_FRAMES, center=True, min_periods=1).mean())
    axis = np.rad2deg(np.arctan2(mean(np.sin(doubled)), mean(np.cos(doubled)))) / 2 % 180
    return axis.reindex(tracks.index)


def export_tracks(tracks: pd.DataFrame, rate_hz: int) -> dict:
    """Columns sorted by frame; offsets[k] … offsets[k + 1] are the rows of frame k (time k / rate_hz)."""
    t = tracks.assign(k=(tracks.t_s * rate_hz).round().astype(int), box=box_heading(tracks)).sort_values(["k", "trackId"])
    counts = np.bincount(t.k, minlength=t.k.max() + 1)
    return {"rate_hz": rate_hz, "offsets": [0] + np.cumsum(counts).tolist(),
            "id": t.trackId.tolist(), "x": column(t.xCenter, 2), "y": column(t.yCenter, 2), "heading": column(t.heading, 1),
            "box": column(t.box, 1),
            "length": column(t.length, 2), "width": column(t.width, 2), "cls": t["class"].map(CLASSES.index).tolist(),
            "speed": column(t.speed_kmh, 1), "acc": column(t.acc_mps2, 2)}


def export_paths(paths: dict, models: list[str], dst: Path) -> list[str]:
    """Actual and predicted future positions as int16 decimetres, shape (samples, series, steps, 2)."""
    series = ["fut"] + models
    stack = np.stack([paths[s] for s in series], 1)
    dm = np.where(np.isnan(stack), NO_VALUE, np.clip(np.round(stack * 10), -32000, 32000)).astype("<i2")
    dm.tofile(dst)
    return series


def export_level2(level2: pd.DataFrame) -> dict:
    """data[variant][horizon][zone][value] = list aligned to t0_s (None where a window has no value)."""
    t0s = np.sort(level2.t0_s.unique())
    data: dict = {}
    for (variant, h, arm), g in level2.groupby(["variant", "horizon_s", "arm"]):
        g = g.set_index("t0_s").reindex(t0s)
        data.setdefault(variant, {}).setdefault(str(h), {})[str(arm)] = {k: column(g[c], 1) for k, c in VALUES.items()}
    return {"t0_s": t0s.tolist(), "data": data}


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def export_scene(key: str) -> dict:
    src, dst = DASH / key, OUT / key
    dst.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "info.json").read_text())
    tracks = pd.read_csv(src / "tracks.csv.gz")
    samples = pd.read_csv(src / "samples.csv")
    z = np.load(src / "paths.npz")
    paths = {k: z[k] for k in z.files}
    models = [m for m in MODELS if m in paths]
    p0 = paths["hist"][:, -1]
    series = export_paths(paths, models, dst / "paths.bin")
    size = background(info, dst / "background.jpg")
    t0s = np.sort(samples.t0_s.unique())
    scene = {
        "key": key, "dataset": info["dataset"], "recording": info["recording"], "extent": info["extent"], "y_down": info["y_down"],
        "rate_hz": info["rate_hz"], "horizons_s": info["horizons_s"], "vehicles": info["vehicles"], "duration_s": info["duration_s"],
        "arms": [{**arm, "label": label} for arm, label in zip(info["arms"], zone_labels(info["arms"]))],
        "background": "background.jpg" if size else None, "background_px": size, "background_note": info.get("background_note"),
        "transfer": info["dataset"] in TRANSFER, "models": models, "series": series, "steps": int(paths["fut"].shape[1]),
        "t0_s": t0s[t0s >= 15].tolist(),                  # traffic variables are evaluated from t0 = 15 s on
        "level1": records(pd.read_csv(src / "level1.csv")),
        "errors": {mode: records(pd.read_csv(src / f)) for mode, f in [("all", "level2_errors.csv"), ("visible", "level2_errors_visible.csv")]},
    }
    (dst / "scene.json").write_text(json.dumps(scene))
    (dst / "tracks.json").write_text(json.dumps(export_tracks(tracks, info["rate_hz"])))
    (dst / "samples.json").write_text(json.dumps({"trackId": samples.trackId.tolist(), "t0_s": samples.t0_s.tolist(),
                                                  "x0": column(pd.Series(p0[:, 0]), 2), "y0": column(pd.Series(p0[:, 1]), 2)}))
    (dst / "level2.json").write_text(json.dumps(export_level2(pd.read_csv(src / "level2.csv.gz"))))
    return {"key": key, "dataset": info["dataset"], "recording": info["recording"]}


def main():
    keys = [p.parent.name for p in DASH.glob("*/info.json")]
    if not keys:
        raise SystemExit(f"No data in {DASH}. Run Section 10 of inD_prediction_notebook.ipynb first.")
    if OUT.exists():
        shutil.rmtree(OUT)
    scenes = sorted((export_scene(k) for k in keys), key=lambda s: (ORDER.index(s["dataset"]), s["key"]))
    noise = DASH.parent / "sensitivity_noise.csv"
    index = {"scenes": scenes, "sensitivity": records(pd.read_csv(noise)) if noise.exists() else None}
    (OUT / "index.json").write_text(json.dumps(index))
    for s in scenes:
        print(f"{s['key']}: {sum(f.stat().st_size for f in (OUT / s['key']).iterdir()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
