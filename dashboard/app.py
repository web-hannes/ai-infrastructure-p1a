"""Dashboard for the prediction notebook: observed and predicted paths and future traffic variables.

Reads what Section 10 of `inD_prediction_notebook.ipynb` writes to `prediction_outputs/dashboard/`.
Start from the repository root (runs locally only, the levelX data may not be shared):

    streamlit run dashboard/app.py

The aerial images are copied to dashboard/static/ (gitignored) and referenced by URL, so the
browser caches them and playback does not resend them with every frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib.path import Path as PolyPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "prediction_outputs" / "dashboard"
STATIC = Path(__file__).resolve().parent / "static"     # served at app/static/ (server.enableStaticServing)
MAX_IMAGE_PX = 2000                                       # exiD images are ~6000 px wide
# Evaluation modes: exported variant -> shown label. "all": every vehicle, the prediction plus the inflow estimate for vehicles
# appearing after t0 (the fixed rule is mixed in); "visible": only the vehicles visible at t0, so the prediction alone is rated.
MODES = {"all vehicles: prediction + inflow estimate": "all", "only vehicles visible at t0: prediction alone": "visible"}
LABELS = {"all": {"reference": "actual", "GRU+inflow": "prediction GRU", "LSTM+inflow": "prediction LSTM", "CA+inflow": "prediction CA",
                  "CV+inflow": "prediction CV", "naive": "naive: last h s repeated"},
          "visible": {"actual (visible at t0)": "actual", "GRU": "prediction GRU", "LSTM": "prediction LSTM", "CA": "prediction CA",
                      "CV": "prediction CV"}}
ERRORS = {"all": "level2_errors.csv", "visible": "level2_errors_visible.csv"}
MAIN = "prediction GRU"
ORDER = list(LABELS["all"].values())                       # table and legend order
COLORS = {"actual": "#8c8c8c", "prediction GRU": "#2ca02c", "prediction CA": "#ff7f0e", "naive: last h s repeated": "#1f77b4",
          "prediction LSTM": "#9467bd", "prediction CV": "#7f7f7f", "GRU": "#2ca02c", "CA": "#ff7f0e", "CV": "#7f7f7f", "LSTM": "#9467bd"}
ACTUAL_PATH = "#ff4fd8"
CLASSES = {"car": ("car", "#29b6f6"), "truck_bus": ("truck / bus", "#ffa000")}   # box colour per vehicle class
VALUES = {"density [veh/km]": "density_veh_km", "flow [veh/h]": "flow_veh_h", "speed [km/h]": "speed_kmh"}
MAE = {"density [veh/km]": "density [veh/km] MAE", "flow [veh/h]": "flow [veh/h] MAE", "speed [km/h]": "speed [km/h] MAE"}
ANIMATION_S = 120                                         # the map plays t0 … t0 + 120 s in the browser
PLAY_MS = {"½×": 2000, "1×": 1000, "2×": 500}             # milliseconds per animation frame (= 1 s of the recording)

INTRO = """
**How it works.** At every moment **t0** the system predicts where each vehicle will be during the next **h seconds**
(h = **horizon**). From the predicted paths it computes for every approach (**zone**, blue area in front of a yellow
counting line) how full it will be (**density**), how many vehicles pass (**flow**) and how fast they drive (**speed**),
and compares this with what **actually** happened. Vehicles that appear only after t0 are added as an estimate (**inflow**);
in the sidebar you can leave them out and rate the prediction alone on the vehicles visible at t0.
"""
GLOSSARY = """
| Term | Meaning |
|---|---|
| **t0** | moment of the prediction; before it is observed, after it is predicted |
| **horizon h** | how far the prediction looks ahead (1–15 s) |
| **CV** | constant velocity; a formula, no AI: speed from the last two positions (0.2 s), keeps driving straight on |
| **CA** | constant acceleration; a formula, no AI: like CV, plus the last acceleration (from three positions, 0.4 s); overshoots at long horizons |
| **GRU** | main model, a learned neural network: reads the last 0.4 s of one vehicle (position, speed, car or truck/bus) and predicts the next 15 s step by step. It sees neither the map nor other vehicles nor traffic lights. Trained on inD intersections; motorways (highD, exiD) have their own model trained on highD |
| **LSTM** | same as GRU with another type of network (with an extra memory cell); for comparison |
| **naive** | no prediction: the next h seconds are like the last h seconds; a prediction should beat this |
| **FDE** | distance between predicted and actual position after h seconds, in metres |
| **MAE** | mean absolute error of density, flow or speed |
"""

st.set_page_config(page_title="Traffic flow prediction", layout="wide")


@st.cache_data
def scenes() -> dict[str, dict]:
    order = ["inD", "highD", "exiD", "uniD", "CVUTD"]
    infos = {p.parent.name: json.loads(p.read_text()) for p in DASH.glob("*/info.json")}
    return dict(sorted(infos.items(), key=lambda kv: (order.index(kv[1]["dataset"]), kv[0])))


@st.cache_data
def load(key: str):
    d = DASH / key
    tracks = pd.read_csv(d / "tracks.csv.gz")
    if not {"class", "length", "width", "heading", "speed_kmh", "acc_mps2"} <= set(tracks.columns):
        st.error(f"{key} was exported by an older notebook version. Run Section 10 of inD_prediction_notebook.ipynb again.")
        st.stop()
    z = np.load(d / "paths.npz")
    return tracks, pd.read_csv(d / "samples.csv"), {k: z[k] for k in z.files}, pd.read_csv(d / "level1.csv")


@st.cache_data
def traffic(key: str, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Traffic variables per zone and window, and the mean errors per horizon, of one evaluation mode with shown labels."""
    labels = LABELS[mode]
    level2 = pd.read_csv(DASH / key / "level2.csv.gz")
    errors = pd.read_csv(DASH / key / ERRORS[mode])
    return tuple(df[df.variant.isin(labels)].assign(label=lambda x: x.variant.map(labels)) for df in (level2, errors))


def background_url(key: str, source: str) -> str | None:
    src = (ROOT / source).resolve()
    return _background_url(key, str(src), src.stat().st_mtime) if src.exists() else None


@st.cache_resource
def _background_url(key: str, source: str, mtime: float) -> str:
    # mtime in the arguments and the URL: a rebuilt image is copied again and not taken from the browser cache
    src = Path(source)
    dst = STATIC / f"{key}.png"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:     # copy again when the notebook rebuilt the image
        STATIC.mkdir(exist_ok=True)
        img = Image.open(src)
        if img.width > MAX_IMAGE_PX:
            img = img.resize((MAX_IMAGE_PX, round(img.height * MAX_IMAGE_PX / img.width)))
        img.save(dst)
    return f"app/static/{key}.png?v={int(mtime)}"


def lines(segments):
    xs, ys = [], []
    for s in segments:
        s = s[~np.isnan(s).any(axis=1)].astype(float).round(2)        # cm are enough and keep the animation frames small
        xs += list(s[:, 0]) + [None]
        ys += list(s[:, 1]) + [None]
    return xs, ys


def boxes(v: pd.DataFrame):
    """Outlines of the vehicle boxes (rectangle from length, width and heading) as one line with gaps; vehicles without size are left out."""
    v = v[(v.length > 0) & (v.width > 0)]
    heading = np.deg2rad(v.heading.to_numpy())
    along = np.c_[np.cos(heading), np.sin(heading)] * v.length.to_numpy()[:, None] / 2
    across = np.c_[-np.sin(heading), np.cos(heading)] * v.width.to_numpy()[:, None] / 2
    c = v[["xCenter", "yCenter"]].to_numpy()
    return lines(np.stack([c + along + across, c + along - across, c - along - across, c - along + across, c + along + across], 1))


def zone_labels(arms: list[dict]) -> dict[int, str]:
    """Distinct display label per numeric arm ID; disambiguates duplicate names (e.g. exiD NW)."""
    counts: dict[str, int] = {}
    for arm in arms:
        counts[arm["name"]] = counts.get(arm["name"], 0) + 1
    labels = {a: (f"{arm['name']} ({a})" if counts[arm["name"]] > 1 else arm["name"])
              for a, arm in enumerate(arms)}
    if len(set(labels.values())) < len(labels):
        return {a: f"{arm['name']} ({a})" for a, arm in enumerate(arms)}
    return labels


def zone_summary_table(w: pd.DataFrame, arms: list[dict]) -> pd.DataFrame:
    """Per-zone actual-vs-predicted table keyed by numeric arm ID before applying display labels."""
    labels = zone_labels(arms)
    arm_ids = list(range(len(arms)))
    rows = []
    for label, col in VALUES.items():
        for shown, name in [(MAIN, "predicted"), ("actual", "actual")]:
            v = w[w.label == shown].set_index("arm")[col]
            rows.append(pd.Series(
                {a: ("–" if pd.isna(v.loc[a] if a in v.index else np.nan) else f"{v.loc[a]:.0f}") for a in arm_ids},
                name=f"{label.split(' [')[0]} {name} [{label.split(' [')[1]}",
            ))
    return pd.DataFrame(rows, columns=arm_ids).rename(columns=labels)


def wape(history: pd.DataFrame, col: str) -> float:
    """Error so far of the main model in %: sum |predicted - actual| / sum actual over the windows where both exist.
    Weighted, because the actual value is often 0, and a mean of single percentages would divide by 0."""
    both = history.pivot(index="t0_s", columns="label", values=col).reindex(columns=[MAIN, "actual"]).dropna()
    total = both["actual"].sum()
    return 100 * (both[MAIN] - both["actual"]).abs().sum() / total if total > 0 else np.nan


def label_position(arm: dict, y_down: bool) -> str:
    """Text position of a zone label next to its click dot (first point of the counting line), pointing away from the zone."""
    dx, dy = np.array(arm["line"][0]) - np.mean(arm["zone"], axis=0)
    return f"{'top' if (dy > 0) != y_down else 'bottom'} {'right' if dx > 0 else 'left'}"


def zone_of(arms: list[dict], x: float, y: float, heading_deg: float) -> int | None:
    """Zone a vehicle is counted in (as in the notebook: inside the polygon and driving inbound), None outside all zones."""
    for a, arm in enumerate(arms):
        inbound = np.dot(arm["dir_in"], [np.cos(np.deg2rad(heading_deg)), np.sin(np.deg2rad(heading_deg))]) > 0
        if inbound and PolyPath(arm["zone"]).contains_point((x, y)):
            return a
    return None


def moment_traces(info, tracks, samples, paths, t0, h, models, vehicle=None):
    """Everything on the map that changes with t0. Always the same list of traces, so animation frames can replace them."""
    labels = zone_labels(info["arms"])
    # one clickable marker per zone (plotly reports clicks on points, not on filled areas), at the corner of the zone where
    # the counting line starts, so it does not sit in the traffic and look like a vehicle; the label sits next to it.
    # Part of every frame, so a click also reports the moment shown.
    corners = np.array([arm["line"][0] for arm in info["arms"]])
    traces = [go.Scatter(x=corners[:, 0], y=corners[:, 1], mode="markers+text", name="zone (click)",
                         customdata=[["zone", a, t0] for a in range(len(corners))], text=[labels[a] for a in range(len(corners))],
                         textposition=[label_position(arm, info["y_down"]) for arm in info["arms"]], textfont=dict(color="yellow", size=14),
                         cliponaxis=False,                                  # labels at the image border stay visible
                         marker=dict(size=14, color="yellow", symbol="circle", line=dict(color="black", width=1.5)),
                         hovertext=[f"zone {labels[a]}: click for its values" for a in range(len(corners))], hoverinfo="text")]
    now = tracks[np.isclose(tracks.t_s, t0)]
    past = tracks[(tracks.t_s > t0 - 2) & (tracks.t_s <= t0 + 1e-6) & tracks.trackId.isin(now.trackId)]
    xs, ys = lines([g[["xCenter", "yCenter"]].to_numpy() for _, g in past.groupby("trackId")])
    traces.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="white", width=1.2), name="observed (last 2 s)", hoverinfo="skip"))
    idx = np.flatnonzero(samples.t0_s.to_numpy() == t0)
    n = int(h * info["rate_hz"])
    p0 = paths["hist"][idx, -1:]
    xs, ys = lines([np.vstack([a, b]) for a, b in zip(p0, paths["fut"][idx, :n])])
    traces.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=ACTUAL_PATH, width=1.5, dash="dot"), name="actual path"))
    for name in models:
        xs, ys = lines([np.vstack([a, b]) for a, b in zip(p0, paths[name][idx, :n])])
        traces.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=COLORS[name], width=1.8), name=f"predicted {name}"))
    for cls, (label, color) in CLASSES.items():
        xs, ys = boxes(now[now["class"] == cls])
        traces.append(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=color, opacity=0.55, line=dict(color=color, width=1),
                                 name=label, hoverinfo="skip"))
    has = now.trackId.isin(samples.trackId.iloc[idx])
    for mask, label, color in [(has, "vehicle with prediction", "white"), (~has, "visible too briefly", "#ff4b4b")]:
        v = now[mask]
        hover = [f"{CLASSES.get(c, (c,))[0]} {tid}" + ("" if np.isnan(kmh) else f", {kmh:.0f} km/h") + ": click for details"
                 for c, tid, kmh in zip(v["class"], v.trackId, v.speed_kmh)]
        traces.append(go.Scatter(x=v.xCenter.round(2), y=v.yCenter.round(2), mode="markers", name=label,
                                 customdata=[["vehicle", tid, t0] for tid in v.trackId], hovertext=hover, hoverinfo="text",
                                 marker=dict(size=7, color=color, line=dict(color="black", width=0.8))))
    v = now[now.trackId == vehicle]
    traces.append(go.Scatter(x=v.xCenter.round(2), y=v.yCenter.round(2), mode="markers", name="selected vehicle", showlegend=False,
                             hoverinfo="skip", marker=dict(size=24, symbol="circle-open", color="white", line=dict(width=2.5))))
    return traces


def map_figure(key, info, tracks, samples, paths, t0s, h, models, selected, vehicle=None):
    """Map at t0s[0]: aerial image and zones stay, the rest is animated over t0s in the browser (no reload per frame)."""
    fig = go.Figure()
    left, right, bottom, top = info["extent"]
    url = background_url(key, info["background"])
    if url:
        fig.add_layout_image(source=url, xref="x", yref="y", x=left, y=bottom if info["y_down"] else top, sizex=right - left,
                             sizey=abs(top - bottom), sizing="stretch", layer="below", yanchor="bottom" if info["y_down"] else "top")
    labels = zone_labels(info["arms"])
    zones = []
    for a, arm in enumerate(info["arms"]):
        z = np.array(arm["zone"] + [arm["zone"][0]])
        edge = dict(color="white", width=3) if a == selected else dict(color="rgba(0,200,255,0.8)", width=0.8)
        zones.append(go.Scatter(x=z[:, 0], y=z[:, 1], fill="toself", fillcolor="rgba(0,200,255,0.12)", mode="lines", hoveron="fills",
                                hoverinfo="text", text=f"zone {labels[a]}: click the yellow dot for its values", line=edge, showlegend=False))
        ln = np.array(arm["line"])
        zones.append(go.Scatter(x=ln[:, 0], y=ln[:, 1], mode="lines", line=dict(color="yellow", width=2), showlegend=False, hoverinfo="skip"))
    for trace in zones + moment_traces(info, tracks, samples, paths, t0s[0], h, models, vehicle):
        fig.add_trace(trace)
    if len(t0s) > 1:
        # every frame holds all traces, also the unchanged zones: plotly loses the drawn element of traces left out of a frame,
        # and clicking a point (selection) then fails
        fig.frames = [go.Frame(name=str(t), data=zones + moment_traces(info, tracks, samples, paths, t, h, models, vehicle)) for t in t0s]
        # redraw=False: only the moving traces are updated, the aerial image is not loaded again (no flicker). No transition:
        # paths have a different number of points in every frame, plotly would morph them into lines across the scene.
        play = lambda ms: dict(frame=dict(duration=ms, redraw=False), transition=dict(duration=0), fromcurrent=True, mode="immediate")
        jump = dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode="immediate")
        fig.update_layout(
            updatemenus=[dict(type="buttons", direction="left", x=0, y=0, xanchor="left", yanchor="top", pad=dict(t=40, r=10),
                              buttons=[dict(label=f"▶ {name}", method="animate", args=[None, play(ms)]) for name, ms in PLAY_MS.items()]
                              + [dict(label="⏸", method="animate", args=[[None], jump])])],
            sliders=[dict(x=0.32, len=0.68, y=0, yanchor="top", pad=dict(t=30), currentvalue=dict(prefix="t0 = ", suffix=" s"),
                          steps=[dict(label=str(t), method="animate", args=[[str(t)], jump]) for t in t0s])])
    xr = [tracks.xCenter.min() - 8, tracks.xCenter.max() + 8]
    yr = [tracks.yCenter.min() - 8, tracks.yCenter.max() + 8]
    fig.update_xaxes(range=xr, showgrid=False, constrain="domain", title="x [m]")
    fig.update_yaxes(range=yr[::-1] if info["y_down"] else yr, showgrid=False, scaleanchor="x", constrain="domain", title="y [m]")
    aspect = (yr[1] - yr[0]) / (xr[1] - xr[0])
    fig.update_layout(height=int(np.clip(1100 * aspect, 320, 760)) + 90, margin=dict(l=10, r=10, t=30, b=100), uirevision=key,
                      legend=dict(orientation="h", y=1.02), plot_bgcolor="#3a3a3a", title=f"prediction for the next {h} s")
    return fig


# ---- sidebar ---------------------------------------------------------------------------------

infos = scenes()
if not infos:
    st.error("No data found. Run Section 10 of inD_prediction_notebook.ipynb first.")
    st.stop()
st.sidebar.title("Traffic flow prediction")
key = st.sidebar.selectbox("Recording", list(infos), format_func=lambda k: f"{infos[k]['dataset']} · recording {infos[k]['recording']}")
info = infos[key]
labels = zone_labels(info["arms"])
tracks, samples, paths, level1 = load(key)
available = [m for m in ["GRU", "LSTM", "CA", "CV"] if m in paths]
models = st.sidebar.multiselect("Predicted paths on the map", available, default=["GRU"])
mode = MODES[st.sidebar.radio("Traffic variables of", list(MODES), help="Vehicles that appear only after t0 cannot be predicted from "
                              "a path; with all vehicles a fixed rule estimates them (inflow). To rate the trajectory model alone, "
                              "compare only the vehicles visible at t0.")]
level2, errors = traffic(key, mode)
st.sidebar.caption(f"{info['vehicles']} vehicles, {info['duration_s'] / 60:.1f} min, {len(info['arms'])} zones.")
if info["dataset"] in ("exiD", "uniD", "CVUTD"):
    st.sidebar.info("Transfer: model trained on another dataset, applied without retraining.")
if info["dataset"] == "CVUTD":
    st.sidebar.warning("CVUTD: the tracks come from a detector and tracker and are not error-free. Background warped onto metres: "
                       + info.get("background_note", "first video frame, the boxes are burned into the video") + ".")

st.markdown(INTRO)
with st.expander("Glossary"):
    st.markdown(GLOSSARY)

t0_values = np.sort(samples.t0_s.unique())
t0_values = t0_values[t0_values >= 15]                   # traffic variables are evaluated from t0 = 15 s on
if st.session_state.get("key") != key:
    st.session_state.update(key=key, t0=int(t0_values[min(30, len(t0_values) - 1)]), zone=0, vehicle=None, last_click=None)
if "clicked_t0" in st.session_state:                      # a click on the map reports the moment shown; set before the slider exists
    st.session_state["t0"] = st.session_state.pop("clicked_t0")
tab_map, tab_ts, tab_err, tab_sens = st.tabs(["Map", "Time series", "Accuracy", "Worse input data"])

with tab_ts:
    st.caption("One traffic variable of one zone over the recording. Each point is the value for the window t0 … t0 + h: "
               "**grey** = actual, **green** = predicted at t0, **blue** = naive guess. Closer to the grey line is better.")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    arm = c1.selectbox("Zone", range(len(info["arms"])), index=st.session_state.get("zone", 0),
                       format_func=lambda a: labels[a])
    hz = c2.select_slider("Horizon h [s]", options=info["horizons_s"], value=5, key="ts_h")
    value = c3.selectbox("Traffic variable", list(VALUES))
    smooth = c4.checkbox("Smooth (30 s)", True, help="Moving average; shows the level but hides that the naive guess comes h seconds late.")
    lines_available = [l for l in ORDER if l in set(level2.label)]
    shown = st.multiselect("Lines", lines_available, default=[l for l in ["actual", MAIN, "naive: last h s repeated"] if l in lines_available])
    g = level2[(level2.arm == arm) & (level2.horizon_s == hz) & level2.label.isin(shown)].sort_values("t0_s")
    if smooth:
        g = g.assign(**{VALUES[value]: g.groupby("label")[VALUES[value]].transform(lambda s: s.rolling(30, min_periods=1, center=True).mean())})
    fig = px.line(g, x="t0_s", y=VALUES[value], color="label", color_discrete_map=COLORS, labels={"t0_s": "t0 [s]", VALUES[value]: value, "label": ""})
    fig.update_traces(line_width=3, selector={"name": "actual"})
    fig.add_vline(x=st.session_state["t0"], line_dash="dot", line_color="grey")
    st.plotly_chart(fig, width="stretch")

with tab_err:
    st.caption("Average error over the whole test set of this dataset, per horizon. **Lower is better.**")
    value_e = st.radio("Traffic variable", list(MAE), horizontal=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(errors, x="horizon_s", y=MAE[value_e], color="label", markers=True, color_discrete_map=COLORS,
                            labels={"horizon_s": "horizon h [s]", MAE[value_e]: f"mean error, {value_e}", "label": ""},
                            title=f"Level 2: error of the predicted {value_e.split(' [')[0]}"), width="stretch")
    c1.caption("If the green line is below the blue one, the prediction beats the naive guess." if mode == "all" else
               "Prediction alone against the actual values of the same vehicles. The naive guess is missing: it repeats what all "
               "vehicles did and cannot be limited to the vehicles visible at t0.")
    c2.plotly_chart(px.line(level1, x="horizon_s", y="FDE_m", color="model", markers=True, log_y=True, color_discrete_map=COLORS,
                            labels={"horizon_s": "horizon h [s]", "FDE_m": "distance after h seconds [m]", "model": ""},
                            title="Level 1: position error of single vehicles (FDE)"), width="stretch")
    c2.caption("Distance between predicted and actual position after h seconds, averaged over all vehicles still visible. "
               "The naive guess predicts no paths, so it has no Level 1 value.")

with tab_sens:
    st.markdown("**How much worse do the results get if the input is not perfect?** A real camera system delivers slightly wrong "
                "positions. Here random noise of a fixed strength (standard deviation σ in metres) is added to the observed positions "
                "of every test vehicle at the inD test intersection (Aseag); the unchanged models predict from these noisy inputs. "
                "The levels are chosen on purpose, from perfect data (0) to strong noise (0.5 m). For comparison: the real CVUTD "
                "tracks scatter by about 1 cm (median). Lower is better.")
    noise_file = DASH.parent / "sensitivity_noise.csv"
    if not noise_file.exists():
        st.info("Run Section 8 of inD_prediction_notebook.ipynb first.")
    else:
        noise = pd.read_csv(noise_file)
        hz_s = st.radio("Horizon h [s]", sorted(noise.horizon_s.unique()), horizontal=True, key="sens_h")
        n = noise[noise.horizon_s == hz_s]
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(n[n.model != "naive (clean data)"], x="sigma_m", y="FDE [m]", color="model", markers=True, log_y=True,
                                color_discrete_map=COLORS, labels={"sigma_m": "position noise σ [m]", "FDE [m]": "distance after h seconds [m]", "model": ""},
                                title="Level 1: position error of single vehicles"), width="stretch")
        c1.caption("The trajectories suffer a lot: a few centimetres of noise already distort the speed estimated from the last 0.4 s.")
        c2.plotly_chart(px.line(n, x="sigma_m", y="density MAE [veh/km]", color="model", markers=True,
                                color_discrete_map={**COLORS, "naive (clean data)": "#1f77b4"},
                                labels={"sigma_m": "position noise σ [m]", "density MAE [veh/km]": "mean error, density [veh/km]", "model": ""},
                                title="Level 2: error of the predicted density (with inflow)"), width="stretch")
        c2.caption("The traffic variables are more robust: even with noisy input the prediction stays below the naive guess on clean data (blue).")

def zone_panel(col, name, w, h, history):
    """Values of the clicked zone for the next h seconds: actual vs. every model and the naive guess, with the GRU error now
    and so far (history = this zone and horizon from the start up to t0)."""
    col.markdown(f"**Zone {name}**, next {h} s")
    rows = w.set_index("label")
    for label, c in VALUES.items():
        true = rows[c].get("actual", np.nan)
        pred = rows[c].get(MAIN, np.nan)
        so_far = wape(history, c)
        if pd.isna(pred):
            col.metric(f"{label} (GRU)", "–")
        else:
            # starts with the signed error, so the arrow points the right way; % only where the actual value is not 0
            now = None if pd.isna(true) else f"{pred - true:+.0f}" + (f" ({(pred - true) / true:+.0%})" if true > 0 else "") + f" vs. actual {true:.0f}"
            col.metric(f"{label} (GRU)", f"{pred:.0f}", now, delta_color="off")
        col.caption("error so far: " + ("–" if pd.isna(so_far) else f"{so_far:.0f} %"),
                    help="All windows of this zone and horizon from the start up to t0: sum of |predicted − actual| divided by the "
                         "sum of the actual values (a % per window would divide by 0 for empty zones).")
    table = rows.loc[[l for l in ORDER if l in rows.index], list(VALUES.values())]
    table.columns = [c.split(" [")[0] for c in VALUES]
    col.dataframe(table.round(0), width="stretch")
    col.caption("Click a yellow dot on the map to choose another zone (the time series tab follows the choice), or a vehicle.")


def vehicle_card(col, tid, t0, h):
    """The clicked vehicle at t0: class, size, motion, time in the image, zone and each model's position error after h s."""
    track = tracks[tracks.trackId == tid]
    now = track[np.isclose(track.t_s, t0)]
    col.markdown(f"**Vehicle {tid}**, at t0 = {t0} s")
    if now.empty:
        col.info("Not in the image at this t0. Click a vehicle or a yellow zone dot on the map.")
        return
    v = now.iloc[0]
    fmt = lambda x, f, unit: "–" if pd.isna(x) else f"{x:{f}} {unit}"
    zone = zone_of(info["arms"], v.xCenter, v.yCenter, v.heading)
    facts = {"class": CLASSES.get(v["class"], (v["class"],))[0],
             "length × width": "–" if not (v.length > 0 and v.width > 0) else f"{v.length:.1f} × {v.width:.1f} m",
             "speed": fmt(v.speed_kmh, ".0f", "km/h"), "acceleration": fmt(v.acc_mps2, "+.1f", "m/s²"),
             "in the image for": f"{t0 - track.t_s.min():.0f} s", "zone": "–" if zone is None else labels[zone]}
    col.table(pd.Series(facts, name="").to_frame())
    i = np.flatnonzero((samples.trackId.to_numpy() == tid) & (samples.t0_s.to_numpy() == t0))
    if not len(i):
        col.caption("No prediction: visible for less than 0.4 s at t0.")
    else:
        n = int(h * info["rate_hz"])
        true = paths["fut"][i[0], n - 1]
        err = {m: np.linalg.norm(paths[m][i[0], n - 1] - true) for m in available}
        col.table(pd.Series({m: fmt(e, ".1f", "m") for m, e in err.items()}, name=f"error after {h} s").to_frame())
        col.caption(f"Distance between predicted and actual position after {h} s; – = the vehicle has left the image by then.")
    col.caption("Click a yellow dot on the map to see a zone again.")


with tab_map:
    @st.fragment
    def map_view():
        options = [int(v) for v in t0_values]
        c1, c2 = st.columns([5, 2])
        t0 = c1.select_slider("Time t0 [s]", options=options, key="t0")
        h = c2.select_slider("Horizon h [s]", options=info["horizons_s"], value=5, key="map_h")
        w = level2[(level2.t0_s == t0) & (level2.horizon_s == h)]
        sel, vehicle = st.session_state.get("zone", 0), st.session_state.get("vehicle")
        c_map, c_card = st.columns([3, 1])
        frames = [t for t in options if t0 <= t <= t0 + ANIMATION_S]
        event = c_map.plotly_chart(map_figure(key, info, tracks, samples, paths, frames, h, models, sel if vehicle is None else None, vehicle),
                                   width="stretch", key="map", on_select="rerun", selection_mode="points")
        # the selection stays set over reruns, so only a new click counts
        clicked = [p["customdata"] for p in event.selection.points if isinstance(p.get("customdata"), list)]
        if clicked and clicked[0] != st.session_state.get("last_click"):
            kind, ident, t = clicked[0]
            st.session_state.update(last_click=clicked[0], clicked_t0=int(t))
            # one card at a time: a zone click replaces the vehicle card and the other way round
            if kind == "zone":
                st.session_state.update(zone=int(ident), vehicle=None)
            else:
                st.session_state["vehicle"] = int(ident)
            st.rerun()                                      # whole app, so the time series follows the clicked zone
        if vehicle is None:
            zone_panel(c_card, labels[sel], w[w.arm == sel], h, level2[(level2.arm == sel) & (level2.horizon_s == h) & (level2.t0_s <= t0)])
        else:
            vehicle_card(c_card, vehicle, t0, h)
        st.caption(f"**▶** under the map plays the next {ANIMATION_S // 60} min from t0 in the browser; the panel on the right and "
                   "the table below belong to t0. Clicking a zone dot or a vehicle sets t0 to the moment shown. "
                   "Boxes: **blue** = car, **orange** = truck / bus; dot in the box: **white** = with prediction, **red** = visible too "
                   "briefly for a prediction. **White** line = observed path, **coloured** = predicted path, **pink dotted** = actual path.")
        st.markdown(f"**Next {h} s per zone: prediction vs. actual** (belongs to the current t0)")
        st.dataframe(zone_summary_table(w, info["arms"]), width="stretch")

    map_view()
