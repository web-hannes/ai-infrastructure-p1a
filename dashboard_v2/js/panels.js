// Right column of the map page: the selected zone (values for the next h seconds) or the selected vehicle,
// and the table of all zones below the map.
import { state, set, wape } from "./store.js";
import { barLine } from "./charts.js";
import { el, icon, fmt, signed, segmented, VALUES, COLORS, NAMES, VARIANTS, CLASS_NAMES } from "./util.js";

const HISTORY_S = 60;                    // the small charts show the last 60 s up to t0, t0 at the right edge

const head = (glyph, title, sub, onClose) => el("div", { class: "panel-head" },
  el("div", {}, el("div", { class: "panel-title" }, el("span", { class: "eyebrow" }, `[${glyph}] ${title.kicker}`), el("h2", {}, title.name)),
    el("div", { class: "sub" }, sub)),
  onClose ? el("button", { class: "icon-btn", title: "Back to the zone", "aria-label": "Close", onclick: onClose, html: icon("close") }) : null);

export function zonePanel(root, data) {
  const { mode, h, t0, zone, barModel } = state, sc = data.scene, arm = sc.arms[zone];
  const i = data.l2Index.get(t0);
  const blocks = Object.entries(VALUES).map(([key, { label, unit }]) => {
    const actual = data.values(mode, "actual", h, zone, key), pred = data.values(mode, barModel, h, zone, key);
    const a = actual?.[i], p = pred?.[i], err = p != null && a != null ? p - a : null;
    const soFar = actual && pred ? wape(pred, actual, i) : null;
    const lo = Math.max(0, i - HISTORY_S + 1);
    const chart = el("div", { class: "mini-chart" });
    const block = el("div", { class: "metric" },
      el("div", { class: "metric-label" }, `${label}`, el("span", {}, unit)),
      el("div", { class: "metric-row" },
        el("div", { class: "metric-value" }, el("i", { style: `background:${COLORS[barModel]}` }), fmt(p), el("small", {}, NAMES[barModel])),
        el("div", { class: "metric-side" },
          el("div", {}, "actual ", el("b", {}, fmt(a))),
          err == null ? null : el("div", { class: "delta" + (Math.abs(err) < 0.5 ? " ok" : "") },
            signed(err) + (a > 0 ? ` (${signed((100 * err) / a)} %)` : "")))),
      chart,
      el("div", { class: "metric-foot", title: "All windows of this zone and horizon from the start up to t0: sum of |predicted − actual| divided by the sum of the actual values (a % per window would divide by 0 for empty zones)." },
        "error so far ", el("b", {}, soFar == null ? "–" : `${fmt(soFar)} %`)));
    return { block, chart, draw: () => actual && pred && barLine(chart, {
      t0s: data.level2.t0_s.slice(lo, i + 1), bars: pred.slice(lo, i + 1), line: actual.slice(lo, i + 1),
      color: COLORS[barModel], name: NAMES[barModel], marker: t0, height: 86, compact: true, unit, domain: [t0 - HISTORY_S + 1, t0],
    }) };
  });

  const names = Object.keys(VARIANTS[mode]);
  const table = el("table", { class: "data" },
    el("thead", {}, el("tr", {}, el("th", {}, ""), ...Object.values(VALUES).map((v) => el("th", {}, v.label)))),
    el("tbody", {}, names.map((n) => el("tr", { class: n === "actual" ? "strong" : n === barModel ? "hl" : "" },
      el("th", {}, el("i", { class: "sw", style: `background:${COLORS[n]}` }), NAMES[n]),
      ...Object.keys(VALUES).map((k) => el("td", {}, fmt(data.valueAt(mode, n, h, zone, k, t0))))))));

  root.replaceChildren(
    head("■", { kicker: "ZONE", name: arm.label }, `next ${h} s from t0 = ${t0} s`),
    // which model the numbers and bars below show (shared with the time series page)
    el("div", { class: "panel-section panel-models" }, el("span", { class: "control-label" }, "Bars"),
      segmented(names.filter((n) => n !== "actual").map((m) => [m, `<i class="sw" style="background:${COLORS[m]}"></i>${NAMES[m]}`]),
        barModel, (v) => set({ barModel: v }), { small: true, label: "Model shown in the bars" })),
    ...blocks.map((b) => b.block),
    el("div", { class: "panel-section" }, el("div", { class: "eyebrow" }, "[◇] ALL MODELS AT t0"), table),
    el("p", { class: "hint" }, "Click a zone or a vehicle on the map. Bars = prediction, black line = actual, over the last 60 s."));
  blocks.forEach((b) => b.draw());
}

export function vehiclePanel(root, data) {
  const { t0, h, vehicle: id } = state, sc = data.scene;
  const close = () => set({ vehicle: null });
  const r = data.frame(Math.round(t0 * data.tracks.rate_hz)).get(id);
  if (r == null) {
    root.replaceChildren(head("●", { kicker: "VEHICLE", name: String(id) }, `t0 = ${t0} s`, close),
      el("div", { class: "panel-section" }, el("p", { class: "empty" }, "Currently not in the map")));
    return;
  }
  const v = data.row(r);
  const facts = [
    ["class", CLASS_NAMES[v.cls]],
    ["length × width", v.length > 0 && v.width > 0 ? `${fmt(v.length, 1)} × ${fmt(v.width, 1)} m` : "–"],
    ["speed", v.speed == null ? "–" : `${fmt(v.speed)} km/h`],
  ];
  // "now": the prediction made at this t0; "track": the mean over every t0 of this vehicle, constant while playing
  const n = h * sc.rate_hz, track = state.errScope === "track";
  const samples = track ? data.samples.trackId.flatMap((tid, s) => (tid === id ? [s] : []))
    : data.samplesAt(t0).filter((s) => data.samples.trackId[s] === id);
  const rows = meanErrors(data, samples, n);
  const count = Math.max(0, ...rows.map(([, e]) => e?.count ?? 0));
  const scope = el("div", { class: "err-switch" },
    segmented([["now", "this t0"], ["track", "whole track"]], state.errScope, (errScope) => set({ errScope }), { small: true, label: "Errors of" }),
    el("span", { class: "unit" }, track ? `mean over ${count} prediction${count === 1 ? "" : "s"} of this vehicle` : `prediction made at t0 = ${t0} s`));
  const ok = samples.length && count;
  const errors = !samples.length ? el("p", { class: "empty" }, "No prediction: visible for less than 0.4 s at t0.")
    : !count ? el("p", { class: "empty" }, `Not visible long enough to evaluate h = ${h} s.`)
    : errorBars(rows);
  root.replaceChildren(
    head("●", { kicker: "VEHICLE", name: `${CLASS_NAMES[v.cls]} ${id}` }, `at t0 = ${t0} s`, close),
    el("dl", { class: "facts" }, facts.flatMap(([k, val]) => [el("dt", {}, k), el("dd", {}, val)])),
    el("div", { class: "panel-section" }, el("div", { class: "eyebrow" }, `[◇] ERRORS OVER THE NEXT ${h} s`), scope, errors,
      ok ? el("p", { class: "hint" }, `ADE = mean distance over 0 … ${h} s, FDE = distance after ${h} s. along = predicted position ahead of or behind `
        + "the actual one in the driving direction at t0 (timing, e.g. braking), across = to its left or right (lane, turn), "
        + `Δv = predicted − actual speed at ${h} s.`) : null));
}

// Mean Level 1 errors per model over the given samples (vehicle × t0); a sample counts if the vehicle is still in the
// image after n steps. The heading at t0 is the one of the box, as in the notebook's level1.
export function meanErrors(data, samples, n) {
  const sc = data.scene, rate = data.tracks.rate_hz;
  const heading = samples.map((s) => data.tracks.heading[data.frame(Math.round(data.samples.t0_s[s] * rate)).get(data.samples.trackId[s])]);
  return sc.models.map((m) => {
    const all = samples.map((s, j) => trajectoryErrors(data, s, sc.series.indexOf(m), n, heading[j])).filter(Boolean);
    const mean = (k) => all.reduce((x, e) => x + e[k], 0) / all.length;
    return [m, all.length ? { ade: mean("ade"), fde: mean("fde"), lon: mean("lon"), lat: mean("lat"), dv: mean("dv"), count: all.length } : null];
  });
}

// One small bar chart per error: ADE / FDE as bars from 0, the signed errors as bars from a middle 0, so a model
// that predicts too short / too far, too far left / right or too slow / too fast shows at a glance.
export const ERROR_INFO = {
  ade: "Mean distance to the actual position",
  fde: "Distance to the actual position at the end",
  lon: "Ahead of or behind the actual position",
  lat: "Left or right of the actual position",
  dv: "Predicted minus actual speed",
};

export function errorBars(rows, { wide = false } = {}) {
  const metrics = [["ADE", "m", "ade", 1], ["FDE", "m", "fde", 1], ["along", "m", "lon", 1, ["behind", "ahead"]],
    ["across", "m", "lat", 1, ["left", "right"]], ["Δv", "km/h", "dv", 1, ["slower", "faster"]]];
  return el("div", { class: "err-blocks" + (wide ? " wide" : "") }, metrics.map(([label, unit, k, digits, sides]) => {
    const max = Math.max(1e-9, ...rows.map(([, e]) => Math.abs(e?.[k] ?? 0)));
    return el("div", { class: "err-block" + (sides ? " diverging" : "") },
      el("div", { class: "err-head", title: ERROR_INFO[k] }, el("b", { class: "info" }, label), el("span", { class: "unit" }, ` ${unit}`)),
      rows.map(([m, e]) => {
        const val = e ? e[k] : null, w = val == null ? 0 : (100 * Math.abs(val)) / max;
        // signed bars start at the middle 0 and grow towards their side
        const bar = el("span", { class: "hbar-fill", style: sides
          ? `width:${w / 2}%;left:${val < 0 ? 50 - w / 2 : 50}%;background:${COLORS[m]}` : `width:${w}%;background:${COLORS[m]}` });
        return el("div", { class: "hbar" }, el("span", { class: "hbar-name" }, m), el("span", { class: "hbar-track" }, bar),
          el("b", {}, val == null ? "–" : sides ? signed(val, digits) : fmt(val, digits)));
      }),
      // the meaning of both sides, under the bars and split at the middle 0
      sides ? el("div", { class: "hbar err-sides" }, el("span", {}),
        el("span", { class: "err-sides-track" }, el("span", {}, `← ${sides[0]}`), el("span", {}, `${sides[1]} →`)), el("span", {})) : null);
  }));
}

// Level 1 errors of one sample and model (as in the notebook's level1): ADE and FDE over the first n steps, and at
// step n the error along / across the heading at t0 and the speed error; null if the vehicle has left the image by then.
function trajectoryErrors(data, i, series, n, headingDeg) {
  const sc = data.scene, truth = [], pred = [];
  for (let k = 0; k < n; k++) {
    const t = data.point(i, 0, k), p = data.point(i, series, k);
    if (!t || !p) return null;
    truth.push(t); pred.push(p);
  }
  const dist = truth.map((t, k) => Math.hypot(pred[k][0] - t[0], pred[k][1] - t[1]));
  const a = (headingDeg * Math.PI) / 180, ex = pred[n - 1][0] - truth[n - 1][0], ey = pred[n - 1][1] - truth[n - 1][1];
  const speed = (q) => (n < 2 ? 0 : (Math.hypot(q[n - 1][0] - q[n - 2][0], q[n - 1][1] - q[n - 2][1]) * sc.rate_hz * 3.6));
  return {
    ade: dist.reduce((x, y) => x + y, 0) / n, fde: dist[n - 1],
    lon: ex * Math.cos(a) + ey * Math.sin(a),
    // positive = to the right of the driving direction (left drifts are drawn on the left); y pointing down mirrors the sides
    lat: (sc.y_down ? 1 : -1) * (-ex * Math.sin(a) + ey * Math.cos(a)),
    dv: speed(pred) - speed(truth),
  };
}

export function zoneTable(root, data) {
  const { mode, h, t0, barModel } = state, arms = data.scene.arms;
  const rows = Object.entries(VALUES).flatMap(([k, { label, unit }]) => [["actual", "actual"], [barModel, "predicted"]].map(([n, word]) =>
    el("tr", { class: n === "actual" ? "strong" : "" }, el("th", {}, `${label} ${word}`, el("span", { class: "unit" }, ` ${unit}`)),
      ...arms.map((_, a) => el("td", {}, fmt(data.valueAt(mode, n, h, a, k, t0)))))));
  root.replaceChildren(
    el("div", { class: "card-head slim" }, el("div", { class: "eyebrow" }, `[◇] ALL ZONES · NEXT ${h} s FROM t0 = ${t0} s · ${NAMES[barModel]} VS. ACTUAL`)),
    el("div", { class: "table-scroll" }, el("table", { class: "data wide" },
      el("thead", {}, el("tr", {}, el("th", {}, ""), ...arms.map((arm, a) => el("th", {
        class: "click" + (a === state.zone && state.vehicle == null ? " on" : ""), onclick: () => set({ zone: a, vehicle: null }) }, arm.label)))),
      el("tbody", {}, rows))));
}
