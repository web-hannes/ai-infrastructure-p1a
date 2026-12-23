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
      el("p", { class: "empty" }, "Not in the image at this t0. Click a vehicle or a zone on the map."));
    return;
  }
  const v = data.row(r), zone = data.zoneOf(v.x, v.y, v.heading);
  const facts = [
    ["class", CLASS_NAMES[v.cls]],
    ["length × width", v.length > 0 && v.width > 0 ? `${fmt(v.length, 1)} × ${fmt(v.width, 1)} m` : "–"],
    ["speed", v.speed == null ? "–" : `${fmt(v.speed)} km/h`],
    ["acceleration", v.acc == null ? "–" : `${signed(v.acc, 1)} m/s²`],
    ["in the image for", `${fmt(t0 - data.firstTime(id))} s`],
    ["zone", zone == null ? "–" : sc.arms[zone].label],
  ];
  const i = data.samplesAt(t0).find((s) => data.samples.trackId[s] === id);
  let errors;
  if (i == null) errors = el("p", { class: "empty" }, "No prediction: visible for less than 0.4 s at t0.");
  else {
    const n = h * sc.rate_hz - 1, truth = data.point(i, 0, n);
    const err = sc.models.map((m) => {
      const p = data.point(i, sc.series.indexOf(m), n);
      return [m, truth && p ? Math.hypot(p[0] - truth[0], p[1] - truth[1]) : null];
    });
    const max = Math.max(1, ...err.map(([, e]) => e ?? 0));
    errors = el("div", { class: "hbars" }, err.map(([m, e]) => el("div", { class: "hbar" },
      el("span", { class: "hbar-name" }, m),
      el("span", { class: "hbar-track" }, el("span", { style: `width:${e == null ? 0 : (100 * e) / max}%;background:${COLORS[m]}` })),
      el("b", {}, e == null ? "–" : `${fmt(e, 1)} m`))));
  }
  root.replaceChildren(
    head("●", { kicker: "VEHICLE", name: `${CLASS_NAMES[v.cls]} ${id}` }, `at t0 = ${t0} s`, close),
    el("dl", { class: "facts" }, facts.flatMap(([k, val]) => [el("dt", {}, k), el("dd", {}, val)])),
    el("div", { class: "panel-section" }, el("div", { class: "eyebrow" }, `[◇] POSITION ERROR AFTER ${h} s`), errors,
      el("p", { class: "hint" }, `Distance between predicted and actual position after ${h} s; – = the vehicle has left the image by then.`)));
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
