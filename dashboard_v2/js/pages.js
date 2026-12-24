// Time series page (one traffic variable of one zone over the recording) and accuracy page (errors per horizon and
// with noisy input).
import { state, set, wape } from "./store.js";
import { barLine, lineChart, legend } from "./charts.js";
import { el, segmented, fmt, signed, smooth, VALUES, COLORS, DASHES, NAMES, VARIANTS, MODELS } from "./util.js";

const SMOOTH_S = 30;
const INFLOW_COLOR = "#6a7282";          // not a model: neutral grey
const WINDOW_S = 60;                     // bars of the last 60 s up to t0; t0 at the right edge, so the bars move left while playing

const control = (label, node) => el("div", { class: "control" }, el("span", { class: "control-label" }, label), node);

export function seriesControls(root, data) {
  const sc = data.scene;
  const models = Object.keys(VARIANTS[state.mode]).filter((n) => n !== "actual");
  root.replaceChildren(
    control("Zone", segmented(sc.arms.map((arm, a) => [a, arm.label]), state.vehicle == null ? state.zone : state.zone, (zone) => set({ zone, vehicle: null }))),
    control("Variable", segmented(Object.entries(VALUES).map(([k, v]) => [k, v.label]), state.tsValue, (tsValue) => set({ tsValue }))),
    control("Bars", segmented(models.map((m) => [m, `<i class="sw" style="background:${COLORS[m]}"></i>${NAMES[m]}`]), state.barModel, (barModel) => set({ barModel }))),
    control("Smooth", segmented([[false, "off"], [true, `${SMOOTH_S} s`]], state.tsSmooth, (tsSmooth) => set({ tsSmooth }),
      { label: "Moving average; shows the level but hides that the naive guess comes h seconds late." })),
  );
}

export function seriesChart(root, data) {
  const { mode, h, zone, tsValue, barModel, tsSmooth, t0 } = state;
  const all = data.level2.t0_s, unit = VALUES[tsValue].unit;
  let actual = data.values(mode, "actual", h, zone, tsValue), bars = data.values(mode, barModel, h, zone, tsValue);
  let naive = mode === "all" && barModel !== "naive" ? data.values(mode, "naive", h, zone, tsValue) : null;
  if (!actual || !bars) { root.replaceChildren(el("p", { class: "empty" }, "No values for this zone.")); return; }
  const i = data.l2Index.get(t0) ?? 0;
  const soFar = wape(bars, actual, i), total = wape(bars, actual, all.length - 1);
  if (tsSmooth) [actual, bars, naive] = [actual, bars, naive].map((v) => v && smooth(v, SMOOTH_S));
  const lo = Math.max(0, i - WINDOW_S + 1), hi = i + 1;
  const cut = (v) => v && v.slice(lo, hi);

  const title = `${VALUES[tsValue].label} in zone ${data.scene.arms[zone].label}`;
  // containers keep the chart height while it is redrawn, so the page does not get shorter and scroll back up
  const chart = el("div", { class: "chart-box", style: "min-height:340px" });
  const overview = el("div", { class: "overview", style: "min-height:44px" });
  root.replaceChildren(
    el("div", { class: "card-head" },
      el("div", {}, el("div", { class: "eyebrow" }, `[■] TIME SERIES · NEXT ${h} s`), el("h2", {}, title, el("span", { class: "unit" }, ` ${unit}`))),
      el("div", { class: "kpis" },
        el("div", { class: "kpi" }, el("span", {}, "error up to t0"), el("b", {}, soFar == null ? "–" : `${fmt(soFar)} %`)),
        el("div", { class: "kpi" }, el("span", {}, "whole recording"), el("b", {}, total == null ? "–" : `${fmt(total)} %`)))),
    legend([{ name: "actual", color: COLORS.actual, strong: true }, { name: `predicted ${NAMES[barModel]}`, color: COLORS[barModel] },
      ...(naive ? [{ name: "naive: last h s repeated", color: "#8f8f8f", dash: [3, 3] }] : [])]),
    chart, overview,
    el("p", { class: "hint" }, "Each bar is the value for the window t0 … t0 + h as predicted at t0; the black line is what actually happened. "
      + "Shown: the last minute up to t0. Click the chart or the strip below to move t0. Error = sum |predicted − actual| / sum actual."));
  barLine(chart, { t0s: all.slice(lo, hi), bars: cut(bars), line: cut(actual), naive: cut(naive), color: COLORS[barModel], name: NAMES[barModel],
    marker: t0, height: 340, unit, domain: [t0 - WINDOW_S + 1, t0], onPick: (t) => set({ t, playing: false }) });
  overviewStrip(overview, all, actual, lo, hi, t0);
}

export function inflowChart(root, data) {
  const { h, zone, tsValue, tsSmooth, t0 } = state;
  const head = el("div", { class: "eyebrow" }, `[◐] INFLOW ESTIMATE · NEXT ${h} s`);
  if (tsValue === "speed") {
    root.replaceChildren(head, el("p", { class: "empty" }, "Inflow is estimated for density and flow only; speed is an average, not a sum over vehicles."));
    return;
  }
  const all = data.level2.t0_s, unit = VALUES[tsValue].unit;
  let { estimate, actual } = data.inflow(h, zone, tsValue);
  if (!estimate || !actual) { root.replaceChildren(head, el("p", { class: "empty" }, "No values for this zone.")); return; }
  const i = data.l2Index.get(t0) ?? 0;
  const soFar = wape(estimate, actual, i), total = wape(estimate, actual, all.length - 1);
  const both = estimate.map((v, k) => (v == null || actual[k] == null ? null : v - actual[k])).filter((v) => v != null);
  const bias = both.length ? both.reduce((a, b) => a + b, 0) / both.length : null;
  if (tsSmooth) [estimate, actual] = [estimate, actual].map((v) => smooth(v, SMOOTH_S));
  const lo = Math.max(0, i - WINDOW_S + 1), hi = i + 1;
  const chart = el("div", { class: "chart-box", style: "min-height:220px" });
  root.replaceChildren(
    el("div", { class: "card-head" },
      el("div", {}, head, el("h2", {}, `Vehicles not yet visible at t0, zone ${data.scene.arms[zone].label}`, el("span", { class: "unit" }, ` ${unit}`))),
      el("div", { class: "kpis" },
        el("div", { class: "kpi" }, el("span", {}, "error up to t0"), el("b", {}, soFar == null ? "–" : `${fmt(soFar)} %`)),
        el("div", { class: "kpi" }, el("span", {}, "whole recording"), el("b", {}, total == null ? "–" : `${fmt(total)} %`)),
        el("div", { class: "kpi", title: "Mean of estimate − actual over the whole recording; below 0 = estimate too low" },
          el("span", {}, "bias"), el("b", {}, bias == null ? "–" : signed(bias, Math.abs(bias) < 10 ? 1 : 0))))),
    legend([{ name: "actual inflow", color: COLORS.actual, strong: true }, { name: "estimate (notebook rule)", color: INFLOW_COLOR }]),
    chart,
    el("p", { class: "hint" }, "What vehicles that appear only after t0 add to the window t0 … t0 + h. Bars = the notebook's estimate (\"+inflow\" minus the "
      + "prediction alone), black line = what they actually added (all vehicles minus those visible at t0). Changes with the estimate in the notebook."));
  barLine(chart, { t0s: all.slice(lo, hi), bars: estimate.slice(lo, hi), line: actual.slice(lo, hi), color: INFLOW_COLOR, name: "estimate",
    marker: t0, height: 220, unit, domain: [t0 - WINDOW_S + 1, t0], onPick: (t) => set({ t, playing: false }) });
}

// whole recording as a small line with the shown window; click or drag to move t0
function overviewStrip(root, t0s, actual, lo, hi, t0) {
  const width = Math.max(root.clientWidth, 200), height = 44, x0 = 44, x1 = width - 12;
  const max = Math.max(1, ...actual.filter((v) => v != null));
  const px = (t) => x0 + ((t - t0s[0]) / (t0s[t0s.length - 1] - t0s[0])) * (x1 - x0);
  const py = (v) => height - 6 - (v / max) * (height - 12);
  let d = "", pen = false;
  t0s.forEach((t, i) => { if (actual[i] == null) { pen = false; return; } d += `${pen ? "L" : "M"}${px(t).toFixed(1)},${py(actual[i]).toFixed(1)}`; pen = true; });
  const winX = px(t0s[lo]), winW = px(t0s[hi - 1]) - winX;
  root.innerHTML = `<svg width="${width}" height="${height}" class="chart">
    <rect x="${x0}" y="0" width="${x1 - x0}" height="${height}" fill="#fafafa" stroke="#e5e5e5"/>
    <rect x="${winX}" y="0" width="${Math.max(winW, 2)}" height="${height}" fill="rgba(10,10,10,0.08)" stroke="#0a0a0a"/>
    <path d="${d}" fill="none" stroke="#0a0a0a" stroke-width="1"/>
    <line x1="${px(t0)}" x2="${px(t0)}" y1="0" y2="${height}" stroke="#0a0a0a" stroke-width="2"/>
    <text x="${x0 - 8}" y="${height / 2}" class="tick" text-anchor="end" dominant-baseline="middle">all</text></svg>`;
  const pick = (e) => {
    const r = root.getBoundingClientRect(), t = t0s[0] + ((e.clientX - r.left - x0) / (x1 - x0)) * (t0s[t0s.length - 1] - t0s[0]);
    set({ t: Math.round(Math.min(Math.max(t, t0s[0]), t0s[t0s.length - 1])), playing: false });
  };
  root.onpointerdown = (e) => { root.setPointerCapture(e.pointerId); pick(e); root.onpointermove = pick; };
  root.onpointerup = () => { root.onpointermove = null; };
}

// The table of the task: per horizon and model ADE, FDE (Level 1) and the speed, flow and density MAE (Level 2).
// Level 2 follows the header switch; the best value per horizon and column is bold.
function summaryTable(sc, mode) {
  const names = Object.keys(VARIANTS[mode]).filter((n) => n !== "actual");
  const columns = [["ADE", "m", (n, h) => sc.level1.find((r) => r.model === n && r.horizon_s === h)?.ADE_m],
    ["FDE", "m", (n, h) => sc.level1.find((r) => r.model === n && r.horizon_s === h)?.FDE_m],
    ...Object.entries(VALUES).map(([k, v]) => [`${v.label} MAE`, v.unit,
      (n, h) => sc.errors[mode].find((r) => r.variant === VARIANTS[mode][n] && r.horizon_s === h)?.[`${k} [${v.unit}] MAE`]])];
  const body = sc.horizons_s.flatMap((h) => {
    const values = names.map((n) => columns.map(([, , get]) => get(n, h) ?? null));
    const best = columns.map((_, c) => Math.min(...values.map((v) => v[c]).filter((v) => v != null)));
    return names.map((n, i) => el("tr", { class: i === 0 ? "group" : "" },
      i === 0 ? el("th", { rowspan: names.length, class: "h" }, `${h} s`) : null,
      el("th", {}, el("i", { class: "sw", style: `background:${COLORS[n]}` }), NAMES[n]),
      ...values[i].map((v, c) => el("td", { class: v != null && v === best[c] ? "best" : "" }, v == null ? "–" : fmt(v, v < 10 ? 2 : v < 100 ? 1 : 0)))));
  });
  return el("div", { class: "card" },
    el("div", { class: "card-head slim" }, el("div", { class: "eyebrow" }, `[■] SUMMARY · ${mode === "all" ? "ALL VEHICLES" : "VISIBLE AT t0"}`)),
    el("div", { class: "table-scroll" }, el("table", { class: "data wide summary" },
      el("thead", {}, el("tr", {}, el("th", {}, "h"), el("th", {}, "model"),
        ...columns.map(([label, unit]) => el("th", {}, label, el("span", { class: "unit" }, ` ${unit}`))))),
      el("tbody", {}, body))),
    el("p", { class: "hint" }, "ADE / FDE: mean / final distance between predicted and actual position (Level 1, vehicles still visible). "
      + "MAE: mean absolute error of the traffic variables per zone and window (Level 2). Bold = best per horizon. "
      + (mode === "all" ? "The naive guess predicts no paths, so it has no ADE / FDE." : "Level 2 only over the vehicles visible at t0; no naive guess.")));
}

export function accuracyPage(root, data, sensitivity) {
  const { mode, accValue, sensH } = state, sc = data.scene, errors = sc.errors[mode];
  const names = Object.keys(VARIANTS[mode]).filter((n) => n !== "actual");
  const key = `${accValue} [${VALUES[accValue].unit}] MAE`;
  const l2 = names.map((n) => ({
    name: NAMES[n], color: COLORS[n], dash: DASHES[n], strong: n === "GRU",
    values: errors.filter((r) => r.variant === VARIANTS[mode][n]).map((r) => [r.horizon_s, r[key]]),
  }));
  const l1 = MODELS.filter((m) => sc.models.includes(m)).map((m) => ({
    name: m, color: COLORS[m], dash: DASHES[m], strong: m === "GRU",
    values: sc.level1.filter((r) => r.model === m).map((r) => [r.horizon_s, r.FDE_m]),
  }));

  const box = (h) => el("div", { class: "chart-box", style: `min-height:${h}px` });
  const c1 = box(280), c2 = box(280);
  const sections = [
    el("div", { class: "section-head" },
      el("div", {}, el("div", { class: "eyebrow" }, "[▲] ACCURACY"), el("h1", {}, "How good is the prediction?"),
        el("p", { class: "lead" }, `Average error over the whole test set of ${sc.dataset}, per horizon. Lower is better.`))),
    summaryTable(sc, mode),
    el("div", { class: "grid-2" },
      el("div", { class: "card" },
        el("div", { class: "card-head" }, el("div", {}, el("div", { class: "eyebrow" }, "LEVEL 2 · TRAFFIC VARIABLES"), el("h2", {}, `Error of the predicted ${VALUES[accValue].label.toLowerCase()}`)),
          segmented(Object.entries(VALUES).map(([k, v]) => [k, v.label]), accValue, (accValue) => set({ accValue }), { small: true })),
        legend(l2), c1,
        el("p", { class: "hint" }, mode === "all" ? "If GRU lies below naive, the prediction beats the naive guess."
          : "Prediction alone against the actual values of the same vehicles. The naive guess is missing: it repeats what all vehicles did and cannot be limited to the vehicles visible at t0.")),
      el("div", { class: "card" },
        el("div", { class: "card-head" }, el("div", {}, el("div", { class: "eyebrow" }, "LEVEL 1 · SINGLE VEHICLES"), el("h2", {}, "Position error after h seconds (FDE)"))),
        legend(l1), c2,
        el("p", { class: "hint" }, "Distance between predicted and actual position after h seconds, averaged over all vehicles still visible. Log scale. The naive guess predicts no paths."))),
  ];
  const draws = [() => lineChart(c1, l2, { xFormat: (v) => `${v} s`, xName: "h", xLabel: "horizon h", height: 280 }),
    () => lineChart(c2, l1, { log: true, xFormat: (v) => `${v} s`, xName: "h", xLabel: "horizon h", height: 280 })];

  if (sensitivity) {
    const horizons = [...new Set(sensitivity.map((r) => r.horizon_s))].sort((a, b) => a - b);
    const h = horizons.includes(sensH) ? sensH : horizons[0];
    const rows = sensitivity.filter((r) => r.horizon_s === h);
    const models = [...new Set(rows.map((r) => r.model))];
    const color = (m) => (m.startsWith("naive") ? COLORS.naive : COLORS[m] ?? "#555");
    const series = (col, skipNaive) => models.filter((m) => !(skipNaive && m.startsWith("naive"))).map((m) => ({
      name: m, color: color(m), dash: m.startsWith("naive") ? [4, 4] : DASHES[m], strong: m === "GRU",
      values: rows.filter((r) => r.model === m).map((r) => [r.sigma_m, r[col]]),
    }));
    const s1 = series("FDE [m]", true), s2 = series("density MAE [veh/km]", false);
    const c3 = box(260), c4 = box(260);
    sections.push(
      el("div", { class: "section-head" },
        el("div", {}, el("div", { class: "eyebrow" }, "[◐] WORSE INPUT DATA"), el("h1", {}, "What if the positions are noisy?"),
          el("p", { class: "lead" }, "A real camera system delivers slightly wrong positions. Random noise of a fixed strength (standard deviation σ) is added to the "
            + "observed positions of every test vehicle at the inD test intersection (Aseag); the unchanged models predict from these noisy inputs. "
            + "For comparison: the real CVUTD tracks scatter by about 1 cm (median). Always inD, independent of the recording chosen above.")),
        control("Horizon", segmented(horizons.map((v) => [v, `${v} s`]), h, (sensH) => set({ sensH })))),
      el("div", { class: "grid-2" },
        el("div", { class: "card" }, el("div", { class: "card-head" }, el("div", {}, el("div", { class: "eyebrow" }, "LEVEL 1"), el("h2", {}, "Position error of single vehicles"))),
          legend(s1), c3, el("p", { class: "hint" }, "The trajectories suffer a lot: a few centimetres of noise already distort the speed estimated from the last 0.4 s.")),
        el("div", { class: "card" }, el("div", { class: "card-head" }, el("div", {}, el("div", { class: "eyebrow" }, "LEVEL 2"), el("h2", {}, "Error of the predicted density (with inflow)"))),
          legend(s2), c4, el("p", { class: "hint" }, "The traffic variables are more robust: even with noisy input the prediction stays below the naive guess on clean data."))));
    draws.push(() => lineChart(c3, s1, { log: true, xFormat: (v) => `${v} m`, xName: "σ", xLabel: "position noise σ", height: 260 }),
      () => lineChart(c4, s2, { xFormat: (v) => `${v} m`, xName: "σ", xLabel: "position noise σ", height: 260 }));
  }
  root.replaceChildren(...sections);
  draws.forEach((d) => d());
}
