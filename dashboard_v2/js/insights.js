// Insights page: which paths each model predicts, and how often. Every path is moved to a common start point and turned
// so the vehicle drives to the right; paths ending in the same direction and distance are bundled into one line whose
// width shows how many paths it stands for.
import { state, set } from "./store.js";
import { el, svg, segmented, fmt, COLORS, MODELS } from "./util.js";
import { meanErrors, errorBars } from "./panels.js";

const ANGLE_BIN = 10;                               // degrees: bundles by direction of the end point …
const DIST_EDGES = [1, 5, 10, 20, 35, 60, 100];     // … and its distance [m]; below 1 m = standing
const TURN_DEG = 20;                                // end point more than 20° to the side = turn
const MAX_WIDTH = 8, MIN_WIDTH = 0.5;              // px, the most frequent bundle and a single path
const MIN_MOVE_M = 0.3;                            // below this the last 0.4 s give no reliable direction
const cache = new Map(), errorCache = new Map();

// paths of all samples whose actual future reaches h, in the vehicle frame (x = driving direction, y = left)
function vehiclePaths(data, h) {
  const key = `${data.scene.key}/${h}`;
  if (cache.has(key)) return cache.get(key);
  const sc = data.scene, rate = sc.rate_hz, n = h * rate, names = ["actual", ...MODELS.filter((m) => sc.models.includes(m))];
  const flip = sc.y_down ? -1 : 1;                  // y pointing down mirrors left and right
  const out = Object.fromEntries(names.map((nm) => [nm, []]));
  for (let i = 0; i < data.samples.trackId.length; i++) {
    if (!data.point(i, 0, n - 1)) continue;           // the actual future must reach h, so all panels show the same samples
    const id = data.samples.trackId[i], k0 = Math.round(data.samples.t0_s[i] * rate);
    const r = data.frame(k0).get(id), prev = data.frame(k0 - 2).get(id);
    if (r == null) continue;
    const x0 = data.samples.x0[i], y0 = data.samples.y0[i], t = data.tracks;
    // driving direction from the last 0.4 s (what the models see too); the box heading only for (almost) standing vehicles
    const moved = prev != null && Math.hypot(x0 - t.x[prev], y0 - t.y[prev]) > MIN_MOVE_M;
    const a = moved ? Math.atan2(y0 - t.y[prev], x0 - t.x[prev]) : (t.heading[r] * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
    names.forEach((nm, j) => {
      const series = j === 0 ? 0 : sc.series.indexOf(nm), path = new Float32Array(2 * (n + 1));
      for (let k = 0; k < n; k++) {
        const p = data.point(i, series, k);
        if (!p) return;
        const dx = p[0] - x0, dy = p[1] - y0;
        path[2 * k + 2] = dx * c + dy * s;
        path[2 * k + 3] = flip * (-dx * s + dy * c);
      }
      out[nm].push(path);
    });
  }
  // a detector heading can be off by 180° (CVUTD): turn a sample around if its actual path goes backwards
  const back = out.actual.map((p) => p[p.length - 2] < -1);
  for (const nm of names) out[nm].forEach((p, i) => { if (back[i]) for (let k = 0; k < p.length; k++) p[k] = -p[k]; });
  cache.set(key, out);
  return out;
}

function bundle(paths) {
  const groups = new Map(), stats = { standing: 0, straight: 0, left: 0, right: 0, total: paths.length };
  for (const p of paths) {
    const ex = p[p.length - 2], ey = p[p.length - 1], d = Math.hypot(ex, ey), deg = (Math.atan2(ey, ex) * 180) / Math.PI;
    if (d < DIST_EDGES[0]) { stats.standing++; continue; }
    stats[Math.abs(deg) <= TURN_DEG ? "straight" : deg > 0 ? "left" : "right"]++;
    const key = `${Math.round(deg / ANGLE_BIN)}/${DIST_EDGES.findIndex((e) => d < e)}`;
    if (!groups.has(key)) groups.set(key, { sum: new Float64Array(p.length), count: 0 });
    const g = groups.get(key);
    for (let k = 0; k < p.length; k++) g.sum[k] += p[k];
    g.count++;
  }
  const bundles = [...groups.values()].map((g) => ({ count: g.count, mean: g.sum.map((v) => v / g.count) })).sort((a, b) => a.count - b.count);
  return { bundles, stats };
}

function fan(container, name, results, maxCount) {
  const width = Math.max(container.clientWidth, 300), height = Math.max(260, Math.min(420, Math.round(width * 0.3)));
  const ox = 28, oy = height / 2;
  // the actual paths fill the graph (same scale for every model); predictions that go further are cut off
  let ahead = 10, side = 5;
  for (const b of results.actual.bundles)
    for (let k = 0; k < b.mean.length; k += 2) { ahead = Math.max(ahead, b.mean[k]); side = Math.max(side, Math.abs(b.mean[k + 1])); }
  const scale = Math.min((width - ox - 16) / ahead, (height / 2 - 12) / side);
  const px = (v) => ox + v * scale, py = (v) => oy - v * scale;
  // logarithmic width: single paths stay visible next to bundles of hundreds
  const widthOf = (count) => MIN_WIDTH + ((MAX_WIDTH - MIN_WIDTH) * Math.log(count)) / Math.log(Math.max(2, maxCount));
  const root = svg("svg", { width, height, class: "chart fan" });
  for (const r of [5, 10, 25, 50, 100, 200]) {        // distance rings, labelled at their top
    if (r * scale > width) break;
    root.append(svg("circle", { cx: ox, cy: oy, r: r * scale, class: "ring" }));
    if (r * scale > height / 2 - 4) continue;
    const t = svg("text", { x: ox + 4, y: oy - r * scale + 11, class: "tick" });
    t.textContent = `${r} m`;
    root.append(t);
  }
  root.append(svg("line", { x1: ox, x2: width, y1: oy, y2: oy, class: "grid" }));
  const draw = (nm, color, opacity) => {
    const total = results[nm].stats.total;
    for (const b of results[nm].bundles) {
      const d = [];
      for (let k = 0; k < b.mean.length; k += 2) d.push(`${k ? "L" : "M"}${px(b.mean[k]).toFixed(1)},${py(b.mean[k + 1]).toFixed(1)}`);
      const line = svg("path", { d: d.join(""), fill: "none", stroke: color, "stroke-width": widthOf(b.count).toFixed(2), "stroke-linecap": "round", "stroke-linejoin": "round", opacity });
      const title = svg("title");
      title.textContent = `${nm}: ${b.count} paths (${fmt((100 * b.count) / total, 1)} %)`;
      line.append(title);
      root.append(line);
    }
  };
  if (name !== "actual") draw("actual", "#0a0a0a", 0.14);    // the actual paths faintly behind, for comparison
  draw(name, COLORS[name], 0.85);
  root.append(svg("path", { d: `M${ox - 16},${oy - 6}l8,6l-8,6`, fill: "none", stroke: "#0a0a0a", "stroke-width": 1.75 }));
  container.replaceChildren(root);
}

export function insightsPage(root, data) {
  const h = state.h, sc = data.scene, paths = vehiclePaths(data, h);
  const names = Object.keys(paths), results = Object.fromEntries(names.map((nm) => [nm, bundle(paths[nm])]));
  const name = names.includes(state.insModel) ? state.insModel : "GRU";
  const total = paths.actual.length;
  const maxCount = Math.max(1, ...names.flatMap((nm) => results[nm].bundles.map((b) => b.count)));
  const s = results[name].stats, pct = (v) => `${fmt((100 * v) / Math.max(1, s.total))} %`;

  const box = el("div", { class: "fan-box" });
  root.replaceChildren(
    el("div", { class: "section-head" },
      el("div", {}, el("div", { class: "eyebrow" }, "[◇] INSIGHTS"), el("h1", {}, "Which paths does each model predict?"),
        el("p", { class: "lead" }, `All ${fmt(total)} vehicles of ${sc.dataset} · ${String(sc.recording).padStart(2, "0")} whose actual path lasts at least ${h} s, `
          + "moved to one start point and turned so they drive to the right. Paths ending in the same direction (10°) and distance band are drawn as one line; "
          + "the wider the line, the more paths it stands for (logarithmic). Vehicles that move less than 1 m are left out of the graph."))),
    el("div", { class: "controls" },
      el("div", { class: "control" }, el("span", { class: "control-label" }, "Model"),
        segmented(names.map((nm) => [nm, `<i class="sw" style="background:${COLORS[nm]}"></i>${nm}`]), name, (insModel) => set({ insModel }))),
      el("div", { class: "control" }, el("span", { class: "control-label" }, "Horizon"),
        segmented(sc.horizons_s.map((v) => [v, `${v} s`]), h, (v) => set({ h: v })))),
    el("div", { class: "card" },
      el("div", { class: "card-head" },
        el("div", {}, el("div", { class: "eyebrow" }, `[◇] PATHS AFTER ${h} s`), el("h2", {}, name === "actual" ? "What vehicles actually did" : `Predicted by ${name}`,
          el("span", { class: "unit" }, name === "actual" ? "" : " · actual paths in light grey behind"))),
        el("div", { class: "kpis" }, ...[["straight", s.straight], ["left", s.left], ["right", s.right], ["standing", s.standing]].map(([k, v]) =>
          el("div", { class: "kpi" }, el("span", {}, k), el("b", {}, pct(v)))))),
      box),
    errorCard(data, h));
  fan(box, name, results, maxCount);
}

// The vehicle card's error charts, averaged over every vehicle and every t0 of the recording (the test part shown here)
function errorCard(data, h) {
  const sc = data.scene, key = `${sc.key}/${h}`;
  if (!errorCache.has(key)) errorCache.set(key, meanErrors(data, data.samples.trackId.map((_, s) => s), h * sc.rate_hz));
  const rows = errorCache.get(key), count = Math.max(0, ...rows.map(([, e]) => e?.count ?? 0));
  return el("div", { class: "card" },
    el("div", { class: "card-head" },
      el("div", {}, el("div", { class: "eyebrow" }, `[■] ERRORS OVER THE NEXT ${h} s · ALL VEHICLES`),
        el("h2", {}, "Does a model predict too short, too far or too fast?")),
      el("div", { class: "kpis" }, el("div", { class: "kpi" }, el("span", {}, "predictions"), el("b", {}, fmt(count))))),
    errorBars(rows, { wide: true }),
    el("p", { class: "hint" }, `Mean over all ${fmt(count)} predictions (every vehicle at every t0) of ${sc.dataset} · ${String(sc.recording).padStart(2, "0")} `
      + `whose vehicle is still in the image after ${h} s. ADE / FDE = mean / final distance. along, across and Δv are signed means, so they show a `
      + "systematic tendency: ahead = predicted too far, faster = predicted too fast, left / right = drifts to one side."));
}
