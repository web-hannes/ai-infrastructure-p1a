// SVG charts: bars (prediction) under a thick black line (actual), and line charts with markers.
import { svg, el, linear, logScale, niceTicks, logTicks, fmt, COLORS, DASHES } from "./util.js";

const INK = "#0a0a0a";
const MARGIN = { top: 12, right: 12, bottom: 26, left: 44 };

function frame(container, height) {
  const width = Math.max(container.clientWidth, 200);
  const root = svg("svg", { width, height, viewBox: `0 0 ${width} ${height}`, class: "chart" });
  container.replaceChildren(root);
  return { root, width, height, x0: MARGIN.left, x1: width - MARGIN.right, y0: height - MARGIN.bottom, y1: MARGIN.top };
}

function yAxis(f, y, ticks, format = (v) => fmt(v)) {
  for (const t of ticks) {
    const py = y(t);
    f.root.append(svg("line", { x1: f.x0, x2: f.x1, y1: py, y2: py, class: "grid" }));
    const label = svg("text", { x: f.x0 - 8, y: py, class: "tick", "text-anchor": "end", "dominant-baseline": "middle" });
    label.textContent = format(t);
    f.root.append(label);
  }
}

function xLabel(f, x, v, text) {
  const t = svg("text", { x: x(v), y: f.y0 + 16, class: "tick", "text-anchor": "middle" });
  t.textContent = text;
  f.root.append(t);
}

function tooltip(container) {
  let tip = container.parentElement.querySelector(":scope > .chart-tip");
  if (!tip) { tip = el("div", { class: "chart-tip", hidden: true }); container.parentElement.append(tip); }
  container.parentElement.style.position = "relative";
  return tip;
}

/**
 * Bars = predicted value per t0, thick black line = actual value, optional dotted naive line.
 * opts: { t0s, bars, line, naive, color, marker (t0), height, onPick(t0), unit, compact,
 *         domain: [first, last] t0 of the x axis (default: the data; a wider domain leaves the rest empty) }
 */
export function barLine(container, opts) {
  const { t0s, bars, line, naive, color, marker, height = 260, onPick, unit = "", compact = false } = opts;
  const [d0, d1] = opts.domain ?? [t0s[0], t0s[t0s.length - 1]];
  const f = frame(container, height);
  if (compact) { f.x0 = 30; f.y0 = height - 18; }
  const all = [...bars, ...line, ...(naive ?? [])].filter((v) => v != null);
  const yMax = Math.max(1, ...all) * 1.08, yMin = Math.min(0, ...all) * 1.08;   // below 0 only where a value is negative
  const x = linear([d0 - 0.5, d1 + 0.5], [f.x0, f.x1]);
  const y = linear([yMin, yMax], [f.y0, f.y1]), base = y(0);
  yAxis(f, y, niceTicks(yMin, yMax, compact ? 2 : 4));

  // bars as one path; below ~2 px per bar they touch and read as an area
  const bw = (f.x1 - f.x0) / (d1 - d0 + 1), gap = bw > 4 ? Math.min(2, bw * 0.25) : 0;
  let d = "";
  t0s.forEach((t, i) => {
    const v = bars[i];
    if (v == null || v === 0) return;
    const px = x(t) - bw / 2 + gap / 2, py = y(v);
    d += `M${px.toFixed(1)},${base.toFixed(1)}V${py.toFixed(1)}h${(bw - gap).toFixed(2)}V${base.toFixed(1)}z`;
  });
  f.root.append(svg("path", { d, fill: color, opacity: 0.85 }));

  const linePath = (vals) => {
    let p = "", pen = false;
    t0s.forEach((t, i) => {
      if (vals[i] == null) { pen = false; return; }
      p += `${pen ? "L" : "M"}${x(t).toFixed(1)},${y(vals[i]).toFixed(1)}`;
      pen = true;
    });
    return p;
  };
  if (naive) f.root.append(svg("path", { d: linePath(naive), fill: "none", stroke: "#8f8f8f", "stroke-width": 1.5, "stroke-dasharray": "3 3" }));
  f.root.append(svg("path", { d: linePath(line), fill: "none", stroke: "#ffffff", "stroke-width": compact ? 4.5 : 6, "stroke-linejoin": "round" }));
  f.root.append(svg("path", { d: linePath(line), fill: "none", stroke: INK, "stroke-width": compact ? 2.5 : 3.5, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  f.root.append(svg("line", { x1: f.x0, x2: f.x1, y1: base, y2: base, class: "axis" }));

  // x ticks in seconds
  const step = niceTicks(0, d1 - d0, compact ? 3 : 6)[1] || 1;
  for (let t = Math.max(0, Math.ceil(d0 / step) * step); t <= d1; t += step) xLabel(f, x, t, `${t}s`);

  if (marker != null && marker >= d0 && marker <= d1) {
    const mx = x(marker);
    f.root.append(svg("line", { x1: mx, x2: mx, y1: f.y1 - 4, y2: f.y0, class: "marker" }));
    f.root.append(svg("rect", { x: mx - 3.5, y: f.y1 - 8, width: 7, height: 7, fill: INK }));
  }

  // hover: crosshair and values; click: pick t0
  const tip = tooltip(container), hair = svg("line", { y1: f.y1, y2: f.y0, class: "hair", visibility: "hidden" });
  const hitArea = svg("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1, fill: "transparent" });
  f.root.append(hair, hitArea);
  const at = (e) => {
    const r = f.root.getBoundingClientRect(), t = Math.round(x.invert(e.clientX - r.left));
    return { i: t0s.indexOf(t), px: e.clientX - r.left, py: e.clientY - r.top };
  };
  hitArea.addEventListener("pointermove", (e) => {
    const { i, px, py } = at(e);
    if (i < 0) return;
    hair.setAttribute("x1", x(t0s[i])); hair.setAttribute("x2", x(t0s[i])); hair.setAttribute("visibility", "visible");
    const row = (c, name, v, cls = "") => `<div class="${cls}"><i style="background:${c}"></i>${name}<b>${fmt(v)}</b></div>`;
    tip.innerHTML = `<div class="tip-head">t0 = ${t0s[i]} s</div>` + row(INK, "actual", line[i], "strong") + row(color, opts.name ?? "predicted", bars[i])
      + (naive ? row("#8f8f8f", "naive", naive[i]) : "") + (unit ? `<div class="tip-unit">${unit}</div>` : "");
    tip.hidden = false;
    const left = px + 16 + tip.offsetWidth > f.width ? px - tip.offsetWidth - 12 : px + 16;
    tip.style.left = left + container.offsetLeft + "px";
    tip.style.top = Math.max(0, py - 20) + container.offsetTop + "px";
  });
  hitArea.addEventListener("pointerleave", () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); });
  if (onPick) {
    hitArea.style.cursor = "pointer";
    hitArea.addEventListener("click", (e) => { const { i } = at(e); if (i >= 0) onPick(t0s[i]); });
  }
}

/**
 * Line chart with markers over a few x values (horizons, noise levels).
 * series: [{ name, values: [[x, y], …], color, dash }], opts: { height, log, xLabel, yLabel, xFormat }
 */
export function lineChart(container, series, opts = {}) {
  const { height = 280, log = false, xFormat = (v) => v } = opts;
  const f = frame(container, height);
  f.x0 = 52;
  if (opts.xLabel) f.y0 = height - 40;
  const xs = [...new Set(series.flatMap((s) => s.values.map((v) => v[0])))].sort((a, b) => a - b);
  const ys = series.flatMap((s) => s.values.map((v) => v[1])).filter((v) => v != null && (!log || v > 0));
  const pad = (f.x1 - f.x0) * 0.04;
  const x = linear([xs[0], xs[xs.length - 1]], [f.x0 + pad, f.x1 - pad]);
  let y;
  if (log) {
    const lo = 10 ** Math.floor(Math.log10(Math.min(...ys))), hi = 10 ** Math.ceil(Math.log10(Math.max(...ys)));
    y = logScale([lo, hi], [f.y0, f.y1]);
    yAxis(f, y, logTicks(lo, hi), (v) => (v < 1 ? String(v) : fmt(v)));
  } else {
    const hi = Math.max(...ys) * 1.1;
    y = linear([0, hi], [f.y0, f.y1]);
    yAxis(f, y, niceTicks(0, hi, 4), (v) => fmt(v, hi < 5 ? 1 : 0));
  }
  f.root.append(svg("line", { x1: f.x0, x2: f.x1, y1: f.y0, y2: f.y0, class: "axis" }));
  xs.forEach((v) => xLabel(f, x, v, xFormat(v)));
  if (opts.xLabel) {
    const t = svg("text", { x: f.x1, y: f.height - 2, class: "axis-label", "text-anchor": "end" });
    t.textContent = opts.xLabel;
    f.root.append(t);
  }
  for (const s of series) {
    const pts = s.values.filter((v) => v[1] != null && (!log || v[1] > 0));
    const d = pts.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)},${y(b).toFixed(1)}`).join("");
    const strong = s.strong;
    f.root.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": strong ? 3 : 2, "stroke-dasharray": s.dash?.join(" ") || null, "stroke-linejoin": "round" }));
    for (const [a, b] of pts) f.root.append(svg("rect", { x: x(a) - 3.5, y: y(b) - 3.5, width: 7, height: 7, fill: s.hollow ? "#fff" : s.color, stroke: s.color, "stroke-width": 1.5 }));
  }

  const tip = tooltip(container), hair = svg("line", { y1: f.y1, y2: f.y0, class: "hair", visibility: "hidden" });
  const hitArea = svg("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1, fill: "transparent" });
  f.root.append(hair, hitArea);
  hitArea.addEventListener("pointermove", (e) => {
    const r = f.root.getBoundingClientRect(), px = e.clientX - r.left;
    const xv = xs.reduce((a, b) => (Math.abs(x(b) - px) < Math.abs(x(a) - px) ? b : a));
    hair.setAttribute("x1", x(xv)); hair.setAttribute("x2", x(xv)); hair.setAttribute("visibility", "visible");
    const rows = series.map((s) => [s, s.values.find((v) => v[0] === xv)?.[1]]).filter(([, v]) => v != null).sort((a, b) => a[1] - b[1]);
    tip.innerHTML = `<div class="tip-head">${opts.xName ?? "x"} = ${xFormat(xv)}</div>`
      + rows.map(([s, v]) => `<div><i style="background:${s.color}"></i>${s.name}<b>${fmt(v, v < 10 ? 2 : 1)}</b></div>`).join("");
    tip.hidden = false;
    const left = px + 16 + tip.offsetWidth > f.width ? px - tip.offsetWidth - 12 : px + 16;
    tip.style.left = left + container.offsetLeft + "px";
    tip.style.top = e.clientY - r.top + container.offsetTop - 20 + "px";
  });
  hitArea.addEventListener("pointerleave", () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); });
}

export function legend(items) {
  return el("div", { class: "legend-row" }, items.map(({ name, color, dash, strong }) =>
    el("span", { class: "legend-item" }, el("i", { class: dash?.length ? "dash" : strong ? "strong" : "", style: `--c:${color}` }), name)));
}

export { COLORS, DASHES };
