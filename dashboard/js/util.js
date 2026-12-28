// Shared constants, scales, formatting and icons.

export const MODELS = ["GRU", "LSTM", "CA", "CV"];
export const MAIN = "GRU";
export const COLORS = { actual: "#0a0a0a", GRU: "#ff5534", LSTM: "#2f6bff", CA: "#f2a900", CV: "#8f8f8f", naive: "#b8b8b8" };
export const DASHES = { actual: [], GRU: [], LSTM: [], CA: [6, 3], CV: [2, 3], naive: [4, 4] };
export const CLASS_NAMES = ["car", "truck / bus"];
export const VALUES = {
  density: { label: "Density", unit: "veh/km" },
  flow: { label: "Flow", unit: "veh/h" },
  speed: { label: "Speed", unit: "km/h" },
};
// Evaluation modes: shown name -> exported variant. "all": every vehicle, the prediction plus the inflow estimate for
// vehicles appearing after t0; "visible": only the vehicles visible at t0, so the prediction alone is rated.
export const VARIANTS = {
  all: { actual: "reference", GRU: "GRU+inflow", LSTM: "LSTM+inflow", CA: "CA+inflow", CV: "CV+inflow", naive: "naive" },
  visible: { actual: "actual (visible at t0)", GRU: "GRU", LSTM: "LSTM", CA: "CA", CV: "CV" },
};
export const NAMES = { actual: "actual", GRU: "GRU", LSTM: "LSTM", CA: "CA", CV: "CV", naive: "naive" };
export const NO_VALUE = -32768;

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) e.append(c instanceof Node ? c : document.createTextNode(c));
  return e;
}

export function svg(tag, attrs = {}) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  return e;
}

export const fmt = (v, digits = 0) => (v == null || Number.isNaN(v) ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits }));
export function signed(v, digits = 0) {
  if (v == null || Number.isNaN(v)) return "–";
  const r = +v.toFixed(digits);                   // sign of the shown value, so a tiny −0.04 reads "±0.0", not "−0.0"
  return (r > 0 ? "+" : r < 0 ? "−" : "±") + fmt(Math.abs(r), digits);
}
export function clock(s) {
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(Math.floor(s - 60 * m)).padStart(2, "0")}`;
}

export function linear([d0, d1], [r0, r1]) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  const f = (v) => r0 + (v - d0) * k;
  f.invert = (p) => (k ? d0 + (p - r0) / k : d0);
  return f;
}

export function logScale([d0, d1], range) {
  const s = linear([Math.log10(d0), Math.log10(d1)], range);
  const f = (v) => s(Math.log10(Math.max(v, d0)));
  f.invert = (p) => 10 ** s.invert(p);
  return f;
}

export function niceTicks(min, max, count = 5) {
  if (!(max > min)) return [min];
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

export function logTicks(min, max) {
  const ticks = [];
  for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++)
    for (const m of [1, 2, 5]) if (m * 10 ** e >= min * 0.999 && m * 10 ** e <= max * 1.001) ticks.push(m * 10 ** e);
  return ticks;
}

// centered moving average that skips missing values
export function smooth(values, window) {
  const half = Math.floor(window / 2);
  return values.map((_, i) => {
    let sum = 0, n = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(values.length - 1, i + half); j++)
      if (values[j] != null) { sum += values[j]; n++; }
    return n ? sum / n : null;
  });
}

// point in polygon (ray casting)
export function inside([x, y], poly) {
  let hit = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

// Lucide-style line icons, 24×24, stroke = currentColor
const ICON_PATHS = {
  play: '<path d="M7 4.5v15a.6.6 0 0 0 .9.5l12-7.5a.6.6 0 0 0 0-1l-12-7.5a.6.6 0 0 0-.9.5z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor" stroke="none"/>',
  back: '<path d="M18 5v14l-10-7z"/><path d="M6 5v14"/>',
  forward: '<path d="M6 5v14l10-7z"/><path d="M18 5v14"/>',
  map: '<path d="M9 4 3 6.5v13.5l6-2.5 6 2.5 6-2.5V4l-6 2.5z"/><path d="M9 4v13.5M15 6.5V20"/>',
  series: '<path d="M3 3v18h18"/><path d="M7 16v-5M11 16V8M15 16v-7M19 16v-3"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1" fill="currentColor"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .9-1 1.6v.6"/><path d="M12 17h.01"/>',
  close: '<path d="M6 6l12 12M18 6 6 18"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  fit: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  car: '<rect x="4" y="7" width="16" height="10" rx="2"/><path d="M8 7v10M16 7v10"/>',
  zone: '<path d="M4 6h16v12H4z" stroke-dasharray="3 2"/><path d="M4 6v12" stroke-width="3"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5h.01"/>',
  alert: '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17h.01"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  insight: '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
};
export const icon = (name, size = 18) =>
  `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name]}</svg>`;

// segmented control: options = [[value, label], …]
export function segmented(options, value, onChange, { small = false, label } = {}) {
  const root = el("div", { class: "seg" + (small ? " seg-sm" : ""), role: "radiogroup", "aria-label": label });
  const render = (v) => {
    root.replaceChildren(...options.map(([val, text, title]) => el("button", {
      class: "seg-btn" + (val === v ? " on" : ""), role: "radio", "aria-checked": String(val === v), title,
      onclick: () => { if (val !== v) { render(val); onChange(val); } }, html: text,
    })));
  };
  render(value);
  root.set = render;
  return root;
}
