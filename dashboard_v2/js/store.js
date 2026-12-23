// App state with change notification, and access to the exported data of one recording.
import { VARIANTS, NO_VALUE, inside } from "./util.js";

const listeners = [];
export const state = {
  scene: null, data: null,
  key: null, mode: "all", page: "map",
  t: 0, t0: 0, h: 5, zone: 0, vehicle: null,
  playing: false, speed: 1,
  mapModels: ["GRU"], barModel: "GRU",
  insModel: "GRU", tsValue: "density", tsSmooth: false, accValue: "density", sensH: 5,
};

export function subscribe(fn) { listeners.push(fn); }

export function set(patch) {
  const changed = new Set();
  if ("t" in patch) {
    const t0 = t0At(patch.t);
    if (t0 !== state.t0) { patch.t0 = t0; }
  }
  for (const [k, v] of Object.entries(patch)) if (state[k] !== v) { state[k] = v; changed.add(k); }
  if (changed.size) for (const fn of listeners) fn(changed);
}

// last evaluated t0 at or before time t (the traffic variables exist from t0 = 15 s on)
function t0At(t) {
  const list = state.scene?.t0_s;
  if (!list?.length) return 0;
  let lo = 0, hi = list.length - 1;
  if (t <= list[0]) return list[0];
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (list[mid] <= t + 1e-6) lo = mid; else hi = mid - 1; }
  return list[lo];
}

export async function loadScene(key) {
  const base = `data/${key}/`;
  const json = (f) => fetch(base + f).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });
  const [scene, tracks, samples, level2, paths] = await Promise.all([
    json("scene.json"), json("tracks.json"), json("samples.json"), json("level2.json"),
    fetch(base + "paths.bin").then((r) => r.arrayBuffer()),
  ]);
  const image = scene.background ? await loadImage(base + scene.background) : null;
  return new SceneData(scene, tracks, samples, level2, new Int16Array(paths), image);
}

function loadImage(src) {
  return new Promise((resolve) => { const img = new Image(); img.onload = () => resolve(img); img.onerror = () => resolve(null); img.src = src; });
}

export class SceneData {
  constructor(scene, tracks, samples, level2, paths, image) {
    Object.assign(this, { scene, tracks, samples, level2, paths, image });
    this.frames = new Map();
    this.byT0 = new Map();
    samples.t0_s.forEach((t0, i) => { if (!this.byT0.has(t0)) this.byT0.set(t0, []); this.byT0.get(t0).push(i); });
    this.l2Index = new Map(level2.t0_s.map((t, i) => [t, i]));
    const range = (v) => v.reduce(([lo, hi], a) => [Math.min(lo, a), Math.max(hi, a)], [Infinity, -Infinity]);
    const [x0, x1] = range(tracks.x), [y0, y1] = range(tracks.y);
    this.bounds = [x0 - 8, x1 + 8, y0 - 8, y1 + 8];
    this.firstSeen = new Map();
    tracks.id.forEach((id, i) => { if (!this.firstSeen.has(id)) this.firstSeen.set(id, i); });
    this.tMax = (tracks.offsets.length - 2) / tracks.rate_hz;
  }

  // rows of frame k as Map trackId -> row index
  frame(k) {
    if (!this.frames.has(k)) {
      const o = this.tracks.offsets, m = new Map();
      if (k >= 0 && k < o.length - 1) for (let r = o[k]; r < o[k + 1]; r++) m.set(this.tracks.id[r], r);
      this.frames.set(k, m);
    }
    return this.frames.get(k);
  }

  row(r) {
    const t = this.tracks;
    return { id: t.id[r], x: t.x[r], y: t.y[r], heading: t.heading[r], box: t.box[r], length: t.length[r], width: t.width[r], cls: t.cls[r], speed: t.speed[r], acc: t.acc[r] };
  }

  // vehicles at time t, positions linearly interpolated between the frames
  vehiclesAt(t) {
    const rate = this.tracks.rate_hz, k = Math.floor(t * rate + 1e-6), f = t * rate - k;
    const now = this.frame(k), next = this.frame(k + 1), out = [];
    for (const [id, r] of now) {
      const v = this.row(r), r2 = next.get(id);
      if (r2 != null && f > 1e-3) {
        const t2 = this.tracks;
        v.x += (t2.x[r2] - v.x) * f;
        v.y += (t2.y[r2] - v.y) * f;
        // a box turned by 180° looks the same: interpolate the box modulo 180°, so a flip does not spin it
        const db = ((((t2.box[r2] - v.box) % 180) + 270) % 180) - 90;
        v.box += db * f;
      }
      out.push(v);
    }
    return out;
  }

  // positions of one track over the frames k0 … k1
  trail(id, k0, k1) {
    const pts = [];
    for (let k = Math.max(0, k0); k <= k1; k++) { const r = this.frame(k).get(id); if (r != null) pts.push([this.tracks.x[r], this.tracks.y[r]]); }
    return pts;
  }

  firstTime(id) {
    const r = this.firstSeen.get(id);
    return this.tracks.offsets.findIndex((o, k) => o <= r && r < this.tracks.offsets[k + 1]) / this.tracks.rate_hz;
  }

  samplesAt(t0) { return this.byT0.get(t0) ?? []; }

  // point `step` of series s (0 = actual future, then scene.models) of sample i, null if missing
  point(i, s, step) {
    const S = this.scene.series.length, n = this.scene.steps, o = ((i * S + s) * n + step) * 2;
    const x = this.paths[o];
    return x === NO_VALUE ? null : [x / 10, this.paths[o + 1] / 10];
  }

  // traffic variable over all t0 (aligned to level2.t0_s); name = actual / GRU / … / naive
  values(mode, name, h, arm, value) {
    const variant = VARIANTS[mode][name];
    return this.level2.data[variant]?.[h]?.[arm]?.[value] ?? null;
  }

  // Inflow (vehicles not yet visible at t0) of density or flow, derived from the exported variants, so it follows any
  // change of the estimate in the notebook: estimate = GRU+inflow − GRU (the same for every model), actual = all
  // vehicles − those visible at t0. Speed is not a sum over vehicles and has no inflow part.
  inflow(h, arm, value) {
    const diff = (a, b) => (a && b ? a.map((v, i) => (v == null || b[i] == null ? null : +(v - b[i]).toFixed(1))) : null);
    return {
      estimate: diff(this.values("all", "GRU", h, arm, value), this.values("visible", "GRU", h, arm, value)),
      actual: diff(this.values("all", "actual", h, arm, value), this.values("visible", "actual", h, arm, value)),
    };
  }

  valueAt(mode, name, h, arm, value, t0) {
    const v = this.values(mode, name, h, arm, value), i = this.l2Index.get(t0);
    return v && i != null ? v[i] : null;
  }

  // zone a vehicle is counted in (inside the polygon and driving inbound, as in the notebook), null outside all zones
  zoneOf(x, y, headingDeg) {
    const rad = (headingDeg * Math.PI) / 180;
    const a = this.scene.arms.findIndex((arm) => arm.dir_in[0] * Math.cos(rad) + arm.dir_in[1] * Math.sin(rad) > 0 && inside([x, y], arm.zone));
    return a < 0 ? null : a;
  }
}

// error so far in %: sum |predicted − actual| / sum actual over the windows up to t0 where both exist
export function wape(pred, actual, upto) {
  let err = 0, total = 0;
  for (let i = 0; i <= upto && i < actual.length; i++)
    if (pred[i] != null && actual[i] != null) { err += Math.abs(pred[i] - actual[i]); total += actual[i]; }
  return total > 0 ? (100 * err) / total : null;
}
