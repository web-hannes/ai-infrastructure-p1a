// Canvas map: greyscale aerial image, zones, vehicles and their observed, actual and predicted paths. Pan with drag,
// zoom with the wheel, click a vehicle or a zone to select it.
import { state, set } from "./store.js";
import { COLORS, DASHES, CLASS_NAMES, inside, fmt } from "./util.js";

const INK = "#0a0a0a";
const TRAIL_S = 0.4;                     // observed path: the last 0.4 s, exactly what the models see

export class MapView {
  constructor(wrap) {
    this.wrap = wrap;
    this.canvas = wrap.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.tip = wrap.querySelector(".map-tip");
    this.view = { s: 1, ox: 0, oy: 0 };
    this.hover = null;
    this.vehicles = [];
    new ResizeObserver(() => this.resize()).observe(wrap);
    this.bindEvents();
  }

  setData(data) {
    this.data = data;
    this.resize();
    this.fit();
  }

  resize() {
    const r = this.wrap.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (!r.width) return;
    this.w = r.width; this.h = r.height;
    this.canvas.width = Math.round(r.width * dpr); this.canvas.height = Math.round(r.height * dpr);
    this.canvas.style.width = r.width + "px"; this.canvas.style.height = r.height + "px";
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (this.data && !this.fitted) this.fit(); else this.draw();
  }

  fit() {
    if (!this.data || !this.w) return;
    const [x0, x1, y0, y1] = this.data.bounds, pad = 24;
    const s = Math.min((this.w - 2 * pad) / (x1 - x0), (this.h - 2 * pad) / (y1 - y0));
    const ys = this.ysign();
    this.view = { s, ox: this.w / 2 - s * (x0 + x1) / 2, oy: this.h / 2 - ys * s * (y0 + y1) / 2 };
    this.fitted = true;
    this.draw();
  }

  zoom(factor, cx = this.w / 2, cy = this.h / 2) {
    const v = this.view, s = Math.min(Math.max(v.s * factor, 0.2), 200);
    const k = s / v.s;
    this.view = { s, ox: cx - (cx - v.ox) * k, oy: cy - (cy - v.oy) * k };
    this.draw();
  }

  ysign() { return this.data?.scene.y_down ? 1 : -1; }
  toScreen(x, y) { const v = this.view; return [x * v.s + v.ox, this.ysign() * y * v.s + v.oy]; }
  toWorld(px, py) { const v = this.view; return [(px - v.ox) / v.s, (py - v.oy) / (this.ysign() * v.s)]; }

  path(points, close = false) {
    const c = this.ctx;
    c.beginPath();
    points.forEach(([x, y], i) => { const [px, py] = this.toScreen(x, y); i ? c.lineTo(px, py) : c.moveTo(px, py); });
    if (close) c.closePath();
  }

  draw() {
    if (!this.data || !this.w) return;
    const c = this.ctx, d = this.data;
    c.save();
    c.fillStyle = "#f4f4f4";
    c.fillRect(0, 0, this.w, this.h);
    this.drawImage();
    this.drawZones();
    this.drawPaths();
    this.vehicles = d.vehiclesAt(state.t);
    this.drawTrails();
    this.drawVehicles();
    this.drawZoneTags();
    c.restore();
    this.drawScale();
  }

  drawImage() {
    const d = this.data, img = d.image;
    if (!img) return;
    const [left, right, bottom, top] = d.scene.extent;
    const ymin = Math.min(bottom, top), ymax = Math.max(bottom, top);
    // the top image row lies at the top of the screen in both y conventions
    const [px, py] = this.toScreen(left, d.scene.y_down ? ymin : ymax);
    const c = this.ctx;
    c.globalAlpha = 0.5;
    c.imageSmoothingQuality = "high";
    c.drawImage(img, px, py, (right - left) * this.view.s, (ymax - ymin) * this.view.s);
    c.globalAlpha = 1;
  }

  drawZones() {
    const c = this.ctx, arms = this.data.scene.arms;
    const selected = state.vehicle == null ? state.zone : null;
    arms.forEach((arm, a) => {
      this.path(arm.zone, true);
      const on = a === selected, hover = this.hover?.kind === "zone" && this.hover.id === a;
      c.fillStyle = on ? "rgba(255,255,255,0.55)" : hover ? "rgba(255,255,255,0.3)" : "rgba(10,10,10,0.04)";
      c.fill();
      c.setLineDash(on ? [] : [4, 3]);
      c.strokeStyle = INK; c.lineWidth = on ? 2.5 : 1;
      c.stroke();
      c.setLineDash([]);
      this.path(arm.line);
      c.lineWidth = 3.5; c.strokeStyle = INK; c.lineCap = "butt";
      c.stroke();
    });
  }

  drawPaths() {
    const c = this.ctx, d = this.data, sc = d.scene;
    const idx = d.samplesAt(state.t0), n = state.h * sc.rate_hz;
    const series = [["actual", 0], ...state.mapModels.filter((m) => sc.models.includes(m)).map((m) => [m, sc.series.indexOf(m)])];
    for (const [name, s] of series) {
      c.strokeStyle = COLORS[name];
      c.lineWidth = name === "actual" ? 1.6 : 2.2;
      c.setLineDash(name === "actual" ? [3, 3] : DASHES[name]);
      c.lineJoin = "round"; c.lineCap = "round";
      c.beginPath();
      for (const i of idx) {
        let pen = this.toScreen(d.samples.x0[i], d.samples.y0[i]);
        c.moveTo(...pen);
        for (let k = 0; k < n; k++) {
          const p = d.point(i, s, k);
          if (!p) break;                                   // the vehicle has left the image
          c.lineTo(...this.toScreen(...p));
        }
      }
      if (name !== "actual") { c.save(); c.strokeStyle = "rgba(255,255,255,0.85)"; c.lineWidth += 2.5; c.setLineDash([]); c.stroke(); c.restore(); }
      c.stroke();
    }
    c.setLineDash([]);
  }

  drawTrails() {
    const c = this.ctx, d = this.data, rate = d.tracks.rate_hz, k = Math.floor(state.t * rate + 1e-6);
    c.strokeStyle = "rgba(10,10,10,0.55)"; c.lineWidth = 1.2;
    for (const v of this.vehicles) {
      const pts = d.trail(v.id, k - Math.round(TRAIL_S * rate), k);
      if (pts.length < 2) continue;
      pts.push([v.x, v.y]);
      this.path(pts);
      c.stroke();
    }
  }

  corners(v) {
    const h = (v.box * Math.PI) / 180, L = v.length / 2, W = v.width / 2;
    const ax = Math.cos(h) * L, ay = Math.sin(h) * L, bx = -Math.sin(h) * W, by = Math.cos(h) * W;
    return [[v.x + ax + bx, v.y + ay + by], [v.x + ax - bx, v.y + ay - by], [v.x - ax - bx, v.y - ay - by], [v.x - ax + bx, v.y - ay + by]];
  }

  drawVehicles() {
    const c = this.ctx, d = this.data;
    const predicted = new Set(d.samplesAt(state.t0).map((i) => d.samples.trackId[i]));
    for (const v of this.vehicles) {
      const has = predicted.has(v.id), truck = v.cls === 1;
      if (v.length > 0 && v.width > 0) this.path(this.corners(v), true);
      else { const [px, py] = this.toScreen(v.x, v.y); c.beginPath(); c.arc(px, py, Math.max(3, this.view.s), 0, 2 * Math.PI); }
      c.fillStyle = truck ? "#ffffff" : INK;
      c.fill();
      c.setLineDash(has ? [] : [2, 2]);
      c.strokeStyle = truck ? INK : "#ffffff";
      c.lineWidth = truck ? 1.8 : 1;
      c.stroke();
      c.setLineDash([]);
      if (!has) {                                           // visible too briefly for a prediction
        const [px, py] = this.toScreen(v.x, v.y);
        c.beginPath(); c.arc(px, py, 2.5, 0, 2 * Math.PI); c.fillStyle = COLORS.GRU; c.fill();
      }
      const hover = this.hover?.kind === "vehicle" && this.hover.id === v.id;
      if (v.id === state.vehicle || hover) {
        const [px, py] = this.toScreen(v.x, v.y), r = Math.max(10, (v.length / 2) * this.view.s + 6);
        c.beginPath(); c.arc(px, py, r, 0, 2 * Math.PI);
        c.strokeStyle = "#ffffff"; c.lineWidth = 5; c.stroke();
        c.strokeStyle = INK; c.lineWidth = v.id === state.vehicle ? 2 : 1; c.stroke();
      }
    }
  }

  drawZoneTags() {
    const c = this.ctx, arms = this.data.scene.arms;
    const selected = state.vehicle == null ? state.zone : null;
    c.font = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
    c.textBaseline = "middle";
    arms.forEach((arm, a) => {
      const [px, py] = this.toScreen(...arm.line[0]);
      const text = arm.label, w = c.measureText(text).width + 12, on = a === selected;
      const x = Math.min(Math.max(px - w / 2, 4), this.w - w - 4), y = Math.min(Math.max(py - 22, 4), this.h - 22);
      c.fillStyle = on ? INK : "#ffffff";
      c.fillRect(x, y, w, 18);
      c.strokeStyle = INK; c.lineWidth = 1;
      c.strokeRect(x + 0.5, y + 0.5, w - 1, 17);
      c.fillStyle = on ? "#ffffff" : INK;
      c.fillText(text, x + 6, y + 9.5);
      arm.tag = [x, y, w, 18];
    });
  }

  drawScale() {
    // scale bar bottom right, 10 / 20 / 50 m
    const c = this.ctx, m = [5, 10, 20, 50, 100].find((m) => m * this.view.s >= 60) ?? 100, w = m * this.view.s;
    const x = this.w - w - 16, y = this.h - 16;
    c.fillStyle = "rgba(255,255,255,0.9)"; c.fillRect(x - 6, y - 18, w + 12, 24);
    c.fillStyle = INK; c.fillRect(x, y - 2, w, 3);
    c.fillRect(x, y - 6, 1.5, 7); c.fillRect(x + w - 1.5, y - 6, 1.5, 7);
    c.font = "500 10px 'IBM Plex Mono', ui-monospace, monospace"; c.textAlign = "center"; c.textBaseline = "alphabetic";
    c.fillText(`${m} m`, x + w / 2, y - 7);
    c.textAlign = "start";
  }

  hit(px, py) {
    if (!this.data) return null;
    const tag = this.data.scene.arms.findIndex((arm) => arm.tag && px >= arm.tag[0] && px <= arm.tag[0] + arm.tag[2] && py >= arm.tag[1] && py <= arm.tag[1] + arm.tag[3]);
    if (tag >= 0) return { kind: "zone", id: tag };
    const [x, y] = this.toWorld(px, py), margin = 6 / this.view.s;
    let best = null, bestD = Infinity;
    for (const v of this.vehicles) {
      const dist = Math.hypot(v.x - x, v.y - y);
      const r = Math.max(v.length, v.width, 1) / 2 + margin;
      if (dist < r && dist < bestD) { best = v; bestD = dist; }
    }
    if (best) return { kind: "vehicle", id: best.id, v: best };
    const zone = this.data.scene.arms.findIndex((arm) => inside([x, y], arm.zone));
    return zone >= 0 ? { kind: "zone", id: zone } : null;
  }

  showTip(hit, px, py) {
    if (!hit) { this.tip.hidden = true; return; }
    const sc = this.data.scene;
    if (hit.kind === "zone") this.tip.innerHTML = `<b>Zone ${sc.arms[hit.id].label}</b><span>click for its values</span>`;
    else {
      const v = hit.v;
      this.tip.innerHTML = `<b>${CLASS_NAMES[v.cls]} ${v.id}</b><span>${v.speed == null ? "" : fmt(v.speed) + " km/h · "}click for details</span>`;
    }
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth;
    this.tip.style.left = Math.min(px + 14, this.w - tw - 8) + "px";
    this.tip.style.top = py + 14 + "px";
  }

  bindEvents() {
    const cv = this.canvas;
    let drag = null;
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY);
    }, { passive: false });
    cv.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, ox: this.view.ox, oy: this.view.oy, moved: false };
      cv.setPointerCapture(e.pointerId);
    });
    cv.addEventListener("pointermove", (e) => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.hypot(dx, dy) > 3) drag.moved = true;
        if (drag.moved) { this.view.ox = drag.ox + dx; this.view.oy = drag.oy + dy; cv.style.cursor = "grabbing"; this.tip.hidden = true; this.draw(); }
        return;
      }
      const hit = this.hit(e.offsetX, e.offsetY);
      const same = hit?.kind === this.hover?.kind && hit?.id === this.hover?.id;
      this.hover = hit;
      cv.style.cursor = hit ? "pointer" : "grab";
      this.showTip(hit, e.offsetX, e.offsetY);
      if (!same && !state.playing) this.draw();
    });
    cv.addEventListener("pointerup", (e) => {
      const was = drag;
      drag = null;
      cv.style.cursor = "grab";
      if (!was || was.moved) return;
      const hit = this.hit(e.offsetX, e.offsetY);
      if (hit?.kind === "zone") set({ zone: hit.id, vehicle: null });
      else if (hit?.kind === "vehicle") set({ vehicle: hit.id });
    });
    cv.addEventListener("pointerleave", () => { this.hover = null; this.tip.hidden = true; if (!state.playing) this.draw(); });
    cv.addEventListener("dblclick", () => this.fit());
  }
}
