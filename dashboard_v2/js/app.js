// Entry point: navigation, recording and mode, player (play / step / timeline), page rendering.
import { state, set, subscribe, loadScene } from "./store.js";
import { MapView } from "./map.js";
import { zonePanel, vehiclePanel, zoneTable } from "./panels.js";
import { seriesControls, seriesChart, inflowChart, accuracyPage } from "./pages.js";
import { insightsPage } from "./insights.js";
import { $, $$, el, icon, segmented, clock, COLORS, MODELS } from "./util.js";

const SPEEDS = [[0.5, "½×"], [1, "1×"], [2, "2×"], [4, "4×"], [8, "8×"]];
const START_T0 = 30;
let index, data, map;

// ---- navigation and header controls ---------------------------------------------------------------------------

function buildNav() {
  $$(".nav-link").forEach((a) => {
    a.insertAdjacentHTML("afterbegin", icon(a.dataset.icon, 16));
    a.addEventListener("click", (e) => { e.preventDefault(); set({ page: a.dataset.page }); });
  });
  const select = $("#recording");
  select.replaceChildren(...index.scenes.map((s) => el("option", { value: s.key }, `${s.dataset} · ${String(s.recording).padStart(2, "0")}`)));
  select.addEventListener("change", () => open(select.value));
  $("#mode").replaceChildren(segmented([["all", "All vehicles", "Prediction + inflow estimate for vehicles that appear after t0"],
    ["visible", "Visible at t0", "Only the vehicles visible at t0: rates the prediction alone"]], state.mode, (mode) => set({ mode }), { small: true, label: "Traffic variables of" }));
  $("#help").innerHTML = icon("help", 18);
  $("#help").addEventListener("click", () => toggleDrawer(true));
  $("#drawer-close").innerHTML = icon("close");
  $("#drawer-close").addEventListener("click", () => toggleDrawer(false));
  $("#scrim").addEventListener("click", () => toggleDrawer(false));
}

function toggleDrawer(open) {
  $("#drawer").classList.toggle("open", open);
  $("#scrim").classList.toggle("open", open);
}

// ---- player ---------------------------------------------------------------------------------------------------

function buildPlayer() {
  $("#prev").innerHTML = icon("back", 16);
  $("#next").innerHTML = icon("forward", 16);
  $("#prev").addEventListener("click", () => step(-1));
  $("#next").addEventListener("click", () => step(1));
  $("#play").addEventListener("click", () => set({ playing: !state.playing }));
  $("#speed").replaceChildren(segmented(SPEEDS, state.speed, (speed) => set({ speed }), { small: true, label: "Speed" }));
  $("#horizon").replaceChildren(segmented([1, 3, 5, 10, 15].map((h) => [h, `${h}`]), state.h, (h) => set({ h }), { small: true, label: "Horizon" }));

  const track = $("#timeline"), hover = $("#timeline-hover");
  const timeAt = (e) => {
    const r = track.getBoundingClientRect(), f = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
    return f * data.tMax;
  };
  let wasPlaying = false;
  track.addEventListener("pointerdown", (e) => {
    track.setPointerCapture(e.pointerId);
    wasPlaying = state.playing;
    track.classList.add("dragging");
    set({ playing: false, t: timeAt(e) });
  });
  track.addEventListener("pointermove", (e) => {
    const t = timeAt(e), r = track.getBoundingClientRect();
    hover.textContent = clock(t);
    hover.style.left = ((t / data.tMax) * r.width) + "px";
    if (track.hasPointerCapture(e.pointerId)) set({ t });
  });
  track.addEventListener("pointerup", () => { track.classList.remove("dragging"); if (wasPlaying) set({ playing: true }); });
  track.addEventListener("keydown", (e) => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") e.stopPropagation(); });
}

function step(dir) {
  const list = data.scene.t0_s, t = state.t;
  const target = dir > 0 ? list.find((v) => v > t + 1e-6) : [...list].reverse().find((v) => v < t - 1e-6);
  if (target != null) set({ t: target, playing: false });
}

let shownPlaying = null;
function renderPlayer() {
  // replace the icon only when the state changes: renewing it every frame swallowed clicks whose press and release
  // fell on different frames (the pressed element was gone)
  if (shownPlaying !== state.playing) {
    shownPlaying = state.playing;
    $("#play").innerHTML = icon(state.playing ? "pause" : "play", 18);
    $("#play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
  }
  const f = data.tMax ? state.t / data.tMax : 0;
  $("#timeline-fill").style.width = `${100 * f}%`;
  $("#timeline-thumb").style.left = `${100 * f}%`;
  $("#clock").textContent = clock(state.t);
  $("#t0").textContent = `${state.t0}`;
}

function buildTicks() {
  const ticks = $("#timeline-ticks"), n = Math.floor(data.tMax / 60);
  ticks.replaceChildren(...Array.from({ length: n }, (_, i) => el("span", { style: `left:${(100 * (i + 1) * 60) / data.tMax}%` })));
  $("#duration").textContent = clock(data.tMax);
  // traffic variables start at t0 = 15 s
  $("#timeline-off").style.width = `${(100 * data.scene.t0_s[0]) / data.tMax}%`;
}

let last = null;
function loop(now) {
  if (state.playing && last != null) {
    const t = state.t + ((now - last) / 1000) * state.speed;
    if (t >= data.tMax) set({ t: data.tMax, playing: false });
    else set({ t });
  }
  last = now;
  requestAnimationFrame(loop);
}

// ---- pages ----------------------------------------------------------------------------------------------------

function renderMapChips() {
  const root = $("#map-models");
  root.replaceChildren(...MODELS.filter((m) => data.scene.models.includes(m)).map((m) => el("button", {
    class: "chip" + (state.mapModels.includes(m) ? " on" : ""), "aria-pressed": String(state.mapModels.includes(m)),
    onclick: () => set({ mapModels: state.mapModels.includes(m) ? state.mapModels.filter((x) => x !== m) : [...state.mapModels, m] }),
  }, el("i", { style: `background:${COLORS[m]}` }), m)));
}

function renderNotice() {
  const sc = data.scene, notes = [];
  if (sc.transfer) notes.push(["info", "Transfer: model trained on another dataset, applied without retraining."]);
  if (sc.dataset === "CVUTD") notes.push(["alert", "CVUTD: the tracks come from a detector and tracker and are not error-free. Background: "
    + (sc.background_note ?? "first video frame, the boxes are burned into the video") + "."]);
  $("#notice").replaceChildren(...notes.map(([i, text]) => el("div", { class: "notice-item", html: icon(i, 15) }, text)));
  document.body.style.setProperty("--notice-h", `${$("#notice").offsetHeight}px`);   // the map fills the rest of the screen
  $("#map-title").textContent = `${sc.dataset} · recording ${String(sc.recording).padStart(2, "0")} · ${sc.vehicles} vehicles · ${(sc.duration_s / 60).toFixed(1)} min`;
}

function renderSide() {
  // the card is rebuilt every second while playing; keep its scroll position
  const side = $("#side"), top = side.scrollTop;
  if (state.vehicle == null) zonePanel(side, data);
  else vehiclePanel(side, data);
  side.scrollTop = top;
}

function renderPage() {
  $$(".nav-link").forEach((a) => a.classList.toggle("on", a.dataset.page === state.page));
  $$(".page").forEach((p) => (p.hidden = p.id !== `page-${state.page}`));
  const dock = state.page === "map" || state.page === "series";       // the player only matters where time moves
  $("#dock").hidden = !dock;
  document.body.classList.toggle("has-dock", dock);
  if (state.page === "map") { renderSide(); zoneTable($("#zone-table"), data); map.resize(); }
  if (state.page === "series") { seriesControls($("#series-controls"), data); seriesChart($("#series-chart"), data); inflowChart($("#inflow-chart"), data); }
  if (state.page === "accuracy") accuracyPage($("#page-accuracy"), data, index.sensitivity);
  if (state.page === "insights") insightsPage($("#page-insights"), data);
}

subscribe((changed) => {
  if (!data) return;
  const has = (...k) => k.some((x) => changed.has(x));
  if (has("mode") && state.mode === "visible" && state.barModel === "naive") state.barModel = "GRU";
  if (has("page", "mode")) return renderPage();
  if (has("t", "playing")) renderPlayer();
  if (has("t", "t0", "h", "mapModels", "zone", "vehicle") && state.page === "map") map.draw();
  if (has("mapModels")) renderMapChips();
  if (state.page === "map" && has("t0", "h", "zone", "vehicle", "barModel", "errScope")) { renderSide(); zoneTable($("#zone-table"), data); }
  if (state.page === "series") {
    if (has("zone", "barModel", "tsValue", "tsSmooth")) seriesControls($("#series-controls"), data);
    if (has("t0", "h", "zone", "barModel", "tsValue", "tsSmooth")) seriesChart($("#series-chart"), data);
    if (has("t0", "h", "zone", "tsValue", "tsSmooth")) inflowChart($("#inflow-chart"), data);
  }
  if (state.page === "accuracy" && has("accValue", "sensH")) accuracyPage($("#page-accuracy"), data, index.sensitivity);
  if (state.page === "insights" && has("h", "insModel")) insightsPage($("#page-insights"), data);
  if (has("h")) $("#horizon .seg").set(state.h);
});

async function open(key) {
  document.body.classList.add("loading");
  $("#loading-text").textContent = `Loading ${key.replace("_", " · ")}…`;
  set({ playing: false });
  try {
    data = await loadScene(key);
  } catch (e) {
    $("#loading-text").textContent = `Could not load ${key}: ${e.message}. Run dashboard_v2/export.py first.`;
    return;
  }
  state.scene = data.scene;
  state.data = data;
  const t0s = data.scene.t0_s;
  set({ key, zone: 0, vehicle: null, mapModels: state.mapModels.filter((m) => data.scene.models.includes(m)) });
  set({ t: t0s[Math.min(START_T0 - t0s[0], t0s.length - 1)] ?? 0 });
  $("#recording").value = key;
  map.setData(data);
  renderMapChips(); renderNotice(); buildTicks(); renderPlayer(); renderPage();
  document.body.classList.remove("loading");
}

function keyboard(e) {
  if (e.target.closest("input, select, textarea") || !data) return;
  if (e.key === " ") { e.preventDefault(); set({ playing: !state.playing }); }
  else if (e.key === "ArrowRight") { e.preventDefault(); e.shiftKey ? set({ t: Math.min(state.t + 10, data.tMax) }) : step(1); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); e.shiftKey ? set({ t: Math.max(state.t - 10, 0) }) : step(-1); }
  else if (e.key === "Escape") { toggleDrawer(false); if (state.vehicle != null) set({ vehicle: null }); }
}

async function main() {
  try {
    index = await fetch("data/index.json").then((r) => r.json());
  } catch {
    $("#loading-text").textContent = "No data found. Run: uv run python dashboard_v2/export.py";
    return;
  }
  map = new MapView($("#map-wrap"));
  $("#zoom-in").innerHTML = icon("plus", 16); $("#zoom-in").onclick = () => map.zoom(1.4);
  $("#zoom-out").innerHTML = icon("minus", 16); $("#zoom-out").onclick = () => map.zoom(1 / 1.4);
  $("#zoom-fit").innerHTML = icon("fit", 16); $("#zoom-fit").onclick = () => map.fit();
  buildNav();
  buildPlayer();
  document.addEventListener("keydown", keyboard);
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => data && renderPage(), 150); });
  await open(index.scenes[0].key);
  requestAnimationFrame(loop);
}

main();
