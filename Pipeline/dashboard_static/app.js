/* Fisheye ADAS dashboard: video-site style player with a gear menu, collapsible statistics, saved predictions
   with feedback, model comparison. Polls /api/state; no dependencies. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const BR = ["fisheye", "undistorted"];
const BR_LABEL = { fisheye: "Fisheye", undistorted: "Undistorted" };
let S = null;                // last /api/state
let srcKind = "sample";
let statWin = "segment";
let seeking = false;
let lastCalibKey = null;
let menuPath = null;         // null = closed, "root" or a submenu key
let HIST = { entries: [], summary: {} };
let histFilter = "all";

// ------------------------------------------------------------------ helpers
async function api(path, body, method) {
  const opt = body === undefined && !method ? {} : {
    method: method || "POST", headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.ok === false) throw new Error(j.error || r.statusText);
  return j;
}
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const isNum = (v) => typeof v === "number" && isFinite(v);
const f = (v, d = 2, unit = "") => (isNum(v) ? v.toFixed(d) + unit : "–");
const fint = (v) => (isNum(v) ? Math.round(v).toLocaleString("en-US") : "–");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function clock(s) {
  if (!isNum(s)) return "0:00";
  s = Math.max(0, s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(sec).padStart(2, "0");
}
function setPressed(group, value, attr = "v") {
  $$("button", group).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[attr] === String(value))));
}
function control(key, value) {
  if (S) S.controls[key] = value;
  api("/api/control", { [key]: value }).catch(showErr);
  render();
}
let toastTimer = null;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3200);
}
function showErr(e) {
  const el = $("#src-err");
  el.dataset.from = "";
  el.textContent = e.message || String(e);
  el.hidden = false;
}
const tip = $("#tooltip");
function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  tip.style.left = left + "px";
  tip.style.top = top + "px";
}
const hideTip = () => (tip.hidden = true);

// ------------------------------------------------------------------ theme + tabs
(function theme() {
  let t = null;
  try { t = localStorage.getItem("dash-theme"); } catch (_) { /* storage blocked */ }
  if (t) document.documentElement.dataset.theme = t;
  $("#theme-btn").onclick = () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("dash-theme", document.documentElement.dataset.theme); } catch (_) { /* ignore */ }
    lastCalibKey = null;
    render();
    if (CMP) renderComparison(CMP);
  };
})();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { lastCalibKey = null; render(); });
function showTab(name) {
  $$(".tabs .chip").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.tab === name)));
  ["live", "history", "compare"].forEach((t) => ($("#tab-" + t).hidden = t !== name));
  if (name === "compare") loadComparison();
  if (name === "history") loadHistory();
  if (name === "live") { lastCalibKey = null; render(); }
}
$$(".tabs .chip").forEach((t) => (t.onclick = () => showTab(t.dataset.tab)));
$("#see-all").onclick = () => showTab("history");

// ------------------------------------------------------------------ source
const SRC_PLACEHOLDER = {
  file: "D:\\path\\to\\fisheye_video.mp4  or  .jpg", camera: "0", url: "rtsp://192.168.1.10:554/stream  or  http://…/video.mjpg",
};
function setSrcKind(kind) {
  srcKind = kind;
  setPressed($("#src-kinds"), kind, "kind");
  const spec = $("#src-spec");
  spec.hidden = kind === "sample" || kind === "upload";
  $("#src-drop").hidden = kind !== "upload";
  $("#src-open").hidden = kind === "upload";
  spec.placeholder = SRC_PLACEHOLDER[kind] || "";
  if (kind === "camera" && !spec.value) spec.value = "0";
  $("#src-open").textContent = kind === "sample" ? "Open sample video" : "Open";
  $("#src-err").hidden = true;
}
$$("#src-kinds .chip").forEach((b) => (b.onclick = () => setSrcKind(b.dataset.kind)));
async function openSource(kind, spec) {
  $("#src-err").hidden = true;
  try { await api("/api/open", { kind, spec }); } catch (e) { showErr(e); }
}
$("#src-open").onclick = () => openSource(srcKind, $("#src-spec").value);
$("#src-spec").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#src-open").click(); });
$("#cover-open").onclick = () => openSource("sample", "");
async function upload(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  const label = $("#src-drop").firstChild;
  label.textContent = `Uploading ${file.name}…`;
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
  } catch (e) { showErr(e); }
  label.textContent = "Drop a video or image, or click to choose";
}
$("#src-file").onchange = (e) => upload(e.target.files[0]);
const drop = $("#src-drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files[0]); });
setSrcKind("sample");

// ------------------------------------------------------------------ player controls
const player = $("#player");
const togglePlay = () => S && S.source && S.calib && control("playing", !S.controls.playing);
$("#play").onclick = togglePlay;
$("#big-play").onclick = togglePlay;
$("#screens").addEventListener("click", () => { if (menuPath) closeMenu(); else togglePlay(); });
$$("#view-seg button").forEach((b) => (b.onclick = () => control("view", b.dataset.v)));
$("#warn-btn").onclick = () => S && control("warnings", !S.controls.warnings);
$("#theater").onclick = () => { $("#tab-live").classList.toggle("theater"); lastCalibKey = null; setTimeout(render, 60); };
$("#fullscreen").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : player.requestFullscreen().catch(() => {}));
const seek = $("#seek");
function paintSeek() {
  const max = parseFloat(seek.max) || 1;
  seek.style.backgroundSize = `${(100 * parseFloat(seek.value)) / max}% 100%`;
}
seek.addEventListener("input", () => { seeking = true; $("#t-now").textContent = clock(parseFloat(seek.value)); paintSeek(); });
seek.addEventListener("change", () => { seeking = false; api("/api/seek", { t: parseFloat(seek.value) }); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { closeMenu(); $("#more-menu").hidden = true; return; }
  if (e.target.matches("input, select, textarea") || !S || $("#tab-live").hidden || $("#fb-dlg").open) return;
  const k = e.key.toLowerCase();
  if (e.code === "Space" || k === "k") { e.preventDefault(); togglePlay(); }
  else if (k === "w") control("warnings", !S.controls.warnings);
  else if (k === "t") $("#theater").click();
  else if (k === "f") $("#fullscreen").click();
  else {
    const v = { Digit1: "fisheye", Digit2: "compare", Digit3: "undistorted" }[e.code];
    if (v) control("view", v);
  }
});
// MJPEG streams are attached after load (a stream never finishes loading); reconnect if the server restarts
addEventListener("load", () => $$("img[data-stream]").forEach((img) => {
  const src = img.dataset.stream;
  img.onerror = () => setTimeout(() => (img.src = src + "?r=" + Date.now()), 2000);
  img.src = src;
}));

// ------------------------------------------------------------------ gear menu
const ICON = {
  view: "M3 5h8v14H3zM13 5h8v14h-8z",
  speed: "M12 4a9 9 0 0 0-7.8 13.5l1.7-1A7 7 0 1 1 19 12h2a9 9 0 0 0-9-8zm4.2 4.4-5.6 4.2a1.5 1.5 0 1 0 2 2l3.6-6.2z",
  pacing: "M13 3 4 14h6l-1 7 9-11h-6l1-7z",
  precision: "M4 7h16v2H4zm0 4h10v2H4zm0 4h16v2H4z",
  lens: "M12 5a7 7 0 1 0 0 14 7 7 0 0 0 0-14zm0 3a4 4 0 1 1 0 8 4 4 0 0 1 0-8z",
  frames: "M4 4h7v7H4zm9 0h7v7h-7zM4 13h7v7H4zm9 0h7v7h-7z",
  tune: "M3 17v2h6v-2H3zM3 5v2h10V5H3zm10 16v-2h8v-2h-8v-2h-2v6h2zM7 9v2H3v2h4v2h2V9H7zm14 4v-2H11v2h10zm-6-4h2V7h4V5h-4V3h-2v6z",
  warn: "M12 3 2 20h20L12 3zm1 13h-2v2h2v-2zm0-6h-2v5h2v-5z",
  turn: "M14 6l-1.4 1.4 3.6 3.6H4v2h12.2l-3.6 3.6L14 18l6-6z",
  car: "M5 11l1.5-4.5h11L19 11v6h-2v2h-2v-2H9v2H7v-2H5v-6zm2.5 1a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3zm9 0a1.5 1.5 0 1 0 0 3 1.5 1.5 0 0 0 0-3z",
  hud: "M3 4h18v12H3zm2 2v8h14V6zM8 18h8v2H8z",
  loop: "M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z",
  back: "M15.4 7.4 14 6l-6 6 6 6 1.4-1.4L10.8 12z",
  chev: "M8.6 16.6 13.2 12 8.6 7.4 10 6l6 6-6 6z",
};
const ico = (k, cls = "ic") => `<svg class="${cls}" viewBox="0 0 24 24"><path d="${ICON[k]}"/></svg>`;
const SPEEDS = { 0.5: "0.5×", 1: "Normal", 2: "2×", 4: "4×" };
const CALIB_N = { 10: "10 frames", 20: "20 frames", 40: "40 frames", 80: "80 frames" };
const TURN = { LEFT: "Left", OFF: "Off", RIGHT: "Right" };
const VEH = { 1.8: "Car (1.8 m)", 0.8: "Motorbike (0.8 m)" };
const SLIDERS = {
  crop_top: { label: "Crop top", min: 0, max: 0.6, step: 0.05, fmt: (v) => Math.round(v * 100) + " %", help: "Removes sky and bonnet before detection." },
  lane_thresh: { label: "Lane existence threshold", min: 0.5, max: 0.99, step: 0.01, fmt: (v) => v.toFixed(2), help: "0.80 was chosen on the validation set." },
  conf_scale: { label: "Vehicle confidence thresholds", min: 0.5, max: 2, step: 0.05, fmt: (v) => "× " + v.toFixed(2), help: "Multiplies the per-class thresholds." },
};
function menuItems() {
  const c = S.controls, o = S.options, live = S.source && S.source.live;
  return [
    { k: "view", icon: "view", label: "Detectors run on", opts: o.view },
    !live && { k: "speed", icon: "speed", label: "Playback speed", opts: SPEEDS },
    !live && { k: "pacing", icon: "pacing", label: "Frame pacing", opts: o.pacing },
    { k: "precision", icon: "precision", label: "Precision", opts: o.precision, short: (v) => v.toUpperCase() },
    "sep",
    { k: "lens_model", icon: "lens", label: "Lens model", opts: o.lens_model, short: (v) => (o.lens_model[v] || v).split("(")[0].trim() },
    { k: "calib_samples", icon: "frames", label: "Lens estimate", opts: CALIB_N, action: "Re-estimate now" },
    { k: "thresholds", icon: "tune", label: "Thresholds", sliders: true },
    "sep",
    { t: "warnings", icon: "warn", label: "Collision and lane warnings" },
    { k: "turn_signal", icon: "turn", label: "Turn signal", opts: TURN },
    { k: "vehicle_w", icon: "car", label: "Recording vehicle", opts: VEH, short: (v) => (v > 1 ? "Car" : "Motorbike") },
    { t: "hud", icon: "hud", label: "Status panel on video" },
    !live && { t: "loop", icon: "loop", label: "Loop video" },
  ].filter(Boolean).map((it) => (it === "sep" ? it : { ...it, cur: it.k ? c[it.k] : c[it.t] }));
}
function renderMenu() {
  const m = $("#menu");
  if (!menuPath || !S) { m.hidden = true; return; }
  const items = menuItems();
  if (menuPath === "root") {
    m.innerHTML = items.map((it) => {
      if (it === "sep") return `<div class="sep"></div>`;
      if (it.t) return `<button class="mi" data-toggle="${it.t}" role="menuitemcheckbox" aria-checked="${!!it.cur}">${ico(it.icon)}<span class="lab">${it.label}</span><span class="sw ${it.cur ? "on" : ""}"></span></button>`;
      let val;
      if (it.sliders) val = `${Math.round(S.controls.crop_top * 100)}% · ${S.controls.lane_thresh.toFixed(2)} · ×${S.controls.conf_scale.toFixed(2)}`;
      else val = it.short ? it.short(it.cur) : (it.opts[it.cur] ?? it.opts[String(it.cur)] ?? it.cur);
      return `<button class="mi" data-sub="${it.k}" role="menuitem">${ico(it.icon)}<span class="lab">${it.label}</span><span class="val">${esc(val)}</span>${ico("chev", "chev")}</button>`;
    }).join("");
  } else {
    const it = items.find((x) => x !== "sep" && x.k === menuPath);
    if (!it) { menuPath = "root"; return renderMenu(); }
    let body;
    if (it.sliders) {
      body = Object.entries(SLIDERS).map(([k, s]) => `<div class="slider"><div class="top"><span>${s.label}</span><b id="mv-${k}">${s.fmt(S.controls[k])}</b></div>
        <input type="range" data-slider="${k}" min="${s.min}" max="${s.max}" step="${s.step}" value="${S.controls[k]}"><small>${s.help}</small></div>`).join("");
    } else {
      body = Object.entries(it.opts).map(([v, lab]) => `<button class="mi opt" data-set="${it.k}" data-v="${esc(v)}" role="menuitemradio" aria-checked="${String(it.cur) === String(v)}"><span class="tick"></span><span class="lab">${esc(lab)}</span></button>`).join("");
      if (it.action) body += `<div class="sep"></div><button class="mi" data-action="recal"><span class="tick"></span><span class="lab">${it.action}</span></button>`;
    }
    m.innerHTML = `<div class="mhead"><button type="button" data-back aria-label="Back">${ico("back", "")}</button>${it.label}</div>${body}`;
  }
  m.hidden = false;
}
function openMenu() { menuPath = "root"; $("#gear").setAttribute("aria-expanded", "true"); player.classList.add("menu-open"); renderMenu(); }
function closeMenu() { menuPath = null; $("#gear").setAttribute("aria-expanded", "false"); player.classList.remove("menu-open"); renderMenu(); }
$("#gear").onclick = (e) => { e.stopPropagation(); menuPath ? closeMenu() : openMenu(); };
$("#menu").addEventListener("click", (e) => {
  e.stopPropagation();
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.back !== undefined) { menuPath = "root"; return renderMenu(); }
  if (b.dataset.sub) { menuPath = b.dataset.sub; return renderMenu(); }
  if (b.dataset.toggle) { control(b.dataset.toggle, !S.controls[b.dataset.toggle]); return renderMenu(); }
  if (b.dataset.action === "recal") { api("/api/recalibrate", {}); toast("Re-estimating the lens…"); return closeMenu(); }
  if (b.dataset.set) {
    const k = b.dataset.set, cur = S.controls[k];
    const v = typeof cur === "number" ? parseFloat(b.dataset.v) : b.dataset.v;
    control(k, v);
    menuPath = "root";
    renderMenu();
  }
});
$("#menu").addEventListener("input", (e) => {
  const k = e.target.dataset.slider;
  if (k) $("#mv-" + k).textContent = SLIDERS[k].fmt(parseFloat(e.target.value));
});
$("#menu").addEventListener("change", (e) => {
  const k = e.target.dataset.slider;
  if (k) { S.controls[k] = parseFloat(e.target.value); api("/api/control", { [k]: parseFloat(e.target.value) }).catch(showErr); }
});
document.addEventListener("click", (e) => {
  if (menuPath && !e.target.closest("#menu")) closeMenu();
  if (!e.target.closest(".dropdown")) $("#more-menu").hidden = true;
});

// ------------------------------------------------------------------ actions under the player
$("#more-btn").onclick = (e) => { e.stopPropagation(); $("#more-menu").hidden = !$("#more-menu").hidden; };
$("#reset").onclick = () => { api("/api/reset_stats", {}); $("#more-menu").hidden = true; toast("Statistics reset"); };
$("#rec").onclick = () => S && S.source && api("/api/record", { on: !S.recording });
$("#desc-toggle").onclick = () => {
  const more = $("#desc-more");
  more.hidden = !more.hidden;
  $("#desc-toggle").textContent = more.hidden ? "...more" : "Show less";
  if (!more.hidden) render();
};
$$("#win-seg button").forEach((b) => (b.onclick = () => { statWin = b.dataset.v; setPressed($("#win-seg"), statWin); render(); }));

// feedback dialog: new entry (rating up / down / none) or editing a saved one
let fbMode = null;   // {kind: "new", rating} | {kind: "edit", entry}
let fbView = "";
function grabScreen() {
  const order = S && S.controls.view === "fisheye" ? ["fisheye"] : ["undistorted", "fisheye"];
  for (const k of order) {
    const img = $(`.screen[data-k="${k}"] img`);
    if (img && img.naturalWidth) {
      const cv = document.createElement("canvas");
      cv.width = img.naturalWidth; cv.height = img.naturalHeight;
      try { cv.getContext("2d").drawImage(img, 0, 0); return cv.toDataURL("image/jpeg", 0.8); } catch (_) { return ""; }
    }
  }
  return "";
}
function predText(views) {
  const b = (S && S.live && S.live.b) || {};
  return views.filter((k) => b[k]).map((k) => `${BR_LABEL[k]}: ${b[k].level === "OFF" ? "warnings off" : b[k].level} · ${b[k].lanes} lanes · ${b[k].tracks} vehicles (tracked)`).join("   |   ");
}
function openFeedback() {
  if (!S || !S.live) { toast("Play a video first: there is no prediction on screen yet"); return; }
  fbMode = { kind: "new" };
  fbView = "";
  setPressed($("#fb-view"), fbView);
  $("#fb-view").closest("fieldset").hidden = S.controls.view !== "compare";
  $("#fb-title").textContent = "Save this frame";
  $("#fb-img").src = grabScreen();
  $("#fb-pred").textContent = "Predicted now: " + predText(Object.keys(S.live.b));
  $("#t-level").value = ""; $("#t-lanes").value = ""; $("#t-veh").value = ""; $("#fb-note").value = "";
  $("#fb-delete").hidden = true;
  $("#fb-dlg").showModal();
}
function openEdit(entry) {
  fbMode = { kind: "edit", entry };
  $("#fb-view").closest("fieldset").hidden = true;
  $("#fb-title").textContent = "Saved frame";
  const img = entry.images.undistorted || entry.images.fisheye;
  $("#fb-img").src = img ? "/feedback/img/" + encodeURIComponent(img) : "";
  const pv = entry.per_view || {};
  $("#fb-pred").textContent = `${entry.source || ""} at ${clock(entry.video_t)} · ` + Object.entries(pv).map(([k, p]) =>
    `${BR_LABEL[k]}: ${p.level === "OFF" ? "warnings off" : p.level} · ${p.lanes} lanes · ${p.tracks} vehicles`).join("   |   ");
  const t = entry.truth || {};
  $("#t-level").value = t.level || ""; $("#t-lanes").value = t.lanes ?? ""; $("#t-veh").value = t.vehicles ?? "";
  $("#fb-note").value = entry.note || "";
  $("#fb-delete").hidden = false;
  $("#fb-dlg").showModal();
}
$$("#fb-view button").forEach((b) => (b.onclick = () => { fbView = b.dataset.v; setPressed($("#fb-view"), fbView); }));
$("#save-frame").onclick = () => openFeedback();
$("#fb-save").onclick = async () => {
  const truth = { level: $("#t-level").value, lanes: $("#t-lanes").value, vehicles: $("#t-veh").value };
  const note = $("#fb-note").value;
  try {
    if (fbMode.kind === "new") {
      await api("/api/feedback", { rating: null, view: fbView, note, truth });
      toast("Frame saved");
    } else {
      await api("/api/history/" + encodeURIComponent(fbMode.entry.id), { note, truth });
      toast("Saved frame updated");
    }
    $("#fb-dlg").close();
    loadHistory();
  } catch (e) { toast(e.message); }
};
$("#fb-delete").onclick = async () => {
  if (!confirm("Delete this saved frame and its images?")) return;
  await api("/api/history/" + encodeURIComponent(fbMode.entry.id), undefined, "DELETE");
  $("#fb-dlg").close();
  toast("Deleted");
  loadHistory();
};

// ------------------------------------------------------------------ polling + render
async function poll() {
  try {
    S = await (await fetch("/api/state")).json();
    render();
  } catch (_) {
    $("#status").dataset.state = "error";
    $("#status-text").textContent = "Server offline";
  }
  setTimeout(poll, document.hidden ? 1500 : 250);
}
const STATE_TEXT = { loading: "Loading models", idle: "Idle", opening: "Opening", calibrating: "Estimating lens",
  ready: "Ready", running: "Running", ended: "Ended", error: "Error" };

function render() {
  if (!S) return;
  const c = S.controls, st = S.status, src = S.source;
  const paused = st.state === "running" && !c.playing;
  $("#status").dataset.state = paused ? "idle" : st.state;
  $("#status-text").textContent = paused ? "Paused" : STATE_TEXT[st.state] || st.state;
  $("#status").title = st.message;
  const errEl = $("#src-err");
  if (st.state === "error") { showErr(new Error(st.message)); errEl.dataset.from = "status"; }
  else if (errEl.dataset.from === "status") { errEl.hidden = true; errEl.dataset.from = ""; }

  // player
  if (player.dataset.view !== c.view) {
    player.dataset.view = c.view;
    // reconnect the video streams: a browser keeps the size of a stream's first image
    $$("#player img[data-stream]").forEach((img) => { if (img.src) img.src = img.dataset.stream + "?r=" + Date.now(); });
  }
  player.classList.toggle("paused", !c.playing);
  const busy = ["opening", "calibrating", "loading"].includes(st.state);
  $("#cover").hidden = !!src && !busy;
  if (busy) {
    $("#cover-title").textContent = st.state === "calibrating" ? "Estimating the lens…" : st.state === "loading" ? "Loading the models…" : "Opening…";
    $("#cover-sub").textContent = st.message;
    $("#cover-open").hidden = true;
  } else {
    $("#cover-title").textContent = "No video open";
    $("#cover-sub").textContent = "Open the sample street video, or choose a file, image, camera or stream on the right.";
    $("#cover-open").hidden = false;
  }
  const isImage = src && src.kind === "image";
  $("#big-play").hidden = !src || !S.calib || c.playing || busy || isImage;
  $("#play").disabled = !src || !S.calib;
  // SVG elements have no .hidden property, so toggle the attribute itself
  $("#ico-play").toggleAttribute("hidden", !!c.playing);
  $("#ico-pause").toggleAttribute("hidden", !c.playing);
  $("#play").setAttribute("aria-label", c.playing ? "Pause" : "Play");
  $("#play").title = c.playing ? "Pause (k)" : "Play (k)";
  const live = src && src.live;
  $("#progress").style.visibility = live || isImage || !src ? "hidden" : "visible";
  $("#t-sep").hidden = $("#t-len").hidden = !!live;
  $("#live-tag").hidden = !live;
  if (src && !live) {
    seek.max = String(Math.max(1, src.duration));
    if (!seeking) { seek.value = String(S.position.t); $("#t-now").textContent = clock(S.position.t); }
    $("#t-len").textContent = clock(src.duration);
  } else {
    $("#t-now").textContent = clock(S.position.t);
  }
  paintSeek();
  setPressed($("#view-seg"), c.view);
  $("#warn-btn").setAttribute("aria-pressed", String(!!c.warnings));
  BR.forEach((k) => {
    const b = S.live && S.live.b[k];
    const el = $("#badge-" + k);
    const lv = b ? b.level : "";
    el.dataset.l = lv;
    el.textContent = !b ? "" : lv === "OFF" ? "WARNINGS OFF" : lv + (isNum(b.ttc_s) ? ` · TTC ${b.ttc_s.toFixed(1)} s` : "");
  });
  if (menuPath === "root") renderMenu();

  // title + meta
  $("#title").textContent = src ? src.name : "No video open";
  const parts = [];
  if (src) {
    parts.push(`<b>${src.w} × ${src.h}</b>`);
    if (!isImage) parts.push(src.live ? "live" : `${src.fps.toFixed(0)} fps · ${clock(src.duration)}`);
    else parts.push("still image");
  }
  if (S.calib) parts.push(`lens: ${esc(S.calib.model)}`);
  parts.push(S.device === "cuda" ? `GPU ${esc(S.gpu || "")}` : "CPU");
  parts.push((c.precision || "fp32").toUpperCase());
  $("#meta-line").innerHTML = parts.join(" · ");
  const rec = $("#rec");
  rec.setAttribute("aria-pressed", String(!!S.recording));
  rec.disabled = !src;
  $("#rec-label").textContent = S.recording ? "Stop" : "Record";
  $("#rec-sub").textContent = S.recording ? `recording · ${clock(S.recording.seconds)}` : "processed video";
  $("#recs").innerHTML = S.recordings.length ? S.recordings.map((r) => r.state === "ready"
    ? `<a href="/download/recording/${encodeURIComponent(r.name)}" title="Download">⬇ ${esc(r.name)}</a>`
    : `<span class="muted small">${esc(r.name)} · encoding…</span>`).join("") : `<span class="muted small">None yet</span>`;
  $("#save-frame").disabled = !S.live;

  // side column
  $("#s-name").textContent = src ? src.name : "–";
  $("#s-size").textContent = src ? `${src.w} × ${src.h} pixels` : "–";
  $("#s-fps").textContent = src ? (isImage ? "still image" : `${src.fps.toFixed(1)} fps`) : "–";
  $("#s-len").textContent = src ? (src.live ? "live" : isImage ? "1 frame" : `${clock(src.duration)} (${fint(src.frames)} frames)`) : "–";
  $("#m-device").textContent = S.device === "cuda" ? `GPU · ${S.gpu}` : "CPU";
  renderLens();

  renderSummary();
  if (!$("#desc-more").hidden && !$("#tab-live").hidden) {
    renderStatsTable();
    renderThroughput();
    renderCharts();
    renderRegister();
  }
}

function renderSummary() {
  const L = S.live;
  const el = $("#desc-summary");
  if (!L) { el.textContent = S.source ? "Waiting for the first processed frame…" : "Statistics appear here once the video plays."; return; }
  const chips = Object.keys(L.b).map((k) => {
    const b = L.b[k];
    return `<span class="live-chip"><i class="sw ${k === "fisheye" ? "fish" : "und"}"></i><b>${BR_LABEL[k]}</b>
      <span class="lvl" data-l="${b.level}">${b.level === "OFF" ? "OFF" : b.level}</span>
      ${b.lanes} lanes · ${b.dets} detections · ${b.tracks} tracks</span>`;
  }).join("");
  const main = L.b.undistorted || L.b.fisheye;
  el.innerHTML = `${chips}<span class="muted">${f(L.proc_fps, 1)} fps · ${f(L.total_ms, 1)} ms per frame</span>
    <span class="msg">${main && main.level !== "OFF" ? esc(main.message || "No active warning") : ""}</span>`;
}

function renderLens() {
  const cal = S.calib;
  const key = cal ? cal.when + cal.model_key + document.documentElement.dataset.theme + $("#lens-chart").clientWidth : "none";
  if (key === lastCalibKey) return;
  lastCalibKey = key;
  const tb = $("#params tbody");
  if (!cal) {
    $("#lens-sub").textContent = S.status.state === "calibrating" ? "estimating…" : "–";
    tb.innerHTML = `<tr><td class="muted">${S.status.state === "calibrating" ? esc(S.status.message) : "Open a source to estimate the lens."}</td></tr>`;
    drawLine($("#lens-chart"), null);
    lastCalibKey = S.status.state === "calibrating" ? null : key;
    return;
  }
  $("#lens-sub").textContent = `${cal.model} · ${cal.samples} frames`;
  const p = cal.params, sd = cal.std;
  const row = (l, v, s) => `<tr><td>${l}</td><td>${v}${s ? ` <span class="muted">± ${s}</span>` : ""}</td></tr>`;
  tb.innerHTML =
    row("Focal length (pixels)", p.fx.toFixed(1), sd.fx.toFixed(1)) +
    ["k1", "k2", "k3", "k4"].map((k) => row(k, p[k].toFixed(4), sd[k].toFixed(4))).join("") +
    row("Principal point", `${p.cx.toFixed(0)}, ${p.cy.toFixed(0)}`) +
    row("Model time per frame", cal.model_ms_per_frame.toFixed(1) + " ms") +
    row("Estimated at", cal.when);
  drawLine($("#lens-chart"), cal.curve.theta_deg.map((t, i) => ({ x: t, y: cal.curve.r_px[i] })));
}

// ------------------------------------------------------------------ statistics
const MEASURES = [
  ["lanes", "Lanes detected", 2, ""],
  ["ego", "Frames with the ego lane found", 1, " %", "share of frames"],
  ["lane_conf", "Lane confidence", 3, ""],
  ["dets", "Vehicle detections", 2, "", "before tracking"],
  ["det_conf", "Detection confidence", 3, ""],
  ["tracks", "Confirmed tracks", 2, "", "after OC-SORT"],
  ["new_ids_per_min", "New track IDs per minute", 1, "", "per minute of video"],
  ["warn", "Frames with CAUTION or DANGER", 1, " %", "share of frames"],
  ["prep_ms", "Input preparation time", 2, " ms", "crop, plus undistortion for B"],
  ["frames", "Frames counted", 0, ""],
];
function renderStatsTable() {
  const s = S.stats[statWin];
  const a = s.fisheye || {}, b = s.undistorted || {};
  $("#cmp-table tbody").innerHTML = MEASURES.map(([k, label, d, unit, hint]) => {
    const va = a[k], vb = b[k];
    const diff = isNum(va) && isNum(vb) ? vb - va : null;
    const fd = (v) => (k === "frames" ? fint(v) : f(v, d, unit));
    const dd = diff === null || k === "frames" ? "–" : (diff > 0 ? "+" : diff < 0 ? "−" : "±") + Math.abs(diff).toFixed(d) + unit;
    return `<tr><td>${label}${hint ? `<span class="hint">${hint}</span>` : ""}</td><td>${fd(va)}</td><td>${fd(vb)}</td><td>${dd}</td></tr>`;
  }).join("");
}
function renderThroughput() {
  const L = S.live;
  $("#k-fps").textContent = L ? f(L.proc_fps, 1) : "–";
  $("#k-fps-d").textContent = S.source && S.source.kind !== "image" ? `source ${S.source.fps.toFixed(0)} fps` : "";
  $("#k-ms").textContent = L ? f(L.total_ms, 1) : "–";
  $("#k-frames").textContent = fint(S.totals.frames);
  $("#k-drop").textContent = f(S.totals.dropped_pct, 1) + " %";
  $("#prec-note").textContent = `${(S.controls.precision || "fp32").toUpperCase()} · ${S.device === "cuda" ? S.gpu : "CPU"}`;
  const parts = [];
  if (L) {
    const n = Object.keys(L.b).length;
    BR.forEach((k) => { if (L.b[k]) parts.push([k === "fisheye" ? "Crop (A)" : "Undistort + crop (B)", L.b[k].prep_ms]); });
    parts.push([`Lane model (${n} image${n > 1 ? "s" : ""})`, L.lane_ms]);
    parts.push([`Vehicle model (${n} image${n > 1 ? "s" : ""})`, L.obj_ms]);
    const known = parts.reduce((s, p) => s + p[1], 0);
    parts.push(["Tracking, warnings, drawing, encoding", Math.max(0, L.total_ms - known)]);
  }
  const mx = Math.max(1, ...parts.map((p) => p[1]));
  $("#stages").innerHTML = parts.map(([l, v]) =>
    `<div class="stage"><span>${l}</span><div class="track"><div class="fill" style="width:${(100 * v) / mx}%"></div></div><span class="num">${f(v, 1)} ms</span></div>`).join("");
}

// ------------------------------------------------------------------ charts
function smooth(rows, key) {
  const out = [];
  let sum = 0, n = 0;
  const q = [];
  for (const r of rows) {
    const v = r[key];
    if (isNum(v)) { q.push([r.ago, v]); sum += v; n++; }
    while (q.length && q[0][0] <= r.ago - 1) { const [, ov] = q.shift(); sum -= ov; n--; }
    out.push(isNum(v) && n ? sum / n : null);
  }
  return out;
}
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function setupCanvas(cv) {
  const dpr = devicePixelRatio || 1;
  // the CSS height comes from the markup's height attribute, read once: setting cv.height below rewrites that
  // attribute with the device-pixel size, so reading it again would grow the chart on every redraw
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute("height");
  const w = cv.clientWidth, h = parseInt(cv.dataset.h, 10);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px";
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}
function axes(ctx, w, h, pad, ymax, xticks, xfmt, xmin, xmax, ydec) {
  ctx.font = `11px ${css("--sans").split(",")[0]}`;
  ctx.fillStyle = css("--muted");
  ctx.strokeStyle = css("--line");
  ctx.lineWidth = 1;
  for (let i = 0; i <= 2; i++) {
    const y = pad.t + (h - pad.t - pad.b) * (1 - i / 2);
    ctx.beginPath(); ctx.moveTo(pad.l, Math.round(y) + 0.5); ctx.lineTo(w - pad.r, Math.round(y) + 0.5); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText((ymax * i / 2).toFixed(ydec), pad.l - 5, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  xticks.forEach((t) => ctx.fillText(xfmt(t), pad.l + ((t - xmin) / (xmax - xmin)) * (w - pad.l - pad.r), h - pad.b + 5));
}
const chartState = new Map();
function renderCharts() {
  const rows = S.chart || [];
  $$(".charts canvas").forEach((cv) => {
    const key = cv.dataset.f;
    drawSeries(cv, rows, BR.map((k) => ({ k, color: css(k === "fisheye" ? "--fish" : "--und"), vals: smooth(rows, `${k}_${key}`) })), key);
  });
}
function drawSeries(cv, rows, series, key) {
  const [ctx, w, h] = setupCanvas(cv);
  const pad = { l: 30, r: 6, t: 8, b: 20 };
  const xmin = -60, xmax = 0;
  const all = series.flatMap((s) => s.vals.filter(isNum));
  const ymax = key === "det_conf" ? 1 : niceMax(Math.max(1, ...all) * 1.1);
  const ydec = key === "det_conf" ? 1 : ymax < 3 ? 1 : 0;
  axes(ctx, w, h, pad, ymax, [-60, -30, 0], (t) => (t === 0 ? "now" : `${t} s`), xmin, xmax, ydec);
  const X = (a) => pad.l + ((a - xmin) / (xmax - xmin)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / ymax);
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = css("--muted");
  (S.markers || []).forEach((m) => {
    if (m.ago < xmin) return;
    const x = Math.round(X(m.ago)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
  });
  ctx.restore();
  ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.lineCap = "round";
  series.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.beginPath();
    let pen = false;
    rows.forEach((r, i) => {
      const v = s.vals[i];
      if (!isNum(v) || r.ago < xmin) { pen = false; return; }
      const x = X(r.ago), y = Y(Math.min(v, ymax));
      if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      pen = true;
    });
    ctx.stroke();
  });
  const st = chartState.get(cv);
  if (st && st.x !== null && rows.length) {
    const ago = xmin + ((st.x - pad.l) / (w - pad.l - pad.r)) * (xmax - xmin);
    let best = 0;
    rows.forEach((r, i) => { if (Math.abs(r.ago - ago) < Math.abs(rows[best].ago - ago)) best = i; });
    const x = X(rows[best].ago);
    ctx.strokeStyle = css("--ink-2"); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, pad.t); ctx.lineTo(Math.round(x) + 0.5, h - pad.b); ctx.stroke();
    const d = key === "det_conf" ? 3 : 2;
    const near = (S.markers || []).filter((m) => Math.abs(m.ago - rows[best].ago) < 2);
    showTip(`<div class="tt-h">${rows[best].ago.toFixed(1)} s ago</div>` +
      series.map((s) => `<div class="tt-row"><i class="sw" style="background:${s.color}"></i>${BR_LABEL[s.k]}: ${f(s.vals[best], d)}</div>`).join("") +
      near.map((m) => `<div>#${m.id} ${esc(m.change)}</div>`).join(""), st.cx, st.cy);
  }
}
function drawLine(cv, rows) {
  const [ctx, w, h] = setupCanvas(cv);
  const pad = { l: 30, r: 6, t: 8, b: 20 };
  if (!rows) {
    ctx.fillStyle = css("--muted"); ctx.font = `12px ${css("--sans").split(",")[0]}`; ctx.textAlign = "center";
    ctx.fillText("No lens estimate yet", w / 2, h / 2);
    return;
  }
  const ymax = niceMax(Math.max(...rows.map((r) => r.y)) * 1.05);
  axes(ctx, w, h, pad, ymax, [0, 30, 60, 90], (t) => `${t}°`, 0, 90, 0);
  const X = (a) => pad.l + (a / 90) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (h - pad.t - pad.b) * (1 - v / ymax);
  ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2;
  ctx.beginPath();
  rows.forEach((r, i) => (i ? ctx.lineTo(X(r.x), Y(r.y)) : ctx.moveTo(X(r.x), Y(r.y))));
  ctx.stroke();
  const st = chartState.get(cv);
  if (st && st.x !== null) {
    const a = ((st.x - pad.l) / (w - pad.l - pad.r)) * 90;
    let best = 0;
    rows.forEach((r, i) => { if (Math.abs(r.x - a) < Math.abs(rows[best].x - a)) best = i; });
    const r = rows[best];
    ctx.fillStyle = css("--accent");
    ctx.beginPath(); ctx.arc(X(r.x), Y(r.y), 4, 0, 2 * Math.PI); ctx.fill();
    showTip(`<div class="tt-h">Ray angle ${r.x.toFixed(0)}°</div>Image radius ${r.y.toFixed(1)} pixels`, st.cx, st.cy);
  }
}
function hookHover(cv, redraw) {
  chartState.set(cv, { x: null });
  cv.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect();
    chartState.set(cv, { x: e.clientX - r.left, cx: e.clientX, cy: e.clientY });
    redraw();
  });
  cv.addEventListener("mouseleave", () => { chartState.set(cv, { x: null }); hideTip(); redraw(); });
}
$$(".charts canvas").forEach((cv) => hookHover(cv, () => S && renderCharts()));
hookHover($("#lens-chart"), () => { lastCalibKey = null; S && renderLens(); });
addEventListener("resize", () => { lastCalibKey = null; render(); if (CMP && !$("#tab-compare").hidden) renderComparison(CMP); });

let regKey = "";
function renderRegister() {
  const segs = S.segments.slice().reverse();
  const key = JSON.stringify(segs.map((s) => [s.id, s.frames, s.change]));
  if (key === regKey) return;
  regKey = key;
  const v = (s, k, m, d) => { const x = s.stats[k]; return x && isNum(x[m]) ? x[m].toFixed(d) : "–"; };
  $("#seg-table tbody").innerHTML = segs.map((s) => `<tr>
    <td>${s.id}</td><td style="text-align:left">${esc(s.change)}</td><td>${s.wall}</td>
    <td>${f(s.start_video_t, 1)}–${f(s.end_video_t, 1)}</td><td>${fint(s.frames)}</td>
    <td>${v(s, "fisheye", "dets", 2)}</td><td>${v(s, "undistorted", "dets", 2)}</td>
    <td>${v(s, "fisheye", "lanes", 2)}</td><td>${v(s, "undistorted", "lanes", 2)}</td>
    <td>${v(s, "fisheye", "ego", 1)}</td><td>${v(s, "undistorted", "ego", 1)}</td>
    <td>${v(s, "fisheye", "new_ids_per_min", 1)}</td><td>${v(s, "undistorted", "new_ids_per_min", 1)}</td></tr>`).join("");
}

// ------------------------------------------------------------------ saved predictions (history)
async function loadHistory() {
  try { HIST = await api("/api/history?limit=300"); } catch (_) { return; }
  renderHistory();
}
function histCard(e) {
  const img = e.images.undistorted || e.images.fisheye;
  const p = e.predicted || {};
  const t = e.truth || {};
  let truth = "no correct answer added";
  if (Object.keys(t).length) {
    const ok = t.level && p.level ? (t.level === p.level ? `<span class="truth-ok">warning right</span>` : `<span class="truth-bad">warning wrong</span>`) : "";
    truth = `correct answer: ${[t.level, isNum(t.lanes) ? t.lanes + " lanes" : "", isNum(t.vehicles) ? t.vehicles + " vehicles" : ""].filter(Boolean).join(", ")}${ok ? " · " + ok : ""}`;
  }
  const lv = p.level && p.level !== "OFF" ? p.level : "";
  return `<button class="hist-item" type="button" data-id="${esc(e.id)}">
    <div class="hi-thumb">${img ? `<img loading="lazy" src="/feedback/img/${encodeURIComponent(img)}" alt="">` : ""}${lv ? `<span class="lv" data-l="${lv}">${lv}</span>` : ""}<span class="dur">${clock(e.video_t)}</span></div>
    <div><p class="hi-title">${p.lanes ?? "–"} lanes · ${p.vehicles ?? "–"} vehicles — ${esc(e.source || "")}</p>
    <div class="hi-meta">${truth}<br>${esc(e.saved_at.replace("T", " "))}${e.note ? " · " + esc(e.note.slice(0, 60)) : ""}</div></div></button>`;
}
function renderHistory() {
  const all = HIST.entries || [];
  $("#side-history").innerHTML = all.length ? all.slice(0, 6).map(histCard).join("")
    : `<p class="muted small">Nothing saved yet. Use Save frame under the video.</p>`;
  const hasTruth = (e) => e.truth && Object.keys(e.truth).length;
  const sel = all.filter((e) => histFilter === "all" || (histFilter === "truth" ? hasTruth(e) : !hasTruth(e)));
  $("#hist-grid").innerHTML = sel.length ? sel.map(histCard).join("") : `<p class="muted">No saved frames in this view.</p>`;
  const s = HIST.summary || {};
  $("#save-sub").textContent = s.saved ? `${fint(s.saved)} saved so far` : "to the saved frames";
  $("#fb-summary").innerHTML = [
    [fint(s.saved), "saved frames"], [fint(s.with_ground_truth), "with a correct answer"],
    [isNum(s.warning_level_accuracy_pct) ? s.warning_level_accuracy_pct.toFixed(0) + " %" : "–", `warning level right (${fint(s.warning_level_checked)} checked)`],
  ].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
  $$(".hist-item").forEach((b) => (b.onclick = () => {
    const e = all.find((x) => x.id === b.dataset.id);
    if (e) openEdit(e);
  }));
}
$$("#hist-filter .chip").forEach((b) => (b.onclick = () => { histFilter = b.dataset.f; setPressed($("#hist-filter"), histFilter, "f"); renderHistory(); }));

// ------------------------------------------------------------------ model comparison
let CMP = null;
async function loadComparison() {
  if (!CMP) CMP = await api("/api/comparison");
  renderComparison(CMP);
}
function renderComparison(d) {
  const u = d.undistortion;
  if (!u) {
    $("#und-table tbody").innerHTML = `<tr><td>Evaluation files not found (FisheyeDistortion/models/kout/fisheye-v3-eval2/eval.json, out/polar_report/bench_cpu.json).</td></tr>`;
  } else {
    const n = u.rows[0].n_test;
    $("#und-hint").textContent = `test set, ${n.toLocaleString("en-US")} images · mean ± standard deviation over seeds`;
    $("#und-table thead").innerHTML = `<tr><th>Model</th><th>Role</th><th>Parameters (M)</th><th>CPU latency (ms)</th><th>T4 latency (ms)</th><th>Grid error (px)</th><th>Grid error, unseen places (px)</th><th>PSNR, median (dB)</th><th>Seeds</th></tr>`;
    $("#und-table tbody").innerHTML = u.rows.map((r) => `<tr class="${r.role === "Proposed" ? "proposed" : ""}" title="${esc(r.runs.join("\n"))}">
      <td>${r.model}</td><td style="font-family:var(--sans)">${r.role}</td><td>${r.params_m.toFixed(3)}</td><td>${f(r.cpu_ms, 2)}</td><td>${f(r.t4_ms, 2)}</td>
      <td>${r.grid_px.toFixed(2)}${r.seeds > 1 ? ` <span class="muted">± ${r.grid_px_sd.toFixed(2)}</span>` : ""}</td><td>${f(r.grid_px_unseen, 2)}</td>
      <td>${r.psnr.toFixed(2)}${r.seeds > 1 ? ` <span class="muted">± ${r.psnr_sd.toFixed(2)}</span>` : ""}</td><td>${r.seeds}</td></tr>`).join("");
    const charts = [["grid_px", "Grid error", "pixels, lower is better", 2], ["psnr", "PSNR, median", "decibels, higher is better", 2],
      ["cpu_ms", "CPU latency", "milliseconds per image", 2], ["params_m", "Parameters", "millions", 2]];
    $("#und-charts").innerHTML = charts.map(([k, t, sub, dd]) => `<div><p class="chart-title">${t}</p><p class="chart-sub">${sub}</p>${hbars(u.rows, k, dd)}</div>`).join("");
    $("#und-note").textContent = `CPU latency: one image, batch size 1, median of 5 × 30 runs on the same CPU; the figure for our model includes the ${u.polar_unwrap_ms} ms angle–radius resampling. Hover a row for the run names.`;
    bindBarTips($("#und-charts"));
  }
  const det = d.detection;
  if (det) {
    const cols = [["precision", "Precision"], ["recall", "Recall"], ["map50", "mAP50"], ["map50_95", "mAP50–95"]];
    $("#det-table thead").innerHTML = `<tr><th>Model</th><th>Parameters (M)</th><th>GFLOPs</th>${cols.map((c) => `<th>${c[1]}</th>`).join("")}<th>End-to-end pipeline (fps)</th></tr>`;
    $("#det-table tbody").innerHTML = ["YOLO11n", "YOLO26n"].map((m) => {
      const a = det[m].rows.all;
      const fps = det[m].pipeline_fps ? det[m].pipeline_fps.end_to_end_fps : null;
      return `<tr class="${m === "YOLO26n" ? "proposed" : ""}"><td>${m}</td><td>${f(det[m].params_m, 2)}</td><td>${f(det[m].gflops, 1)}</td>${cols.map((c) => `<td>${a[c[0]].toFixed(3)}</td>`).join("")}<td>${f(fps, 1)}</td></tr>`;
    }).join("");
    $("#det-chart").innerHTML = `<div class="grouped">${d.classes.map((c) => `<div class="grp"><div class="bars">${["YOLO11n", "YOLO26n"].map((m, i) => {
      const v = det[m].rows[c] ? det[m].rows[c].map50 : 0;
      return `<div class="b" data-tip="${c} · ${m}: mAP50 ${v.toFixed(3)}" style="height:${100 * v}%;background:var(${i ? "--und" : "--fish"})"><span>${v.toFixed(2)}</span></div>`;
    }).join("")}</div></div>`).join("")}</div><div class="grouped-labels">${d.classes.map((c) => `<div>${c}</div>`).join("")}</div>`;
    bindBarTips($("#det-chart"));
  } else {
    $("#det-table tbody").innerHTML = `<tr><td>Detection logs not found.</td></tr>`;
  }
  const lane = d.lane;
  if (lane) {
    $("#lane-table thead").innerHTML = `<tr><th>Model</th><th>Role</th><th>Parameters (M)</th><th>Validation F1</th><th>Epochs</th><th>Test F1</th></tr>`;
    $("#lane-table tbody").innerHTML = Object.keys(lane).map((m) => {
      const used = m.includes("ResNet");
      return `<tr class="${used ? "proposed" : ""}"><td>${m}</td><td style="font-family:var(--sans)">${used ? "Used in the pipeline" : "Earlier variant (retired)"}</td><td>${lane[m].params_m.toFixed(2)}</td><td>${lane[m].val_f1.toFixed(3)}</td><td>${lane[m].epoch}</td><td>${lane[m].test ? lane[m].test.f1.toFixed(3) + ` <span class="muted">(${lane[m].test.n_test.toLocaleString("en-US")} images)</span>` : "–"}</td></tr>`;
    }).join("");
  } else {
    $("#lane-table tbody").innerHTML = `<tr><td>Lane checkpoints not found.</td></tr>`;
  }
}
function hbars(rows, key, d) {
  const mx = Math.max(...rows.map((r) => r[key]));
  return rows.map((r) => `<div class="hbar ${r.role === "Proposed" ? "proposed" : ""}" data-tip="${r.model} (${r.role}): ${r[key].toFixed(d)}">
    <span class="name">${r.model}</span><div class="track"><div class="bar" style="width:${(78 * r[key]) / mx}%"></div>
    <span class="val" style="left:${(78 * r[key]) / mx}%">${r[key].toFixed(d)}</span></div></div>`).join("");
}
function bindBarTips(root) {
  $$("[data-tip]", root).forEach((el) => {
    el.addEventListener("mousemove", (e) => showTip(el.dataset.tip, e.clientX, e.clientY));
    el.addEventListener("mouseleave", hideTip);
  });
}

poll();
loadHistory();
setInterval(() => { if (!document.hidden) loadHistory(); }, 15000);
