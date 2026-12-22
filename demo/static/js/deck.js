// The slide engine. The address holds the place: #/11/2 is slide 11 after two presses. Any place can be drawn from
// nothing, so reload, Back and the return from the demo always show the same thing.
import { bars as barChart, dots, lines, spectrogram } from "./charts.js";
import { clipGrid } from "./clips.js";
import { field } from "./dither.js";
import { clamp, ease, mix, tween } from "./motion.js";
import { bars, blend, fit } from "./wave.js";

const $ = (id) => document.getElementById(id);
const root = document.documentElement, body = document.body;
const load = async (name) => (await fetch(`/static/data/${name}.json`)).json();
const [site, extra] = await Promise.all([load("site"), load("deck")]);
const { summary, clips, dog } = site;
const MODELS = ["SVM", "Small CNN", "YAMNet", "CNN14"], BEST = 3;

// ---------------------------------------------------------------- numbers in the text
const gains = summary.noise0.aug.map((v, i) => v - summary.noise0.clean[i]);
const data = {
  ...site, ...extra, gains: { min: Math.min(...gains), max: Math.max(...gains) },
  ece: { before: summary.ece0.aug_before[BEST] * 100, after: summary.ece0.aug_after[BEST] * 100 },
};
for (const e of document.querySelectorAll("[data-v]")) {
  const v = e.dataset.v.split(".").reduce((o, k) => o[k], data), d = +(e.dataset.d ?? 1);
  e.textContent = ("sign" in e.dataset && v > 0 ? "+" : "") + v.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });
}

// ---------------------------------------------------------------- what each scene draws: scene id -> f(step, ms)
// step -1 is the scene before it appears. ms is 0 when the state must be there at once.
const draw = {};

for (const t of extra.tiles) {
  const li = document.createElement("li"), c = document.createElement("canvas"), name = document.createElement("span");
  name.textContent = t.name[0].toUpperCase() + t.name.slice(1);
  li.append(c, name);
  $("tiles").append(li);
  spectrogram(c, t);
}

const ring = field($("ring"), "ring", (w, h) => {
  const tall = w < 720, r = tall ? w * .3 : Math.min(h * .33, w * .2);
  return { uRing: tall ? [w * .98, h * .44, r] : [w - r * 1.12, h * .5, r] };
});
ring.bands(dog.levels.clean.bands);
const FALL = [["85.2%", "Accuracy on clean sound", 85.2], ["78.5%", "Accuracy with some noise, 20 dB", 78.5],
              ["62.7%", "Accuracy with more noise, 10 dB", 62.7], ["49.5%", "Accuracy when noise is as loud as the sound, 0 dB", 49.5]];
let fallen = 0;
draw.s4 = (step, ms) => {
  const from = fallen, to = step > 0 ? 3 : 0;
  tween("fall", ms && 1600, (t) => {
    fallen = mix(from, to, t);
    const i = Math.round(fallen), a = Math.min(2, Math.floor(fallen));       // only the four published values are ever shown
    $("fall-value").textContent = FALL[i][0];
    $("fall-label").textContent = FALL[i][1];
    $("fall-bar").style.width = `${mix(FALL[a][2], FALL[a + 1][2], ease(fallen - a))}%`;
  });
};

const KINDS = ["clean", "noise", "reverb", "clip", "overlap"];
let wave = extra.damage.clean;
const WHITE = "#F2F2EF";
const waves = () => { bars(fit($("wave-a")), extra.damage.clean, 1, "#7C7F82", 5); bars(fit($("wave-b")), wave, 1, WHITE, 5); };
new ResizeObserver(waves).observe($("wave-b"));
draw.s7 = (step, ms) => {
  const from = wave, to = extra.damage[KINDS[Math.max(0, step)]];
  [...$("kinds").children].forEach((li, i) => li.classList.toggle("now", i === Math.max(0, step)));
  tween("wave", ms && 600, (t) => { wave = blend(from, to, t); waves(); });
};

const ABOUT = ["MFCC features, trained from scratch", "Spectrograms, trained from scratch", "Pretrained by Google, new last layer", "Pretrained on AudioSet, fine-tuned"];
MODELS.forEach((name, i) => {
  const cell = document.createElement("div");
  cell.innerHTML = "<b></b><small></small>";
  cell.children[0].textContent = name;
  cell.children[1].textContent = ABOUT[i];
  $("matrix").append(cell);
  for (let c = 0; c < 3; c++) {
    const files = document.createElement("div");
    files.className = "files";
    files.dataset.from = 1;
    files.innerHTML = "<i></i>".repeat(80);
    files.style.setProperty("--k", i * 3 + c);
    $("matrix").append(files);
  }
});
draw.s8 = (step) => $("matrix").classList.toggle("filled", step >= 2);

const snr = lines($("snr"), MODELS.map((name, i) => ({ name, values: summary.snr_clean[`m${i + 1}`], cls: `l${i + 1}` })),
  [27, 20, 10, 5, 0, -5].map((v) => -v), ["Clean", "20 dB", "10 dB", "5 dB", "0 dB", "−5 dB"], "Accuracy by noise level, clean-trained models");
const grids = [["a", "m2_clean"], ["b", "m4_clean"]].map(([k, run]) => [k, run, clipGrid($(`grid-${k}`), clips)]);
for (const [k, run, show] of grids) $(`count-${k}`).textContent = `${show(run, "0")} of 280`;
draw.s10 = (step) => {
  snr(step === 0 || stacked());
  for (const [, , show] of grids) show.reveal(step >= 1);
};

const remedies = dots($("remedies"), MODELS, [{ key: "clean", label: "Trained on clean clips", side: "l" }, { key: "aug", label: "Trained with noise and echo", side: "r" },
  { key: "denoise", label: "Denoiser put in front", side: "r" }], summary.noise0);
draw.s11 = (step) => remedies(["clean", "aug", "denoise"].slice(0, step + 1));

const points = (a) => a.map((v) => v * 100);
const calibration = dots($("calibration"), MODELS, [{ key: "clean", label: "Before temperature scaling", side: "l" }, { key: "after", label: "After", side: "r" }],
  { clean: points(summary.ece0.clean_before), after: points(summary.ece0.clean_after) }, { max: 20, unit: "" });
const missed = barChart($("missed"), MODELS), falsely = barChart($("false"), MODELS);
draw.s12 = (step) => {
  calibration(step >= 0 ? ["clean", "after"] : ["clean"]);
  const run = step >= 2 ? "aug" : "clean";
  missed(step >= 1 ? summary.alert0[run].map((v) => 100 - v) : null);
  falsely(step >= 1 ? summary.fa0[run] : null);
  $("alert-who").textContent = step >= 2 ? "trained with noise and echo" : "trained on clean clips";
};

const real = barChart($("real"), MODELS, { best: BEST });
const latency = barChart($("latency"), MODELS, { best: BEST, max: 400, unit: " ms" });
draw.s13 = (step) => {
  real(step >= 0 ? summary.rw.clean : null);
  latency(step >= 1 ? MODELS.map((_, i) => summary.lat[`m${i + 1}`]) : null);
};

const says = ({ label, p, alert }) => `a ${label}, ${Math.round(p * 100)}%: ${alert ? "alert" : "no alert"}`;
$("d1").textContent = says(dog.levels.clean.heard.m2_clean);
$("d2").textContent = says(dog.levels["0"].heard.m2_clean);
$("d3").textContent = says(dog.levels["0"].heard.m2_aug);

const panels = [...$("damages").children].map((box) => {
  const chart = document.createElement("div");
  chart.className = "chart";
  box.append(chart);
  return barChart(chart, MODELS, { best: BEST });
});
draw.b1 = (step) => panels.forEach((show, i) => show(step >= 0 ? MODELS.map((_, m) => summary.other[`m${m + 1}`][i]) : null));

const lost = summary.perclass.filter(([n]) => !["cat", "rooster"].includes(n)).sort((a, b) => (b[1] - b[2]) - (a[1] - a[2]));
const erased = dots($("erased"), lost.map(([n]) => (n === "door wood knock" ? "door knock" : n)).map((n) => n[0].toUpperCase() + n.slice(1)),
  [{ key: "clean", label: "Without denoiser", side: "r" }, { key: "denoise", label: "With denoiser", side: "l" }],
  { clean: lost.map((r) => r[1]), denoise: lost.map((r) => r[2]) }, { digits: 0 });
draw.b2 = (step) => erased(step >= 0 ? ["clean", "denoise"] : ["clean"]);

// ---------------------------------------------------------------- the place
const scenes = [...document.querySelectorAll(".scene")];
const names = scenes.map((s) => s.id.replace("s", "")), last = names.indexOf("15");   // the backup slides follow the last one
const steps = scenes.map((s) => +(s.dataset.steps ?? 0));
const tall = matchMedia("(max-width: 800px) and (orientation: portrait)");
const stacked = () => tall.matches;
let at = -1, step = 0, overview = false;

function place() {
  const [, name, s] = location.hash.match(/^#\/(\w+)(?:\/(\d+))?$/) ?? [];
  const i = Math.max(0, names.indexOf(name));
  return [i, clamp(+(s ?? 0), 0, steps[i])];
}

function state(i, s, ms) {
  for (const e of scenes[i].querySelectorAll("[data-from], [data-to]")) {
    const on = stacked() || (s >= +(e.dataset.from ?? -1) && s <= +(e.dataset.to ?? Infinity));
    e.classList.toggle("off", !on);
    e.inert = !on;
  }
  draw[scenes[i].id]?.(s, ms);
}
/** Applies a state without animating towards it. */
function still(i, s) {
  scenes[i].classList.add("cut");
  state(i, s, 0);
  scenes[i].offsetWidth;                                       // the browser must take this state in before the next one
  scenes[i].classList.remove("cut");
}

function show() {
  const [i, s] = place(), entering = i !== at;
  if (stacked() || overview) return;
  if (entering) {
    still(i, -1);
    scenes.forEach((scene, k) => { scene.classList.toggle("on", k === i); scene.inert = k !== i; });
    $("say").textContent = `Slide ${names[i].toUpperCase()}: ${scenes[i].querySelector("h1, h2").textContent}`;
  }
  state(i, s, 1);
  [at, step] = [i, s];
  const { section, source } = scenes[i].dataset;
  $("chrome").classList.toggle("bare", !section);
  $("at-section").textContent = section;
  $("at-source").textContent = source ?? "";
  $("at-slide").textContent = i > last ? names[i].toUpperCase() : `${names[i]} of ${names[last]}`;
  $("progress").firstElementChild.style.width = `${Math.min(1, (i + s / (steps[i] + 1)) / last) * 100}%`;
}

/** Steps replace the address; jumps add to the history, so Back returns from a backup slide. */
function go(i, s, jump = false) {
  const url = `#/${names[i]}${s ? `/${s}` : ""}`;
  history[jump ? "pushState" : "replaceState"](null, "", url);
  show();
}
const next = () => { if (step < steps[at]) go(at, step + 1); else if (at !== last && at < scenes.length - 1) go(at + 1, 0); };
const back = () => { if (step > 0) go(at, step - 1); else if (at > 0) go(at - 1, steps[at - 1]); };
addEventListener("hashchange", show);
addEventListener("popstate", show);

// Ticks of the progress bar: where each section starts
let seen = "";
scenes.slice(0, last + 1).forEach((s, i) => {
  if (!s.dataset.section || s.dataset.section === seen) return;
  seen = s.dataset.section;
  const tick = document.createElement("span");
  tick.textContent = seen;
  tick.style.left = `${i / last * 100}%`;
  $("progress").append(tick);
});

// ---------------------------------------------------------------- sizes, and the page of all slides
function size() {
  const k = Math.min(innerWidth / 1600, innerHeight / 900);
  root.style.setProperty("--k", overview || stacked() ? 1 : k);
  root.style.setProperty("--sw", `${overview || stacked() ? 1600 : innerWidth / k}px`);
  root.style.setProperty("--sh", `${overview || stacked() ? 900 : innerHeight / k}px`);
  fit.scale = overview || stacked() ? 1 : k;
  if (overview) root.style.setProperty("--thumb", scenes[0].clientWidth / 1600);
}
scenes.forEach((s, i) => {
  const pick = document.createElement("button");
  pick.className = "pick";
  pick.type = "button";
  pick.innerHTML = "<span></span>";
  pick.firstChild.textContent = names[i].toUpperCase();
  pick.setAttribute("aria-label", `Slide ${names[i].toUpperCase()}: ${s.getAttribute("aria-label") ?? s.querySelector("h2").textContent}`);
  pick.addEventListener("click", () => { all(false); go(i, 0, i !== place()[0]); });
  s.append(pick);
});
/** Shows every slide in its final state, or goes back to the current one. */
function all(on) {
  if (on === overview || stacked()) return;
  overview = on;
  body.classList.toggle("overview", on);
  $("overview").setAttribute("aria-pressed", on);
  $("overview").textContent = on ? "Back to the slide" : "All slides";
  size();
  if (on) {
    scenes.forEach((s, i) => { s.inert = false; s.firstElementChild.inert = true; still(i, steps[i]); });
    scenes[at].lastElementChild.focus();
    scenes[at].scrollIntoView({ block: "center" });
  } else {
    scenes.forEach((s) => { s.firstElementChild.inert = false; });
    at = -1;
    scrollTo(0, 0);
    show();
  }
}
function layout() {
  body.classList.toggle("stack", stacked());
  size();
  if (stacked()) scenes.forEach((s, i) => { s.inert = false; still(i, steps[i]); });
  else { at = -1; show(); }
}
tall.addEventListener("change", () => { all(false); layout(); });
addEventListener("resize", size);

// ---------------------------------------------------------------- keys, clicks, wheel, touch
const full = () => (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen()).catch(() => {});
const KEYS = {
  ArrowRight: next, ArrowDown: next, PageDown: next, " ": next, Enter: next, ArrowLeft: back, ArrowUp: back, PageUp: back, Backspace: back,
  Home: () => go(0, 0), End: () => go(last, 0), f: full, o: () => all(true), Escape: () => all(true),
};
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || stacked()) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (overview) { if (key === "o" || key === "Escape") { e.preventDefault(); all(false); } return; }
  if ((key === " " || key === "Enter") && e.target.closest("a, button")) return;
  if (key === " " && e.shiftKey) { e.preventDefault(); return back(); }
  if (KEYS[key]) { e.preventDefault(); KEYS[key](); }
});
$("overview").addEventListener("click", () => all(!overview));
$("full").addEventListener("click", full);
addEventListener("fullscreenchange", () => { $("full").textContent = document.fullscreenElement ? "Exit full screen" : "Full screen"; });

let touch = null;
addEventListener("touchstart", (e) => { touch = e.touches.length === 1 ? e.touches[0].clientX : null; }, { passive: true });
addEventListener("click", (e) => {
  const control = e.target.closest("a, button");
  if (control) { if (e.detail) control.blur(); return; }       // so that Space moves on, not the button again
  if (!overview && !stacked() && !getSelection().toString()) next();
});
addEventListener("touchend", (e) => {
  const moved = touch == null ? 0 : e.changedTouches[0].clientX - touch;
  if (overview || stacked() || Math.abs(moved) < 50) return;
  (moved < 0 ? next : back)();
}, { passive: true });

// One gesture is one step. A trackpad keeps sending ever smaller movements after the fingers lift; only a pause
// or a clear new push counts as the next gesture.
let quietSince = 0, before = 0, fired = 0;
addEventListener("wheel", (e) => {
  if (overview || stacked() || e.ctrlKey) return;
  e.preventDefault();
  const d = Math.abs(e.deltaY) > Math.abs(e.deltaX) ? e.deltaY : e.deltaX, size = Math.abs(d), now = e.timeStamp;
  const fresh = now - quietSince > 160 || (now - fired > 350 && size > 20 && size > before * 1.8);
  quietSince = now;
  before = size;
  if (fresh && size >= 4) { fired = now; (d > 0 ? next : back)(); }
}, { passive: false });

// Coming back from the demo shows the thank-you
$("open-demo").addEventListener("click", () => history.replaceState(null, "", "#/15/1"));
addEventListener("pageshow", (e) => { if (e.persisted) show(); });

// In full screen the pointer hides when it rests
let rest = 0;
addEventListener("pointermove", () => {
  body.classList.remove("resting");
  clearTimeout(rest);
  rest = setTimeout(() => body.classList.toggle("resting", !!document.fullscreenElement), 2500);
});

layout();
body.classList.add("ready");
