import { field } from "./dither.js";
import { buried, ribbon } from "./wave.js";
import { clipGrid } from "./clips.js";
import { clamp, ease, idle, mix, onEnter, onTrack, part, still, tween } from "./motion.js";

const $ = (id) => document.getElementById(id);
const live = document.documentElement.classList.contains("live");
const site = await (await fetch("/static/data/site.json")).json();
const { dog, clips } = site;
const chosen = (box) => box.querySelector("input:checked").value;
const choose = (box, value) => { box.querySelector(`input[value="${value}"]`).checked = true; };
const onResize = (el, fn) => new ResizeObserver(fn).observe(el);

if (!still && globalThis.Lenis) new Lenis({ lerp: .14, autoRaf: true });

function says(el, state, { label, p, right, alert }, before = "") {
  el.textContent = `${before}a ${label}, ${Math.round(p * 100)}%`;
  el.classList.toggle("right", right);
  state.textContent = alert ? "Alert sent" : "No alert";
}

// One sound at a time, only when asked
const player = new Audio();
let playing = null;
function stop() { player.pause(); playing?.setAttribute("aria-pressed", "false"); playing = null; }
player.addEventListener("ended", stop);
function playButton(button, level) {
  button.addEventListener("click", () => {
    const again = playing === button;
    stop();
    if (again) return;
    player.src = `/static/audio/dog_${level()}.wav`;
    playing = button;
    button.setAttribute("aria-pressed", "true");
    player.play().catch(stop);
  });
}

// ---------------------------------------------------------------- hero, and the dive through the dome
const SCATTER = { clean: 0, 10: .35, 0: .8 };
const hero = document.querySelector(".stage"), fall = document.querySelector(".fall"), card = document.querySelector(".listen");
let dive = 0;

/** The dome's circle at this point of the dive, in the panel's pixels (y from the bottom). */
function circle(w, h) {
  const top = h - card.offsetTop + Math.min(50, h * .06), half = Math.min(w * .47, top * 2.1);
  const r = (top * top + half * half) / (2 * top), t = ease(part(dive, .06, .46));
  return [w / 2, mix(top - r, h / 2, t), mix(r, Math.hypot(w, h) / 2 * 1.06, t)];
}
const dome = field($("dome"), "dome", (w, h) => {
  const below = h - card.offsetTop - card.offsetHeight, t = ease(part(dive, .06, .46));
  return { uDome: circle(w, h), uHill: below * 1.12 * mix(1, 2.4, t), uCell: (w < 720 ? 3 : 4) * mix(1, 3, t) };
});
const ring = field($("ring"), "ring", (w, h) => {
  const narrow = w < 720, r = narrow ? w * .3 : Math.min(h * .33, w * .2);
  const home = narrow ? [w * .98, h * .44, r] : [w - r * 1.12, h * .5, r];
  if (!live) return { uRing: home };
  const t = ease(part(dive, .18, .56));                       // from a point ahead of us, past us, to its place
  return { uRing: [mix(w / 2, home[0], t), h / 2, mix(h * .06, home[2], t) + Math.sin(Math.PI * t) * h * .3] };
});
ring.bands(dog.levels.clean.bands);

let shown = { bands: dog.levels.clean.bands, scatter: 0 };
function heroLevel() {
  const level = chosen($("hero-level")), from = shown, to = { bands: dog.levels[level].bands, scatter: SCATTER[level] };
  says($("heard"), $("state"), dog.levels[level].heard.m2_clean);
  tween("hero", 450, (t) => {
    shown = { bands: to.bands.map((row, i) => row.map((v, j) => mix(from.bands[i][j], v, t))), scatter: mix(from.scatter, to.scatter, t) };
    dome.bands(shown.bands);
    dome.set({ uScatter: Math.max(shown.scatter, part(dive, .1, .4) * .5) });
  });
}
$("hero-level").addEventListener("change", () => { stop(); heroLevel(); });
playButton($("hero-play"), () => chosen($("hero-level")));
heroLevel();

// First visit in a session: the bark draws itself, then the dome rises around it
if (!still && !sessionStorage.seen && scrollY < 50) {
  dome.set({ uGrow: 0 });
  tween("open", 1300, (t) => dome.set({ uGrow: t }));
}
sessionStorage.seen = "1";
idle(hero, () => dive < .5, (s) => dome.set({ uTime: s % 1000 }));

const FALL = [["85.2%", "Accuracy on clean sound", 85.2], ["78.5%", "Accuracy with some noise, 20 dB", 78.5],
              ["62.7%", "Accuracy with more noise, 10 dB", 62.7], ["49.5%", "Accuracy when noise is as loud as the sound", 49.5]];
function drawDive(p) {
  dive = p;
  const [first, second] = hero.querySelectorAll("h1 span"), away = ease(part(p, 0, .24)), rest = 1 - ease(part(p, 0, .1));
  first.style.transform = `translate3d(${-away * 75}vw, 0, 0)`;
  second.style.transform = `translate3d(${away * 75}vw, 0, 0)`;
  first.style.opacity = second.style.opacity = 1 - part(p, .12, .24);
  for (const el of hero.querySelectorAll(".pill, .lede, .actions, .listen")) el.style.opacity = rest;
  card.style.transform = `translate3d(0, ${(1 - rest) * 60}px, 0)`;
  hero.inert = rest < .5;                                      // faded-out buttons take no clicks or focus
  if (p > .1 && playing === $("hero-play")) stop();
  dome.set({ uScatter: Math.max(shown.scatter, part(p, .1, .4) * .5) });

  const open = part(p, .16, .36), [x, y, r] = circle(fall.clientWidth, fall.clientHeight);
  fall.style.visibility = open > 0 ? "visible" : "hidden";
  fall.style.opacity = open;
  fall.style.clipPath = p >= .46 ? "none" : `circle(${r}px at ${x}px ${fall.clientHeight - y}px)`;
  ring.set({});
  [[".meta", .56], ["h2", .50], [".figure", .60]].forEach(([sel, at]) => {
    const t = ease(part(p, at, at + .06)), el = fall.querySelector(sel);
    el.style.opacity = t;
    el.style.transform = `translate3d(${(1 - t) * -40}px, 0, 0)`;
  });
  const k = part(p, .68, .89) * 3, i = Math.min(3, Math.round(k)), a = Math.min(2, Math.floor(k));
  $("fall-value").textContent = FALL[i][0];                    // only the four published values are ever shown
  $("fall-label").textContent = FALL[i][1];
  $("fall-bar").style.width = `${mix(FALL[a][2], FALL[a + 1][2], ease(k - a))}%`;
}
if (live) onTrack($("dive"), drawDive);

// ---------------------------------------------------------------- 280 clips
const ABOUT = {
  m2_clean: $("about").textContent,
  m2_aug: "The same small network and the same noise. This time it also trained with background noise and room echo.",
  m4_aug: "CNN14 is a larger network, pretrained on about 1.9 million sound clips, then trained with noise. It is the model we recommend.",
};
const LEVELS = ["clean", "20", "10", "5", "0"];
const STAGES = [...LEVELS.map((lv) => ["m2_clean", lv]), ["m2_aug", "0"], ["m4_aug", "0"]];
const show = clipGrid($("grid"), clips);
let blend = null;                                              // [level, next, t] while scrolling
function grid() {
  const level = chosen($("level")), model = chosen($("model"));
  $("count").textContent = show(model, level);
  $("about").textContent = ABOUT[model];
}
const wave = () => buried($("wave"), dog, ...(blend ?? [chosen($("level"))]));
for (const box of [$("level"), $("model")]) box.addEventListener("change", () => { blend = null; grid(); wave(); });
onResize($("wave"), wave);
if (live) {
  let stage = -1;
  onTrack($("fade"), (p) => {
    const at = part(p, .03, .97) * STAGES.length, i = Math.min(STAGES.length - 1, Math.floor(at));
    if (i !== stage) { stage = i; choose($("model"), STAGES[i][0]); choose($("level"), STAGES[i][1]); grid(); }
    else if (chosen($("model")) !== STAGES[i][0] || chosen($("level")) !== STAGES[i][1]) return;   // a choice made by hand stays
    const k = clamp(at - .5, 0, LEVELS.length - 1), a = Math.min(LEVELS.length - 2, Math.floor(k));
    blend = [LEVELS[a], LEVELS[a + 1], k - a];
    wave();
  });
} else grid();

// ---------------------------------------------------------------- the same bark, two models
const loud = dog.levels["0"].heard;
says($("says-a"), $("alert-a"), loud.m2_clean, "Hears ");
says($("says-b"), $("alert-b"), loud.m2_aug, "Hears ");
let drawn = 1;
const ribbons = () => {
  ribbon($("ribbon-a"), dog.levels.clean.bands, "242, 242, 239", drawn);
  ribbon($("ribbon-b"), dog.levels.clean.bands, "168, 245, 154", drawn);
};
onResize($("ribbon-a"), ribbons);
if (live) onEnter(document.querySelector(".cards"), .85, .4, (p) => { drawn = p; ribbons(); });
playButton($("pair-play"), () => "0");
