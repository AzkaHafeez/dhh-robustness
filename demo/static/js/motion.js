// Scroll as a number. Every scene is a function of its progress, 0 to 1, so scrolling back redraws exactly what was there.

export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const mix = (a, b, t) => a + (b - a) * t;
export const part = (p, from, to) => clamp((p - from) / (to - from));
export const ease = (t) => t * t * (3 - 2 * t);
export const still = !document.documentElement.classList.contains("motion");

const watched = [];
let queued = false;
function run() {
  queued = false;
  for (const w of watched) {
    const p = w.progress();
    if (p !== w.last) { w.last = p; w.draw(p); }
  }
}
const request = () => { if (!queued) { queued = true; requestAnimationFrame(run); } };
addEventListener("scroll", request, { passive: true });
addEventListener("resize", () => { for (const w of watched) w.last = null; request(); });

function watch(progress, draw) { watched.push({ progress, draw, last: null }); request(); }

/** 0 when a track's panel sticks under the menu, 1 when it lets go. */
export function onTrack(track, draw) {
  const pinned = track.firstElementChild;
  watch(() => {
    const length = track.offsetHeight - pinned.offsetHeight, top = parseFloat(getComputedStyle(pinned).top) || 0;
    return clamp((top - track.getBoundingClientRect().top) / Math.max(length, 1));
  }, draw);
}

/** 0 when an element's top is `from` of the window height down the screen, 1 when it is `to`. */
export function onEnter(el, from, to, draw) {
  watch(() => part(-el.getBoundingClientRect().top / innerHeight, -from, -to), draw);
}

/** Runs draw(0..1) over `ms`; a new call with the same key replaces the running one. */
const running = new Map();
export function tween(key, ms, draw, done) {
  cancelAnimationFrame(running.get(key));
  if (still || !ms) { draw(1); done?.(); return; }
  const start = performance.now();
  const step = (now) => {
    const t = clamp((now - start) / ms);
    draw(ease(t));
    if (t < 1) running.set(key, requestAnimationFrame(step)); else done?.();
  };
  running.set(key, requestAnimationFrame(step));
}

/** Calls draw(seconds) about 30 times a second while `el` is on screen and `wanted()` holds. */
export function idle(el, wanted, draw) {
  let seen = false, last = 0;
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; }).observe(el);
  const tick = (now) => {
    requestAnimationFrame(tick);
    if (!seen || still || now - last < 32 || !wanted()) return;
    last = now;
    draw(now / 1000);
  };
  requestAnimationFrame(tick);
}
