// Waveforms on 2D canvases.

export function fit(canvas) {
  const dpr = Math.min((window.devicePixelRatio || 1) * (fit.scale ?? 1), 2.5), w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [c, w, h];
}

/** One waveform as thin bars. `outline` is [lowest, highest] sample per slice. */
export function bars([c, w, h], [lo, hi], gain, colour, step = 4) {
  const mid = h / 2, n = Math.floor(w / step);
  c.fillStyle = colour;
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i / n * lo.length), b = Math.max(a + 1, Math.floor((i + 1) / n * lo.length));
    const top = Math.max(...hi.slice(a, b)) * gain * mid, bottom = Math.min(...lo.slice(a, b)) * gain * mid;
    c.fillRect(i * step, mid - Math.max(top, 1), step / 2, Math.max(top, 1) + Math.max(-bottom, 1));
  }
}

export const blend = (a, b, t) => a.map((side, s) => side.map((v, i) => v + (b[s][i] - v) * t));

/** The mixture in grey with the bark itself in white on top: the bark stays, the noise grows.
 *  `next` and `t` blend towards the following noise level while scrolling. */
export function buried(canvas, dog, level, next = level, t = 0) {
  const on = fit(canvas), a = dog.levels[level], b = dog.levels[next];
  if (level !== "clean" || t) bars(on, blend(a.outline, b.outline, t), 1, "#5C5E60");
  bars(on, dog.levels.clean.outline, a.bark + (b.bark - a.bark) * t, "#F2F2EF");
}

/** Translucent curves crossing a bright centre line, one per frequency band of the bark. */
export function ribbon(canvas, bands, rgb, drawn = 1) {
  const [c, w, h] = fit(canvas), mid = h / 2, x0 = w * .1, span = w * .8, n = 240;
  const colour = (a) => `rgba(${rgb}, ${a})`;
  c.beginPath();
  c.rect(0, 0, x0 + span * drawn + (drawn >= 1 ? w : 0), h);       // revealed from the left
  c.clip();
  c.globalCompositeOperation = "lighter";
  bands.forEach((row, i) => {
    const y = (t) => {
      const p = t * .56 * (row.length - 1), k = Math.floor(p), e = row[k] + (row[Math.min(k + 1, row.length - 1)] - row[k]) * (p - k);
      const taper = Math.sin(Math.PI * Math.min(1, t * 1.02)) ** .6;
      return mid + Math.sin(t * (7 + i * 3.1) + i * 2.3) * Math.min(1, e * 1.35) * taper * mid * (.94 - i * .05);
    };
    c.beginPath();
    c.moveTo(x0, mid);
    for (let j = 0; j <= n; j++) c.lineTo(x0 + span * j / n, y(j / n));
    c.lineTo(x0 + span, mid);
    c.fillStyle = colour(.13);
    c.fill();
    c.shadowColor = colour(.8);
    c.shadowBlur = 7;
    c.lineWidth = 1.1;
    c.strokeStyle = colour(.42);
    c.stroke();
    c.shadowBlur = 0;
  });
  const g = c.createLinearGradient(x0, 0, x0 + span, 0);
  g.addColorStop(0, colour(0)); g.addColorStop(.12, colour(.95)); g.addColorStop(.7, colour(.8)); g.addColorStop(1, colour(0));
  c.fillStyle = g;
  c.shadowColor = colour(1);
  c.shadowBlur = 12;
  c.fillRect(x0, mid - 1.25, span, 2.5);
  c.shadowBlur = 0;
}
