// The deck's charts. Marks are placed by CSS percentages, so a new state is a CSS transition from the old one.
// Values come from the data files. Every bar and dot carries its number; the line chart has a hidden table and a readout.

const NS = "http://www.w3.org/2000/svg";
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const svg = (tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
};
const one = (v, digits = 1) => v.toFixed(digits);

function axis(root, max, unit) {
  const a = el("div", "axis");
  a.setAttribute("aria-hidden", "true");
  for (let i = 0; i <= 4; i++) {
    const t = el("span", "", `${max * i / 4}${unit}`);
    t.style.left = `${25 * i}%`;
    a.append(t);
  }
  root.append(a);
}

/** Horizontal bars, one per name, the value at the tip. Returns show(values); show(null) empties the chart. */
export function bars(root, names, { max = 100, unit = "%", best = -1 } = {}) {
  const rows = names.map((name, i) => {
    const row = el("div", "bar-row"), track = el("div", "track"), bar = el("i"), value = el("b");
    if (i === best) bar.className = "best";
    track.append(bar, value);
    row.append(el("span", "name", name), track);
    root.append(row);
    return { bar, value };
  });
  return (values) => rows.forEach(({ bar, value }, i) => {
    const at = values ? values[i] / max * 100 : 0;
    bar.style.width = `${at}%`;
    value.style.left = `${at}%`;
    value.style.opacity = values ? 1 : 0;
    if (values) value.textContent = `${one(values[i])}${unit}`;
  });
}

/** Rows of dots on one axis. marks: [{ key, label, side }]; the first mark is where the others start from.
 *  Returns show(keys): the listed marks move to their values, the others wait, unseen, on the first mark. */
export function dots(root, names, marks, values, { max = 100, unit = "%", digits = 1 } = {}) {
  const key = el("p", "legend");
  const keys = marks.map((m) => { const s = el("span", "", m.label); s.prepend(el("i", `mark ${m.key}`)); key.append(s); return s; });
  root.append(key);
  const plot = el("div", "plot");
  root.append(plot);
  const rows = names.map((name, r) => {
    const row = el("div", "dot-row"), track = el("div", "track");
    const base = values[marks[0].key][r];
    const parts = marks.map((m) => {
      const v = values[m.key][r], link = el("s", m.key), dot = el("i", `mark ${m.key}`), num = el("b", `${m.side === "l" && v / max < .09 ? "r" : m.side} ${m.key}`, one(v, digits));
      track.append(link, dot, num);
      return { m, v, link, dot, num };
    });
    row.append(el("span", "name", name), track);
    plot.append(row);
    return { base, parts };
  });
  axis(plot, max, unit);
  return (shown) => {
    keys.forEach((k, i) => { k.style.opacity = shown.includes(marks[i].key) ? 1 : 0; });
    for (const { base, parts } of rows) for (const { m, v, link, dot, num } of parts) {
      const on = shown.includes(m.key), at = (on ? v : base) / max * 100, from = base / max * 100;
      dot.style.left = num.style.left = `${at}%`;
      link.style.left = `${Math.min(at, from)}%`;
      link.style.width = `${Math.abs(at - from)}%`;
      dot.style.opacity = num.style.opacity = link.style.opacity = on ? 1 : 0;
    }
  };
}

/** Accuracy against noise level. series: [{ name, values, cls }]; x: numeric positions with their labels. */
export function lines(root, series, x, labels, caption) {
  const box = el("div", "lines"), tip = el("div", "tip");
  tip.hidden = true;
  root.append(box, tip);

  const table = el("table", "vh");
  table.append(el("caption", "", caption));
  const head = el("tr");
  head.append(el("th", "", "Model"), ...labels.map((l) => el("th", "", l)));
  table.append(head);
  for (const s of series) {
    const tr = el("tr");
    tr.append(el("th", "", s.name), ...s.values.map((v) => el("td", "", `${one(v)}%`)));
    table.append(tr);
  }
  root.append(table);

  let geometry = null, drawn = false;
  function build() {
    const w = box.clientWidth, h = box.clientHeight, f = parseFloat(getComputedStyle(box).fontSize);
    if (!w || !h) return;
    const L = f * 2.9, R = f * 5.6, T = f * .8, B = f * 3.1;
    const px = (v) => L + (v - x[0]) / (x.at(-1) - x[0]) * (w - L - R), py = (v) => T + (1 - v / 100) * (h - T - B);
    const grid = svg("svg", { viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true" }), data = grid.cloneNode(), names = grid.cloneNode();
    for (const v of [0, 25, 50, 75, 100]) {
      grid.append(svg("line", { x1: L, x2: w - R, y1: py(v), y2: py(v), class: "rule" }));
      grid.append(svg("text", { x: L - f * .6, y: py(v) + f * .35, "text-anchor": "end" }, `${v}${v === 100 ? "%" : ""}`));
    }
    labels.forEach((l, i) => grid.append(svg("text", { x: px(x[i]), y: h - B + f * 1.5, "text-anchor": "middle" }, w < 500 && i < labels.length - 1 ? l.replace(" dB", "") : l)));
    data.setAttribute("class", "data");
    names.setAttribute("class", "names");
    // names stand at the line ends, moved apart by a few pixels where two would touch
    const ends = series.map((s) => ({ s, y: py(s.values.at(-1)) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) {
      const lack = f * 1.15 - (ends[i].y - ends[i - 1].y);
      if (lack > 0) { ends[i - 1].y -= lack / 2; ends[i].y += lack / 2; }
    }
    for (const s of series) {
      data.append(svg("path", { d: "M" + s.values.map((v, i) => `${px(x[i]).toFixed(1)} ${py(v).toFixed(1)}`).join("L"), class: s.cls }));
      s.values.forEach((v, i) => data.append(svg("circle", { cx: px(x[i]), cy: py(v), r: f * .24, class: s.cls })));
      names.append(svg("text", { x: w - R + f * .7, y: ends.find((e) => e.s === s).y + f * .35 }, s.name));
    }
    const hair = svg("line", { y1: T, y2: h - B, class: "hair", visibility: "hidden" });
    grid.append(hair);
    box.replaceChildren(grid, data, names);
    geometry = { px, hair, w, L, R };
    box.classList.toggle("drawn", drawn);
  }
  new ResizeObserver(build).observe(box);

  box.addEventListener("pointermove", (e) => {
    if (!geometry || e.pointerType === "touch") return;
    const r = box.getBoundingClientRect(), k = r.width / geometry.w, at = (e.clientX - r.left) / k;   // the stage is scaled
    if (at < geometry.L - 30 || at > geometry.w - geometry.R + 30) return leave();
    const i = x.reduce((best, v, j) => (Math.abs(geometry.px(v) - at) < Math.abs(geometry.px(x[best]) - at) ? j : best), 0);
    const pos = geometry.px(x[i]);
    geometry.hair.setAttribute("x1", pos);
    geometry.hair.setAttribute("x2", pos);
    geometry.hair.setAttribute("visibility", "visible");
    tip.replaceChildren(el("p", "", labels[i]), ...series.map((s) => {
      const p = el("p");
      p.append(el("i", s.cls), el("b", "", `${one(s.values[i])}%`), ` ${s.name}`);
      return p;
    }));
    tip.hidden = false;
    tip.classList.toggle("left", pos > geometry.w * .6);
    tip.style.left = `${pos}px`;
  });
  const leave = () => { tip.hidden = true; geometry?.hair.setAttribute("visibility", "hidden"); };
  box.addEventListener("pointerleave", leave);
  return (on) => { drawn = on; box.classList.toggle("drawn", on); if (!on) leave(); };
}

/** One byte per pixel, base64, to a greyscale canvas. */
export function spectrogram(canvas, { rows, cols, pixels }) {
  const bytes = Uint8Array.from(atob(pixels), (c) => c.charCodeAt(0));
  canvas.width = cols;
  canvas.height = rows;
  const c = canvas.getContext("2d"), image = c.createImageData(cols, rows);
  bytes.forEach((v, i) => {
    const t = v / 255, g = 16 + 232 * t ** 1.7;
    image.data.set([g, g, g * .985, 255], i * 4);
  });
  c.putImageData(image, 0, 0);
}
