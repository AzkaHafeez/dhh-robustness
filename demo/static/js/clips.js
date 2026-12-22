// The 280 critical-sound test clips as squares: 7 rows of 40.

export function clipGrid(root, clips) {
  const n = clips.per_class;
  const rows = clips.classes.map((name) => {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<span class="name"></span><span class="cells" aria-hidden="true"></span><span class="n"></span>`;
    row.children[0].textContent = name[0].toUpperCase() + name.slice(1);
    for (let i = 0; i < n; i++) {
      const cell = document.createElement("i");
      cell.style.setProperty("--i", i);
      row.children[1].append(cell);
    }
    root.append(row);
    return row;
  });
  /** Shows one model at one noise level; returns how many clips it recognised. */
  const show = (run, level) => {
    const hits = clips.caught[run][level];
    let total = 0;
    rows.forEach((row, r) => {
      let count = 0;
      [...row.children[1].children].forEach((cell, i) => {
        const on = hits[r * n + i] === "1";
        cell.classList.toggle("on", on);
        count += on;
      });
      row.children[2].innerHTML = `${count}<span class="vh"> of ${n} recognised</span>`;
      total += count;
    });
    return total;
  };
  /** Hides or fills the squares without changing the counts. */
  show.reveal = (on) => root.classList.toggle("waiting", !on);
  return show;
}
