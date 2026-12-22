// Runs before the page is drawn. html.motion: animate. html.live: also pin the scroll scenes, which need room
// (only on a page marked data-pins; the presentation must not reload when it goes full screen).
// The system's "reduce motion" setting decides, until the visitor uses the switch in the menu.
(() => {
  const root = document.documentElement, reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const roomy = matchMedia("(min-width: 1180px) and (min-height: 640px)");
  const saved = () => { try { return localStorage.getItem("motion"); } catch { return null; } };
  const wanted = () => (saved() ? saved() === "on" : !reduce.matches);
  const live = () => root.hasAttribute("data-pins") && wanted() && roomy.matches;
  root.classList.toggle("motion", wanted());
  root.classList.toggle("live", live());
  // The two layouts differ too much to swap in place
  const reload = () => { if (root.classList.contains("live") !== live()) location.reload(); };
  roomy.addEventListener("change", reload);
  reduce.addEventListener("change", reload);
  addEventListener("DOMContentLoaded", () => {
    const button = document.getElementById("motion");
    if (!button) return;
    button.textContent = `Animation ${wanted() ? "on" : "off"}`;
    button.setAttribute("aria-pressed", wanted());
    button.addEventListener("click", () => {
      try { localStorage.setItem("motion", wanted() ? "off" : "on"); } catch { return; }
      scrollTo(0, 0);
      location.reload();
    });
  });
})();
