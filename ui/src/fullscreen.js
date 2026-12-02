// Fullscreen / presentation mode.
// Adds a "Fullscreen" key to the control deck. In this mode the controls, both
// screens and the timeline are sized to fit one viewport exactly, so nothing in
// the arena is cut off. The rest of the page stays below and can be scrolled to.
// Shortcut: F toggles, Esc leaves.

const root = document.documentElement;
const transport = document.querySelector(".transport");
const arena = document.getElementById("arena");
const timeline = document.querySelector(".timeline");

const button = document.createElement("button");
button.type = "button";
button.className = "key";
button.id = "fullscreen";
button.title = "Fullscreen (F)";
button.setAttribute("aria-pressed", "false");
button.textContent = "Fullscreen";
if (transport) transport.append(button);

const canFullscreen = Boolean(root.requestFullscreen && document.fullscreenEnabled !== false);

function fit() {
  if (!root.classList.contains("present") || !arena) return;
  // Everything above the arena (banner, control deck) and the timeline below it
  // are measured; the arena gets whatever height is left in the viewport.
  const above = arena.getBoundingClientRect().top + window.scrollY;
  let below = 0;
  if (timeline) {
    below = timeline.offsetHeight + parseFloat(getComputedStyle(timeline).marginTop || "0");
  }
  const height = Math.max(300, window.innerHeight - above - below - 8);
  root.style.setProperty("--arena-h", `${Math.floor(height)}px`);
}

function setPresenting(on) {
  root.classList.toggle("present", on);
  button.textContent = on ? "Exit fullscreen" : "Fullscreen";
  button.setAttribute("aria-pressed", String(on));
  if (on) {
    window.scrollTo(0, 0);
    fit();
    requestAnimationFrame(fit);
    setTimeout(fit, 250); // after the browser finishes its fullscreen transition
  } else {
    root.style.removeProperty("--arena-h");
  }
}

async function toggle() {
  const on = !root.classList.contains("present");
  if (canFullscreen) {
    try {
      if (on) await root.requestFullscreen();
      else if (document.fullscreenElement) await document.exitFullscreen();
    } catch {
      // The browser refused real fullscreen (embedded frame, permissions).
      // The fitted layout is still applied to the window.
    }
  }
  setPresenting(on);
}

button.addEventListener("click", toggle);

// Leaving with Esc or the browser's own control.
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && root.classList.contains("present")) setPresenting(false);
  else fit();
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "f" && event.key !== "F") return;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const tag = event.target?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || event.target?.isContentEditable) return;
  event.preventDefault();
  toggle();
});

window.addEventListener("resize", fit);
if ("ResizeObserver" in window) {
  const observer = new ResizeObserver(fit);
  for (const el of [document.getElementById("deck"), timeline]) if (el) observer.observe(el);
}
