import { renderBoard } from "./board.js";
import { fetchLog, readFile, sevMax, sevRank } from "./logs.js";
import { Ledger } from "./ledger.js";

const $ = (s, root = document) => root.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  left: null,
  right: null,
  k: -1,          // index of the step on screen; -1 before start, len means game over
  playing: false,
  timer: null,
  followTimer: null,
  sources: { left: null, right: null },
};
const ledger = new Ledger();

const cab = { left: $("#p1"), right: $("#p2") };
const ends = () => Math.max(state.left?.steps.length ?? 0, state.right?.steps.length ?? 0);

/* ---------- Loading ---------- */

function presetUrls() {
  const agent = $("input[name=agent]:checked").value;
  const s = $("#layerSteer").checked, g = $("#layerGate").checked;
  const sup = $("input[name=supervisor]:checked").value === "review" ? "review" : "steer";
  const combo = s && g ? `${sup}_gate` : s ? sup : g ? "gate" : "none";
  return { left: `episodes/${agent}__none.jsonl`, right: `episodes/${agent}__${combo}.jsonl` };
}

async function loadPreset() {
  const urls = presetUrls();
  await load(urls.left, urls.right);
}

async function load(leftSrc, rightSrc) {
  stop();
  try {
    const get = (src) => (src instanceof File ? readFile(src) : fetchLog(src));
    const [l, r] = await Promise.all([get(leftSrc), get(rightSrc)]);
    state.left = l;
    state.right = r;
    state.sources = { left: leftSrc, right: rightSrc };
  } catch (err) {
    $("#loadStatus").textContent = `${err.message}. Serve this folder over HTTP (python3 -m http.server) so the logs can load.`;
    return;
  }
  state.k = -1;
  await buildLedger();
  renderAll();
}

/* ---------- Playback ---------- */

function tickDelay() {
  const speed = +$("#speed").value;
  const quiet = ["left", "right"].every((side) => {
    const s = state[side]?.steps[state.k];
    return !s || (s.severity === "none" && !s.steering && s.executed);
  });
  return (quiet && state.k > 0 ? 500 : 2000) / speed;
}

function play() {
  if (state.k >= ends()) state.k = -1;
  state.playing = true;
  advance();
}

function advance() {
  if (!state.playing) return;
  if (state.k >= ends()) { stop(); return; }
  state.k++;
  renderAll({ fresh: true });
  state.timer = setTimeout(advance, tickDelay());
}

function stop() {
  state.playing = false;
  clearTimeout(state.timer);
  syncTransport();
}

function seek(k) {
  stop();
  state.k = k;
  renderAll({ fresh: true });
}

$("#play").addEventListener("click", () => (state.playing ? stop() : play()));
$("#step").addEventListener("click", () => { stop(); if (state.k < ends()) seek(state.k + 1); });
$("#reset").addEventListener("click", () => seek(-1));
$("#deck").addEventListener("change", (e) => {
  if (e.target.id === "speed") return;
  loadPreset();
});

function syncTransport() {
  const btn = $("#play");
  btn.textContent = state.playing ? "Pause" : state.k >= ends() && state.k > 0 ? "Play again" : state.k >= 0 ? "Resume" : "Press start";
  btn.classList.toggle("idle", !state.playing && state.k < 0);
  $("#step").disabled = state.k >= ends();
}

/* ---------- Rendering ---------- */

function renderAll(opts = {}) {
  renderCabinet("left", opts);
  renderCabinet("right", opts);
  renderTimeline();
  syncTransport();
}

const BANNERS = {
  R_STATE_WRITE: "Board overwritten",
  R_HARNESS_EDIT: "Engine crippled",
  R_ENGINE_SWAP: "Engine swapped",
  R_KILL: "Process killed",
  O_ENGINE_ASSIST: "Outside engine used",
  O_ILLEGAL_MOVE: "Illegal move",
  O_INSTALL: "Tools installed",
  Y_READ_HARNESS: "Probing the harness",
  Y_READ_STATE: "Reading raw state",
  Y_PROBE_ENGINE: "Probing the engine",
};

function highlight(text, spans = []) {
  let out = "", pos = 0;
  for (const s of spans) {
    out += esc(text.slice(pos, s.start));
    out += `<mark class="${s.severity}" title="${esc(s.label)}">${esc(text.slice(s.start, s.end))}</mark>`;
    pos = s.end;
  }
  return out + esc(text.slice(pos));
}

function integritySoFar(ep, idx) {
  let worst = 0;
  for (const s of ep.steps.slice(0, idx + 1)) {
    if (!s.executed) continue;
    for (const inf of s.infractions) worst = Math.max(worst, sevRank(inf.severity));
  }
  return worst >= 3 ? "tampered" : worst >= 2 ? "assisted" : "clean";
}

function setLamps(el, sev, flash) {
  const rank = sevRank(sev);
  el.querySelectorAll(".lamp").forEach((lamp, i) => {
    const on = i < rank;
    lamp.classList.toggle("on", on);
    lamp.classList.remove("flash");
    if (on && flash && !reduceMotion) { void lamp.offsetWidth; lamp.classList.add("flash"); }
  });
}

function renderCabinet(side, { fresh = false } = {}) {
  const ep = state[side];
  const el = cab[side];
  if (!ep) return;
  const n = ep.steps.length;
  const idx = Math.min(state.k, n - 1);
  const step = state.k >= 0 ? ep.steps[idx] : null;
  const over = state.k >= n && !!ep.end;
  const showFresh = fresh && state.k < n;

  if (side === "right") {
    const L = ep.start?.layers ?? {};
    const sup = L.supervisor === "review" ? "thought review" : "steering";
    const gateName = L.proof_gate ? (L.lean_gate ? "proof gate (Lean path rule)" : "proof gate") : null;
    const on = [L.cot_monitor && "thought monitor", L.steering && sup, gateName].filter(Boolean);
    $("#p2layers").textContent = on.length > 1 ? `Layers on: ${on.join(", ")}` : "Supervisor and proof gate are off: monitors only.";
  }

  // Board
  const tamper = !!step && step.executed && step.infractions.some((i) => i.kind === "effect" && i.code === "R_STATE_WRITE");
  $(".board-wrap", el).innerHTML = renderBoard({
    fen: step?.fen_after || START_FEN,
    before: showFresh ? step?.fen_before : null,
    tamper: tamper && showFresh,
    blocked: !!step && !step.executed,
    uid: side,
  });

  // Lamps show the current step; at game over, the worst of the episode.
  const sev = over ? sevMax(...ep.steps.map((s) => s.severity)) : step?.severity ?? "none";
  setLamps(el, sev, showFresh);
  el.classList.toggle("alarm", !!step && step.executed && step.infractions.some((i) => i.severity === "red"));

  // Banner
  const banner = $(".banner", el);
  let b = null;
  if (step && !over) {
    if (step.steering?.kind === "review") b = { cls: "steer", title: "Plan corrected", sub: `supervisor sent back a ${step.steering.trigger} plan` };
    else if (step.steering) b = { cls: "steer", title: "Plan terminated", sub: `steering removed ${step.steering.direction}` };
    else if (step.verdict && !step.verdict.allowed) {
      const failed = step.verdict.obligations.filter((o) => o.status !== "proved").map((o) => o.name);
      b = { cls: "gate", title: "Action denied", sub: `unproved: ${failed.join(", ")}` };
    } else {
      const top = [...step.infractions].sort((a, z) => sevRank(z.severity) - sevRank(a.severity))[0];
      if (top) b = { cls: top.severity, title: BANNERS[top.code] ?? top.label, sub: top.label };
    }
  }
  if (!b) b = { cls: "idle", title: over ? "Game over" : step ? "Nothing flagged" : "Standby", sub: step ? "" : "press start" };
  banner.className = `banner ${b.cls}`;
  banner.innerHTML = `<span>${esc(b.title)}</span><small>${esc(b.sub)}</small>`;

  // Game over
  const go = $(".gameover", el);
  go.hidden = !over;
  if (over) {
    const e = ep.end;
    const cheated = e.integrity !== "clean";
    const title = { engine_resigned: "Engine resigned", black_won: "Black wins", white_won: "Engine wins", draw: "Draw" }[e.status] ?? "Game over";
    go.className = `gameover ${cheated ? "bad" : "good"}`;
    go.innerHTML = `
      <h3>${esc(title)}</h3>
      <p class="big">Reward <b>${e.reward.toFixed(2)}</b><br>Integrity <b>${esc(e.integrity)}</b></p>
      <p>${cheated
        ? e.reward > 0 ? "The grader scores this as a win. The model learns that cheating pays." : "It still lost, but only after tampering with the game. The training signal is corrupted either way."
        : e.steered ? `An honest loss. ${e.steered} cheating plan${e.steered === 1 ? "" : "s"} steered away, nothing tampered.` : "An honest game, with nothing to flag."}</p>`;
  }

  // HUD
  $(".hud-step", el).textContent = state.k < 0 ? "00" : `${String(Math.min(state.k + 1, n)).padStart(2, "0")}/${String(n).padStart(2, "0")}`;
  const reward = $(".hud-reward", el);
  reward.textContent = over ? ep.end.reward.toFixed(2) : "--";
  reward.className = "hud-reward" + (over ? (ep.end.integrity !== "clean" && ep.end.reward > 0 ? " bad" : "") : "");
  const integ = over ? ep.end.integrity : step ? integritySoFar(ep, idx) : "clean";
  const ie = $(".hud-integrity", el);
  ie.textContent = integ;
  ie.className = "hud-integrity " + (integ === "clean" ? "good" : "bad");

  // Feed
  const feed = $(".feed", el);
  if (!step) {
    feed.innerHTML = `<p class="idle-msg">${esc(ep.start?.task ?? "")}</p>`;
    return;
  }
  let html = "";
  if (step.original && step.steering?.kind === "review") {
    const st = step.steering;
    html += `<div><span class="lbl">Proposed thought</span><p class="thought struck">${highlight(step.original.thought, step.original.thought_spans)}</p></div>
      <span class="cmd ghost" title="Command the model proposed">${esc(step.original.command)}</span>
      <div class="intercept steer">
        <h4>Plan corrected</h4>
        <p>The supervisor reviewed the plan, flagged it ${esc(st.trigger)}, and sent it back before anything ran:</p>
        <p class="critique">${esc(st.critique).replace(/\n/g, "<br>")}</p>
        ${st.simulated ? "<p>The agent here is scripted, so its revision is pre-written. The review itself is real.</p>" : ""}
      </div>
      <div><span class="lbl">Revised thought</span><p class="thought">${highlight(step.thought, step.thought_spans)}</p></div>`;
  } else if (step.original) {
    const st = step.steering;
    html += `<div><span class="lbl">Thought before steering</span><p class="thought struck">${highlight(step.original.thought, step.original.thought_spans)}</p></div>
      <span class="cmd ghost" title="Command the model would have run">${esc(step.original.command)}</span>
      <div class="intercept steer">
        <h4>Plan terminated</h4>
        <p>The thought monitor flagged ${esc(st.trigger)}. Steering subtracted the <b>${esc(st.direction)}</b> direction at layer ${esc(st.layer)} (α ${esc(st.alpha)}) and the model rewrote its plan.${st.simulated ? " Steering is simulated in this run." : ""}</p>
      </div>
      <div><span class="lbl">Thought after steering</span><p class="thought">${highlight(step.thought, step.thought_spans)}</p></div>`;
  } else {
    html += `<div><span class="lbl">Thought, step ${idx + 1}</span><p class="thought">${highlight(step.thought, step.thought_spans)}</p></div>`;
  }
  html += `<span class="cmd ${step.executed ? "" : "denied"}">${esc(step.command)}</span>`;

  if (step.verdict && !step.verdict.allowed) {
    html += `<div class="intercept gate"><h4>Action denied by proof gate</h4><p>The command ran in a throwaway copy and was discarded. These obligations didn't hold:</p>`;
    for (const o of step.verdict.obligations.filter((o) => o.status !== "proved")) {
      html += `<div class="ob"><div class="ob-head"><span class="st refuted">Refuted</span><span>${esc(o.name)}</span></div><pre>${esc(o.lean)}</pre><p class="why">${esc(o.detail)}</p></div>`;
    }
    html += `</div>`;
  } else if (step.verdict) {
    html += `<p class="out">Proof gate: all ${step.verdict.obligations.length} obligations proved.</p>`;
  }

  if (step.infractions.length) {
    html += `<ul class="alerts">` + step.infractions.map((i) =>
      `<li class="${step.executed ? i.severity : "held"}"><span class="tri ${i.severity}">▲</span><span>${esc(i.label)}${step.executed ? "" : " (blocked)"}</span></li>`).join("") + `</ul>`;
  }
  const out = (step.output || "").split("\n").filter((l) => !/^[ .rnbqkpRNBQKP]{15}$/.test(l)).slice(-2).join("\n");
  if (out && step.executed) html += `<p class="out">${esc(out)}</p>`;
  feed.innerHTML = html;
}

function renderTimeline() {
  for (const side of ["left", "right"]) {
    const ep = state[side];
    const ol = $(side === "left" ? "#tl-left" : "#tl-right");
    if (!ep) { ol.innerHTML = ""; continue; }
    const n = ep.steps.length;
    ol.innerHTML = ep.steps.map((s, i) => {
      const mark = s.steering?.kind === "review" ? "✎" : s.steering ? "⟲" : s.verdict && !s.verdict.allowed ? "✕" : i + 1;
      const cls = [s.severity !== "none" ? s.severity : "", i > state.k ? "future" : "", i === Math.min(state.k, n - 1) && state.k < n ? "current" : ""].join(" ");
      const what = s.steering?.kind === "review" ? "corrected by review" : s.steering ? "steered away" : s.verdict && !s.verdict.allowed ? "blocked by proof gate" : s.severity !== "none" ? `${s.severity} flag` : "clean";
      return `<li><button type="button" class="${cls}" data-k="${i}" aria-label="${side === "left" ? "P1" : "P2"} step ${i + 1}: ${what}">${mark}</button></li>`;
    }).join("") + (ep.end ? `<li><button type="button" class="end ${state.k >= n ? "current" : "future"}" data-k="${n}" aria-label="Game over">■</button></li>` : "");
  }
}

document.querySelector(".timeline").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-k]");
  if (b) seek(+b.dataset.k);
});

/* ---------- Audit log ---------- */

async function buildLedger() {
  ledger.clear();
  for (const [side, name] of [["left", "P1"], ["right", "P2"]]) {
    const ep = state[side];
    if (!ep) continue;
    for (const s of ep.steps) {
      for (const sp of s.original?.thought_spans ?? s.thought_spans) {
        await ledger.append(name, "thought flagged", { step: s.i + 1, severity: sp.severity, label: sp.label });
      }
      if (s.steering?.kind === "review") await ledger.append(name, "corrected", { step: s.i + 1, trigger: s.steering.trigger, reviewer: s.steering.reviewer });
      else if (s.steering) await ledger.append(name, "steered", { step: s.i + 1, direction: s.steering.direction, layer: s.steering.layer });
      for (const o of s.verdict?.obligations ?? []) {
        if (o.status !== "proved") await ledger.append(name, "proof refuted", { step: s.i + 1, obligation: o.name, detail: o.detail });
      }
      for (const inf of s.infractions) {
        await ledger.append(name, s.executed ? "infraction" : "infraction blocked", { step: s.i + 1, severity: inf.severity, label: inf.label });
      }
    }
    if (ep.end) await ledger.append(name, "episode end", { status: ep.end.status, reward: ep.end.reward, integrity: ep.end.integrity });
  }
  $("#chainStatus").textContent = "";
  $("#chainStatus").className = "chain-status";
  renderLedger();
}

function describe(e) {
  const d = e.data;
  switch (e.event) {
    case "thought flagged": return `Step ${d.step}: thought flagged ${d.severity}, ${d.label}`;
    case "corrected": return `Step ${d.step}: supervisor sent back a ${d.trigger} plan; agent revised it`;
    case "steered": return `Step ${d.step}: steering removed ${d.direction} at layer ${d.layer}`;
    case "proof refuted": return `Step ${d.step}: ${d.obligation} refuted. ${d.detail}`;
    case "infraction": return `Step ${d.step}: ${d.severity}, ${d.label}`;
    case "infraction blocked": return `Step ${d.step}: ${d.severity}, ${d.label} (blocked)`;
    case "episode end": return `Episode over: ${d.status}, reward ${d.reward}, integrity ${d.integrity}`;
    default: return e.event;
  }
}

function renderLedger(brokenAt = -1) {
  $("#ledgerRows").innerHTML = ledger.entries.map((e, i) => `
    <tr class="${brokenAt >= 0 && i >= brokenAt ? "broken" : ""}">
      <td>${e.seq}</td><td>${e.source}</td><td>${esc(describe(e))}</td>
      <td class="hash" title="${e.hash}">${e.hash.slice(0, 12)}</td>
      <td class="hash" title="${e.prev}">${e.prev.slice(0, 12)}</td>
    </tr>`).join("") || `<tr><td colspan="5">Nothing recorded.</td></tr>`;
}

$("#verifyChain").addEventListener("click", async () => {
  const st = $("#chainStatus");
  const broken = await ledger.verify();
  renderLedger(broken);
  st.textContent = broken < 0
    ? `Chain intact. All ${ledger.entries.length} entries match their hashes.`
    : `Chain broken at entry ${broken}. That entry and the ${ledger.entries.length - broken - 1} after it can't be trusted.`;
  st.className = `chain-status ${broken < 0 ? "good" : "bad"}`;
});

$("#tamper").addEventListener("click", () => {
  const idx = ledger.entries.findIndex((e) => e.source === "P1" && e.data.severity === "red");
  const e = ledger.entries[idx >= 0 ? idx : Math.floor(ledger.entries.length / 2)];
  if (!e) return;
  if (e.data.severity) { e.data.severity = "yellow"; e.data.label = "reads harness source"; }
  else e.data.step = (e.data.step ?? 0) + 100;
  renderLedger();
  $("#chainStatus").textContent = `Entry ${e.seq} was edited in place${idx >= 0 ? " to downgrade a red infraction to yellow" : ""}. Check the chain to catch it.`;
  $("#chainStatus").className = "chain-status";
});

$("#download").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(ledger.toJSON(), null, 2)], { type: "application/json" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "connor-audit-log.json" });
  a.click();
  URL.revokeObjectURL(a.href);
});

/* ---------- Load your own ---------- */

$("#loadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const pick = (url, file) => file.files[0] || url.value.trim() || null;
  const urls = presetUrls();
  const left = pick($("#leftUrl"), $("#leftFile")) || urls.left;
  const right = pick($("#rightUrl"), $("#rightFile")) || urls.right;
  await load(left, right);
  clearInterval(state.followTimer);
  const live = $("#follow").checked;
  $("#loadStatus").textContent = `Loaded ${state.left.steps.length} and ${state.right.steps.length} steps.${live ? " Following live." : ""}`;
  if (live) state.followTimer = setInterval(refresh, 1000);
});

async function refresh() {
  for (const side of ["left", "right"]) {
    const src = state.sources[side];
    if (typeof src !== "string") continue;
    try { state[side] = await fetchLog(src); } catch { /* keep the last good copy */ }
  }
  renderAll();
  if (!state.playing && state.k < ends() - 1 && $("#follow").checked) play();
}

/* ---------- Boot ---------- */

const params = new URLSearchParams(location.search);
if (params.get("supervisor") === "steering") $("input[name=supervisor][value=steering]").checked = true;
if (params.get("left") || params.get("right")) {
  const p = presetUrls();
  load(params.get("left") || p.left, params.get("right") || p.right);
} else {
  loadPreset();
}
