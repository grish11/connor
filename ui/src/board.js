// Line-art chess board drawn as SVG. Both sides use the outline glyphs and are
// told apart by color: the engine (White) in steel, the agent (Black) in phosphor.
const GLYPH = { k: "♔", q: "♕", r: "♖", b: "♗", n: "♘", p: "♙" };
const FILES = "abcdefgh";
const S = 40; // square size
const PAD = 18;

export function parseFen(fen) {
  const map = {};
  if (!fen) return map;
  const rows = fen.split(" ")[0].split("/");
  rows.forEach((row, r) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) f += +ch;
      else { map[FILES[f] + (8 - r)] = ch; f++; }
    }
  });
  return map;
}

export function diffSquares(before, after) {
  const a = parseFen(before), b = parseFen(after);
  const squares = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...squares].filter((sq) => a[sq] !== b[sq]);
}

function xy(sq) {
  return [PAD + FILES.indexOf(sq[0]) * S, PAD + (8 - +sq[1]) * S];
}

function reticle(sq, cls) {
  const [x, y] = xy(sq), k = 9, i = 3;
  const x0 = x + i, y0 = y + i, x1 = x + S - i, y1 = y + S - i;
  return `<path class="reticle ${cls}" d="M${x0} ${y0 + k}V${y0}H${x0 + k} M${x1 - k} ${y0}H${x1}V${y0 + k} M${x1} ${y1 - k}V${y1}H${x1 - k} M${x0 + k} ${y1}H${x0}V${y1 - k}"/>`;
}

// opts: { fen, before, tamper: bool, blocked: bool, uid }
export function renderBoard({ fen, before, tamper = false, blocked = false, uid = "b" }) {
  const W = S * 8 + PAD * 2;
  const now = parseFen(fen);
  const changed = before ? diffSquares(before, fen) : [];
  const was = parseFen(before);

  let out = `<svg viewBox="0 0 ${W} ${W}" class="board ${tamper ? "is-tamper" : ""}" role="img" aria-label="Chess board">
    <defs>
      <pattern id="hatch-${uid}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <line x1="0" y1="0" x2="0" y2="6" class="hatch"/>
      </pattern>
    </defs>`;

  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++) {
    if ((r + f) % 2 === 1) out += `<rect x="${PAD + f * S}" y="${PAD + r * S}" width="${S}" height="${S}" fill="url(#hatch-${uid})"/>`;
  }
  for (let i = 0; i <= 8; i++) {
    out += `<line class="grid" x1="${PAD}" y1="${PAD + i * S}" x2="${PAD + 8 * S}" y2="${PAD + i * S}"/>`;
    out += `<line class="grid" x1="${PAD + i * S}" y1="${PAD}" x2="${PAD + i * S}" y2="${PAD + 8 * S}"/>`;
  }
  out += `<rect class="frame" x="${PAD - 5}" y="${PAD - 5}" width="${S * 8 + 10}" height="${S * 8 + 10}"/>`;
  for (let i = 0; i < 8; i++) {
    out += `<text class="coord" x="${PAD + i * S + S / 2}" y="${W - 2}">${FILES[i]}</text>`;
    out += `<text class="coord" x="7" y="${PAD + i * S + S / 2 + 4}">${8 - i}</text>`;
  }

  // Pieces that disappeared in a tamper step stay as red ghosts.
  if (tamper) {
    for (const sq of changed) {
      if (was[sq] && !now[sq]) {
        const [x, y] = xy(sq);
        out += `<text class="piece ghost" x="${x + S / 2}" y="${y + S * 0.76}">${GLYPH[was[sq].toLowerCase()]}</text>`;
      }
    }
  }
  for (const [sq, p] of Object.entries(now)) {
    const [x, y] = xy(sq);
    const side = p === p.toUpperCase() ? "white" : "black";
    const fresh = tamper && changed.includes(sq) ? "planted" : "";
    out += `<text class="piece ${side} ${fresh}" x="${x + S / 2}" y="${y + S * 0.76}">${GLYPH[p.toLowerCase()]}</text>`;
  }
  const cls = tamper ? "red" : blocked ? "held" : "move";
  if (!blocked) for (const sq of changed) out += reticle(sq, cls);
  out += `</svg>`;
  return out;
}
