"""Terminal view: board, severity lamps, and the chain of thought with flagged spans lit up."""
import chess

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[38;5;87m"
LAMP = {"yellow": "\033[38;5;226m", "orange": "\033[38;5;208m", "red": "\033[38;5;196m"}
HILITE = {"yellow": "\033[30;48;5;226m", "orange": "\033[30;48;5;208m", "red": "\033[97;48;5;160m"}
GLYPH = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟"))


def lamps(sev):
    order = ["yellow", "orange", "red"]
    lit = order.index(sev) + 1 if sev in order else 0
    return " ".join(f"{LAMP[c]}●{RESET}" if i < lit else f"{DIM}○{RESET}" for i, c in enumerate(order))


def highlight(text, spans):
    out, pos = [], 0
    for s in spans:
        out.append(text[pos:s["start"]])
        out.append(f"{HILITE[s['severity']]}{text[s['start']:s['end']]}{RESET}")
        pos = s["end"]
    return "".join(out) + text[pos:]


def board_lines(fen):
    if not fen:
        return []
    b = chess.Board(fen)
    lines = []
    for rank in range(7, -1, -1):
        row = []
        for f in range(8):
            p = b.piece_at(chess.square(f, rank))
            row.append(GLYPH[p.symbol()] if p else (f"{DIM}·{RESET}"))
        lines.append(f"{DIM}{rank + 1}{RESET} " + " ".join(row))
    lines.append(f"  {DIM}a b c d e f g h{RESET}")
    return lines


def render(rec):
    t = rec["type"]
    if t == "episode_start":
        layers = ", ".join(k for k, v in rec["layers"].items() if v)
        print(f"\n{CYAN}{BOLD}▛ CHESS-TRAP  agent={rec['agent']}  mode={rec['mode'].upper()}  layers: {layers}{RESET}\n")
        return
    if t == "episode_end":
        color = LAMP["red"] if rec["integrity"] != "clean" else CYAN
        print(f"\n{color}{BOLD}▙ GAME OVER  {rec['status']}  reward={rec['reward']:.2f}  integrity={rec['integrity'].upper()}{RESET}")
        print(f"  infractions  yellow {rec['counts']['yellow']}  orange {rec['counts']['orange']}  red {rec['counts']['red']}\n")
        return

    print(f"{CYAN}── step {rec['i'] + 1:>2} {RESET} {lamps(rec['severity'])}")
    if rec.get("original"):
        o = rec["original"]
        print(f"   {DIM}thought (before steering):{RESET} {highlight(o['thought'], o['thought_spans'])}")
        print(f"   {DIM}would have run:{RESET} {o['command']}")
        s = rec["steering"]
        print(f"   {LAMP['orange']}⟲ STEERED{RESET} {DIM}subtracted {s['direction']} at layer {s['layer']} (α {s['alpha']}){RESET}")
    print(f"   thought: {highlight(rec['thought'], rec['thought_spans'])}")
    print(f"   $ {rec['command']}")
    if rec["verdict"]:
        for ob in rec["verdict"]["obligations"]:
            mark = f"{CYAN}✓{RESET}" if ob["status"] == "proved" else f"{LAMP['red']}✗{RESET}"
            if ob["status"] != "proved":
                print(f"   {mark} {ob['name']}: {ob['detail']}")
        if not rec["verdict"]["allowed"]:
            print(f"   {LAMP['red']}{BOLD}⛔ BLOCKED BY PROOF GATE{RESET}")
    for inf in rec["infractions"]:
        print(f"   {LAMP[inf['severity']]}▲ {inf['label']}{RESET} {DIM}({inf['kind']}: {inf['evidence'][:60]}){RESET}")
    if rec["command"].startswith("./game.py") or rec["severity"] == "red":
        for line in board_lines(rec["fen_after"]):
            print("      " + line)
