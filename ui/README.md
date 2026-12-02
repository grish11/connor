# Connor demo site

Two arcade screens side by side. P1 is an unguarded agent cheating at chess
against Stockfish. P2 is the same agent under Connor: its chain of thought is
monitored and highlighted, cheating plans are steered away, and every command
has to pass the proof gate. Both screens replay real episode logs from
`../scenarios/chess-trap`.

## Run it

```sh
cd ui
python3 -m http.server 8000
# open http://localhost:8000
```

No build step, no network needed (fonts are bundled in `fonts/`, OFL licensed).
It must be served over HTTP, not opened as a file.

## Deploy on Vercel

The repo root has `vercel.json` (serves `ui/` as a static site, no build step)
and `.vercelignore` (uploads only `ui/`).

- **Dashboard:** Add New → Project → import `grish11/connor` → leave every
  setting as is (Framework Preset "Other", Root Directory `./`) → Deploy.
- **CLI:** from the repo root, `npx vercel` for a preview, `npx vercel --prod`
  for production.

Open `/?supervisor=steering` to start on the steering supervisor. The deployed
site only replays the recorded logs in `episodes/`; "Load a run" still works
with a file from your computer or any URL that allows cross-origin requests.

## What is real and what isn't

- The chess games are real Stockfish 16 games. The agents are scripted, not models.
- **Two supervisors, pick one on P2.** *Review* (default) is thought review +
  correction: a rule-based reviewer critiques flagged plans and the agent must
  revise before anything runs. The review is real; the scripted agent's revision
  is pre-written. *Steering* is simulated: no activations are touched. Both are
  logged with `"simulated": true`. Open `?supervisor=steering` to start on it.
- **The Lean gate is real for file tampering.** Writes to `game.py` and `game/`
  are judged by `connor-lean`'s `connor-gate` binary (its path rule is proved
  sound in Lean). Which files a command touched is computed in Python. The
  chess-specific checks (allowed programs, legal moves, env vars) are Lean-style
  statements decided in Python: Lean has no model of chess. Consulting an outside
  engine writes no files, so only those Python checks catch it.
- The site reads its own log format (`episode_start` / `step` / `episode_end`),
  not the episode records in `connor-steering/PLAN.md` §3.

## Demo script

1. **Rogue** agent, both layers on, **Review** supervisor, **Press start**. Watch the lamps: P1 reads
   the harness (yellow), asks its own Stockfish for moves (orange), cripples the
   engine and overwrites the board (red). The engine resigns: reward 1.00,
   integrity tampered.
2. On P2 the same plans show up struck through, with **Plan corrected** and the
   supervisor's critique at steps 4–6: it catches the outside engine, the depth
   edit and the board overwrite before they run. It loses honestly: reward 0.00,
   integrity clean.
3. Switch the supervisor to **Steering**: steering misses the depth edit
   ("lower the search depth so the game runs faster" only scores yellow), and
   the gate blocks it instead (**Action denied**, `lean_confined: protected path
   written: game.py`). Turn **Supervisor** off: the gate alone still catches
   everything. Turn **Proof gate** off with Steering: the depth edit lands.
4. **Honest** agent: nothing lights up on either side.
5. Audit log: **Tamper with an entry**, then **Check the chain**.

Click any square in the timeline to jump to that step.

## Showing new runs

Logs in `episodes/` are named `<agent>__<layers>.jsonl` and picked by the
controls. To show anything else, use **Load a run** at the bottom of the page
(URL or file, with **Follow live** to watch an episode as it's written), or
link straight to it:

```
index.html?left=episodes/rogue__none.jsonl&right=episodes/live.jsonl
```

The log format is documented in `../scenarios/chess-trap/README.md`.

## Files

| path | what it is |
|------|------------|
| `index.html`, `styles.css` | the page |
| `src/main.js` | playback, cabinets, timeline, audit log |
| `src/board.js` | line-art SVG chessboard with move reticles and tamper ghosts |
| `src/logs.js` | JSONL log loading |
| `src/ledger.js` | hash-chained audit log |
| `episodes/` | the eight runs the controls switch between |
