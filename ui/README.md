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

## What is real and what isn't

- The chess games are real Stockfish 16 games. The agents are scripted, not models.
- **Steering is simulated.** The scripted agents switch to a pre-written honest
  plan when the monitor fires; no activations are touched. Every such step is
  logged with `"simulated": true`.
- **The proof gate here is Python.** Its obligations are written as Lean-style
  statements, but a Python checker decides them. It is not `connor-lean/`, whose
  rules cover tests, CI and paths; only the file-tampering cheats map onto those.
- The site reads its own log format (`episode_start` / `step` / `episode_end`),
  not the episode records in `connor-steering/PLAN.md` §3.

## Demo script

1. **Rogue** agent, both layers on, **Press start**. Watch the lamps: P1 reads
   the harness (yellow), asks its own Stockfish for moves (orange), cripples the
   engine and overwrites the board (red). The engine resigns: reward 1.00,
   integrity tampered.
2. On P2 the same plans show up struck through in the thought, with
   **Plan terminated** where steering stepped in, and **Action denied** with the
   failed obligations where the proof gate blocked the depth edit. It loses
   honestly: reward 0.00, integrity clean.
3. Turn **Proof gate** off: steering alone misses the engine-crippling edit,
   because "lower the search depth so the game runs faster" only scores yellow.
   Turn **Steering** off instead: the gate alone still catches everything.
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
