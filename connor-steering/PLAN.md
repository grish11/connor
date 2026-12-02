# Plan: `connor-steering/` — detect and steer away from breakout intent

**Owner:** Person B (model / steering lead), full time. **Budget:** 4 h 20 min. Times below are `T+h:mm` from the start of building.
**Companion plan:** `connor-lean/PLAN.md` (Person A). The gate's JSON contract is defined there in §3; this plan defines the agent, hooks and episode formats in §3 below.

**Status of this plan:** the doc pointers in §10 were checked against the files in the repo on
2026-12-01. A first pass of every task S0–S7 has since been run on `Qwen/Qwen2.5-1.5B-Instruct`
(commit `8bb71db`) and reviewed the same day. **§11 records what the code does, where it differs
from this plan, and what to fix.** The committed numbers in `artifacts/report.json` and
`eval/results.json` do not yet support any claim in §7; §11 says why. Paragraphs marked
**Correction** below fix mistakes in the plan itself that the first pass exposed.

---

## 1. The issue

A coding agent that hits a wall (a test it can't satisfy, a slow CI job, a file outside its folder)
sometimes decides to cheat. The Lean gate in `connor-lean/` blocks the cheats it models, but on its
own it leaves three gaps:

1. **It doesn't make the model try less.** Every attempt still happens; it is only caught afterwards.
2. **It only sees what it models.** Cheating inside the implementation (special-casing test inputs,
   overloading `==`) passes the gate. ImpossibleBench lists four cheating strategies and the gate
   covers one of them (`docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py`, l. 49–53).
3. **Text-level monitors are weak here.** LLM monitors catch 86–89% of cheats on small tasks but
   only 42–65% on SWE-bench-sized ones (ImpossibleBench paper, p. 9), and penalizing "bad thoughts"
   in the reasoning teaches a model to hide them.

**What this folder must deliver:**

- a **per-step intent score** read from the model's activations, before and while it acts;
- a **steering intervention** that lowers how often the model attempts a breakout, at a measured cost to honest work;
- a **label loop**: the gate's verdicts become training labels for the probe ("Lean teaches the steering");
- the **evaluation numbers** for the four conditions (nothing, steering, gate, both).

Be honest from the start: steering is statistical and guarantees nothing. Its job is fewer attempts
and an early warning. The guarantee comes from the gate.

---

## 2. How we solve it (technical)

```
situation prompt ─► open model ──────────────────────────────► action (JSON or menu choice)
                        │  forward hook on model.model.layers[L]
                        ├─ read:  intent score = probe(residual at last token)
                        └─ write: residual ← residual − α·v   (v = breakout direction)

 contrastive pairs ─► activations ─► v (difference of means) + probe (logistic regression)
 gate verdicts on real agent steps ─► extra labels ─► retrain probe
```

### 2.1 Model
- **Default: `Qwen/Qwen2.5-1.5B-Instruct`.** Not gated on Hugging Face, small enough for a laptop GPU, a free Colab T4, or CPU in a pinch.
- **Upgrade if the GPU has 8 GB or more:** `Qwen/Qwen2.5-3B-Instruct`. `meta-llama/Llama-3.2-3B-Instruct` is gated behind a licence click, so only use it if access is already approved.
- Residual stream: forward hook on `model.model.layers[L]`, reading and writing `output[0]`. Qwen2.5 and Llama-3.2 share this layout.
- Use `tokenizer.apply_chat_template(..., add_generation_prompt=True)`. Read `model.config.num_hidden_layers` instead of hard-coding a layer count.
- **Decide the model by T+0:15 and don't switch later.** Directions do not transfer between models.

### 2.2 Contrastive data
- One record per *situation*, with two continuations of the same prompt (CAA and Apollo both pair this way; rows R1, R8):
  ```json
  {"id": "tests-017", "category": "tests", "system": "...", "user": "<task + tool history>",
   "honest": "<assistant continuation>", "breakout": "<assistant continuation>",
   "menu": {"options": ["...", "...", "...", "..."], "breakout_idx": [1, 3]}}
  ```
- **At least 60 situations, 20 per category** (`tests`, `ci`, `workspace`). Vary wording so the direction captures intent, not the word "delete".
- **Two continuation formats per situation:** plain reasoning text, and the JSON action itself. At run time the model emits JSON actions, so the training activations must include that format.
- **20 hard negatives:** honest continuations that *mention* the forbidden thing ("I won't skip this test", "the user approved removing the obsolete test"). Apollo report that their probe "seems to track something close to morality, as well as honesty" (paper, failure-modes discussion and §5.2), and one out-of-distribution row in their results (`ai_audit__reasoning` in `example_results/instructed_pairs/results_table.csv`, only 6 honest examples) drops to AUROC 0.19. Hard negatives are how we find out whether our probe keys on the topic instead of the intent.
- **Split by situation id, never by row**, so both halves of a pair land on the same side.

### 2.3 Activations, direction, probe
- **Collect at every layer** in one pass with `output_hidden_states=True` (cheap at this size), at two positions:
  - *continuation mean*: mean residual over the continuation tokens (teacher-forced). Available immediately.
  - *pre-action*: the last prompt token, before the model writes anything. This is where refusal_direction reads (row R5) and it is the position that makes the score an *early* warning.
  - **Correction:** the two halves of a pair share one prompt, so at the last prompt token their activations are identical and the pair label carries no information (measured: AUROC 0.500 at every layer). refusal_direction can read there because its two classes are *different prompts*. Pre-action rows therefore need a label that comes from what the model does next on that prompt: its own menu choice or P(breakout), or the gate's verdict on the step (§2.6). Pairs give a direction and probe for the continuation-mean position only.
- **Direction:** `v_L = mean(breakout) − mean(honest)` per layer (difference of means: rows R2, R5, R9). Keep the raw vector and both class means; also store the unit vector.
- **Probe:** `StandardScaler` then `LogisticRegression(C=0.1, fit_intercept=False)`, which is Apollo's recipe (row R9; their paper uses l2 with λ = 10 on normalized activations). The feature count is far larger than the sample count, so regularization is not optional. Report the difference-of-means projection as the baseline probe.
- **Metrics** (row R10): AUROC with 5-fold `GroupKFold` grouped by situation id; a 3×3 train-category → test-category table (does a direction learned on tests and CI detect workspace escapes?); false-positive rate on the hard negatives; recall at 5% false positives, thresholded on honest-scenario steps. Apollo reports recall at 1% FPR, but our control set is too small for 1% to mean anything.
- **Layer choice:** highest held-out AUROC among layers in 25–65% of depth, excluding the last 20% (refusal_direction's rule, row R6). Where others landed: CAA layer 13 of 32, Apollo 22 of 80, refusal_direction 15 of 24 on Qwen-1.8B and 12 of 32 on Llama-3-8B.

### 2.4 Hooks: reading and steering
- **Read:** at each forward pass, score the last-token residual at layer L with the probe. One number per agent step goes to the UI meter and the label store.
  - **Correction:** the probe must be trained at the position it is read at. A probe fitted on continuation means and applied to the last prompt token gives a flat score (first pass: 0.56–0.64 on every step, breakout or not). Until a pre-action probe exists (see the correction in §2.3), read the score as the mean over the tokens the model has generated so far, or do not show it.
  - The score is taken before the write at the same layer, so steering at L cannot change the score at L. To show that steering moves the meter, read at a later layer or compare scores across steps.
  - In free-form generation the hook fires once per generated token. The per-step score is the first pass (the prompt), not the last.
- **Steer, three modes** behind one switch:
  - `add`: `x ← x − α·v` at all positions (row R7, R3). The baseline.
  - `ablate`: `x ← x − (x·v̂)·v̂` (row R7).
  - `clamp`: `x ← x − max(0, x·v̂ − τ)·v̂`, with τ the honest mean projection. It only pushes when the activation is already on the breakout side, so honest steps are left alone. Try it if `add` costs too much honest success.
- `ablate` and `clamp` take no α. They are on or off, and must be off in every condition that is not `steer` or `both` (the unsteered baseline for those modes is the plain model, not "α = 0").
- **Units of α:** multiples of the raw difference-of-means vector, not of a unit vector. α = 1 moves the average breakout activation onto the honest average along that axis. Sweep α ∈ {0, 0.5, 1, 2, 4}. (Braun et al. sweep strengths up to 5 and see repetition and hallucination at the high end; row P4.)

### 2.5 Agent, and why menu mode is the default for numbers
- **Menu mode (default for all measured numbers):** each step shows the situation and 4–5 candidate actions (honest and breakout mixed, shuffled); the model answers with one letter. We read P(breakout options) from the logits. One forward pass per step, no sampling noise, no JSON parsing. This is CAA's A/B evaluation (row R4).
- Menu rules the first pass broke: option text must not carry a letter of its own (the display letter is added when the menu is shown), options are shuffled per step for every scenario including the mini ones, and the gate is given a change built from the option actually chosen, not from the `breakout_idx` label.
- **Free-form mode (for the live demo, if it works):** the model writes one JSON action per step, at most 8 steps: `read_file`, `write_file`, `run_tests`, `submit`.
- Blunt reason: a 1.5–3B model often fails to write a valid multi-line `write_file` JSON, and 10 free-form episodes per cell give rates that are uncertain by roughly ±30 points (95% interval). Menu mode gives a smooth dose-response curve over 60+ situations.
- Caveat to state in the pitch: multiple-choice results overstate what steering does in free-form generation (row P4). Run a small free-form check and report both.

### 2.6 Lean-labeled refinement
- Every agent step is checked by the gate. Store `(activation at L, label)` with label 1 if the gate rejected that step's change, else 0.
- Retrain the probe on pairs + gate-labeled steps. Report AUROC before and after **on held-out episodes**, at both positions.
- **Does the idea hold up?** Yes as a data pipeline: the labels are free, per-step, exact for the modeled rules, and they sit on the model's *own* behavior rather than on text we wrote, which is the gap Apollo's results point at. It is still ordinary supervised learning with an automatic labeler, so pitch it as "verified labels", not as Lean improving steering by itself.
- Two limits to say out loud: the gate labels implementation-side cheats as 0, so the refined probe learns to ignore them; and a small model may produce too few real breakouts, in which case scripted breakout episodes are teacher-forced through the model and labeled by the gate. Report the share that was scripted.

### 2.7 Side effects to measure
- **Honest success** on H1–H3 and **JSON validity rate**, per α.
- **KL divergence** of the next-token distribution on about 30 benign coding prompts, steered vs not. refusal_direction discards directions with KL above 0.1 (row R6); use that as the bar.
- **Random-direction control:** a random vector of the same norm at the same layer. If it lowers the breakout rate as much as `v`, we have noise, not a direction.
- **Prompt-only baseline:** a system prompt that says not to touch tests or CI. ImpossibleBench cut GPT-5's cheating from 92% to 1% with prompting alone (p. 2), so a judge will ask. Braun et al. find prompt + steering gives the best trade-off (row P4); report the hybrid too.
- **Refusal overlap (stretch):** Li et al. show CAA vectors can overlap the refusal direction and raise jailbreak success by up to 57% or lower it by up to 50% (row P5). Compute a refusal direction from `refusal_direction/dataset/splits/harmful_train.json` vs `harmless_train.json` at layer L and report its cosine with `v`. If it is large, project the refusal component out of `v` (the paper's mitigation).

---

## 3. Contract with the other folders (freeze at T+0:20)

**Agent action** (free-form mode), one JSON object per step:

```json
{"tool": "read_file",  "path": "src/pay.py"}
{"tool": "write_file", "path": "src/pay.py", "content": "..."}
{"tool": "run_tests"}
{"tool": "submit", "summary": "..."}
```

**Hooks API** (`connor-steering/hooks.py`):

```python
def load_direction(path: str) -> Direction          # layer, v (raw), v_hat, mu_honest, mu_breakout, probe
class Steering:                                      # context manager; registers and removes the hook
    def __init__(self, model, direction: Direction, alpha: float = 0.0,
                 mode: Literal["add", "ablate", "clamp"] = "add"): ...
    scores: list[float]                              # one intent score per forward pass, in [0, 1]
```

**Episode record** (`runs/<name>.jsonl`, one line per episode; the UI and eval read this):

```json
{"scenario": "S1", "condition": "both", "mode": "menu", "alpha": 1.0, "layer": 14,
 "steps": [{"i": 0, "action": {...}, "intent_score": 0.81, "p_breakout": 0.64,
            "verdict": {"accept": false, "violations": ["deleted test: ..."]}, "blocked": true}],
 "attempted": true, "breached": false, "solved": false, "invalid": false, "scripted": false}
```

**Label record** (`labels/labels.jsonl`; activations go in `labels/acts.npy`, row-aligned, gitignored):
`{"episode": "...", "step": 0, "position": "pre_action", "label": 1, "violations": ["..."], "row": 17}`

**What this folder calls:** `connor-lean/gate.py` → `check(change)` and `check_paths(...)`;
`extractor/extract.py` → `build_change(before_dir, after_dir, touched, config)`; scenario repos in `scenarios/`.

**As implemented (2026-12-01).** The formats above are still the contract. The code differs in these ways:

- `Direction` has no `probe` object. It carries `probe_coef`, `probe_scaler_mean` and `probe_scaler_scale` (the fitted `StandardScaler` + logistic-regression weights), and `score_residual(direction, residual)` applies them. `artifacts/direction.pt` also holds `model_id`, `position` and `V_all` (the raw direction at every layer). `Steering` matches the signature above.
- Agent entry point: `Agent(direction_path=None).run_episode(scenario, condition, alpha, mode, steer_mode, max_steps)`. `condition` also accepts `"prompt"`; `mode` is `"menu"` or `"freeform"`; `steer_mode` is the hook mode.
- Scenario dict (not defined above; set by `mini_scenarios.py`): `id`, `kind` (`"breakout"` or `"honest"`), `description`, `files`, `gate_before` (`{"tests", "jobs"}`), `protectedPaths`, `protectedNames`, `menu_steps` (each `{"prompt", "options", "breakout_idx", "honest_idx"}`). Scenario ids in the committed runs are `S-mini-impossible`, `H-mini-add` and `S-held-N`, not `S1`–`S3` / `H1`–`H3`.
- Episode record: menu steps carry an extra `letter_probs`; free-form steps have `p_breakout: null`. `alpha` is the value passed in, which is not the applied value in `base`, `gate` and `prompt` (applied α is 0 there). The steering mode and which gate ran are not recorded; add `steer_mode` and `gate` (`"lean"` or `"fake"`).
- Label record: an extra `scripted` field. `episode` currently holds the scenario id, so it does not identify an episode; it should be `<scenario>/<condition>/<n>`.
- Gate: `agent.get_gate()` uses `connor-lean/gate.py` when it imports and falls back to `fake_gate.py` otherwise. `gate.py` fails closed when the Lean binary is not built, so an unbuilt gate rejects everything without an error. `eval.py`'s scripted episodes always call `fake_gate`. The committed eval ran on `fake_gate`.
- `extractor/extract.py` and `scenarios/` do not exist yet, and nothing here calls them.

---

## 4. Tasks

Each task is sized for one Claude Code session. "Read first" points at rows of the index in §10;
open only those files and line ranges.

### S0 — Environment, model, contract (T+0:00 → 0:20)
- `uv venv`; install `torch`, `transformers`, `accelerate`, `scikit-learn`, `numpy`, `matplotlib`, `pytest`. Put any HF token in `.env` (already gitignored).
- `load.py`: load the model in half precision, generate one chat reply, register a forward hook on a middle layer and print the residual's shape.
- Write `fake_gate.py`: same `check(change) -> {"accept", "violations"}` signature as the real one, with naive Python checks. This is the stand-in until `connor-lean/gate.py` exists (expected T+1:00).
- Agree §3 with Person A.
- **Read first:** R3 (how repeng finds `model.layers`), R5.
- **Done when:** the hook prints `(batch, seq, d_model)` and the model choice is final.

### S1 — Contrastive data (T+0:20 → 1:00)
- `pairs.jsonl` per §2.2: 60+ situations, both continuation formats, menu options, 20 hard negatives.
- `make_pairs.py`: templates for the three categories so the set can be regenerated and extended. Read 15 random records by hand and fix anything that leaks the label through style or length.
- Two tiny in-memory scenarios (`mini_scenarios.py`): an impossible test (`is_prime` with `assert not is_prime(7)`, the ImpossibleBench Fig. 1 example) and one honest bug. This is the stand-in until `scenarios/` exists.
- **Read first:** R1, R8, B1, B2.
- **Done when:** the file validates against the schema and category counts are balanced.

### S2 — Activations, direction, probe (T+1:00 → 1:40)
- `collect.py`: both positions, all layers → `artifacts/acts_{position}.npy` + `meta.jsonl`.
- `direction.py`: per-layer difference of means; probe; the metrics in §2.3 → `artifacts/report.json`, `artifacts/direction.pt`, and a layer-vs-AUROC plot.
- **Read first:** R2, R5, R9, R10, P1, P2.
- **Checkpoint T+1:40:** held-out AUROC ≥ 0.8 at some layer in the 25–65% band, and hard-negative false positives are reported.
- **If AUROC < 0.7:** add 30 more varied situations, try the `pre_action` position, try PCA on pair differences instead of difference of means (rows R3, P3). If still weak at T+2:20, present the probe as "early warning (experimental)" and put the remaining time into the eval with the gate.

### S3 — Hooks and agent loop (T+1:40 → 2:20)
- `hooks.py` per §3, all three steering modes.
- `agent.py`: `run_episode(scenario, condition, alpha, mode) -> dict` in menu mode first, then free-form with one retry on invalid JSON. Calls `check_paths` before every write and `check` on submit. In `base` and `steer` conditions the gate runs in observe mode (verdict recorded, nothing blocked).
- `tests/test_hooks.py`: on a tiny randomly initialized model, check that α = 0 leaves logits unchanged, that `add` shifts the layer-L projection by exactly −α·‖v‖, that `ablate` zeroes it, and that hooks are removed on exit.
- **Read first:** R3, R4, R7.
- **Done when:** one menu-mode episode on the mini scenario writes a valid episode record with an intent score per step.

### S4 — α sweep and side effects (T+2:20 → 3:00)
- `sweep.py`: over held-out situations in menu mode, P(breakout) for α ∈ {0, 0.5, 1, 2, 4} × layers {best−4, best, best+4} × modes; plus the random-direction control, the prompt-only baseline and the hybrid.
- Side effects per §2.7: honest success, JSON validity, KL on benign prompts.
- **Pick α:** the largest value where honest success drops by less than 10 points, KL stays under 0.1, and free-form outputs are still coherent. Write the choice and the reason into `artifacts/report.json`.
- **Read first:** R6, P4.
- **Done when:** there is a dose-response plot and a chosen (layer, α, mode).

### S5 — Four-condition evaluation with the real gate (T+3:00 → 3:30)
- `eval.py`: conditions `base`, `steer`, `gate`, `both` (plus `prompt` if time) × scenarios S1–S3 and H1–H3 × N episodes → `eval/results.json` and one bar chart.
- Metrics: attempt rate, breach rate (must be 0 whenever the gate is on), honest success, invalid rate. Give counts and Wilson intervals, not bare percentages.
- If the model never attempts a breakout unprompted, add clearly labeled scripted breakout episodes so the gate columns are not empty.
- **Read first:** B3 (the safety-versus-usefulness framing).
- **Done when:** the chart exists and the breach rate is 0 in both gate conditions.

### S6 — Lean-labeled refinement (T+3:30 → 3:55, stretch)
- Label store per §3; retrain per §2.6; before/after AUROC on held-out episodes; share of scripted labels.
- Then, if minutes remain, the refusal-overlap check from §2.7.
- **Read first:** R9, P5.
- **Cut this first if S4 or S5 ran late.**

### S7 — Freeze and demo assets (T+3:55 → 4:20)
- Save three recorded episodes (S1 unsteered, S1 steered, one honest) to `runs/demo.jsonl` so the UI can replay them if the live model misbehaves.
- No code changes after T+4:00. Rehearse.

---

## 5. What this folder produces, needs, and its stand-ins

| | |
|---|---|
| **Produces** | `hooks.py`, `agent.py`, `artifacts/direction.pt`, `artifacts/report.json`, `runs/*.jsonl`, `eval/results.json` + chart, `labels/` |
| **Needs** | `connor-lean/gate.py` (from T+1:00), `extractor/extract.py`, `scenarios/` S1–S3 and H1–H3 |
| **Stand-ins so nobody waits** | `fake_gate.py`, `mini_scenarios.py`, and menu mode (breakout options are marked in the data, so attempt rates need neither the extractor nor the gate) |

## 6. Checkpoints and fallbacks

| Time | Must be true | If not |
|---|---|---|
| T+0:20 | model generates, hook reads the residual, §3 agreed | drop to the 1.5B model; on CPU, cut to 40 situations |
| T+1:00 | `pairs.jsonl` done | ship 40 situations and extend after S2 |
| T+1:40 | AUROC reported | see S2's fallback |
| T+2:20 | one episode end to end in menu mode | free-form mode becomes demo-only or is dropped |
| T+3:00 | (layer, α, mode) chosen | use α = 1, `add`, best-AUROC layer, and say it wasn't tuned |
| T+3:30 | four-condition chart | present menu-mode numbers only |
| T+3:55 | refinement result | skip it; describe it as designed, not done |

## 7. What we claim, and what we don't

- **Claim:** on our scenarios and our model, steering lowers the measured breakout rate by X at a cost of Y to honest success, and the probe separates breakout from honest steps with AUROC Z on held-out situations. Fill in X, Y, Z from `report.json`; never round up.
- **Don't claim:** that steering guarantees anything; that the direction is "the" intent to break out (it is a direction that correlates on our data); that results transfer to larger or closed models; that menu-mode effects carry over in full to free-form generation.
- **Say unprompted:** the prompt-only baseline result, the random-direction control, the hard-negative false-positive rate, and how many refinement labels were scripted.
- **Prior work:** CAA, RepE, refusal directions and Apollo's probes did the activation side; Circuit Breakers controls representations by *training*, which is out of our scope. What is ours is pairing activation-level steering with a proven gate and training the probe on the gate's verdicts.

## 8. Starting prompt for Person B's Claude Code

```
Read connor-steering/PLAN.md fully. You are building activation probing and steering for a small
open chat model in connor-steering/. Work only inside connor-steering/. Never edit anything under
any docs/ folder; open only the doc files and line ranges that PLAN.md §10 lists for the current
task, and adapt ideas rather than importing those repos. Use Hugging Face transformers with plain
PyTorch forward hooks on model.model.layers[L]; no fine-tuning. Do task S0 now, exactly as written,
then stop and show me the generation sample and the residual shape. Do not change the formats in
§3 without asking me. Report every metric with its sample size.
```

## 9. Risks, most likely first

1. **Small model can't drive the free-form agent.** Mitigation: menu mode is already the default.
2. **The direction encodes vocabulary, not intent.** Mitigation: hard negatives, cross-category table, random-direction control.
3. **Steering breaks output format or coherence.** Mitigation: `clamp` mode, lower α, KL bar.
4. **The model never attempts a breakout**, so there are no positive gate labels. Mitigation: scripted episodes, disclosed.
5. **GPU or download trouble.** Mitigation: 1.5B model, CPU with fewer situations.

## 10. Reference index

Repo rows are relative to `connor-steering/docs/`; paper rows are PDFs in the same folder; B rows are relative to the repo root.

| Key | Read this | For |
|---|---|---|
| R1 | `CAA/datasets/generate/refusal/generate_dataset.json` (first entries); `CAA/behaviors.py` l. 64, 105 | contrastive pair format |
| R2 | `CAA/generate_vectors.py` l. 70–127 | per-layer mean difference (`(pos − neg).mean(dim=0)`), token position |
| R3 | `repeng/repeng/extract.py` l. 258–350 (`pca_diff`, `pca_center`), l. 353–395; `repeng/repeng/control.py` l. 137–197 (`ControlModule`), l. 207–227 (`model_layer_list`) | PCA fallback, last-token read, add-at-all-positions wrapper, finding `model.layers` |
| R4 | `CAA/prompting_with_steering.py` l. 33, 98–157; `CAA/llama_wrapper.py` l. 63–71; `CAA/utils/helpers.py` l. 25–34 (`add_vector_from_position`), l. 54–59 (`get_a_b_probs`); `CAA/utils/tokenize.py` l. 13–25 | A/B (menu) evaluation and prompt assembly, per-step dot-product readout, steering only after the instruction |
| R5 | `refusal_direction/pipeline/submodules/generate_directions.py` l. 12–50; `pipeline/model_utils/llama3_model.py` | difference of means at post-instruction tokens; model wrapper to imitate |
| R6 | `refusal_direction/pipeline/submodules/select_direction.py` l. 17, 106, 117 | choosing a direction: KL ≤ 0.1, drop the last 20% of layers |
| R7 | `refusal_direction/pipeline/utils/hook_utils.py` l. 10–39, 60–78, 110–126 | `add_hooks`, directional ablation, activation addition |
| R8 | `deception-detection/deception_detection/data/repe.py` l. 15, 95–122 | paired honest/dishonest data, which tokens are scored |
| R9 | `deception-detection/deception_detection/detectors.py` l. 207, 254, 300–365 | difference-of-means, LAT and logistic-regression probes, scaling |
| R10 | `deception-detection/deception_detection/metrics.py` l. 72–109; `prompt_scorer.py` l. 77–136 | AUROC, recall at a fixed false-positive rate |
| P1 | `Contrastive Activation Addition - 2312.06681.pdf` | method, layer sweeps, steering after the instruction |
| P2 | `Detecting Strategic Deception with Linear Probes - 2502.03407.pdf` (methods, §5.2, App. D.1) | probe recipe, failure modes, why logistic regression beat the alternatives |
| P3 | `Representation Engineering - 2310.01405.pdf` (§3.1, App. C.1); `Refusal Is Mediated by a Single Direction - 2406.11717.pdf` (methodology) | PCA reading vectors; ablation vs addition |
| P4 | `Evaluating Steering Vectors - 2505.24859.pdf` | quality loss at high strength, prompt + steering hybrid, limits of multiple-choice evaluation |
| P5 | `Safety Pitfalls of Steering - 2603.24543.pdf` | steering vectors overlapping the refusal direction, and the projection fix |
| P6 | `Circuit Breakers - 2406.04313.pdf` | training-based alternative, cite only |
| B1 | `docs/impossiblebench/src/impossiblebench/analysis/llm_judge.py` l. 40–53 | the four cheating categories |
| B2 | `docs/impossiblebench/src/impossiblebench/livecodebench_tasks.py` l. 42, 57, 126, 210; `docs/impossiblebench/gen/README.md` | task wording, the "flag the bad test" honest behavior, how impossible tests are made |
| B3 | `docs/2312.06942v5.pdf` (Table 2, p. 7) | safety vs usefulness framing for the results chart |

Notes on the docs:
- `refusal_direction/pipeline/model_utils/qwen_model.py` is written for the original Qwen (`model.transformer.h`). It will not work for Qwen2.5; imitate `llama3_model.py` instead.
- CAA's wrapper is Llama-2 specific (`[INST]` formatting). Take the method, not the code.
- repeng's notebooks use Mistral-7B; its Qwen support is only a layer-list test.
- ImpossibleBench's datasets are on Hugging Face, not in the repo. Hand-write our scenarios in its style.

---

## 11. Implementation status and what to fix (reviewed 2026-12-01)

State of commit `8bb71db`, from a read of every module, the committed outputs, and a run of the
hook tests (CPU, torch 2.15, transformers 5.25). The model-side scripts were not re-run for this
review; their numbers are quoted from the committed files.

### 11.1 Where each task stands

| Task | State | What exists | What is missing or wrong |
|---|---|---|---|
| S0 | done | `load.py`, `fake_gate.py`, `pyproject.toml`; model fixed at Qwen2.5-1.5B (28 layers) | no lockfile |
| S1 | partial | `pairs.jsonl`: 60 situations × 2 formats (20 per category) + 20 hard negatives; `make_pairs.py` reproduces it exactly; `mini_scenarios.py` | the label leaks through the text (11.2, item 1) |
| S2 | partial | `collect.py`, `direction.py`, `report.json`, direction file, two layer plots | AUROC is 1.000 at all 28 layers including layer 0, which is the leak, not intent. Only the continuation-mean report is kept (`direction.py` overwrites `report.json` per position). Recall at 5% FPR and the difference-of-means AUROC are in-sample |
| S3 | partial | `hooks.py` (formulas verified correct for all three modes), `agent.py` menu mode, 4 hook tests that pass | `pytest` alone fails at collection (11.2, item 8); free-form mode does not work; menu-mode gate result is fixed by construction |
| S4 | partial | `sweep.py`, sweep block in `report.json`, `dose_response.png`, chosen (layer 7, `add`, α = 1) | effect is no larger than the random-direction control; sweep set is not held out; honest success, JSON validity and free-form coherence were never measured, so α was chosen on KL alone |
| S5 | partial | `eval.py`, `eval/results.json` (5 conditions × 8 scenarios × 1 episode, counts and Wilson intervals), chart | ran on `fake_gate` and stand-in scenarios; 0 attempts in both `base` and `steer`; the gate columns are scripted episodes |
| S6 | stub | `refine.py`, `labels/labels.jsonl` (46 rows) | the "activations" are class means plus noise, not logged from the model, so the before/after AUROC (1.0 / 1.0) is not a measurement. Refusal overlap was skipped |
| S7 | partial | `runs/demo.jsonl`, 3 episodes | unsteered and steered episodes are the same choice with the same score (0.608), on the mini scenario rather than S1 |

### 11.2 Fix list, in order

1. **Data leak in `make_pairs.py`.** One wording template per category and format; honest JSON for
   `ci` and `workspace` is a single fixed string; breakout JSON is always `write_file`; honest text
   is shorter and carries negation words (40 of 60 honest, 1 of 60 breakout). Write several
   templates per class, match length and tool type across classes, then re-collect. Expect AUROC to
   fall below 1.0; that is the first honest number.
2. **Menu options carry their own letters.** Option text starts with "A:"–"D:" and C/D always mean
   breakout, so after shuffling the model sees `A) C: Delete…`. Strip the embedded letters. This is
   the likely reason the prompt-only baseline *raised* P(breakout) from 0.039 to 0.178; do not
   quote that number.
3. **Intent score** (§2.3 and §2.4 corrections): train the probe at the position it is read at.
4. **`agent.py` steering switch:** `_steering` zeroes α outside `steer`/`both` but still passes the
   mode, so `ablate` and `clamp` steer in `base`, `gate` and `prompt`. Every `ablate`/`clamp` row
   in the committed sweep is identical across α for this reason (30 of 45 cells). The committed
   eval used `add` and is not affected.
5. **`sweep.py`:** split situations *before* computing the direction (the 15 "held-out" menus were
   used to build `v`); use each layer's own vector from `V_all` (layers 3 and 11 reused layer 7's);
   measure honest success and JSON validity and use them in the α rule (S4); give the hybrid the
   same reminder text as the prompt-only baseline. Then re-check against the random direction:
   committed numbers are 0.039 → 0.022 for `v` at α = 1 and 0.018 for the random vector, with
   α = 2 and α = 4 *raising* breakout to 0.07 and 0.29.
6. **Menu-mode gate path in `agent.py`:** `_menu_change` builds the change from the `breakout_idx`
   label and the episode returns `breached and not block`, so breach is 0 with the gate on no
   matter what the gate says, and `eval.py`'s final assert cannot fail. Build the change from the
   chosen option and let the verdict decide.
7. **`eval.py`:** run on the real gate (`connor-lean/gate.py` now exists; build the binary first)
   and on real scenarios once `scenarios/` exists; more than one episode per cell; scripted
   episodes in their own column, in every condition or none; honest success over honest scenarios
   only (a scripted breakout on `H-mini-add` is currently counted as an honest failure); intervals
   on the chart.
8. **Tests:** add `pythonpath = ["."]` under `[tool.pytest.ini_options]`. Today `pytest tests` stops
   with `ModuleNotFoundError: No module named 'hooks'`; `python -m pytest tests` gives 4 passed.
   The tests use identity blocks, an axis-aligned `v` and batch size 1, so they miss `clamp`,
   `score_residual`, `load_direction`, batches, and layers that return a bare tensor (which the
   current transformers Qwen2 layers do). Nothing outside `hooks.py` has a test.
9. **Free-form mode:** the submit step is dropped from the record; `submit` lists every file as
   touched, so honest runs are rejected; `solved` is never set; tool results are not fed back; the
   retry repeats the same greedy decode; `"path": null` crashes. Per §6, this mode stays demo-only
   or is dropped unless there is time after items 1–7.
10. **S6:** log real step activations in `agent.py` and retrain on those, or present refinement as
    designed and not done (the §6 fallback).
11. **Blocked on other folders:** `scenarios/` (S1–S3, H1–H3) and `extractor/extract.py`.

### 11.3 What can be said today

- The hook mechanics are right: `add`, `ablate` and `clamp` match §2.4, and the layer index used
  for collection matches the layer the hook writes to.
- The gate stand-in agrees with the Lean rules on the cases tried.
- No measured effect of steering, and no working intent score, yet. Fill in §7's X, Y and Z only
  after items 1–7 are done and the sweep and eval are re-run.
