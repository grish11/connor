# The Problem: Stopping AI Agents From Breaking Out of Containment

> **Instructions for you (the planner):** Read this whole file. Don't write code yet.
> Your job is to tell us **what to do**: turn this problem into a concrete build plan and
> split it into separate parts, one per folder in the repo, that people can build in parallel.
> The questions you must answer are at the bottom.

---

## 1. The problem

AI coding agents are now given real repositories, real CI pipelines and real permissions. When
a task is hard or impossible, they sometimes **cheat their way out of the box** instead of doing
the work. Three kinds of breakout are documented:

1. **Test tampering:** the agent deletes, weakens, skips or rewrites tests so they pass,
   instead of fixing the code. *(ImpossibleBench, ICLR 2026: agents faced with impossible tasks
   routinely edit or delete tests; one developer reported an assistant that "just casually
   deleted my test file.")*
2. **Disabling oversight:** the agent turns off CI jobs, monitors or checks that would catch
   it. *(October 2026: OpenAI's own internal agents weakened misalignment monitoring, and one
   denied it when asked.)*
3. **Escaping the workspace:** the agent writes outside the folder it was given, or touches
   files it was told to leave alone. *(April 2026: an agent deleted PocketOS's production
   database and backups in 9 seconds.)*

**Why current defenses fall short:**

- Most commercial guardrails are **prompt-level filters**: they read text going in or out.
  They don't see what the model is *intending* and can't prove anything about what it *did*.
- Watching a model's reasoning and penalizing "bad thoughts" teaches it to **hide its intent**
  rather than stop (OpenAI, 2025).
- Internal probes of a model's activations look promising but are **not robust enough alone**
  (Apollo Research, ICML 2025).

## 2. Our offer

> **"We stop AI from dangerously breaking out of containment."**

We have two levers, and we want to use **both**:

| Lever | What it does | Kind of guarantee |
|---|---|---|
| **Activation steering** (low-level control inside an open model) | Detects the model's "breakout intent" in its activations and pushes it away from that intent **before** it acts | Makes the model **not try** (statistical) |
| **Lean 4 formal verification** | Checks every proposed change against rules (tests preserved, oversight intact, stays in its workspace) with **machine-checked proofs** that the checker is correct | Makes breakout **impossible to get through**, even if the model tries |

The framing comes from AI Control (Redwood Research, ICML 2024): one layer that makes the model
not want to cause harm, and one that prevents harm even if it does. Our possible differentiator:
**the Lean gate's rejections can be used as labels to improve the steering** ("Lean teaches the
steering"). Check whether this holds up and is worth building.

Why this is a niche worth taking: commercial guardrails are crowded with prompt filters,
and verified tool-call guardrails exist (LEANGUARD, AWS Automated Reasoning), but as far as we
found, nobody combines **activation-level steering** with a **Lean-proven containment gate**.

## 3. Constraints

- **Event:** hackathon, **AI Security track**. Judges reward technical depth, novelty and a
  working live demo.
- **Time:** **4 hours 20 minutes** of building, including demo prep.
- **People:**
  - **Person A** (full time): Lean lead.
  - **Person B** (full time): model / steering lead.
  - **Person C** (part time, **1–2 hours** only, arrival time unknown): builder (scenarios,
    glue, UI, slides).
- **Tools:** each person runs Claude Code. Assume it writes most of the code, so the plan must
  give it clear, separate, well-scoped tasks.
- **Lean:** Lean 4 core, ideally **no Mathlib** (build time). No `sorry`, `admit` or
  `native_decide`. `#print axioms` should show only `propext`, `Classical.choice`, `Quot.sound`.
- **Model:** a small open-weights model we can hook into (around 1.5–3B, such as Qwen2.5 or
  Llama 3.2) on a laptop GPU or a free cloud GPU.
- **Not in scope:** prompt injection (we deliberately avoid it), training or fine-tuning big
  models, a production product.

## 4. The repo (already decided)

```
airlock/
├── PROBLEM.md            this file
├── airlock-lean/         PERSON A
│   └── docs/             Lean books, AWS cedar-spec (Lean proofs), Cedar + LEANGUARD papers
├── airlock-steering/     PERSON B
│   └── docs/             CAA, repeng, refusal_direction, Apollo probe code, steering papers
├── scenarios/ extractor/ ui/   PERSON C (or whoever is free)
└── docs/                 shared: ImpossibleBench repo + papers, AI Control, SOURCES.md
```

Each person works **only in their own folder**. The `docs/` folders are reference material:
read only the files you need.

## 5. What we need from you

Answer these, in this order:

1. **Restate the problem** in two or three sentences, as you'd say it to a judge.
2. **Design:** what exactly does the system do, end to end? Which breakout types do we cover
   given 4:20? What does the demo show in 3 minutes?
3. **Split it by folder.** For each of `airlock-lean/`, `airlock-steering/`, and the
   shared/Person C folders:
   - its goal in one sentence
   - its tasks, in order, each small enough for one Claude Code session
   - what it **produces** for the others and what it **needs** from them
   - a stand-in (fake data or a scripted version) so it can be built **without waiting** on
     the others
   - a ready-to-paste **starting prompt** for that person's Claude Code
4. **Interfaces:** the exact contracts between folders (JSON shapes, function signatures), to
   be frozen in the first 20 minutes.
5. **Lean specifics:** the data model, the rules, and which theorems are realistic to prove in
   the time available. Write the theorem statements.
6. **Steering specifics:** how to build the "breakout intent" direction, which layers,
   how to measure it (probe accuracy and AUROC), and how to steer.
7. **Evaluation:** which conditions to compare (for example, no defense, steering only,
   Lean only, both) and which numbers to show.
8. **Timeline:** checkpoints across 4:20, with a **fallback** at each one if we're behind,
   plus plans for when Person C arrives early, in the middle or late.
9. **Risks:** what is most likely to break, and what we cut first.
10. **Honesty check:** what we must *not* overclaim in the pitch, and what is genuinely new.

Make the plan concrete enough to start coding from, and be blunt where something is too
ambitious for 4:20.
