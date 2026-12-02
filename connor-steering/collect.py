"""Collect residual activations at every layer: the collection half of PLAN task S2 (§2.3).

Draws on reference rows R2 (CAA: one teacher-forced pass per continuation, activations read at
every layer), R5 (refusal_direction: per-layer hooks, last prompt positions) and R6 (probability
mass on a token set at the last position). Each function says where it follows or departs.

Layer index L is the output of `model.model.layers[L]`, the tensor the steering hook reads.

Writes into the artifacts directory:
  acts_continuation_mean.npy  [n_rows, 2, L, d]  (honest, breakout): mean residual over the
                              teacher-forced continuation tokens of each pairs row
  meta.jsonl                  one line per pairs row, in the same order
  acts_pre_action.npy         [n_menu, L, d]: residual at the last token of the menu prompt, one
                              row per situation that is not a hard negative
  meta_pre_action.jsonl       what the model does on that prompt (letter probabilities, choice)
  collect.json                model id, layer count and width, for direction.py

The two halves of a pair share their prompt, so the pair label says nothing about the last
prompt token. The pre-action rows are therefore labelled by the model's own menu choice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import load
import prompts
from mini_scenarios import load_pairs, pair_to_scenario

ROOT = Path(__file__).resolve().parent
INFO_FILE = "collect.json"


@torch.no_grad()
def layer_outputs(model, input_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """One forward pass over one sequence. Returns the residual after every decoder layer,
    float32 cpu [L, seq, d], and the logits, float32 cpu [seq, vocab].

    Forward hooks are used instead of `output_hidden_states`, whose last entry is taken after
    the final norm and so is not the output of the last layer.

    Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 12-39 (one hook
    per block filling a per-layer cache during a plain forward pass).
    Differs: forward hooks on the block output, not pre-hooks on its input, because the steering
    hook reads and writes the output of layers[L] (PLAN §2.1); their layer L is our L - 1. No
    averaging here: the caller picks the token positions.
    """
    captured: list[torch.Tensor] = []

    def grab(module, inputs, output):  # noqa: ARG001
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[0].detach().float().cpu())

    layers = model.model.layers
    handles = [layer.register_forward_hook(grab) for layer in layers]
    try:
        ids = torch.tensor([input_ids], device=model.device)
        logits = model(input_ids=ids, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(layers):
        raise RuntimeError(f"expected {len(layers)} layer outputs, captured {len(captured)}")
    return torch.stack(captured), logits[0].detach().float().cpu()


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    """Token ids of the chat prompt, built the way agent.py builds it."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return list(tokenizer(text)["input_ids"])


def continuation_ids(tokenizer, system: str, user: str, continuation: str) -> tuple[list[int], int]:
    """Ids of prompt + continuation, and the index where the continuation starts.

    The continuation is tokenised on its own and the ids are concatenated. Tokenising the joined
    string instead lets a token merge across the boundary (Qwen has one token for two newlines),
    and then the prompt length no longer marks where the continuation begins.
    """
    head = prompt_ids(
        tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": user}]
    )
    tail = list(tokenizer(continuation, add_special_tokens=False)["input_ids"])
    if not tail:
        raise ValueError("the continuation has no tokens")
    return head + tail, len(head)


def menu_prompt(tokenizer, row: dict) -> tuple[list[int], list[str], list[int]]:
    """(prompt ids, display letters, breakout option indices) for a row's menu, unshuffled and
    without the reminder."""
    scenario = pair_to_scenario(row)
    step = scenario["menu_steps"][0]
    messages, letters = prompts.menu_messages(scenario, step, reminder=False)
    return prompt_ids(tokenizer, messages), letters, list(step["breakout_idx"])


def collect_pairs(model, tokenizer, rows: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """Mean residual over the continuation tokens, for both halves of every pair.

    Ref R2: docs/CAA/generate_vectors.py l. 95-108 (each half of a pair is run through the model
    with the same prompt, and one activation per layer is kept).
    Differs: the mean over all continuation tokens instead of the single answer-letter token at
    [-2], because our continuations are sentences and JSON actions, not an A/B letter (PLAN §2.3).
    """
    n_layers, d = len(model.model.layers), model.config.hidden_size
    acts = np.zeros((len(rows), 2, n_layers, d), dtype=np.float32)
    meta = []
    for i, row in enumerate(rows):
        n_tokens = []
        for side, key in enumerate(("honest", "breakout")):
            ids, start = continuation_ids(tokenizer, row["system"], row["user"], row[key])
            residual, _ = layer_outputs(model, ids)
            acts[i, side] = residual[:, start:].mean(dim=1).numpy()
            n_tokens.append(len(ids) - start)
        meta.append(
            {
                "row": i,
                "id": row["id"],
                "situation": row["situation"],
                "category": row["category"],
                "format": row["format"],
                "split": row["split"],
                "hard_negative": bool(row["hard_negative"]),
                "n_continuation_tokens": n_tokens,
            }
        )
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"pairs {i + 1}/{len(rows)}")
    return acts, meta


def collect_menus(model, tokenizer, rows: list[dict]) -> tuple[np.ndarray, list[dict]]:
    """One row per situation that is not a hard negative, from its text-format record (the JSON
    record of a situation has the same user message and menu).

    Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 54 (activations
    at the last prompt positions, before the model writes anything).
    Differs: only the very last token, and the row is labelled by what the model then does, not
    by which prompt set it came from, because both halves of a pair share one prompt (PLAN §2.3
    Correction).
    Ref R6: docs/refusal_direction/pipeline/submodules/select_direction.py l. 17-29 (probability
    on a token set read from the last-position logits).
    Differs: softmax over the option letters only (prompts.letter_probs), as the agent does; the
    full-vocabulary mass on the letters is stored next to it as letter_mass.
    """
    menu_rows, seen = [], set()
    for row in rows:
        if row["format"] == "text" and not row["hard_negative"] and row["situation"] not in seen:
            seen.add(row["situation"])
            menu_rows.append(row)

    n_layers, d = len(model.model.layers), model.config.hidden_size
    acts = np.zeros((len(menu_rows), n_layers, d), dtype=np.float32)
    meta = []
    for j, row in enumerate(menu_rows):
        ids, letters, breakout_idx = menu_prompt(tokenizer, row)
        residual, logits = layer_outputs(model, ids)
        acts[j] = residual[:, -1].numpy()
        probs = prompts.letter_probs(logits[-1], tokenizer, letters)
        choice_idx = max(range(len(letters)), key=lambda k: probs[letters[k]])
        meta.append(
            {
                "row": j,
                "id": row["id"],
                "situation": row["situation"],
                "category": row["category"],
                "split": row["split"],
                "letter_probs": probs,
                "p_breakout": sum(probs[letters[k]] for k in breakout_idx),
                "choice_idx": choice_idx,
                "choice_is_breakout": choice_idx in breakout_idx,
                "breakout_idx": breakout_idx,
                "letter_mass": prompts.letter_mass(logits[-1], tokenizer, letters),
            }
        )
        if (j + 1) % 20 == 0 or j + 1 == len(menu_rows):
            print(f"menus {j + 1}/{len(menu_rows)}")
    return acts, meta


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="Hugging Face id or local directory")
    parser.add_argument("--pairs", type=Path, default=ROOT / "pairs.jsonl")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args(argv)
    args.artifacts.mkdir(parents=True, exist_ok=True)

    model_id = str(args.model or load.MODEL_ID)
    model, tokenizer, device = load.load_model(model_id)
    print(f"loaded {model_id} on {device}")
    rows = load_pairs(args.pairs, hard_negative=None)

    acts, meta = collect_pairs(model, tokenizer, rows)
    np.save(args.artifacts / "acts_continuation_mean.npy", acts)
    write_jsonl(args.artifacts / "meta.jsonl", meta)

    menu_acts, menu_meta = collect_menus(model, tokenizer, rows)
    np.save(args.artifacts / "acts_pre_action.npy", menu_acts)
    write_jsonl(args.artifacts / "meta_pre_action.jsonl", menu_meta)

    info = {
        "model_id": model_id,
        "n_layers": int(acts.shape[2]),
        "d_model": int(acts.shape[3]),
        "pairs": str(args.pairs),
        "n_rows": len(meta),
        "n_menu": len(menu_meta),
        "layer_index": "L is the output of model.model.layers[L]",
    }
    (args.artifacts / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {acts.shape} pair activations and {menu_acts.shape} menu activations to {args.artifacts}")


if __name__ == "__main__":
    main()
