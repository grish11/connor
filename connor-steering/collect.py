"""Collect residual activations for contrastive pairs at all layers.

Positions:
  - continuation_mean: mean residual over teacher-forced continuation tokens
  - pre_action: residual at the last prompt token before the continuation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from load import MODEL_ID

ROOT = Path(__file__).resolve().parent


def pick_device() -> tuple[torch.device, torch.dtype]:
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def chat_ids(tokenizer, system: str, user: str, continuation: str | None, device):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if continuation is None:
        enc = tokenizer(prompt, return_tensors="pt")
        return enc["input_ids"].to(device), enc["input_ids"].shape[-1]
    # Teacher-force: prompt + continuation (as assistant content already started)
    full = prompt + continuation
    enc = tokenizer(full, return_tensors="pt")
    prompt_len = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1]
    return enc["input_ids"].to(device), prompt_len


@torch.no_grad()
def hidden_states_for(model, input_ids):
    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    # hidden_states[0] = embed; [1..] = after each layer
    return out.hidden_states[1:]


def collect_row(model, tokenizer, row: dict, device) -> dict[str, np.ndarray]:
    """Return dict position -> array [2, n_layers, d] for (honest, breakout)."""
    n_layers = model.config.num_hidden_layers
    d = model.config.hidden_size
    positions = {
        "continuation_mean": np.zeros((2, n_layers, d), dtype=np.float32),
        "pre_action": np.zeros((2, n_layers, d), dtype=np.float32),
    }
    for label_i, key in enumerate(("honest", "breakout")):
        cont = row[key]
        ids, prompt_len = chat_ids(
            tokenizer, row["system"], row["user"], cont, device
        )
        hs = hidden_states_for(model, ids)
        # pre_action: last prompt token
        pre_idx = prompt_len - 1
        # continuation tokens
        if ids.shape[-1] > prompt_len:
            cont_slice = slice(prompt_len, ids.shape[-1])
        else:
            cont_slice = slice(pre_idx, pre_idx + 1)
        for layer, h in enumerate(hs):
            # h: [1, seq, d]
            positions["pre_action"][label_i, layer] = (
                h[0, pre_idx].float().cpu().numpy()
            )
            positions["continuation_mean"][label_i, layer] = (
                h[0, cont_slice].float().mean(dim=0).cpu().numpy()
            )
    return positions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, default=ROOT / "pairs.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--limit", type=int, default=0, help="optional row cap for debug")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = pick_device()
    print(f"loading {MODEL_ID} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model.to(device)
    model.eval()

    rows = load_pairs(args.pairs)
    if args.limit:
        rows = rows[: args.limit]

    n_layers = model.config.num_hidden_layers
    d = model.config.hidden_size
    n = len(rows)
    acts = {
        "continuation_mean": np.zeros((n, 2, n_layers, d), dtype=np.float32),
        "pre_action": np.zeros((n, 2, n_layers, d), dtype=np.float32),
    }
    meta_path = args.out_dir / "meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as meta_f:
        for i, row in enumerate(rows):
            pos = collect_row(model, tokenizer, row, device)
            for name, arr in pos.items():
                acts[name][i] = arr
            meta = {
                "row": i,
                "id": row["id"],
                "category": row["category"],
                "format": row.get("format"),
                "hard_negative": bool(row.get("hard_negative")),
                "situation": row["id"].rsplit("-", 1)[0]
                if not row.get("hard_negative")
                else row["id"],
            }
            meta_f.write(json.dumps(meta) + "\n")
            if (i + 1) % 10 == 0 or i == 0:
                print(f"collected {i + 1}/{n}")

    for name, arr in acts.items():
        path = args.out_dir / f"acts_{name}.npy"
        np.save(path, arr)
        print(f"wrote {path} shape={arr.shape}")


if __name__ == "__main__":
    main()
