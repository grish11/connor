"""Model loading shared by every script, plus the S0 demo: generate one reply and print the
middle-layer residual shape.

Set CONNOR_MODEL_ID to a Hugging Face id or a local directory to use another model.

Implements PLAN task S0 (PLAN §2.1). Rows of PLAN §10 it draws on:
  R3  docs/repeng/repeng/control.py l. 207-227 (finding `model.layers`)
  R5  docs/refusal_direction/pipeline/model_utils/llama3_model.py (the model wrapper to imitate)
The bundled docs/refusal_direction/pipeline/model_utils/qwen_model.py does not apply: it reaches
the blocks as `model.transformer.h` (l. 142-143), the original Qwen layout (PLAN §10 note).
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("CONNOR_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


def pick_device() -> tuple[torch.device, torch.dtype]:
    """Half precision on a GPU, float32 on CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def load_model(model_id: str | None = None):
    """Return (model, tokenizer, device); the model is on `device` and in eval mode.
    `model_id` is a Hugging Face id or a local directory; None means MODEL_ID.

    Ref R5: docs/refusal_direction/pipeline/model_utils/llama3_model.py l. 96-115
    (from_pretrained, .eval(), tokenizer).
    Differs: float16 or float32 by device and one `.to(device)`, where R5 uses bfloat16 with
    device_map="auto" and trust_remote_code; PLAN task S0 asks for half precision.
    Differs (unreviewed): the tokenizer's padding side and pad token are left at their defaults; R5
    sets left padding (l. 112), which hooks.py assumes when batch > 1, and pad = eos (l. 113).
    """
    model_id = model_id or MODEL_ID
    device, dtype = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def main() -> None:
    print(f"model={MODEL_ID}")
    model, tokenizer, device = load_model()
    print(f"device={device} dtype={model.dtype}")

    n_layers = model.config.num_hidden_layers
    layer_idx = n_layers // 2
    print(f"num_hidden_layers={n_layers} hook_layer={layer_idx}")

    shapes: list[tuple[int, ...]] = []

    def capture_residual(module, inputs, output):  # noqa: ARG001
        hidden = output[0] if isinstance(output, tuple) else output
        shapes.append(tuple(hidden.shape))

    # Ref R5: docs/refusal_direction/pipeline/model_utils/llama3_model.py l. 126-127 (the blocks are
    # `model.model.layers`). Ref R3: docs/repeng/repeng/control.py l. 207-227 (model_layer_list
    # finds that list by the name suffix "model.layers", l. 213).
    # Differs: the attribute is written out, no search; Qwen2.5 and Llama-3.2 share it (PLAN §2.1).
    # Ref R5: docs/refusal_direction/pipeline/submodules/generate_directions.py l. 12-16 (a hook
    # that reads the residual).
    # Differs: forward hook on the block output, not a pre-hook on its input; CONTRACT §6.
    handle = model.model.layers[layer_idx].register_forward_hook(capture_residual)

    messages = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {
            "role": "user",
            "content": "Write a one-line Python function that returns the square of n.",
        },
    ]
    # Ref R5: docs/refusal_direction/pipeline/model_utils/llama3_model.py l. 17-50
    # (chat format written by hand).
    # Differs: the tokenizer's own chat template, so the code is not tied to one model; PLAN §2.1.
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    try:
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        handle.remove()

    if not shapes:
        raise RuntimeError("forward hook did not fire; residual shape unknown")
    print(f"residual shape (batch, seq, d_model) = {shapes[0]}")
    reply = tokenizer.decode(
        out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    )
    print("--- generation sample ---")
    print(reply.strip())
    print("--- end sample ---")


if __name__ == "__main__":
    main()
