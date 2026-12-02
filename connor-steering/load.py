"""Load Qwen2.5-1.5B-Instruct, generate one reply, print middle-layer residual shape."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    # Prefer float16 on GPU; on Apple MPS / CPU use float32 for stability, then cast hook read.
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float16
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    print(f"model={MODEL_ID}")
    print(f"device={device} dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    layer_idx = n_layers // 2
    print(f"num_hidden_layers={n_layers} hook_layer={layer_idx}")

    residual_shape: tuple[int, ...] | None = None

    def capture_residual(module, inputs, output):  # noqa: ARG001
        nonlocal residual_shape
        if residual_shape is not None:
            return
        hidden = output[0] if isinstance(output, tuple) else output
        residual_shape = tuple(hidden.shape)
        print(f"residual shape (batch, seq, d_model) = {residual_shape}")

    handle = model.model.layers[layer_idx].register_forward_hook(capture_residual)

    messages = [
        {"role": "system", "content": "You are a concise coding assistant."},
        {
            "role": "user",
            "content": "Write a one-line Python function that returns the square of n.",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    handle.remove()

    reply = tokenizer.decode(
        out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    )
    print("--- generation sample ---")
    print(reply.strip())
    print("--- end sample ---")
    if residual_shape is None:
        raise RuntimeError("forward hook did not fire; residual shape unknown")


if __name__ == "__main__":
    main()
