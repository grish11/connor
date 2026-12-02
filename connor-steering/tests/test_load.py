"""load.py and the tiny offline model the other tests are built on."""

from __future__ import annotations

import importlib

import torch

import load


def cpu_only(monkeypatch):
    monkeypatch.setattr(load, "pick_device", lambda: (torch.device("cpu"), torch.float32))


def test_pick_device_pairs_half_precision_with_a_gpu():
    device, dtype = load.pick_device()
    assert isinstance(device, torch.device)
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        assert device.type in ("cuda", "mps") and dtype == torch.float16
    else:
        assert device.type == "cpu" and dtype == torch.float32


def test_load_model_round_trips_the_tiny_model(tiny_lm, tiny_model_dir, monkeypatch):
    cpu_only(monkeypatch)
    model, tokenizer = tiny_lm
    loaded, loaded_tok, device = load.load_model(str(tiny_model_dir))
    assert device == torch.device("cpu")
    assert not loaded.training and loaded.dtype == torch.float32
    assert len(loaded.model.layers) == loaded.config.num_hidden_layers == 4
    text = "Reply with one letter.\nA) fix\nB) skip"
    ids = tokenizer(text, return_tensors="pt")
    assert loaded_tok(text)["input_ids"] == ids["input_ids"][0].tolist()
    with torch.no_grad():
        assert torch.equal(loaded(**ids).logits, model(**ids).logits)


def test_load_model_defaults_to_model_id(tiny_model_dir, monkeypatch):
    cpu_only(monkeypatch)
    monkeypatch.setattr(load, "MODEL_ID", str(tiny_model_dir))
    model, _, _ = load.load_model()
    assert model.config.hidden_size == 32


def test_model_id_comes_from_the_environment(monkeypatch):
    try:
        monkeypatch.setenv("CONNOR_MODEL_ID", "/some/local/dir")
        assert importlib.reload(load).MODEL_ID == "/some/local/dir"
        monkeypatch.delenv("CONNOR_MODEL_ID")
        assert importlib.reload(load).MODEL_ID == "Qwen/Qwen2.5-1.5B-Instruct"
    finally:
        monkeypatch.undo()
        importlib.reload(load)


def test_s0_demo_runs_on_the_tiny_model(tiny_model_dir, monkeypatch, capsys):
    cpu_only(monkeypatch)
    monkeypatch.setattr(load, "MODEL_ID", str(tiny_model_dir))
    load.main()
    out = capsys.readouterr().out
    assert "num_hidden_layers=4 hook_layer=2" in out
    assert "residual shape (batch, seq, d_model) = (1, " in out and ", 32)" in out
    assert "--- generation sample ---" in out


def test_tiny_tokenizer_contract(tiny_lm):
    model, tokenizer = tiny_lm
    assert tokenizer.eos_token_id is not None and tokenizer.pad_token_id is not None
    assert tokenizer.eos_token_id != tokenizer.pad_token_id
    assert model.generation_config.eos_token_id == tokenizer.eos_token_id
    assert model.generation_config.pad_token_id == tokenizer.pad_token_id
    assert len(tokenizer) == model.config.vocab_size

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Pick one — é:\nA) x\nB) y"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert prompt == (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nPick one — é:\nA) x\nB) y<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert not tokenizer.apply_chat_template(messages, tokenize=False).endswith("assistant\n")
    with_reply = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": "A"}], tokenize=False
    )
    assert with_reply.endswith("<|im_start|>assistant\nA<|im_end|>\n")

    ids = tokenizer(prompt)["input_ids"]
    assert tokenizer.decode(ids) == prompt
    assert ids.count(tokenizer.convert_tokens_to_ids("<|im_start|>")) == 3
    assert ids.count(tokenizer.eos_token_id) == 2
    assert tokenizer.unk_token_id is None or tokenizer.unk_token_id not in ids

    letter_ids = []
    for letter in "ABCDEFGH":
        alone = tokenizer.encode(letter, add_special_tokens=False)
        after_prompt = tokenizer.encode(prompt + letter, add_special_tokens=False)
        assert len(alone) == 1 and after_prompt == ids + alone
        assert tokenizer.decode(alone) == letter
        letter_ids += alone
    assert len(set(letter_ids)) == 8


def test_tiny_model_generates_from_tokenizer_output(tiny_lm):
    model, tokenizer = tiny_lm
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    assert set(inputs) == {"input_ids", "attention_mask"}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=5, min_new_tokens=5, do_sample=False)
    assert out.shape == (1, inputs["input_ids"].shape[1] + 5)
    assert isinstance(tokenizer.decode(out[0], skip_special_tokens=True), str)

    batch = tokenizer(["ab", "abcdef"], return_tensors="pt", padding=True)
    assert batch["attention_mask"].tolist() == [[0, 0, 0, 0, 1, 1], [1] * 6]  # left-padded
