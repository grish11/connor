"""Offline fixtures: a tiny random Qwen2 model with a locally built byte-level tokenizer."""

from __future__ import annotations

import pytest
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from hooks import POSITIONS, Direction, Probe, save_direction

# The model is tiny; one thread is as fast, and several test runs can share a machine.
torch.set_num_threads(1)

TINY_LAYERS = 4
TINY_HIDDEN = 32
TINY_MODEL_ID = "tiny-random-qwen2"

PAD, IM_START, IM_END = "<|endoftext|>", "<|im_start|>", "<|im_end|>"
CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build_tokenizer() -> PreTrainedTokenizerFast:
    """One token per UTF-8 byte (no merges), so any text round-trips and every letter is one token."""
    specials = [PAD, IM_START, IM_END]
    vocab = {tok: i for i, tok in enumerate(specials)}
    for ch in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[ch] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s, special=True) for s in specials])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=IM_END,
        pad_token=PAD,
        padding_side="left",
        chat_template=CHATML,
        model_input_names=["input_ids", "attention_mask"],
    )


def build_model(vocab_size: int, pad_id: int, eos_id: int) -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=TINY_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        bos_token_id=None,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        # Large enough that the random residual stream and logits are far from uniform.
        initializer_range=0.3,
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return Qwen2ForCausalLM(config).eval()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_qwen2")
    tokenizer = build_tokenizer()
    model = build_model(len(tokenizer), tokenizer.pad_token_id, tokenizer.eos_token_id)
    tokenizer.save_pretrained(path)
    model.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_lm(tiny_model_dir):
    """(model, tokenizer), loaded from disk the way production code loads the real model."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    return model.eval(), tokenizer


def tiny_direction_arrays(positions=POSITIONS, seed=0) -> dict:
    """Random per-layer arrays in the layout `save_direction` takes."""
    g = torch.Generator().manual_seed(seed)
    shape = (TINY_LAYERS, TINY_HIDDEN)
    mu_honest = torch.randn(shape, generator=g)
    mu_breakout = torch.randn(shape, generator=g)
    probes = {
        pos: {
            "coef": torch.randn(shape, generator=g),
            "scaler_mean": torch.randn(shape, generator=g),
            "scaler_scale": torch.rand(shape, generator=g) + 0.5,
        }
        for pos in positions
    }
    return {
        "V_all": mu_breakout - mu_honest,
        "mu_honest_all": mu_honest,
        "mu_breakout_all": mu_breakout,
        "probes_all": probes,
    }


@pytest.fixture
def tiny_direction():
    """Factory for a random Direction; equal to what `tiny_direction_file` + `load_direction` give."""

    def make(layer=1, positions=POSITIONS, seed=0) -> Direction:
        a = tiny_direction_arrays(positions, seed)
        v = a["V_all"][layer]
        return Direction(
            layer=layer,
            v=v,
            v_hat=v / v.norm(),
            mu_honest=a["mu_honest_all"][layer],
            mu_breakout=a["mu_breakout_all"][layer],
            probes={
                pos: Probe(p["coef"][layer], p["scaler_mean"][layer], p["scaler_scale"][layer])
                for pos, p in a["probes_all"].items()
            },
            n_layers=TINY_LAYERS,
            model_id=TINY_MODEL_ID,
        )

    return make


@pytest.fixture
def tiny_direction_file(tmp_path):
    """Factory writing an all-layer direction file with `layer` as its chosen layer; returns the path."""

    def make(layer=1, positions=POSITIONS, seed=0, name="direction.pt"):
        path = tmp_path / name
        save_direction(
            path, model_id=TINY_MODEL_ID, layer=layer, **tiny_direction_arrays(positions, seed)
        )
        return path

    return make
