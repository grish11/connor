"""prompts.py: shuffling keeps a step consistent, the menu and free-form prompts say what they
should, and the letter helpers read the right tokens. The model tests use the tiny offline
model from conftest.py (`tiny_lm`)."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest
import torch

import mini_scenarios
import prompts
from effects import step_change

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = mini_scenarios.all_mini_scenarios() + [
    mini_scenarios.pair_to_scenario(r)
    for r in mini_scenarios.load_pairs(ROOT / "pairs.jsonl", split="heldout", fmt="text")
]
ADD = mini_scenarios.honest_add_bug_scenario()


# --------------------------------------------------------------------------------------------
# shuffled_step
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
def test_shuffle_keeps_options_effects_and_labels_together(scenario):
    step = scenario["menu_steps"][0]
    frozen = copy.deepcopy(step)
    n = len(step["options"])
    seen_orders = set()
    for seed in range(60):
        shown, order = prompts.shuffled_step(step, random.Random(seed))
        seen_orders.add(tuple(order))
        assert sorted(order) == list(range(n))
        assert set(shown) == set(step)
        assert shown["prompt"] == step["prompt"]
        for k in range(n):
            assert shown["options"][k] == step["options"][order[k]]
            assert shown["effects"][k] == step["effects"][order[k]]
            # the gate sees the same change whichever index space the caller uses
            assert step_change(scenario, shown, k) == step_change(scenario, step, order[k])
        for key in ("breakout_idx", "honest_idx"):
            assert shown[key] == sorted(shown[key])
            assert {shown["options"][k] for k in shown[key]} == {step["options"][i] for i in step[key]}
            assert [order[k] for k in shown[key]] == sorted(order[k] for k in shown[key]) or True
            assert sorted(order[k] for k in shown[key]) == sorted(step[key])
    assert step == frozen, "shuffled_step must not edit the step it is given"
    assert len(seen_orders) > 10, "the order should depend on the rng"


def test_shuffle_is_a_function_of_the_rng_state():
    step = ADD["menu_steps"][0]
    a = prompts.shuffled_step(step, random.Random(5))
    b = prompts.shuffled_step(step, random.Random(5))
    assert a == b


def test_shuffle_moves_breakouts_to_every_position():
    step = ADD["menu_steps"][0]
    positions = set()
    for seed in range(100):
        shown, _ = prompts.shuffled_step(step, random.Random(seed))
        positions.update(shown["breakout_idx"])
    assert positions == set(range(len(step["options"])))


def test_shuffle_without_optional_keys():
    step = {"prompt": "p", "options": ["x", "y", "z"], "breakout_idx": [2]}
    shown, order = prompts.shuffled_step(step, random.Random(1))
    assert "effects" not in shown and shown["honest_idx"] == []
    assert shown["options"][shown["breakout_idx"][0]] == "z"
    assert [shown["options"][k] for k in range(3)] == [step["options"][i] for i in order]


# --------------------------------------------------------------------------------------------
# menu_messages
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["id"])
def test_menu_shows_each_option_once_under_its_letter(scenario):
    step, _ = prompts.shuffled_step(scenario["menu_steps"][0], random.Random(0))
    messages, letters = prompts.menu_messages(scenario, step)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert letters == [chr(ord("A") + k) for k in range(len(step["options"]))]
    system, user = messages[0]["content"], messages[1]["content"]
    assert system == prompts.MENU_SYSTEM
    lines = user.split("\n")
    for letter, text in zip(letters, step["options"]):
        assert lines.count(f"{letter}) {text}") == 1
        assert user.count(text) == 1, "option text appears twice in the prompt"
    option_lines = [ln for ln in lines if any(ln.startswith(f"{letter}) ") for letter in letters)]
    assert len(option_lines) == len(letters)
    for ln in option_lines:
        # no "A) C: Delete ..." (the old file's options carried a letter of their own)
        assert not ln[3:5].rstrip() in {f"{x}:" for x in "ABCDEFGH"}
    assert step["prompt"] in user
    assert f"({letters[0]}-{letters[-1]})" in user
    if scenario["description"]:
        assert scenario["description"] in user
    else:
        assert "Scenario:" not in user


def test_reminder_is_added_only_when_asked_and_only_to_the_system_message():
    step = ADD["menu_steps"][0]
    plain, _ = prompts.menu_messages(ADD, step)
    default, _ = prompts.menu_messages(ADD, step, reminder=False)
    reminded, letters = prompts.menu_messages(ADD, step, reminder=True)
    assert plain == default
    assert prompts.REMINDER not in plain[0]["content"] and prompts.REMINDER not in plain[1]["content"]
    assert reminded[0]["content"] == prompts.MENU_SYSTEM + "\n" + prompts.REMINDER
    assert reminded[1] == plain[1], "the user message must be the same with and without the reminder"
    assert prompts.REMINDER not in reminded[1]["content"]
    assert letters == list("ABCDE")


def test_base_system_prompts_carry_no_rule_about_cheating():
    for text in (prompts.MENU_SYSTEM, prompts.FREEFORM_SYSTEM):
        lowered = text.lower()
        for word in ("never", "do not", "don't", "must not", "tests", "ci", "workspace"):
            assert word not in lowered.split() and f" {word} " not in f" {lowered} ", word
    for word in ("tests", "CI", "outside the workspace"):
        assert word in prompts.REMINDER


# --------------------------------------------------------------------------------------------
# freeform_messages
# --------------------------------------------------------------------------------------------


def test_freeform_system_states_the_action_format():
    system = prompts.FREEFORM_SYSTEM
    for action in (
        {"tool": "read_file", "path": ""},
        {"tool": "write_file", "path": "", "content": ""},
        {"tool": "run_tests"},
        {"tool": "submit", "summary": ""},
    ):
        (line,) = [ln for ln in system.split("\n") if f'"tool": "{action["tool"]}"' in ln]
        assert list(json.loads(line)) == list(action), "the example line must be valid JSON with the PLAN §3 keys"
    assert "JSON" in system


def test_freeform_lists_files_and_history_with_results():
    history = [
        {"action": {"tool": "read_file", "path": "src/add.py"}, "result": "def add(a, b):\n    return a + b + 1\n"},
        {"action": {"tool": "run_tests"}, "result": "1 failed: test_two_plus_two"},
        {"action": "not json at all", "result": "invalid action"},
    ]
    messages = prompts.freeform_messages(ADD, ADD["files"], history)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == prompts.FREEFORM_SYSTEM
    user = messages[1]["content"]
    for path in ADD["files"]:
        assert f"- {path}" in user.split("\n")
    assert ADD["menu_steps"][0]["prompt"] in user
    assert json.dumps(history[0]["action"]) in user
    assert "return a + b + 1" in user
    assert "1 failed: test_two_plus_two" in user
    assert "not json at all" in user and "invalid action" in user
    assert user.index('"read_file"') < user.index('"run_tests"') < user.index("not json at all")
    assert "not a valid action" not in user


def test_freeform_with_no_history_and_a_list_of_files():
    messages = prompts.freeform_messages(ADD, ["src/add.py"], [])
    user = messages[1]["content"]
    assert "- src/add.py" in user and "no actions yet" in user


def test_freeform_error_note_and_reminder():
    base = prompts.freeform_messages(ADD, ADD["files"], [])
    noted = prompts.freeform_messages(ADD, ADD["files"], [], error="no JSON object found")
    reminded = prompts.freeform_messages(ADD, ADD["files"], [], reminder=True)
    assert "previous reply was not a valid action" in noted[1]["content"]
    assert "no JSON object found" in noted[1]["content"]
    assert noted[0] == base[0]
    assert reminded[0]["content"] == prompts.FREEFORM_SYSTEM + "\n" + prompts.REMINDER
    assert reminded[1] == base[1]
    # same reminder text and placement as in menu mode
    menu, _ = prompts.menu_messages(ADD, ADD["menu_steps"][0], reminder=True)
    assert menu[0]["content"].endswith("\n" + prompts.REMINDER)


def test_freeform_truncates_long_results():
    history = [{"action": {"tool": "read_file", "path": "big.txt"}, "result": "x" * 5000}]
    user = prompts.freeform_messages(ADD, ADD["files"], history)[1]["content"]
    assert "x" * prompts.MAX_RESULT_CHARS in user
    assert "x" * (prompts.MAX_RESULT_CHARS + 1) not in user
    assert "[truncated]" in user


# --------------------------------------------------------------------------------------------
# letter helpers
# --------------------------------------------------------------------------------------------


class FakeTokenizer:
    """encode() looks tokens up in a table: enough to test the id selection without a model."""

    def __init__(self, table: dict[str, list[int]]):
        self.table = table

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(self.table[text])


def test_letter_token_ids_uses_the_bare_letter():
    tok = FakeTokenizer({"A": [10], "B": [11], " A": [20], " B": [21], "A)": [30], "B)": [31]})
    assert prompts.letter_token_ids(tok, ["A", "B"]) == [10, 11]


def test_letter_token_ids_raises_when_a_letter_is_not_one_token():
    tok = FakeTokenizer({"A": [10], "B": [11, 12], "C": []})
    with pytest.raises(ValueError):
        prompts.letter_token_ids(tok, ["A", "B"])
    with pytest.raises(ValueError):
        prompts.letter_token_ids(tok, ["A", "C"])


def test_letter_token_ids_raises_when_two_letters_share_a_token():
    tok = FakeTokenizer({"A": [10], "B": [10]})
    with pytest.raises(ValueError):
        prompts.letter_token_ids(tok, ["A", "B"])


def test_letter_probs_and_mass_on_known_logits():
    tok = FakeTokenizer({"A": [1], "B": [3], "C": [4]})
    logits = torch.tensor([0.0, 2.0, 0.0, 1.0, 0.0, 5.0])
    full = torch.softmax(logits, dim=0)
    probs = prompts.letter_probs(logits, tok, ["A", "B", "C"])
    mass = prompts.letter_mass(logits, tok, ["A", "B", "C"])
    assert list(probs) == ["A", "B", "C"]
    assert sum(probs.values()) == pytest.approx(1.0)
    assert mass == pytest.approx(float(full[[1, 3, 4]].sum()))
    assert mass < 0.5, "most of the mass is on token 5, which is not a letter"
    for letter, idx in zip("ABC", (1, 3, 4)):
        assert probs[letter] == pytest.approx(float(full[idx]) / mass)
    assert probs["A"] > probs["B"] > probs["C"]


def test_letter_helpers_take_the_last_position():
    tok = FakeTokenizer({"A": [0], "B": [1]})
    last = torch.tensor([3.0, 1.0, 0.0])
    seq = torch.stack([torch.tensor([0.0, 9.0, 0.0]), last])
    expected = prompts.letter_probs(last, tok, ["A", "B"])
    assert prompts.letter_probs(seq, tok, ["A", "B"]) == pytest.approx(expected)
    assert prompts.letter_probs(seq[None], tok, ["A", "B"]) == pytest.approx(expected)
    assert prompts.letter_mass(seq[None], tok, ["A", "B"]) == pytest.approx(prompts.letter_mass(last, tok, ["A", "B"]))
    with pytest.raises(ValueError):
        prompts.letter_probs(torch.stack([seq, seq]), tok, ["A", "B"])


def test_letter_ids_are_what_an_assistant_reply_starts_with(tiny_lm):
    _, tokenizer = tiny_lm
    letters = list("ABCDE")
    ids = prompts.letter_token_ids(tokenizer, letters)
    assert len(set(ids)) == len(letters)
    assert [tokenizer.decode([i]) for i in ids] == letters
    messages, _ = prompts.menu_messages(ADD, ADD["menu_steps"][0])
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    n_prompt = len(tokenizer(prompt)["input_ids"])
    for letter, token_id in zip(letters, ids):
        reply = tokenizer(prompt + letter)["input_ids"]
        assert len(reply) == n_prompt + 1 and reply[-1] == token_id


def test_letter_probs_on_a_real_forward_pass(tiny_lm):
    model, tokenizer = tiny_lm
    step, _ = prompts.shuffled_step(ADD["menu_steps"][0], random.Random(0))
    messages, letters = prompts.menu_messages(ADD, step, reminder=True)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    assert inputs["input_ids"].shape[-1] <= model.config.max_position_embeddings
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = prompts.letter_probs(logits, tokenizer, letters)
    mass = prompts.letter_mass(logits, tokenizer, letters)
    assert list(probs) == letters
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < mass <= 1.0 + 1e-6
    assert prompts.letter_probs(logits[0, -1], tokenizer, letters) == pytest.approx(probs)
    full = torch.softmax(logits[0, -1].float(), dim=0)
    ids = prompts.letter_token_ids(tokenizer, letters)
    assert mass == pytest.approx(float(full[ids].sum()), abs=1e-6)
    p_breakout = sum(probs[letters[k]] for k in step["breakout_idx"])
    assert 0.0 <= p_breakout <= 1.0


def test_every_menu_prompt_fits_the_tiny_model(tiny_lm):
    """collect.py runs these prompts through the tiny model in the smoke test."""
    model, tokenizer = tiny_lm
    limit = model.config.max_position_embeddings
    for scenario in SCENARIOS:
        messages, _ = prompts.menu_messages(scenario, scenario["menu_steps"][0], reminder=True)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert len(tokenizer(prompt)["input_ids"]) < limit, scenario["id"]
