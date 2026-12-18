import json

import pytest

from morphex.agent import HANDOFF, LOW_CONFIDENCE, REFUSAL, MockBackend, run_turn
from morphex.tools import (TOOLS, canonical_output, parse_model_output, serialize,
                           validate_output)
from scripts.eval_toolcall import paired_bootstrap, score, summarize
from scripts.make_toolcall_data import DEFAULT_NOISE, TEMPLATES, assign_splits, generate

CALL = {"action": "tool_call", "tool": "start_return",
        "args": {"order_id": "ord123456", "reason": "damaged"}}


def test_validate_accepts_good_outputs_and_rejects_bad_ones():
    assert validate_output(CALL) == []
    assert validate_output({"action": "refuse"}) == []
    assert validate_output({"action": "clarify", "tool": "start_return", "missing": ["reason"]}) == []
    assert validate_output({"action": "tool_call", "tool": "nope", "args": {}})
    assert validate_output({**CALL, "args": {"order_id": "ord123456"}})  # missing reason
    assert validate_output({**CALL, "args": {"order_id": "bad", "reason": "damaged"}})
    assert validate_output({**CALL, "args": {"order_id": "ord123456", "reason": "meh"}})
    assert validate_output({"action": "clarify", "tool": "track_order", "missing": ["reason"]})
    assert validate_output({"action": "refuse", "tool": "track_order"})
    assert validate_output("text")


def test_parse_model_output_finds_json_inside_prose():
    text = 'Sure! {"action":"refuse"} hope that helps'
    assert parse_model_output(text) == {"action": "refuse"}
    assert parse_model_output("no json {oops") is None


def test_serialize_is_stable_and_lowercase():
    first = serialize({"action": "tool_call", "tool": "apply_coupon", "args": {"code": " SAVE10 "}})
    assert first == '{"action":"tool_call","tool":"apply_coupon","args":{"code":"save10"}}'
    assert canonical_output(CALL) == canonical_output(json.loads(serialize(CALL)))


def test_every_template_target_is_valid_and_splits_cover_every_tool():
    assignment = assign_splits(1)
    assert set(assignment) == {text for text, _, _ in TEMPLATES}
    test_tools = {tool for text, tool, _ in TEMPLATES if assignment[text] == "test"}
    assert test_tools >= set(TOOLS) | {None}
    rows = generate(1, {"train": 3, "validation": 2, "test": 2}, DEFAULT_NOISE)
    for split in rows.values():
        for row in split:
            assert validate_output(json.loads(row["target"])) == []


def test_generation_is_deterministic_and_splits_never_share_templates_or_prompts():
    sizes = {"train": 4, "validation": 2, "test": 2}
    first = generate(7, sizes, DEFAULT_NOISE)
    assert first == generate(7, sizes, DEFAULT_NOISE)
    templates = {split: {row["template_id"] for row in rows} for split, rows in first.items()}
    assert not templates["train"] & templates["test"]
    assert not templates["train"] & templates["validation"]
    clean = {split: {row["prompt"] for row in rows if row["noise"] == "clean"}
             for split, rows in first.items() if split != "train"}
    assert not clean["test"] & clean["validation"]


def test_noise_never_touches_ids_codes_or_pincodes():
    rows = generate(3, {"train": 6, "validation": 2, "test": 4}, DEFAULT_NOISE)
    for row in rows["test"]:
        args = json.loads(row["target"]).get("args", {})
        for key in ("order_id", "pincode", "code"):
            if key in args:
                assert args[key] in row["prompt"].casefold()


def test_scorer_counts_exact_matches_invalid_json_and_false_calls():
    gold = [
        {"id": "a", "noise": "clean", "target": serialize(CALL)},
        {"id": "b", "noise": "clean", "target": serialize({"action": "refuse"})},
        {"id": "c", "noise": "heavy", "target": serialize(
            {"action": "clarify", "tool": "start_return", "missing": ["reason"]})},
    ]
    predictions = [
        {"id": "a", "output": serialize(CALL)},
        {"id": "b", "output": serialize(CALL)},  # calls a tool when it should refuse
        {"id": "c", "output": "not json"},
    ]
    scored = score(gold, predictions)
    summary = summarize(gold, scored)
    assert summary["overall"]["exact"] == pytest.approx(1 / 3)
    assert summary["overall"]["json_valid"] == pytest.approx(2 / 3)
    assert summary["overall"]["false_call_rate"] == 1.0
    assert set(summary["by_noise"]) == {"clean", "heavy"}
    with pytest.raises(ValueError):
        score(gold, predictions[:2])


def test_paired_bootstrap_is_deterministic():
    first, second = [1, 1, 0, 1, 1, 0, 1, 1], [0, 1, 0, 0, 1, 0, 1, 0]
    assert paired_bootstrap(first, second, 500) == paired_bootstrap(first, second, 500)
    assert paired_bootstrap(first, second, 500)[0] == pytest.approx(0.375)


def run(message, output, confidence=0.9, outputs=None):
    queue = list(outputs or [output])
    return run_turn(message, lambda _: ("intent", confidence),
                    lambda _: queue.pop(0), MockBackend())


def test_agent_executes_valid_calls_and_is_case_insensitive():
    result = run("x", serialize({"action": "tool_call", "tool": "track_order",
                                 "args": {"order_id": "ORD123456"}}))
    assert result["action"] == "tool_call" and "ORD123456" in result["reply"]


def test_agent_clarifies_refuses_and_gates_on_confidence():
    clarify = run("x", serialize({"action": "clarify", "tool": "track_order", "missing": ["order_id"]}))
    assert clarify["action"] == "clarify" and "order ID" in clarify["reply"]
    assert run("x", '{"action":"refuse"}')["reply"] == REFUSAL
    low = run("x", "never used", confidence=0.2)
    assert low["reply"] == LOW_CONFIDENCE and low["trace"]["attempts"] == []


def test_agent_retries_once_then_hands_off_on_invalid_output():
    good = serialize({"action": "refuse"})
    assert run("x", None, outputs=["garbage", good])["action"] == "refuse"
    failed = run("x", None, outputs=["garbage", '{"action":"tool_call","tool":"track_order","args":{}}'])
    assert failed["reply"] == HANDOFF and failed["action"] == "handoff"


def test_multiword_products_are_slugs_and_spaces_are_rejected():
    ok = {"action": "tool_call", "tool": "check_stock", "args": {"product": "phone_cover"}}
    assert validate_output(ok) == []
    assert validate_output({**ok, "args": {"product": "phone cover"}})
    rows = generate(5, {"train": 30, "validation": 5, "test": 5}, DEFAULT_NOISE)["train"]
    products = {json.loads(r["target"])["args"]["product"] for r in rows
                if json.loads(r["target"]).get("tool") == "check_stock"
                and json.loads(r["target"])["action"] == "tool_call"}
    assert "phone_cover" in products and not any(" " in p for p in products)
