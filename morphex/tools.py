"""Retail tool registry and the model-output contract.

The model must answer with one JSON object:

    {"action": "tool_call", "tool": "track_order", "args": {"order_id": "ord123456"}}
    {"action": "clarify", "tool": "start_return", "missing": ["reason"]}
    {"action": "refuse"}

All argument values are lowercase-canonical: the MorpheX tokenizer casefolds its
input, so a model built on it cannot output capital letters. Backends match
case-insensitively. Multi-word values are written as slugs with underscores
("phone_cover"): the project BPE tokenizers cannot represent whether a space was present,
so spaces must never carry meaning in an output.
"""
import json
import re

ORDER_ID = r"ord\d{6}"
PINCODE = r"[1-9]\d{5}"
COUPON = r"[a-z]{3,10}\d{0,3}"
PRODUCT = r"[a-z0-9]+(?:[_-][a-z0-9]+)*"

RETURN_REASONS = ("damaged", "wrong_item", "size", "quality", "changed_mind")
CANCEL_REASONS = ("late_delivery", "ordered_by_mistake", "found_cheaper", "changed_mind")

TOOLS = {
    "track_order": {"required": {"order_id": {"pattern": ORDER_ID}}, "optional": {}},
    "cancel_order": {
        "required": {"order_id": {"pattern": ORDER_ID}},
        "optional": {"reason": {"enum": CANCEL_REASONS}},
    },
    "start_return": {
        "required": {"order_id": {"pattern": ORDER_ID}, "reason": {"enum": RETURN_REASONS}},
        "optional": {},
    },
    "check_refund_status": {"required": {"order_id": {"pattern": ORDER_ID}}, "optional": {}},
    "apply_coupon": {"required": {"code": {"pattern": COUPON}}, "optional": {}},
    "change_address": {
        "required": {"order_id": {"pattern": ORDER_ID}, "pincode": {"pattern": PINCODE}},
        "optional": {},
    },
    "check_stock": {"required": {"product": {"pattern": PRODUCT}}, "optional": {}},
    "talk_to_human": {"required": {}, "optional": {}},
}

ACTIONS = ("tool_call", "clarify", "refuse")


def normalize_text(value):
    return " ".join(str(value).casefold().split())


def parse_model_output(text):
    """Return the first JSON object in the model text, or None if there is none."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text or ""):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _argument_errors(tool, args):
    spec = TOOLS[tool]
    errors = []
    allowed = {**spec["required"], **spec["optional"]}
    for name in args:
        if name not in allowed:
            errors.append(f"unknown argument {name!r} for {tool}")
    for name, rule in allowed.items():
        if name not in args:
            if name in spec["required"]:
                errors.append(f"missing required argument {name!r}")
            continue
        value = args[name]
        if not isinstance(value, str) or not value.strip():
            errors.append(f"argument {name!r} must be a non-empty string")
        elif "enum" in rule and value not in rule["enum"]:
            errors.append(f"argument {name!r} not in {list(rule['enum'])}")
        elif "pattern" in rule and not re.fullmatch(rule["pattern"], value):
            errors.append(f"argument {name!r} has invalid format")
    return errors


def validate_output(obj):
    """Return a list of contract violations; an empty list means the output is valid."""
    if not isinstance(obj, dict):
        return ["output is not a JSON object"]
    action = obj.get("action")
    if action not in ACTIONS:
        return [f"unknown action {action!r}"]
    if action == "refuse":
        return [] if set(obj) <= {"action"} else ["refuse takes no other fields"]
    tool = obj.get("tool")
    if tool not in TOOLS:
        return [f"unknown tool {tool!r}"]
    if action == "tool_call":
        args = obj.get("args")
        if not isinstance(args, dict):
            return ["tool_call needs an args object"]
        return _argument_errors(tool, args)
    missing = obj.get("missing")
    required = TOOLS[tool]["required"]
    if not isinstance(missing, list) or not missing:
        return ["clarify needs a non-empty missing list"]
    if any(name not in required for name in missing):
        return [f"missing may only name required arguments of {tool}"]
    return []


def canonical_args(args):
    return {key: normalize_text(value) for key, value in sorted(args.items())}


def canonical_output(obj):
    """Comparable form of a valid output object."""
    action = obj.get("action")
    if action == "refuse":
        return {"action": "refuse"}
    if action == "tool_call":
        return {"action": action, "tool": obj["tool"], "args": canonical_args(obj["args"])}
    return {"action": action, "tool": obj.get("tool"), "missing": sorted(obj.get("missing", []))}


def serialize(obj):
    """Stable training-target text: compact JSON with sorted argument keys."""
    return json.dumps(canonical_output(obj), ensure_ascii=False, separators=(",", ":"))
