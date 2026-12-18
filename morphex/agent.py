"""One turn of the support agent: route, generate, validate, act, reply.

The pieces are injected so the loop runs without any model:
  classify(message) -> (intent, confidence)   MorpheX encoder + intent head
  generate(message) -> str                    the tool-calling model's raw text
  backend                                     object with one method per tool
Replies are fixed Hinglish templates; the model never writes free text to the user.
"""
from morphex.tools import TOOLS, parse_model_output, validate_output

CLARIFY_QUESTIONS = {
    "order_id": "Aapka order ID kya hai? (jaise ORD123456)",
    "reason": "Iska reason kya hai: damaged, galat item, size, quality ya mann badal gaya?",
    "code": "Kaunsa coupon code lagana hai?",
    "pincode": "Naya 6-digit pincode batayein.",
    "product": "Kaunsa product check karna hai?",
}
LOW_CONFIDENCE = "Mujhe poori baat samajh nahi aayi. Kya aap thoda aur batayenge?"
REFUSAL = "Maaf kijiye, main sirf order, return, refund, coupon aur stock me madad kar sakta hoon."
HANDOFF = "Main ise sahi se nahi samajh paya, aapko customer care agent se connect kar raha hoon."
HUMAN = "Theek hai, aapko customer care agent se connect kar raha hoon."


class MockBackend:
    """Deterministic stand-in for the retail system, for tests and demos."""

    def track_order(self, order_id):
        return f"Order {order_id.upper()} abhi transit me hai, 2 din me deliver hoga."

    def cancel_order(self, order_id, reason=None):
        return f"Order {order_id.upper()} cancel kar diya gaya hai."

    def start_return(self, order_id, reason):
        return f"Order {order_id.upper()} ka return shuru ho gaya hai ({reason})."

    def check_refund_status(self, order_id):
        return f"Order {order_id.upper()} ka refund process me hai, 5-7 din lagenge."

    def apply_coupon(self, code):
        return f"Coupon {code.upper()} lag gaya."

    def change_address(self, order_id, pincode):
        return f"Order {order_id.upper()} ka naya pincode {pincode} set ho gaya hai."

    def check_stock(self, product):
        return f"{product.replace('_', ' ')} abhi stock me hai."

    def talk_to_human(self):
        return HUMAN


def run_turn(message, classify, generate, backend, threshold=0.5, retries=1):
    """Return {"reply": str, "action": str, "tool": str|None, "trace": dict}."""
    intent, confidence = classify(message)
    trace = {"intent": intent, "confidence": confidence, "attempts": []}
    if confidence < threshold:
        return {"reply": LOW_CONFIDENCE, "action": "low_confidence", "tool": None, "trace": trace}

    for _ in range(retries + 1):
        raw = generate(message)
        parsed = parse_model_output(raw)
        errors = ["no JSON object"] if parsed is None else validate_output(parsed)
        trace["attempts"].append({"raw": raw, "errors": errors})
        if errors:
            continue
        action = parsed["action"]
        if action == "refuse":
            return {"reply": REFUSAL, "action": "refuse", "tool": None, "trace": trace}
        tool = parsed["tool"]
        if action == "clarify":
            missing = parsed["missing"][0]
            return {"reply": CLARIFY_QUESTIONS.get(missing, LOW_CONFIDENCE),
                    "action": "clarify", "tool": tool, "trace": trace}
        args = {key: str(value).casefold() for key, value in parsed["args"].items()}
        reply = getattr(backend, tool)(**args)
        return {"reply": reply, "action": "tool_call", "tool": tool, "trace": trace}
    return {"reply": HANDOFF, "action": "handoff", "tool": None, "trace": trace}


assert all(hasattr(MockBackend, name) for name in TOOLS)
