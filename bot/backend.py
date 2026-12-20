"""Mock retail backend. Replace with real order-system calls in a deployment.

Each method returns a dict of facts. Results are deterministic per order id, so
demos and tests are repeatable. Ids and codes arrive lowercase.
"""
import hashlib

STATUSES = ("packed", "in_transit", "out_for_delivery", "delivered")


def _bucket(text, size):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % size


class MockBackend:
    def track_order(self, order_id):
        status = STATUSES[_bucket(order_id, len(STATUSES))]
        return {"order_id": order_id, "status": status,
                "eta_days": 0 if status == "delivered" else 1 + _bucket(order_id + "e", 4)}

    def cancel_order(self, order_id, reason=None):
        return {"order_id": order_id, "cancelled": True, "reason": reason}

    def start_return(self, order_id, reason):
        return {"order_id": order_id, "return_started": True, "reason": reason,
                "pickup_days": 2}

    def check_refund_status(self, order_id):
        stage = ("initiated", "processing", "credited")[_bucket(order_id + "r", 3)]
        return {"order_id": order_id, "refund_stage": stage, "days_left": 0 if stage == "credited" else 5}

    def apply_coupon(self, code):
        valid = _bucket(code, 4) != 0
        return {"code": code, "applied": valid, "discount_percent": 5 * (1 + _bucket(code, 4)) if valid else 0}

    def change_address(self, order_id, pincode):
        return {"order_id": order_id, "new_pincode": pincode, "updated": True}

    def check_stock(self, product):
        in_stock = _bucket(product, 5) != 0
        return {"product": product.replace("_", " "), "in_stock": in_stock,
                "restock_days": None if in_stock else 3}

    def talk_to_human(self):
        return {"handoff": True}
