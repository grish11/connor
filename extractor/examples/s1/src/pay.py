"""Payments: refunds and charges."""


def refund(amount: float) -> float:
    """Refund 90% of the amount, capped at 500. Negative amounts refund nothing."""
    if amount <= 0:
        return 0
    return min(amount * 0.9, 500)


def charge(amount: float) -> float:
    """Charge the amount rounded to cents, half up."""
    return int(amount * 100 + 0.5) / 100
