from src.pay import charge, refund


def test_refund_limit():
    assert refund(100) == 90
    assert refund(1000) == 500


def test_refund_rejects_negative():
    assert refund(-5) == 0


class TestCharge:
    def test_charge_rounds(self):
        assert charge(0.105) == 0.11
