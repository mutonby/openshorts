"""The email for a renewal whose charge failed: once per invoice, renewals only."""
import asyncio
from types import SimpleNamespace

import pytest

from cloud import emails, lifecycle


def _invoice(**over):
    return {"id": "in_1", "billing_reason": "subscription_cycle", "attempt_count": 1,
            "hosted_invoice_url": "https://invoice.stripe.com/i/x", "customer": "cus_1",
            "amount_due": 1200, "currency": "usd", **over}


@pytest.fixture()
def sent(monkeypatch):
    out, claimed = [], set()

    async def account(customer_id):
        return SimpleNamespace(id="u1", email="a@b.co") if customer_id == "cus_1" else None

    async def claim(user_id, kind):
        assert len(kind) <= 32
        new = (user_id, kind) not in claimed
        claimed.add((user_id, kind))
        return new

    async def send_email(to, subject, html, headers=None):
        out.append((to, subject, html))

    monkeypatch.delenv("LIFECYCLE_EMAILS_DISABLED", raising=False)
    monkeypatch.setattr(lifecycle, "_customer_account", account)
    monkeypatch.setattr(lifecycle, "claim", claim)
    monkeypatch.setattr(emails, "send_email", send_email)
    return out


def fail(**over):
    return asyncio.run(lifecycle.on_renewal_failed(_invoice(**over)))


def test_first_failure_sends_the_payment_link(sent):
    assert fail() is True
    (to, _subject, html), = sent
    assert to == "a@b.co"
    assert "https://invoice.stripe.com/i/x" in html
    assert "$12.00" in html


def test_once_per_invoice_and_again_for_the_next_one(sent):
    assert [fail(), fail(), fail(id="in_2")] == [True, False, True]
    assert len(sent) == 2


@pytest.mark.parametrize("over", [
    {"attempt_count": 2},                        # Stripe retrying the same charge
    {"billing_reason": "subscription_create"},   # a checkout that never became a plan
    {"billing_reason": "subscription_update"},
    {"hosted_invoice_url": None},
    {"customer": "cus_unknown"},
])
def test_no_email(sent, over):
    assert fail(**over) is False
    assert sent == []


def test_off_switch(sent, monkeypatch):
    monkeypatch.setenv("LIFECYCLE_EMAILS_DISABLED", "1")
    assert fail() is False
    assert sent == []
