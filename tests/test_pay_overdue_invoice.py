"""The button of a failed renewal opens the unpaid invoice, not the card form."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

billing = pytest.importorskip("cloud.billing")

PAGE = "https://invoice.stripe.com/i/x"
PORTAL = "https://billing.stripe.com/p/x"


def _invoice(**over):
    return {"latest_invoice": {"id": "in_1", "status": "open", "hosted_invoice_url": PAGE, **over}}


@pytest.fixture()
def ask(monkeypatch):
    def _ask(status, stripe_sub=None):
        """Returns (answer, subscriptions read from Stripe)."""
        read = []
        row = SimpleNamespace(status=status, stripe_subscription_id="sub_1") if status else None

        class Session:
            async def execute(self, _query):
                return SimpleNamespace(scalar_one_or_none=lambda: row)

        @asynccontextmanager
        async def session():
            yield Session()

        async def user(_request, _detail):
            return SimpleNamespace(id="u1", email="a@b.co")

        async def portal(_request):
            return {"url": PORTAL}

        def retrieve(sub_id, expand):
            read.append((sub_id, expand))
            if isinstance(stripe_sub, Exception):
                raise stripe_sub
            return stripe_sub

        monkeypatch.setattr(billing, "get_session_user_required", user)
        monkeypatch.setattr(billing.database, "session", session)
        monkeypatch.setattr(billing, "create_portal", portal)
        monkeypatch.setattr(billing.stripe.Subscription, "retrieve", retrieve)
        return asyncio.run(billing.pay_invoice(None)), read
    return _ask


@pytest.mark.parametrize("status", ["past_due", "unpaid", "incomplete"])
def test_an_unpaid_invoice_is_opened(ask, status):
    answer, read = ask(status, _invoice())
    assert answer == {"url": PAGE, "kind": "invoice"}
    assert read == [("sub_1", ["latest_invoice"])]


@pytest.mark.parametrize("stripe_sub", [
    _invoice(status="paid"),              # paid a moment ago, webhook on its way
    _invoice(status="void"),
    _invoice(hosted_invoice_url=None),
    {"latest_invoice": None},
    {"latest_invoice": "in_1"},           # not expanded
    billing.stripe.APIConnectionError("down"),
])
def test_without_an_open_invoice_it_is_the_portal(ask, stripe_sub):
    assert ask("past_due", stripe_sub)[0] == {"url": PORTAL, "kind": "portal"}


@pytest.mark.parametrize("status", [None, "active", "paused", "canceled"])
def test_nothing_owed_asks_stripe_nothing(ask, status):
    assert ask(status, _invoice()) == ({"url": PORTAL, "kind": "portal"}, [])
