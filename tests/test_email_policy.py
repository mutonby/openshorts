"""Disposable-domain blocking, email alias normalization and MX verification."""
import asyncio

import pytest

from cloud import email_policy as ep


class TestDisposable:
    def test_known_temp_mail_blocked(self):
        assert ep.is_disposable("x@mailinator.com") is True
        assert ep.is_disposable("y@10minutemail.com") is True

    def test_db_observed_domains_blocked(self):
        assert ep.is_disposable("a@luckfeed.com") is True
        assert ep.is_disposable("b@web-library.net") is True
        assert ep.is_disposable("c@onldm.net") is True

    def test_real_providers_allowed(self):
        for e in ("real@gmail.com", "u@outlook.com", "u@icloud.com", "u@yandex.ru"):
            assert ep.is_disposable(e) is False

    def test_case_insensitive(self):
        assert ep.is_disposable("X@MailInator.CoM") is True

    def test_list_loaded(self):
        assert ep.disposable_count() > 50


class TestMailbox:
    """What a new account is called: its mailbox, however it was typed."""

    @pytest.mark.parametrize("typed,mailbox", [
        ("Ana+1@outlook.es", "ana@outlook.es"), ("ana+x+y@hotmail.fr", "ana@hotmail.fr"),
        ("ana+1@pm.me", "ana@pm.me"), ("ana+1@zoho.com", "ana@zoho.com"),
        ("a.n.a+1@googlemail.com", "ana@gmail.com"), ("ana+1@gmail.com", "ana@gmail.com"),
        # Not one of them: two addresses there may be two people.
        ("ana+1@example.com", "ana+1@example.com"), ("ana+1@gmx.de", "ana+1@gmx.de"),
        ("first.last@outlook.es", "first.last@outlook.es"), ("", ""), ("nobody", "nobody"),
    ])
    def test_one_name_per_mailbox(self, typed, mailbox):
        assert ep.mailbox_email(typed) == mailbox

    def test_an_account_keeps_the_address_it_was_created_with(self):
        pytest.importorskip("sqlalchemy")
        from types import SimpleNamespace

        class _Session:
            asked = 0

            def __init__(self, *emails):
                self.emails = emails

            async def execute(self, stmt):
                self.asked += 1
                email = list(stmt.compile().params.values())[0]
                return SimpleNamespace(
                    scalar_one_or_none=lambda: "id" if email in self.emails else None)

        async def of(typed, *existing):
            s = _Session(*existing)
            return await ep.account_email(s, typed), s.asked

        def run(*a):
            return asyncio.run(of(*a))
        old = ("ana+1@outlook.es", "eva@googlemail.com")
        assert run("Ana+1@outlook.es", *old) == ("ana+1@outlook.es", 1)
        assert run("e.va@googlemail.com", *old) == ("eva@googlemail.com", 1)
        assert run("ana+2@outlook.es", *old) == ("ana@outlook.es", 1)
        assert run("new@googlemail.com", *old) == ("new@gmail.com", 1)
        # Everybody else costs no query.
        assert run("eva@gmail.com", *old) == ("eva@gmail.com", 0)
        assert run("ana@outlook.es", *old) == ("ana@outlook.es", 0)
        assert run("a+b@example.com", *old) == ("a+b@example.com", 0)


class TestNormalize:
    def test_gmail_dots_and_tags_stripped(self):
        assert ep.normalize_email("Foo.Bar+promo@gmail.com") == "foobar@gmail.com"
        assert ep.normalize_email("a.b.c@googlemail.com") == "abc@googlemail.com"

    def test_other_providers_strip_tag_keep_dots(self):
        assert ep.normalize_email("user+tag@outlook.com") == "user@outlook.com"
        # Dots are significant outside Gmail — must be preserved.
        assert ep.normalize_email("first.last@outlook.com") == "first.last@outlook.com"

    def test_non_aliasing_provider_untouched(self):
        assert ep.normalize_email("normal@yahoo.com") == "normal@yahoo.com"
        assert ep.normalize_email("a.b@protonmail.com") == "a.b@protonmail.com"

    def test_lowercased(self):
        assert ep.normalize_email("USER@Example.COM") == "user@example.com"


class TestClassifyMxHosts:
    def test_disposable_infrastructure_caught(self):
        # onldm.net-style rotating front domain: MX points at the real provider.
        assert ep.classify_mx_hosts(["prd-smtp.10minutemail.com."]) == ep.MX_DISPOSABLE
        assert ep.classify_mx_hosts(["mail.mailinator.com"]) == ep.MX_DISPOSABLE

    def test_null_mx_means_no_mail(self):
        assert ep.classify_mx_hosts(["."]) == ep.MX_NONE

    def test_real_provider_ok(self):
        assert ep.classify_mx_hosts(["aspmx.l.google.com."]) == ep.MX_OK
        assert ep.classify_mx_hosts(["mx1.privateemail.com", "mx2.privateemail.com"]) == ep.MX_OK

    def test_suffix_match_not_substring(self):
        assert ep.classify_mx_hosts(["not10minutemail.com"]) == ep.MX_OK

    def test_any_disposable_host_taints(self):
        hosts = ["aspmx.l.google.com.", "backup.guerrillamail.com."]
        assert ep.classify_mx_hosts(hosts) == ep.MX_DISPOSABLE


class TestMxVerdict:
    """The resolver is monkeypatched: no network in tests."""

    def setup_method(self):
        ep._mx_cache.clear()

    def test_fail_open_on_resolver_trouble(self, monkeypatch):
        pytest.importorskip("dns")

        async def boom(domain, rtype):
            raise RuntimeError("resolver down")

        monkeypatch.setattr(ep, "_resolve", boom)
        assert asyncio.run(ep.mx_verdict("u@example.com")) == ep.MX_OK

    def test_nxdomain_is_no_mx(self, monkeypatch):
        dns = pytest.importorskip("dns")
        import dns.resolver

        async def nx(domain, rtype):
            raise dns.resolver.NXDOMAIN()

        monkeypatch.setattr(ep, "_resolve", nx)
        assert asyncio.run(ep.mx_verdict("u@no-such-domain.example")) == ep.MX_NONE

    def test_no_mx_falls_back_to_a_record(self, monkeypatch):
        dns = pytest.importorskip("dns")
        import dns.resolver

        async def no_mx_but_a(domain, rtype):
            if rtype == "MX":
                raise dns.resolver.NoAnswer()
            return ["1.2.3.4"]

        monkeypatch.setattr(ep, "_resolve", no_mx_but_a)
        assert asyncio.run(ep.mx_verdict("u@a-record-only.example")) == ep.MX_OK

    def test_no_mx_falls_back_to_aaaa_record(self, monkeypatch):
        dns = pytest.importorskip("dns")
        import dns.resolver

        async def ipv6_only(domain, rtype):
            if rtype == "AAAA":
                return ["::1"]
            raise dns.resolver.NoAnswer()

        monkeypatch.setattr(ep, "_resolve", ipv6_only)
        assert asyncio.run(ep.mx_verdict("u@ipv6-only.example")) == ep.MX_OK

    def test_error_verdicts_cached_briefly(self, monkeypatch):
        dns = pytest.importorskip("dns")
        import dns.resolver

        async def nx(domain, rtype):
            raise dns.resolver.NXDOMAIN()

        monkeypatch.setattr(ep, "_resolve", nx)
        assert asyncio.run(ep.mx_verdict("u@transient-blip.example")) == ep.MX_NONE
        import time
        _, expiry = ep._mx_cache["transient-blip.example"]
        # A transient NXDOMAIN must not pin the lockout for the full hour.
        assert expiry - time.monotonic() <= ep._MX_ERROR_TTL + 1

    def test_mx_blocklist_loaded_from_file(self):
        assert "10minutemail.com" in ep._DISPOSABLE_MX
        assert len(ep._DISPOSABLE_MX) >= 10

    def test_verdict_is_cached_per_domain(self, monkeypatch):
        pytest.importorskip("dns")
        calls = []

        async def counting(domain, rtype):
            calls.append(domain)

            class R:
                exchange = "prd-smtp.10minutemail.com."

            return [R()]

        monkeypatch.setattr(ep, "_resolve", counting)
        assert asyncio.run(ep.mx_verdict("a@onldm.net")) == ep.MX_DISPOSABLE
        assert asyncio.run(ep.mx_verdict("b@onldm.net")) == ep.MX_DISPOSABLE
        assert calls == ["onldm.net"]

    def test_empty_email_is_no_mx(self):
        pytest.importorskip("dns")
        assert asyncio.run(ep.mx_verdict("")) == ep.MX_NONE


class TestMxIpBlocklist:
    """Nov-2026 fronts MX to their own mail.<front> name; the IP gives them away."""

    def setup_method(self):
        ep._mx_cache.clear()

    @staticmethod
    def _mx(*hosts):
        from types import SimpleNamespace
        return [SimpleNamespace(exchange=h) for h in hosts]

    def test_ip_list_loaded_from_file(self):
        assert "45.55.106.248" in ep._DISPOSABLE_MX_IPS
        # Shared providers must never be on it.
        assert not any(ip.startswith("162.159.") for ip in ep._DISPOSABLE_MX_IPS)

    def test_own_named_mx_on_farm_ip_is_disposable(self, monkeypatch):
        pytest.importorskip("dns")

        async def res(name, rtype):
            if rtype == "MX":
                return self._mx("mail.brand-new-front.example.")
            return ["45.55.106.248"]

        monkeypatch.setattr(ep, "_resolve", res)
        assert asyncio.run(ep.mx_verdict("abc123@brand-new-front.example")) == ep.MX_DISPOSABLE

    def test_real_mx_ip_is_fine(self, monkeypatch):
        pytest.importorskip("dns")

        async def res(name, rtype):
            if rtype == "MX":
                return self._mx("mail.realcompany.example.")
            return ["203.0.113.10"]

        monkeypatch.setattr(ep, "_resolve", res)
        assert asyncio.run(ep.mx_verdict("ana@realcompany.example")) == ep.MX_OK

    def test_mx_host_that_fails_to_resolve_fails_open(self, monkeypatch):
        pytest.importorskip("dns")

        async def res(name, rtype):
            if rtype == "MX":
                return self._mx("mail.realcompany.example.")
            raise RuntimeError("resolver down")

        monkeypatch.setattr(ep, "_resolve", res)
        assert asyncio.run(ep.mx_verdict("ana@realcompany.example")) == ep.MX_OK

    def test_implicit_mx_on_farm_ip_is_disposable(self, monkeypatch):
        dns = pytest.importorskip("dns")
        import dns.resolver

        async def res(name, rtype):
            if rtype == "MX":
                raise dns.resolver.NoAnswer()
            return ["95.216.191.158"]

        monkeypatch.setattr(ep, "_resolve", res)
        assert asyncio.run(ep.mx_verdict("x@no-mx-front.example")) == ep.MX_DISPOSABLE

    def test_new_farm_domains_blocked_by_name(self):
        assert ep.is_disposable("rekewar535@micropaste.com") is True
        assert ep.is_disposable("gegohef955@fulldiets.com") is True


class TestNewAccounts:
    """The long public list: only for addresses that have no account yet."""

    @pytest.mark.parametrize("email", [
        "a@uqu.me", "a@gmeenramy.com", "A@Mailinator.com", "a@x.mailinator.com"])
    def test_throwaway_mailboxes_open_no_account(self, email):
        assert ep.refuses_new_account(email)

    @pytest.mark.parametrize("email", [
        "a@gmail.com", "a@mycompany.io", "a@simplelogin.com", "a@privaterelay.appleid.com",
        "a@duck.com", "a@mozmail.com", "a@com", "", None])
    def test_real_mailboxes_and_alias_services_do(self, email):
        assert not ep.refuses_new_account(email)

    def test_it_does_not_touch_who_already_has_minutes(self):
        assert not ep.is_disposable("a@uqu.me")


@pytest.mark.parametrize("email", ["a@example.com", "a@mail.example.org", "a@corp.test", "a@x.invalid"])
def test_reserved_domains_open_no_account_in_production(email, monkeypatch):
    from cloud import email_policy as m
    assert not m.refuses_new_account(email)  # what the rest of the suite signs up with
    monkeypatch.setattr(m, "REFUSE_RESERVED", True)
    assert m.refuses_new_account(email)
    assert not m.refuses_new_account("a@testing.com") and not m.refuses_new_account("a@example.com.co")


@pytest.mark.parametrize("email", ["a@tempinbox.xyz", "a@mail.tempinbox.xyz", "a@temp-mail.io", "a@tempm.com"])
def test_domains_only_the_wider_list_has(email):
    from cloud.email_policy import refuses_new_account
    assert refuses_new_account(email)


@pytest.mark.parametrize("email", ["a@gmail.com", "a@yandex.net", "a@compaq.com", "a@shop.ddns.net", "a@passinbox.com"])
def test_real_mail_those_lists_also_carry_is_allowed(email):
    from cloud.email_policy import refuses_new_account
    assert not refuses_new_account(email)
