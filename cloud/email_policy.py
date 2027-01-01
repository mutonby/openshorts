"""Email hygiene for sign-up: block disposable domains, normalize aliases,
verify the domain can actually receive mail.

Three abuse vectors this closes, now that the free plan is open to email (not
just Google) accounts:
  * temp-mail domains → free-minute farms (blocklist below, plus MX-target
    matching for the rotating front domains the blocklist can't keep up with).
  * provider aliases (gmail dots / +tags) → one address becomes infinite
    accounts → normalized to a single canonical form.
  * nonexistent addresses/domains → every magic link bounces back into the
    support inbox and burns sender reputation with PrivateEmail.
"""
import os
import re
import time

_DOMAINS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "disposable_domains.txt")

# Providers where a "+tag" suffix and (for Google) dots are ignored by the
# mail server, so foo+1@ and f.oo@ all deliver to the same inbox.
_DOT_INSENSITIVE = {"gmail.com", "googlemail.com"}
_PLUS_ALIASING = _DOT_INSENSITIVE | {
    "outlook.com", "hotmail.com", "live.com", "icloud.com", "me.com",
    "fastmail.com", "protonmail.com", "proton.me", "yahoo.com",
}


def _load_list(path: str) -> set:
    domains = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip().lower()
                if line and not line.startswith("#"):
                    domains.add(line)
    except FileNotFoundError:
        pass
    return domains


_DISPOSABLE = _load_list(_DOMAINS_FILE)

# Public lists of throwaway domains, joined: all of
# https://github.com/disposable-email-domains/disposable-email-domains (CC0), plus
# what at least 3 of six name (that one, disposable/disposable-email-domains,
# 7c/fakefilter, wesbos/burner-email-providers, FGRibreau/mailchecker and
# groundcat/disposable-email-domain-list), without popular sites, public suffixes
# or schools: they also carry real companies.
# Only for NEW accounts. ``is_disposable`` also decides the free minutes of
# accounts that already exist, so the two lists stay apart.
_SIGNUP_DISPOSABLE = _load_list(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "disposable_signup_domains.txt"))

# They forward to a real mailbox: not throwaway, whatever a list says.
_ALIAS_SERVICES = frozenset({
    "simplelogin.com", "simplelogin.co", "simplelogin.fr", "slmail.me", "slmails.com", "aleeas.com",
    "privaterelay.appleid.com", "duck.com", "mozmail.com", "relay.firefox.com",
    "passmail.net", "passinbox.com", "addy.io", "anonaddy.com", "anonaddy.me",
})

# Reserved for documentation and tests (RFC 2606, RFC 6761): nobody has a mailbox
# there, so an account on one can never be reached.
_RESERVED = frozenset({"example.com", "example.net", "example.org", "example", "test", "invalid", "localhost"})
REFUSE_RESERVED = True  # the test suite turns it off: it signs up with example.com


def is_disposable(email: str) -> bool:
    """True if the address's domain is a known disposable/temp-mail provider."""
    domain = (email or "").rsplit("@", 1)[-1].strip().lower()
    return domain in _DISPOSABLE


def refuses_new_account(email: str) -> bool:
    """True if nobody may open an account with this address: its domain, or the
    one it hangs from, is a throwaway one. Ask only when there is no account."""
    labels = (email or "").rsplit("@", 1)[-1].strip().lower().rstrip(".").split(".")
    suffixes = [".".join(labels[i:]) for i in range(len(labels) - 1)]
    if any(s in _ALIAS_SERVICES for s in suffixes):
        return False
    if REFUSE_RESERVED and _RESERVED & {*suffixes, labels[-1]}:
        return True
    return any(s in _DISPOSABLE or s in _SIGNUP_DISPOSABLE for s in suffixes)


def normalize_email(email: str) -> str:
    """Canonical form used as the account key.

    Lowercases; strips a +tag from providers that ignore it; strips dots from
    the Gmail local part. Non-aliasing providers keep their local part intact
    so we never merge two genuinely different addresses.
    """
    email = (email or "").strip().lower()
    if "@" not in email:
        return email
    local, domain = email.rsplit("@", 1)
    if domain in _PLUS_ALIASING and "+" in local:
        local = local.split("+", 1)[0]
    if domain in _DOT_INSENSITIVE:
        local = local.replace(".", "")
    return f"{local}@{domain}"


# More providers that deliver "+tag" to the plain address, and that never let
# anybody have a "+" in their own. They came after accounts existed, so they
# decide what a NEW account is called (account_email) and whether two spellings
# are one mailbox; never the name an existing account is kept under.
_PLUS_ALIASING_NEW = frozenset({
    "msn.com", "live.co.uk", "live.fr", "hotmail.fr", "hotmail.es", "hotmail.it",
    "hotmail.co.uk", "hotmail.de", "outlook.es", "outlook.fr", "outlook.de", "outlook.it",
    "zoho.com", "pm.me", "yandex.ru", "yandex.com",
})


def mailbox_email(email: str) -> str:
    """``normalize_email`` for a new account: one name per mailbox, whichever
    of its provider's spellings was typed."""
    local, at, domain = normalize_email(email).rpartition("@")
    if domain in _PLUS_ALIASING_NEW:
        local = local.split("+", 1)[0] or local
    if domain == "googlemail.com":
        domain = "gmail.com"
    return f"{local}{at}{domain}"


async def account_email(session, email: str) -> str:
    """The address an account is looked up and created under: the one it was
    created with when there is one, else its mailbox's."""
    known, mailbox = normalize_email(email), mailbox_email(email)
    if known == mailbox:
        return known
    from sqlalchemy import select
    from .models import User
    found = (await session.execute(
        select(User.id).where(User.email == known))).scalar_one_or_none()
    return known if found is not None else mailbox


# A temp-mail service now mints a new domain every few days, each with its own
# "mail.<domain>" on a fresh server: no list knows it in advance, and each one
# brings a run of email sign-ups that spend their free minutes.
# A real custom domain (a company, a school) almost never brings more than a
# couple of email sign-ups in a week, so past ``DOMAIN_SIGNUPS_PER_WEEK`` new
# email accounts on one domain refuse more; Google sign-in is unaffected. The
# big mailbox providers and academic/government domains are exempt.
DOMAIN_SIGNUPS_PER_WEEK = 5
_MAILBOX_PROVIDERS = _PLUS_ALIASING | {
    "gmx.de", "gmx.net", "gmx.com", "web.de", "yandex.ru", "yandex.com", "mail.ru",
    "qq.com", "163.com", "126.com", "aol.com", "zoho.com", "msn.com", "yahoo.co.jp",
    "yahoo.fr", "yahoo.es", "yahoo.co.uk", "hotmail.fr", "hotmail.es", "hotmail.co.uk",
    "outlook.es", "outlook.fr", "libero.it", "orange.fr", "free.fr", "laposte.net",
    "t-online.de", "naver.com", "daum.net", "seznam.cz", "wp.pl", "o2.pl", "interia.pl",
    "rediffmail.com", "uol.com.br", "bol.com.br", "tutanota.com", "tuta.io", "pm.me",
}
_ACADEMIC = re.compile(r"(^|\.)(edu|gov|mil)(\.[a-z]{2})?$|(^|\.)(ac|edu|gov)\.[a-z]{2}$")


def signup_velocity_applies(email: str) -> bool:
    """Whether the per-domain weekly sign-up ceiling covers this address."""
    domain = (email or "").rsplit("@", 1)[-1].strip().lower()
    if not domain or domain in _MAILBOX_PROVIDERS:
        return False
    return not _ACADEMIC.search(domain)


def disposable_count() -> int:
    return len(_DISPOSABLE)


# --------------------------------------------------------------------------- #
# MX verification
# --------------------------------------------------------------------------- #
# Disposable providers rotate their front domains faster than any blocklist
# (onldm.net was one of 10minutemail's), but every front domain points its MX
# at the provider's real SMTP hosts, which stay put. Matching the MX target
# catches the whole rotation at once. Suffix match against the domains in
# disposable_mx.txt — same ops workflow as the sign-up blocklist above.
_MX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "disposable_mx.txt")
_DISPOSABLE_MX = _load_list(_MX_FILE)
# Same idea one level down: fronts that MX to their own "mail.<front>" name
# (temp-mail.org style, nov-2026) all resolve to a handful of provider IPs.
_MX_IPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "disposable_mx_ips.txt")
_DISPOSABLE_MX_IPS = _load_list(_MX_IPS_FILE)
_MX_IP_HOSTS_MAX = 3     # a domain lists 1-3 MX hosts; never resolve dozens

MX_OK = "ok"
MX_NONE = "no_mx"
MX_DISPOSABLE = "disposable_mx"

_MX_TIMEOUT = 4.0        # seconds; a slow resolver must not stall sign-in
_MX_CACHE_TTL = 3600.0   # verdicts computed from an actual DNS answer
_MX_ERROR_TTL = 60.0     # error-derived verdicts: a blip must not stick for 1h
_MX_CACHE_MAX = 10_000   # bots probing random domains must not grow it unbounded
_mx_cache = {}           # domain -> (verdict, monotonic expiry)
_resolver = None


def classify_mx_hosts(hosts) -> str:
    """Verdict from a domain's MX target hostnames."""
    hosts = [str(h).rstrip(".").lower() for h in hosts]
    # RFC 7505 null MX (a single "." target): the domain declares it takes no mail.
    if not any(hosts):
        return MX_NONE
    for host in hosts:
        if any(host == d or host.endswith("." + d) for d in _DISPOSABLE_MX):
            return MX_DISPOSABLE
    return MX_OK


def _get_resolver():
    # One shared resolver: reads resolv.conf once, and its LRU cache honors
    # each record's real TTL, so a junk-domain flood can't force live lookups
    # for the hot legit domains (gmail, outlook, …).
    global _resolver
    import dns.asyncresolver
    import dns.resolver

    if _resolver is None:
        r = dns.asyncresolver.Resolver()
        r.lifetime = _MX_TIMEOUT
        r.cache = dns.resolver.LRUCache()
        _resolver = r
    return _resolver


async def _resolve(domain: str, rtype: str):
    return await _get_resolver().resolve(domain, rtype)


async def _hosts_on_disposable_ip(hosts) -> bool:
    """True if any of these mail hosts resolves to a known temp-mail IP.

    Fails open: a host that doesn't resolve (or a resolver error) just doesn't
    count, so a DNS blip never turns a real domain into a disposable one."""
    if not _DISPOSABLE_MX_IPS:
        return False
    for host in list(hosts)[:_MX_IP_HOSTS_MAX]:
        host = str(host).rstrip(".").lower()
        if not host:
            continue
        try:
            answers = await _resolve(host, "A")
        except Exception:
            continue
        if any(str(a) in _DISPOSABLE_MX_IPS for a in answers):
            return True
    return False


async def _implicit_mx(domain: str):
    """RFC 5321 implicit MX: no MX record → deliverable if A or AAAA exists."""
    import dns.resolver

    for rtype in ("A", "AAAA"):
        try:
            answers = await _resolve(domain, rtype)
            if rtype == "A" and any(str(a) in _DISPOSABLE_MX_IPS for a in answers):
                return MX_DISPOSABLE, _MX_CACHE_TTL
            return MX_OK, _MX_CACHE_TTL
        except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
            continue
        except Exception:
            return MX_OK, _MX_ERROR_TTL
    return MX_NONE, _MX_ERROR_TTL


async def mx_verdict(email: str) -> str:
    """MX_OK / MX_NONE / MX_DISPOSABLE for the address's domain.

    Fails open (MX_OK) on resolver trouble — a DNS blip must never lock real
    users out of sign-in — and error-derived verdicts are cached only briefly
    so a transient NXDOMAIN can't pin a lockout for an hour.
    """
    import dns.resolver

    domain = (email or "").rsplit("@", 1)[-1].strip().lower()
    if not domain:
        return MX_NONE
    now = time.monotonic()
    hit = _mx_cache.get(domain)
    if hit and hit[1] > now:
        return hit[0]

    ttl = _MX_CACHE_TTL
    try:
        answers = await _resolve(domain, "MX")
        hosts = [r.exchange for r in answers]
        verdict = classify_mx_hosts(hosts)
        if verdict == MX_OK and await _hosts_on_disposable_ip(hosts):
            verdict = MX_DISPOSABLE
    except dns.resolver.NXDOMAIN:
        verdict, ttl = MX_NONE, _MX_ERROR_TTL
    except dns.resolver.NoAnswer:
        verdict, ttl = await _implicit_mx(domain)
    except Exception:
        verdict, ttl = MX_OK, _MX_ERROR_TTL

    # FIFO-evict one entry when full (dicts keep insertion order) — a flood of
    # junk domains must not wipe the whole cache at once.
    while len(_mx_cache) >= _MX_CACHE_MAX:
        _mx_cache.pop(next(iter(_mx_cache)))
    _mx_cache[domain] = (verdict, now + ttl)
    return verdict
