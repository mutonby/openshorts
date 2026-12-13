#!/usr/bin/env python3
"""Weekly indie VTuber rotation sync for the Oracle Cloud ARM64 control plane.

Reads candidate creator names/handles from `last30days` output (file path or
stdin), filters out corporate agencies and corpo talent aliases defined in
`oracle_control/config/channels.json`, validates surviving Twitch logins via
Twitch Helix `GET /helix/users`, and updates `active_rotation` (2-4 channels),
automatically falling back to `whitelist_indies` if fewer than 2 survive.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "channels.json"
DEFAULT_ENV_PATH = Path.home() / ".hermes" / ".env"
TWITCH_TOKEN_URL = "https://id.twitch.tv/oauth2/token"
TWITCH_USERS_URL = "https://api.twitch.tv/helix/users"
TWITCH_LOGIN_RE = re.compile(r"^[a-zA-Z0-9_]{3,25}$")
MIN_ROTATION = 2
MAX_ROTATION = 4


@dataclass(frozen=True)
class ChannelsConfig:
    blacklist_agencies: list[str]
    blacklist_talent_aliases: list[str]
    whitelist_indies: list[str]
    active_rotation: list[str]

    @classmethod
    def load(cls, path: Path) -> ChannelsConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            blacklist_agencies=[str(x) for x in raw.get("blacklist_agencies", [])],
            blacklist_talent_aliases=[str(x) for x in raw.get("blacklist_talent_aliases", [])],
            whitelist_indies=[str(x).strip().lower() for x in raw.get("whitelist_indies", []) if str(x).strip()],
            active_rotation=[str(x).strip().lower() for x in raw.get("active_rotation", []) if str(x).strip()],
        )

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "blacklist_agencies": self.blacklist_agencies,
            "blacklist_talent_aliases": self.blacklist_talent_aliases,
            "whitelist_indies": self.whitelist_indies,
            "active_rotation": self.active_rotation,
        }


def load_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser (stdlib-only) with os.environ fallback."""
    env = dict(os.environ)
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in env:
            env[k] = v
    return env


def parse_candidates(raw_text: str) -> list[str]:
    """Extract candidate names/handles from JSON, newline list, or markdown text."""
    text = raw_text.strip()
    if not text:
        return []
    # 1. JSON array or object with candidates/creators/channels/items
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        if isinstance(parsed, dict):
            for key in ("candidates", "creators", "channels", "indies", "items"):
                if isinstance(parsed.get(key), list):
                    out: list[str] = []
                    for item in parsed[key]:
                        if isinstance(item, dict):
                            val = item.get("login") or item.get("twitch") or item.get("name") or ""
                            if val:
                                out.append(str(val).strip())
                        elif str(item).strip():
                            out.append(str(item).strip())
                    return out
    except ValueError:
        pass

    # 2. Plain text / markdown lines (supports "- @handle (Agency)" or "1. name")
    out = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            out.append(cleaned)
    return out


def _normalise_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def is_blacklisted(candidate: str, config: ChannelsConfig) -> bool:
    """Return True if candidate matches any corporate agency or talent alias."""
    low = candidate.lower()
    compact = _normalise_token(candidate)
    for term in (*config.blacklist_agencies, *config.blacklist_talent_aliases):
        t_low = term.lower().strip()
        t_compact = _normalise_token(term)
        if not t_low:
            continue
        if t_low in low or (len(t_compact) >= 4 and t_compact in compact):
            return True
    return False


def extract_twitch_login(candidate: str) -> str | None:
    """Extract a plausible Twitch login from a handle, URL, or plain name."""
    url_match = re.search(r"twitch\.tv/([a-zA-Z0-9_]{3,25})", candidate, re.IGNORECASE)
    if url_match:
        return url_match.group(1).lower()
    # Strip parenthetical notes, leading @, and trailing descriptions.
    base = re.split(r"[\s(\[\-:|,]", candidate.lstrip("@").strip(), maxsplit=1)[0].strip()
    if TWITCH_LOGIN_RE.match(base):
        return base.lower()
    compact = re.sub(r"[^a-zA-Z0-9_]", "", candidate).lower()
    if TWITCH_LOGIN_RE.match(compact):
        return compact
    return None


def mint_twitch_app_token(client_id: str, client_secret: str, *, timeout: int = 20) -> str:
    data = urllib.parse.urlencode({
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials",
    }).encode("utf-8")
    req = urllib.request.Request(TWITCH_TOKEN_URL, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    token = str(body.get("access_token") or "")
    if not token:
        raise RuntimeError("Twitch OAuth did not return an access_token")
    return token


def validate_twitch_logins(logins: list[str], client_id: str, access_token: str, *, timeout: int = 20) -> list[str]:
    """Validate candidate logins against Twitch Helix GET /helix/users, preserving order."""
    deduped = list(dict.fromkeys(l.lower() for l in logins if TWITCH_LOGIN_RE.match(l)))
    if not deduped:
        return []
    valid_set: set[str] = set()
    # Helix allows up to 100 login params per call.
    for i in range(0, len(deduped), 100):
        batch = deduped[i : i + 100]
        query = urllib.parse.urlencode([("login", login) for login in batch])
        req = urllib.request.Request(
            f"{TWITCH_USERS_URL}?{query}",
            headers={
                "Client-Id": client_id,
                "Authorization": f"Bearer {access_token}",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        for user in body.get("data") or []:
            login = str(user.get("login") or "").lower()
            if login:
                valid_set.add(login)
    return [l for l in deduped if l in valid_set]


def select_rotation(
    raw_candidates: list[str],
    config: ChannelsConfig,
    *,
    validator=None,
) -> tuple[list[str], bool]:
    """Filter corporate agencies/aliases, validate Twitch logins, and enforce 2-4 cap.

    Returns (new_rotation, fell_back_to_whitelist).
    """
    filtered_logins: list[str] = []
    for raw in raw_candidates:
        if is_blacklisted(raw, config):
            continue
        login = extract_twitch_login(raw)
        if login and not is_blacklisted(login, config) and login not in filtered_logins:
            filtered_logins.append(login)

    validated = validator(filtered_logins) if validator else filtered_logins
    if len(validated) < MIN_ROTATION:
        fallback = list(dict.fromkeys(config.whitelist_indies))[:MAX_ROTATION]
        return fallback, True
    return validated[:MAX_ROTATION], False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync weekly indie VTuber active_rotation from last30days output.")
    parser.add_argument("input_file", nargs="?", help="Path to last30days output file (reads stdin if omitted)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to channels.json")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Path to ~/.hermes/.env")
    parser.add_argument("--dry-run", action="store_true", help="Do not write channels.json")
    args = parser.parse_args(argv)

    raw_text = Path(args.input_file).read_text(encoding="utf-8") if args.input_file else sys.stdin.read()
    candidates = parse_candidates(raw_text)
    config = ChannelsConfig.load(args.config)
    env = load_dotenv(args.env_file)

    client_id = env.get("TWITCH_CLIENT_ID", "").strip()
    client_secret = env.get("TWITCH_CLIENT_SECRET", "").strip()

    validator = None
    if client_id and client_secret:
        token = mint_twitch_app_token(client_id, client_secret)
        validator = lambda logins: validate_twitch_logins(logins, client_id, token)

    new_rotation, fell_back = select_rotation(candidates, config, validator=validator)
    updated = ChannelsConfig(
        blacklist_agencies=config.blacklist_agencies,
        blacklist_talent_aliases=config.blacklist_talent_aliases,
        whitelist_indies=config.whitelist_indies,
        active_rotation=new_rotation,
    )
    if not args.dry_run:
        tmp = args.config.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(updated.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.config)

    mode = "fallback -> whitelist_indies" if fell_back else "validated candidates"
    print(f"Weekly VTuber sync ({mode}): active_rotation = {new_rotation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
