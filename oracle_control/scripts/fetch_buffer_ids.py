#!/usr/bin/env python3
"""One-time helper to fetch BUFFER_ORG_ID and connected YouTube/TikTok BUFFER_CHANNEL_IDS.

Usage:
    BUFFER_API_KEY=your_token python3 oracle_control/scripts/fetch_buffer_ids.py
    # or:
    python3 oracle_control/scripts/fetch_buffer_ids.py --api-key your_token
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

BUFFER_GRAPHQL_URL = "https://api.buffer.com"

# Buffer's GraphQL API exposes organizations and their connected channels.
ORG_AND_CHANNELS_QUERY = """
query FetchOrgAndChannels {
  account {
    organizations {
      id
      name
      channels {
        id
        name
        service
        displayName
      }
    }
  }
}
"""


@dataclass(frozen=True)
class BufferChannel:
    channel_id: str
    service: str
    name: str


@dataclass(frozen=True)
class BufferOrg:
    org_id: str
    name: str
    channels: list[BufferChannel]


def fetch_buffer_orgs(api_key: str, *, endpoint: str = BUFFER_GRAPHQL_URL, timeout: int = 30) -> list[BufferOrg]:
    """Query Buffer's GraphQL API for organizations and their connected channels."""
    if not api_key.strip():
        raise ValueError("BUFFER_API_KEY must be non-empty")
    payload = json.dumps({"query": ORG_AND_CHANNELS_QUERY}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Buffer GraphQL HTTP {e.code}: {detail}") from e

    if body.get("errors"):
        raise RuntimeError(f"Buffer GraphQL errors: {json.dumps(body['errors'])}")

    orgs_raw = ((body.get("data") or {}).get("account") or {}).get("organizations") or []
    orgs: list[BufferOrg] = []
    for o in orgs_raw:
        channels = [
            BufferChannel(
                channel_id=str(ch.get("id") or ""),
                service=str(ch.get("service") or "").lower(),
                name=str(ch.get("displayName") or ch.get("name") or ""),
            )
            for ch in (o.get("channels") or [])
            if ch.get("id")
        ]
        if o.get("id"):
            orgs.append(BufferOrg(org_id=str(o["id"]), name=str(o.get("name") or ""), channels=channels))
    return orgs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch Buffer Organization ID and YouTube/TikTok Channel IDs.")
    parser.add_argument("--api-key", default=os.environ.get("BUFFER_API_KEY", ""), help="Buffer API token")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args(argv)

    if not args.api_key.strip():
        print("Error: pass --api-key or set BUFFER_API_KEY in the environment.", file=sys.stderr)
        return 1

    orgs = fetch_buffer_orgs(args.api_key)
    if args.json:
        print(json.dumps([
            {
                "org_id": o.org_id,
                "name": o.name,
                "channels": [{"id": c.channel_id, "service": c.service, "name": c.name} for c in o.channels],
            }
            for o in orgs
        ], indent=2))
        return 0

    if not orgs:
        print("No Buffer organizations returned for this API key.")
        return 0

    for org in orgs:
        print(f"Organization: {org.name}")
        print(f"  BUFFER_ORG_ID={org.org_id}")
        video_ids: list[str] = []
        for ch in org.channels:
            marker = ""
            if ch.service in ("youtube", "tiktok"):
                video_ids.append(ch.channel_id)
                marker = "  <-- Shorts/TikTok"
            print(f"  - [{ch.service}] {ch.name}: {ch.channel_id}{marker}")
        if video_ids:
            print(f"  BUFFER_CHANNEL_IDS={','.join(video_ids)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
