#!/usr/bin/env python3
"""Check the LithosAI account balance and warn before it runs dry.

The provider is a custom OpenAI-compatible endpoint configured in
~/.config/OpenBot/openbot-custom-providers-v1.json (baseUrl
https://api.lithosai.cloud/v1). Its key lives in the same file under
`providers[].secret` and is never printed by this tool.

There is no published balance API that I could confirm, so this probes a list of
plausible endpoints and reports the first that answers. If none does, it says so
plainly rather than pretending the balance is fine.

    python3 scripts/lithos_credits.py              # human readable
    python3 scripts/lithos_credits.py --json       # machine readable
    python3 scripts/lithos_credits.py --warn-below 5

Exit codes: 0 ok, 1 low balance (warn), 2 cannot determine, 3 no credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

CONFIG = Path.home() / ".config/OpenBot/openbot-custom-providers-v1.json"

# Probed in order; the first 200 with a number in it wins.
CANDIDATES = [
    "/credits",
    "/credit",
    "/balance",
    "/usage",
    "/account",
    "/account/balance",
    "/me",
    "/key",
    "/dashboard/billing/credit_grants",
    "/dashboard/billing/subscription",
]

MONEY_KEYS = (
    "balance", "credits", "credit", "remaining", "available", "total_available",
    "credit_balance", "remaining_credits", "amount", "left", "quota",
)


def load_credentials() -> tuple[str, str] | None:
    env_key = os.environ.get("LITHOS_API_KEY")
    env_url = os.environ.get("LITHOS_BASE_URL")
    if env_key:
        return env_url or "https://api.lithosai.cloud/v1", env_key
    if not CONFIG.is_file():
        return None
    try:
        data = json.loads(CONFIG.read_text())
    except Exception:
        return None
    for prov in data.get("providers", []):
        if str(prov.get("id", "")).lower() == "lithosai" or "lithos" in str(prov.get("name", "")).lower():
            key = prov.get("secret") or prov.get("apiKey") or prov.get("key")
            if key:
                return prov.get("baseUrl", "https://api.lithosai.cloud/v1").rstrip("/"), key
    return None


def get(url: str, key: str, timeout: float = 12.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "User-Agent": "openbot-lithos-credits/1",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(4000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(1500).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {e}"


def extract_number(payload: str) -> tuple[str, float] | None:
    """Find the most likely balance figure in a JSON body."""
    try:
        d = json.loads(payload)
    except Exception:
        return None

    found: list[tuple[str, float]] = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                kl = k.lower()
                if isinstance(v, (int, float)) and any(m in kl for m in MONEY_KEYS):
                    found.append((f"{path}{k}", float(v)))
                elif isinstance(v, str):
                    try:
                        f = float(v)
                        if any(m in kl for m in MONEY_KEYS):
                            found.append((f"{path}{k}", f))
                    except ValueError:
                        pass
                walk(v, f"{path}{k}.")
        elif isinstance(o, list):
            for i, v in enumerate(o[:10]):
                walk(v, f"{path}[{i}].")

    walk(d)
    if not found:
        return None
    # prefer an exact "balance"/"credits"/"remaining" name
    for want in ("balance", "credits", "remaining", "credit_balance", "total_available"):
        for name, val in found:
            if name.lower().endswith(want):
                return name, val
    return found[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warn-below", type=float, default=5.0,
                    help="warn when the balance drops below this [5.0]")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    creds = load_credentials()
    if creds is None:
        msg = "no LithosAI credentials found (env LITHOS_API_KEY or the OpenBot custom provider file)"
        print(json.dumps({"ok": False, "error": msg}) if args.json else f"UNKNOWN: {msg}")
        return 3

    base, key = creds
    tried: list[dict] = []
    for path in CANDIDATES:
        url = base + path
        status, body = get(url, key)
        tried.append({"path": path, "status": status})
        if status == 200 and body.strip():
            hit = extract_number(body)
            if hit:
                name, value = hit
                low = value < args.warn_below
                if args.json:
                    print(json.dumps({
                        "ok": True, "endpoint": path, "field": name,
                        "balance": value, "warn_below": args.warn_below, "low": low,
                        "tried": tried,
                    }))
                else:
                    state = "LOW" if low else "ok"
                    print(f"LithosAI balance: {value:g}  (field {name}, from {path})  [{state}]")
                    if low:
                        print(f"WARNING: below the {args.warn_below:g} threshold. Top up before a long run.")
                return 1 if low else 0
        # 401/403 on the first auth attempt means the key itself is rejected
        if status in (401, 403):
            tried[-1]["note"] = "auth rejected"

    if not args.json:
        print("UNKNOWN: connected to the provider but found no balance endpoint.")
        print("Probed:", ", ".join(f"{t['path']}({t['status']})" for t in tried))
        print("Set LITHOS_CREDITS_PATH once you know the right path, and I will pin it.")
    else:
        print(json.dumps({"ok": False, "error": "no balance endpoint found", "tried": tried}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
