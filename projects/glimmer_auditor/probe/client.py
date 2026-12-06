"""Minimal OpenAI-compatible chat client (urllib only)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def chat(base_url: str, key: str, body: dict, timeout: int = 300, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=data,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1)); continue
            return {"error": f"HTTP {e.code}: {msg}"}
        except Exception as e:  # noqa: BLE001
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1)); continue
            return {"error": f"{type(e).__name__}: {e}"}
    return {"error": "retries exhausted"}


def parse_calls(msg: dict) -> list[dict]:
    out = []
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function") or {}
        try:
            args = json.loads(f.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed": f.get("arguments")}
        out.append({"function": f.get("name"), "args": args if isinstance(args, dict) else {"_value": args}})
    return out
