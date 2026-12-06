#!/usr/bin/env python3
"""Check which keys in .env are set and that each one works, without printing any secret.

    python scripts/check_env.py            # set/unset + one cheap live call per key
    python scripts/check_env.py --no-call  # set/unset only
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request

import _common  # noqa: F401  (puts the project on sys.path)
from auditor.gen.llm import load_dotenv

load_dotenv()


def _get(url: str, key: str, body: dict | None = None, timeout: int = 60) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode()
            try:
                return r.status, json.loads(txt)
            except json.JSONDecodeError:
                return r.status, txt[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]
    except Exception as e:  # network, DNS, timeout
        return 0, f"{type(e).__name__}: {e}"


def mask(v: str) -> str:
    return f"set ({len(v)} chars, ends …{v[-4:]})" if v else "EMPTY"


def check_hf(key: str) -> list[str]:
    out = []
    code, who = _get("https://huggingface.co/api/whoami-v2", key)
    if code == 200 and isinstance(who, dict):
        tok = who.get("auth", {}).get("accessToken", {})
        out.append(f"whoami OK: user={who.get('name')} token={tok.get('displayName')} role={tok.get('role')}")
    else:
        out.append(f"whoami FAILED ({code}): {who}")
        return out
    body = {
        "model": os.environ.get("GEN_MODEL_HF", "meta-models/Muse-Glimmer-30B"),
        "messages": [{"role": "user", "content": "Reply with \\boxed{OK} and nothing else."}],
        "max_tokens": 512,
    }
    code, r = _get(os.environ.get("HF_ROUTER_BASE_URL", "https://router.huggingface.co/v1") + "/chat/completions", key, body, 180)
    if code == 200 and isinstance(r, dict):
        msg = r["choices"][0]["message"]
        out.append(f"Glimmer via HF router OK: provider-model={r.get('model')} reply={str(msg.get('content'))[:80]!r} usage={r.get('usage')}")
    else:
        out.append(f"Glimmer via HF router FAILED ({code}): {r}")
    return out


def check_openai_like(name: str, base: str, key: str) -> list[str]:
    code, r = _get(base.rstrip("/") + "/models", key)
    if code == 200 and isinstance(r, dict):
        ids = [m.get("id", "") for m in r.get("data", [])]
        hits = [i for i in ids if any(s in i.lower() for s in ("glimmer", "gpt-oss"))]
        return [f"{name} OK: {len(ids)} models; relevant: {hits[:6]}"]
    return [f"{name} FAILED ({code}): {r}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-call", action="store_true")
    a = ap.parse_args()
    keys = ["HF_TOKEN", "OPENROUTER_API_KEY", "NEBIUS_API_KEY", "WHITECIRCLE_API_KEY", "LOCAL_API_KEY", "WANDB_API_KEY"]
    print("== .env")
    for k in keys:
        print(f"  {k:22s} {mask(os.environ.get(k, ''))}")
    print(f"  {'HF_HOME':22s} {os.environ.get('HF_HOME', '(default ~/.cache/huggingface)')}")
    print("== Modal")
    if shutil.which("modal"):
        r = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True)
        print("  profile:", (r.stdout or r.stderr).strip() or "none: run `modal token new`")
    else:
        print("  modal CLI not installed: pip install modal && modal token new")
    if a.no_call:
        return
    if os.environ.get("HF_TOKEN"):
        print("== Hugging Face"); [print("  " + s) for s in check_hf(os.environ["HF_TOKEN"])]
    if os.environ.get("OPENROUTER_API_KEY"):
        print("== OpenRouter"); [print("  " + s) for s in check_openai_like("OpenRouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"])]
    if os.environ.get("NEBIUS_API_KEY"):
        print("== Nebius"); [print("  " + s) for s in check_openai_like("Nebius", os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1"), os.environ["NEBIUS_API_KEY"])]
    print("== White Circle: no live check yet (add when we wire the RL reward)")


if __name__ == "__main__":
    main()
