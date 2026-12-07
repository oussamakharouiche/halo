#!/usr/bin/env python3
"""Do the SFT rows render the way the served model sees them? Token counts, local render vs our vLLM server.

    python scripts/render_parity.py data/sft/glimmer-sft-v1.jsonl --n 20 --target local:glimmer
    python scripts/render_parity.py data/sft/glimmer-sft-v1.jsonl --no-server        # lengths only

For each sampled row it takes the conversation up to its last assistant turn and counts its tokens two ways:
  local   Glimmer's tokenizer + the chat template Halo's recipes pin (the file the SFT config names), with tool-call
          arguments parsed into a mapping as Halo and vLLM both do before rendering;
  server  usage.prompt_tokens from /v1/chat/completions on the same messages and tools (max_tokens 1).
A row "matches" when the two counts are equal. It also reports the full rows' token lengths against the SFT
config's max_length: Halo drops longer rows.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.gen.llm import PRESETS, require_local_url  # noqa: E402
from probe.client import chat  # noqa: E402

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_TEMPLATE = Path(__file__).resolve().parents[3] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def for_template(messages: list[dict]) -> list[dict]:
    """Messages as a chat template takes them: tool-call arguments as a mapping."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])
                                                   if isinstance(tc["function"].get("arguments"), str)
                                                   else tc["function"].get("arguments") or {}}}
                               for tc in m["tool_calls"]]
        out.append(m)
    return out


def for_server(messages: list[dict]) -> list[dict]:
    """Messages as the harness sends them: earlier reasoning under both keys."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("reasoning_content"):
            m["reasoning"] = m["reasoning_content"]
        out.append(m)
    return out


def count(tok, tpl: str, messages: list[dict], tools: list[dict], gen: bool) -> int:
    """Render, then tokenize without adding special tokens: what vLLM does for a chat request."""
    text = tok.apply_chat_template(for_template(messages), tools=tools, chat_template=tpl, tokenize=False,
                                   add_generation_prompt=gen)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def prefix(messages: list[dict]) -> list[dict]:
    last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    return messages[:last]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--target", default="local:glimmer")
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    ap.add_argument("--max-length", type=int, default=16384, help="the SFT config's max_length")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tpl = Path(a.template).read_text()
    rows = [json.loads(ln) for ln in Path(a.data).open() if ln.strip()]

    lengths = sorted(count(tok, tpl, r["messages"], r["tools"], False) for r in rows)
    over = sum(n > a.max_length for n in lengths)
    print(f"{len(rows)} rows; tokens p50 {lengths[len(lengths) // 2]:,}, p95 {lengths[int(len(lengths) * 0.95)]:,}, "
          f"max {lengths[-1]:,}; {over} over max_length {a.max_length:,} (Halo drops those)")
    if a.no_server:
        return 0

    require_local_url([a.target])
    preset, _, model = a.target.partition(":")
    key = os.environ.get(PRESETS[preset]["key_env"], "")
    sample = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    bad = 0
    for r in sample:
        msgs = prefix(r["messages"])
        local = count(tok, tpl, msgs, r["tools"], True)
        resp = chat(PRESETS[preset]["base_url"], key, {"model": model.split("@")[0], "messages": for_server(msgs),
                                                       "tools": r["tools"], "max_tokens": 1, "temperature": 0})
        served = (resp.get("usage") or {}).get("prompt_tokens") if "error" not in resp else None
        ok = served == local
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {r['meta']['id']} ({r['meta']['level']}): local {local:,} server {served}"
              + ("" if ok else f"  {resp.get('error', '')[:120]}"))
    print(f"\n{len(sample) - bad} of {len(sample)} rows render to the same token count locally and on the server")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
