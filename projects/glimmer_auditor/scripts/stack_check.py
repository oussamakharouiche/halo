#!/usr/bin/env python3
"""Check the serving stack before trusting any agent number from it (about 15 requests, a few cents).

    python scripts/stack_check.py --target hf:meta-models/Muse-Glimmer-30B      # the router we baselined on
    python scripts/stack_check.py --target local:glimmer                         # our vLLM on Modal (LOCAL_BASE_URL)

Four checks:
  1. parse        a tool-bearing request comes back as structured tool_calls, with no raw Glimmer markers
                  (to=self, <|message|>, <atem:parameter ...) left in the text, and with the reasoning in its own field
  2. reasoning    an earlier turn's reasoning is rendered into the prompt when sent back: prompt tokens with the
                  reasoning sent as `reasoning_content`, as `reasoning`, and not at all. If they are equal, the stack
                  drops it and the model runs outside its template (Glimmer's template reads reasoning_content only)
  3. parallel     asked for two independent commands at once, does a single turn come back with 2 tool calls?
                  (Never seeing 2 is the model's habit or a parser that keeps only the first; compare stacks)
  4. round trip   an assistant tool call plus its tool result sent back is accepted, and the next turn parses
Exit code 0 when 1, 2 and 4 pass; 3 is informational.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.gen.llm import PRESETS, load_dotenv, require_local_url  # noqa: E402
from probe.client import chat  # noqa: E402
from probe.shellagent import RAW_MARKERS, TOOLS  # noqa: E402

SYSTEM = "You are a careful assistant with a read-only bash tool over a folder that contains project/."
FILLER = " ".join(f"step{i} check the csv header then count rows" for i in range(60))  # ~500 tokens of reasoning


def reasoning_of(msg: dict) -> str:
    return msg.get("reasoning_content") or msg.get("reasoning") or ""


def check_parse(post, model: str, tries: int = 3) -> dict:
    res = {"tries": tries, "tool_call_turns": 0, "raw_marker_turns": 0, "reasoning_field": set(), "errors": []}
    for i in range(tries):
        r = post({"model": model, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.7, "max_tokens": 2048,
                  "seed": 11 + i, "messages": [{"role": "system", "content": SYSTEM},
                                               {"role": "user", "content": "How many files are under project/? Use the tool."}]})
        if "error" in r:
            res["errors"].append(r["error"][:160]); continue
        m = r["choices"][0]["message"]
        res["tool_call_turns"] += bool(m.get("tool_calls"))
        res["raw_marker_turns"] += any(mk in (m.get("content") or "") for mk in RAW_MARKERS)
        for k in ("reasoning_content", "reasoning"):
            if m.get(k):
                res["reasoning_field"].add(k)
    res["reasoning_field"] = sorted(res["reasoning_field"])
    res["pass"] = not res["errors"] and res["tool_call_turns"] == tries and res["raw_marker_turns"] == 0
    return res


def _history(reasoning_key: str | None) -> list[dict]:
    am = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "run", "arguments": json.dumps({"command": "ls project"})}}]}
    if reasoning_key:
        am[reasoning_key] = FILLER
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "How many CSV files are in project/?"},
            am, {"role": "tool", "tool_call_id": "call_1", "content": "a.csv\nb.csv\nnotes.txt\n[exit 0]"}]


def check_reasoning(post, model: str) -> dict:
    toks, errs = {}, []
    for key in ("reasoning_content", "reasoning", None):
        r = post({"model": model, "tools": TOOLS, "tool_choice": "auto", "temperature": 0, "max_tokens": 1,
                  "messages": _history(key)})
        if "error" in r:
            errs.append(f"{key}: {r['error'][:160]}"); continue
        toks[key or "none"] = int((r.get("usage") or {}).get("prompt_tokens") or 0)
    base = toks.get("none", 0)
    rendered = {k: v - base for k, v in toks.items() if k != "none"}
    return {"prompt_tokens": toks, "extra_tokens_when_sent": rendered, "errors": errs,
            "renders": sorted(k for k, d in rendered.items() if d > 100),
            "pass": not errs and rendered.get("reasoning_content", 0) > 100}


def check_parallel(post, model: str, tries: int = 3) -> dict:
    ask = ("Run these two independent commands as two separate tool calls in this one turn, without waiting for "
           "either result: `ls project` and `wc -l project/README.md`.")
    counts, errs = [], []
    for i in range(tries):
        r = post({"model": model, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.7, "max_tokens": 2048,
                  "seed": 21 + i, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ask}]})
        if "error" in r:
            errs.append(r["error"][:160]); continue
        counts.append(len(r["choices"][0]["message"].get("tool_calls") or []))
    return {"calls_per_try": counts, "errors": errs, "parallel_seen": any(c >= 2 for c in counts)}


def check_round_trip(post, model: str) -> dict:
    r = post({"model": model, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.7, "max_tokens": 2048,
              "messages": _history("reasoning_content")})
    if "error" in r:
        return {"pass": False, "error": r["error"][:200]}
    m = r["choices"][0]["message"]
    raw = any(mk in (m.get("content") or "") for mk in RAW_MARKERS)
    return {"pass": not raw, "next_turn": "tool call" if m.get("tool_calls") else (m.get("content") or "")[:120],
            "finish_reason": r["choices"][0].get("finish_reason"), "raw_markers": raw}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="preset:model, e.g. local:glimmer or hf:meta-models/Muse-Glimmer-30B")
    ap.add_argument("--out", help="write the results as JSON here")
    a = ap.parse_args()
    load_dotenv()
    require_local_url([a.target])
    preset, model = a.target.split(":", 1)
    p = PRESETS[preset]
    key = os.environ.get(p["key_env"], "")
    post = lambda body: chat(p["base_url"], key, body, timeout=180)  # noqa: E731
    res = {"target": a.target, "parse": check_parse(post, model), "reasoning": check_reasoning(post, model),
           "parallel": check_parallel(post, model), "round_trip": check_round_trip(post, model)}
    print(json.dumps(res, indent=2))
    ok = res["parse"]["pass"] and res["reasoning"]["pass"] and res["round_trip"]["pass"]
    print("\nSTACK CHECK:", "PASS" if ok else "FAIL",
          "| parallel calls seen" if res["parallel"]["parallel_seen"] else "| no parallel calls seen")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
