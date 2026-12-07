#!/usr/bin/env python3
"""Audit the harness, not the model: could our tools, sandbox or serving stack be inflating the gap?

    python scripts/harness_audit.py runs/native_t24 runs/ctrl_strength

Reads the saved runs (no API calls, no GPU) and reports per model and family:

  turns / calls        mean model turns and tool calls per episode; calls/turn and the share of turns with 2+ calls
                       (parallel calls: if a model never has them, check the parser is not dropping them)
  refused              share of calls the read-only sandbox refused, and the reasons
  tool errors          share of calls that failed (non-zero exit, timeout, SQL error)
  empty                calls with no command (missing or unreadable arguments)
  repeats              share of calls that exactly repeat an earlier call in the same episode
  bad endings          episodes that ended with neither a tool call nor a boxed answer
  raw markers          turns whose text still holds Glimmer's raw segment markers (a parser that did not run);
                       per-turn finish reasons and cut-offs too, in runs made with update15 or later
  api errors           episodes lost to an API error
  acc@8 raw / adj      acc@8, and acc@8 if every turn whose calls were all refused, failed or empty were given back.
                       If "adj" stays far below the peer, sandbox friction is not what makes the model slow.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe.shellagent import RAW_MARKERS  # noqa: E402

FAMILIES = ("shellagent", "sqlagent", "shellhard", "sqlhard")
ARG_KEY = {"shellagent": "command", "sqlagent": "query", "shellhard": "command", "sqlhard": "query"}


def call_text(family: str, raw_args: str) -> str | None:
    """The command or query inside a saved tool call's arguments; None when it cannot be read (or was cut at 300)."""
    try:
        v = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return None
    return str(v.get(ARG_KEY[family], "")) if isinstance(v, dict) else None


def outcome(family: str, out: str) -> str:
    """ok | refused | error, from a saved tool output (first 1,500 characters)."""
    o = out or ""
    if o.startswith("REFUSED"):
        return "refused"
    if family in ("sqlagent", "sqlhard"):
        return "error" if o.startswith("ERROR") else "ok"
    if o.startswith("[timeout"):
        return "error"
    m = re.search(r"\[exit (\d+)\]\s*$", o)
    return "error" if (m and m.group(1) != "0") else "ok"


def episode_stats(family: str, row: dict) -> dict:
    ag = row.get("agent") or {}
    tr = ag.get("transcript") or []
    turns, calls, multi, friction_turns, repeats, empty, refused, errors = 0, 0, 0, 0, 0, 0, 0, 0
    reasons, seen = Counter(), set()
    raw_marker_turns = 0
    i = 0
    while i < len(tr):
        m = tr[i]
        if m.get("role") != "assistant":
            i += 1
            continue
        turns += 1
        cmds = m.get("cmd") or []
        if not cmds and any(mk in (m.get("content") or "") for mk in RAW_MARKERS):
            raw_marker_turns += 1
        outs = [tr[j].get("content") or "" for j in range(i + 1, min(i + 1 + len(cmds), len(tr)))
                if tr[j].get("role") == "tool"]
        multi += len(cmds) > 1
        kinds = []
        for raw, out in zip(cmds, outs):
            calls += 1
            text = call_text(family, raw)
            kind = outcome(family, out)
            if text is not None and not text.strip():
                empty += 1
                kind = "empty"
            if kind == "refused":
                refused += 1
                r = re.search(r"\(([^)]*)\)", out)
                reasons[r.group(1) if r else out[:60]] += 1
            elif kind == "error":
                errors += 1
            key = (text or raw).strip()
            if key in seen:
                repeats += 1
            seen.add(key)
            kinds.append(kind)
        if kinds and all(k != "ok" for k in kinds):
            friction_turns += 1
        i += 1 + len(outs)
    return {"turns": ag.get("turns", turns), "calls": calls, "multi_turns": multi, "parsed_turns": turns,
            "friction_turns": friction_turns, "repeats": repeats, "empty": empty, "refused": refused,
            "errors": errors, "reasons": reasons, "raw_marker_turns": max(raw_marker_turns, ag.get("unparsed_turns", 0)),
            "cut_off_turns": ag.get("cut_off_turns", 0), "finish_reasons": ag.get("finish_reasons")}


def audit(rows: list[dict], budget: int = 8) -> dict:
    groups = defaultdict(list)
    for r in rows:
        fam = r["id"].split("/")[0]
        if fam in FAMILIES:
            groups[(r["target"], fam)].append(r)
    out = {}
    for (tgt, fam), rs in sorted(groups.items()):
        eps = [(r, episode_stats(fam, r)) for r in rs if r.get("agent")]
        api_err = sum(1 for r in rs if str(r.get("detail", "")).startswith("ERROR"))
        n = max(len(eps), 1)
        calls = sum(e["calls"] for _, e in eps) or 1
        turns = sum(e["turns"] for _, e in eps) or 1
        bad_end = sum(1 for r, _ in eps if not r["ok"] and r.get("detail", "").startswith("no boxed answer"))
        acc_raw = sum(1 for r, e in eps if r["ok"] and e["turns"] <= budget) / n
        acc_adj = sum(1 for r, e in eps if r["ok"] and e["turns"] - e["friction_turns"] <= budget) / n
        fr = Counter(f for _, e in eps for f in (e["finish_reasons"] or []))
        reasons = Counter()
        for _, e in eps:
            reasons.update(e["reasons"])
        out[(tgt, fam)] = {
            "episodes": len(eps), "api_errors": api_err,
            "turns": turns / n, "calls": calls / n, "calls_per_turn": calls / turns,
            "multi_call_turns": sum(e["multi_turns"] for _, e in eps) / turns,
            "refused": sum(e["refused"] for _, e in eps) / calls, "tool_errors": sum(e["errors"] for _, e in eps) / calls,
            "empty": sum(e["empty"] for _, e in eps) / calls, "repeats": sum(e["repeats"] for _, e in eps) / calls,
            "friction_turns": sum(e["friction_turns"] for _, e in eps) / turns,
            "bad_endings": bad_end, "raw_marker_turns": sum(e["raw_marker_turns"] for _, e in eps),
            "cut_off_turns": sum(e["cut_off_turns"] for _, e in eps), "finish_reasons": dict(fr),
            f"acc@{budget}": acc_raw, f"acc@{budget}_adj": acc_adj, "refusal_reasons": dict(reasons.most_common(4)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()
    b = a.budget
    for run in a.runs:
        rows = [json.loads(ln) for ln in (Path(run) / "samples.jsonl").open()]
        res = audit(rows, b)
        print(f"\n## {run}\n")
        head = ["model", "family", "eps", "turns", "calls", "calls/turn", "2+ call turns", "refused", "tool errors",
                "empty", "repeats", "bad endings", "raw markers", "cut off", "api errors", f"acc@{b}", f"acc@{b} adj"]
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for (tgt, fam), s in res.items():
            name = tgt.split(":", 1)[-1].split("/")[-1]
            print("| " + " | ".join([name, fam, str(s["episodes"]), f"{s['turns']:.1f}", f"{s['calls']:.1f}",
                                     f"{s['calls_per_turn']:.2f}", f"{s['multi_call_turns']:.0%}", f"{s['refused']:.1%}",
                                     f"{s['tool_errors']:.1%}", f"{s['empty']:.1%}", f"{s['repeats']:.0%}",
                                     str(s["bad_endings"]), str(s["raw_marker_turns"]), str(s["cut_off_turns"]),
                                     str(s["api_errors"]), f"{s[f'acc@{b}']:.0%}", f"{s[f'acc@{b}_adj']:.0%}"]) + " |")
        for (tgt, fam), s in res.items():
            extra = []
            if s["refusal_reasons"]:
                extra.append("refusals: " + ", ".join(f"{k} x{v}" for k, v in s["refusal_reasons"].items()))
            if s["finish_reasons"]:
                extra.append("finish reasons: " + ", ".join(f"{k or 'none'} x{v}" for k, v in s["finish_reasons"].items()))
            if extra:
                print(f"- {tgt.split(':', 1)[-1]} {fam}: " + "; ".join(extra))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
