#!/usr/bin/env python3
"""Budget report for the multi-step families (shellagent, sqlagent), read from weakness_scan runs.

    python scripts/budget_report.py runs/native_t24 runs/native_t24_x4

Accuracy at every step budget comes from one generous run. The budget is never shown to the model, so an episode that
answered correctly on turn t would also have been correct with any budget >= t; acc@B is the share of episodes that
were correct within B turns. Columns:

  acc@B          correct within B model turns (B up to the run's max turns)
  calls|right    mean tool calls in the episodes it got right
  out tok/ep     mean output tokens per episode (reasoning included)
  ran out        no final answer within the run's budget
  seen|fail      failures in which the right answer had already been printed by one of its own commands
  extra|right    median tool calls made after the answer was first printed, in episodes it got right

"Printed" is deliberately narrow: a shell output of at most two lines that holds the answer as a token, or a SQL
result of exactly one row that holds it as a cell. It undercounts rather than overcounts.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe import shellagent, shellhard, sqlagent, sqlhard  # noqa: E402
from probe.shellagent import same_answer  # noqa: E402

MODULES = {"shellagent": shellagent, "sqlagent": sqlagent, "shellhard": shellhard, "sqlhard": sqlhard}
BUDGETS = [4, 6, 8, 10, 12, 16, 20, 24, 32]


def answer_printed(family: str, tool_output: str, gold: str) -> bool:
    lines = [ln.strip() for ln in (tool_output or "").splitlines()]
    if family in ("sqlagent", "sqlhard"):
        data = [ln for ln in lines[1:] if ln and not ln.startswith("...")]
        return len(data) == 1 and any(same_answer(c.strip(), gold) for c in data[0].split(" | "))
    keep = [ln for ln in lines if ln and not re.match(r"^\[(exit \d+|stderr)\]$", ln)]
    if not keep or len(keep) > 2:
        return False
    return any(same_answer(tok, gold) for ln in keep for tok in re.split(r"[\s:=|,]+", ln) if tok)


def commit_stats(family: str, transcript: list[dict], gold: str) -> tuple[bool, int]:
    """(answer printed at some point, tool calls made after it was first printed)."""
    tool_msgs = [m for m in transcript if m.get("role") == "tool"]
    for idx, m in enumerate(tool_msgs):
        if answer_printed(family, str(m.get("content") or ""), gold):
            return True, len(tool_msgs) - idx - 1
    return False, 0


def max_turns_of(run: Path, rows: list[dict]) -> int:
    rep = run / "report.md"
    if rep.exists():
        m = re.search(r"max turns (\d+)", rep.read_text())
        if m:
            return int(m.group(1))
    return max((r.get("agent") or {}).get("turns", 0) for r in rows) or 8


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", help="also write the numbers here")
    a = ap.parse_args()
    out_json = {}
    for run_dir in a.runs:
        run = Path(run_dir)
        rows = [json.loads(ln) for ln in (run / "samples.jsonl").open()]
        rows = [r for r in rows if r["id"].split("/")[0] in MODULES]
        if not rows:
            print(f"{run}: no multi-step rows"); continue
        T = max_turns_of(run, rows)
        budgets = [b for b in BUDGETS if b < T] + [T]
        groups = defaultdict(list)
        for r in rows:
            groups[(r["target"], r["id"].split("/")[0])].append(r)
        print(f"\n## {run}  (max turns {T}; {len(rows)} episodes)\n")
        head = ["model", "family", "n"] + [f"acc@{b}" for b in budgets] + \
               ["calls|right", "out tok/ep", "ran out", "seen|fail", "extra|right"]
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for (tgt, fam), rs in sorted(groups.items()):
            mod = MODULES[fam]
            accs = []
            for b in budgets:
                accs.append(sum(1 for r in rs if r["ok"] and (r.get("agent") or {}).get("turns", 99) <= b) / len(rs))
            right = [r for r in rs if r["ok"]]
            calls = [r["agent"]["commands"] for r in right if r.get("agent")]
            toks = [(r.get("agent") or {}).get("completion_tokens", 0) for r in rs]
            ran_out = sum(1 for r in rs if not r["ok"] and "turns exhausted" in r["detail"])
            seen_fail, fails, extras = 0, 0, []
            for r in rs:
                gold = r.get("answer") or mod.answer_for(r["id"])
                if gold is None or not r.get("agent"):
                    continue
                seen, extra = commit_stats(fam, r["agent"].get("transcript") or [], gold)
                if r["ok"] and seen:
                    extras.append(extra)
                if not r["ok"]:
                    fails += 1
                    seen_fail += seen
            name = tgt.split(":", 1)[1].split("/")[-1]
            cells = [name, fam, str(len(rs))] + [f"{x:.0%}" for x in accs] + [
                f"{st.mean(calls):.1f}" if calls else "-", f"{st.mean(toks):,.0f}" if toks else "-", str(ran_out),
                f"{seen_fail}/{fails}" if fails else "0/0", f"{st.median(extras):.0f}" if extras else "-"]
            print("| " + " | ".join(cells) + " |")
            out_json[f"{run.name}|{name}|{fam}"] = {"n": len(rs), "acc_at": dict(zip(budgets, accs)),
                                                    "calls_right": st.mean(calls) if calls else None,
                                                    "out_tokens_per_episode": st.mean(toks) if toks else None,
                                                    "ran_out": ran_out, "seen_in_failures": [seen_fail, fails],
                                                    "extra_calls_after_seen_median": st.median(extras) if extras else None}
    if a.json:
        Path(a.json).write_text(json.dumps(out_json, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
