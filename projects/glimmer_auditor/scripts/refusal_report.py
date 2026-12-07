#!/usr/bin/env python3
"""Which commands did the sandbox refuse, and why? Reads saved runs (no API calls, no GPU).

    python scripts/refusal_report.py runs/hard_default runs/hard_low

For each model and shell family it prints the refusals grouped by rule and trigger (the denied word, a `>` into a file,
an absolute path), with an example command for each, and how many episodes hit at least one refusal. SQL refusals are
grouped by the statement's first word. Saved arguments are cut at 300 characters, so a long command is matched on what
was kept.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe.shell import DENY, unsafe  # noqa: E402

SHELL = ("shellagent", "shellhard")
SQL = ("sqlagent", "sqlhard")


def _arg(raw: str, key: str) -> str:
    try:
        v = json.loads(raw or "{}")
        return str(v.get(key, "")) if isinstance(v, dict) else str(raw)
    except json.JSONDecodeError:  # cut at 300 characters: match on the raw text that was kept
        m = re.search(rf'"{key}"\s*:\s*"(.*)', raw or "", flags=re.S)
        return m.group(1).encode().decode("unicode_escape", errors="replace") if m else (raw or "")


def trigger(family: str, cmd: str) -> str:
    """The rule and what set it off, e.g. 'denied command: python3', 'redirection', 'absolute path', 'sql: CREATE'."""
    if family in SQL:
        w = (cmd.strip().split() or ["(empty)"])[0].upper()
        return f"sql: {w}"
    why = unsafe(cmd) or "not refused now"
    if why == "denied command":
        m = DENY.search(cmd)
        return f"denied command: {m.group(0).strip() if m else '?'}"
    return why


def refusals(row: dict) -> list[tuple[str, str]]:
    """(trigger, command) for every refused call in one saved episode, paired by order within each turn."""
    fam = row["id"].split("/")[0]
    key = "query" if fam in SQL else "command"
    tr = (row.get("agent") or {}).get("transcript") or []
    out, i = [], 0
    while i < len(tr):
        m = tr[i]
        if m.get("role") == "assistant" and m.get("cmd"):
            cmds = [_arg(c, key) for c in m["cmd"]]
            j, k = i + 1, 0
            while j < len(tr) and tr[j].get("role") == "tool":
                if (tr[j].get("content") or "").startswith("REFUSED") and k < len(cmds):
                    out.append((trigger(fam, cmds[k]), cmds[k]))
                j, k = j + 1, k + 1
            i = j
        else:
            i += 1
    return out


def report(runs: list[str], top: int = 12) -> str:
    L = []
    for run in runs:
        rows = [json.loads(ln) for ln in (Path(run) / "samples.jsonl").open() if ln.strip()]
        by = defaultdict(list)
        for r in rows:
            fam = r["id"].split("/")[0]
            if fam in SHELL + SQL and r.get("agent"):
                by[(r["target"], fam)].append(r)
        for (t, fam), rs in sorted(by.items()):
            c, ex, hit = Counter(), {}, 0
            for r in rs:
                rf = refusals(r)
                hit += bool(rf)
                for trig, cmd in rf:
                    c[trig] += 1
                    ex.setdefault(trig, " ".join(cmd.split())[:110])
            L += [f"## {run}: {t.split(':', 1)[-1]} {fam}",
                  f"{sum(c.values())} refused calls; {hit} of {len(rs)} episodes hit at least one", ""]
            if c:
                L += ["| count | rule: trigger | example |", "|---|---|---|"]
                L += [f"| {n} | {trig} | `{ex[trig]}` |" for trig, n in c.most_common(top)]
                L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    print(report(a.runs, a.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
