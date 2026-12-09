#!/usr/bin/env python3
"""Glimmer's free reasoning dial against our adapters, and what the model does after the answer is on screen.

    python scripts/dial_report.py --root runs/dev-12-13 --tags sft-v3,rft-r2,grpo-a,grpo-wc

Exploratory (registered Dec 8, 23:30 IST, claude/stage-b-2026-12-08.md); dev seeds only, never the held-out set.
Reads the rows `final_eval.py` already wrote under <root>: base/ (base default = high, low, low + batch),
dial/ (base medium and xhigh, from `final_eval.py run --dev --part dial`) and each adapter's part (its default and
low). No server is needed.

Two tables, written to <root>/dial-report.md (and .json):
1. The dial: per setting, the 4-family mean of acc@8 and output tokens per task, then per family acc@8, final
   accuracy (acc@24 for the easy families, acc@32 for the hard ones), wrong answers and tokens.
2. After the answer appeared: for every episode whose own command output at some point showed the right answer,
   how many more model turns and tool calls it spent before answering, and how often it never answered (ran out)
   or answered wrong after seeing it.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe import shellagent, shellhard, sqlagent, sqlhard  # noqa: E402
from scripts.budget_report import answer_printed  # noqa: E402

MODULES = {"shellagent": shellagent, "sqlagent": sqlagent, "shellhard": shellhard, "sqlhard": sqlhard}
FAMILIES = ["shellagent", "sqlagent", "shellhard", "sqlhard"]
FINAL = {"shellagent": 24, "sqlagent": 24, "shellhard": 32, "sqlhard": 32}
BASE = {"local:glimmer@low": "base low", "local:glimmer@medium": "base medium", "local:glimmer": "base high (default)",
        "local:glimmer@xhigh": "base xhigh", "local:glimmer@low+batch": "base low + batch"}
BASE_ORDER = list(BASE.values())
PEER_NAMES = {"qwen": "Qwen3.8-27B", "qwen36": "Qwen3.6-27B", "gemma4": "Gemma 4 31B", "gemma4moe": "Gemma 4 26B-A4B",
              "inkling": "Inkling 2 Mini"}
PEER = {f"local:{k}": f"{v} default (untuned)" for k, v in PEER_NAMES.items()}
PEER_DIRS = ["peer"] + [f"peer-{k}" for k in PEER_NAMES if k != "qwen"]
JOBS = ("easy_s1", "hard_s1")


def _rows(path: Path) -> list[dict]:
    for name in ("samples.jsonl", "samples.partial.jsonl"):
        f = path / name
        if f.exists():
            return [json.loads(ln) for ln in f.open(encoding="utf-8") if ln.strip()]
    return []


def load(root: Path, tags: list[str], trained: str = "auditor") -> tuple[dict, list[str]]:
    """setting -> family -> finished episodes; and notes on missing parts."""
    out, notes = defaultdict(lambda: defaultdict(list)), []
    labels = [("base", BASE), ("dial", BASE)] + [(d, PEER) for d in PEER_DIRS] + [(t, {f"local:{trained}": f"{t} default",
                                                       f"local:{trained}@low": f"{t} low"}) for t in tags]
    for part, label in labels:
        for job in JOBS:
            rows = _rows(root / part / job)
            if not rows and part.startswith("peer-"):
                continue   # a peer that was not run
            if not rows:
                notes.append(f"{part}/{job}: no rows")
            for r in rows:
                name = label.get(r.get("target"))
                if name and not str(r.get("detail", "")).startswith("ERROR"):
                    out[name][r["id"].split("/")[0]].append(r)
    return out, notes


def ran_out(r: dict) -> bool:
    return "turns exhausted" in str(r.get("detail", ""))


def after_answer(fam: str, r: dict) -> tuple[int, int] | None:
    """(model turns, tool calls) spent after the first command output that showed the right answer; None when no
    output ever showed it. Turns count the assistant messages after that output, the answering one excluded."""
    ag = r.get("agent") or {}
    tr = ag.get("transcript") or []
    gold = r.get("answer") or MODULES[fam].answer_for(r["id"])
    if gold is None:
        return None
    for i, m in enumerate(tr):
        if m.get("role") == "tool" and answer_printed(fam, str(m.get("content") or ""), gold):
            later = tr[i + 1:]
            turns = sum(1 for x in later if x.get("role") == "assistant")
            calls = sum(1 for x in later if x.get("role") == "tool")
            return max(turns - (1 if r["ok"] or not ran_out(r) else 0), 0), calls
    return None


def family_stats(fam: str, rs: list[dict]) -> dict:
    n = len(rs)
    turns = [(r.get("agent") or {}).get("turns", 99) for r in rs]
    right = sum(1 for r in rs if r["ok"])
    out = sum(1 for r in rs if not r["ok"] and ran_out(r))
    seen = [(r, after_answer(fam, r)) for r in rs]
    seen = [(r, s) for r, s in seen if s is not None]
    right_seen = [s for r, s in seen if r["ok"]]
    return {
        "n": n,
        "acc8": sum(1 for r, t in zip(rs, turns) if r["ok"] and t <= 8) / n,
        "final": sum(1 for r, t in zip(rs, turns) if r["ok"] and t <= FINAL[fam]) / n,
        "wrong": n - right - out, "ran_out": out,
        "tokens": st.mean(float((r.get("agent") or {}).get("completion_tokens") or 0) for r in rs),
        "seen": len(seen),
        "extra_turns_right": st.mean(t for t, _ in right_seen) if right_seen else None,
        "extra_calls_right": st.mean(c for _, c in right_seen) if right_seen else None,
        "seen_ran_out": sum(1 for r, _ in seen if not r["ok"] and ran_out(r)),
        "seen_wrong": sum(1 for r, _ in seen if not r["ok"] and not ran_out(r)),
    }


def build(root: Path, tags: list[str], trained: str = "auditor") -> tuple[str, dict]:
    data, notes = load(root, tags, trained)
    order = [s for s in BASE_ORDER + list(PEER.values()) if s in data] + [s for t in tags for s in (f"{t} default", f"{t} low") if s in data]
    stats = {s: {f: family_stats(f, data[s][f]) for f in FAMILIES if data[s].get(f)} for s in order}
    L = [f"# Glimmer's reasoning dial vs our adapters ({root})", "",
         "Exploratory; dev seeds only. acc@8: right within 8 model turns. Final accuracy: right within 24 turns "
         "(easy families) or 32 (hard ones). Base high is Glimmer's default level. Qwen's tokens use its own "
         "tokenizer, so its token column is close to, not exactly, comparable.", ""] + [f"- {n}" for n in notes]
    L += ["", "## 1. The dial", "", "| setting | families | mean acc@8 | mean output tokens / task | " +
          " | ".join(f"{f} acc@8 / final / wrong / tokens" for f in FAMILIES) + " |",
          "|" + "---|" * (4 + len(FAMILIES))]
    for s in order:
        fs = stats[s]
        cells = [f"{fs[f]['acc8']:.0%} / {fs[f]['final']:.0%} / {fs[f]['wrong']} / {fs[f]['tokens']:,.0f}"
                 if f in fs else "-" for f in FAMILIES]
        mean8 = st.mean(v["acc8"] for v in fs.values()) if fs else float("nan")
        meantok = st.mean(v["tokens"] for v in fs.values()) if fs else float("nan")
        L.append(f"| {s} | {len(fs)} | {mean8:.1%} | {meantok:,.0f} | " + " | ".join(cells) + " |")
    L += ["", "## 2. After the answer appeared on screen", "",
          "Episodes whose own command output showed the right answer at some point. Extra turns / calls: spent after "
          "that output by the episodes that then answered right. Ran out / wrong: of the episodes that saw it.", "",
          "| setting | family | n | saw the answer | extra turns (right) | extra calls (right) | then ran out | "
          "then wrong |", "|---|---|---|---|---|---|---|---|"]
    for s in order:
        for f in FAMILIES:
            v = stats[s].get(f)
            if not v:
                continue
            et = "-" if v["extra_turns_right"] is None else f"{v['extra_turns_right']:.1f}"
            ec = "-" if v["extra_calls_right"] is None else f"{v['extra_calls_right']:.1f}"
            L.append(f"| {s} | {f} | {v['n']} | {v['seen']} | {et} | {ec} | {v['seen_ran_out']} | {v['seen_wrong']} |")
    return "\n".join(L) + "\n", stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs/dev-12-13")
    ap.add_argument("--tags", default="", help="adapter tags whose rows sit under <root>, comma-separated")
    ap.add_argument("--trained", default="auditor", help="the adapter's served name")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if root.name.startswith("final") or root == Path("runs/final"):
        raise SystemExit("dial_report reads dev rows only; the held-out run is reported by final_eval.py")
    text, stats = build(root, [t for t in a.tags.split(",") if t], a.trained)
    dest = root / "dial-report.md"
    dest.write_text(text, encoding="utf-8")
    dest.with_suffix(".json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(text + f"\nwritten to {dest} (and {dest.with_suffix('.json').name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
