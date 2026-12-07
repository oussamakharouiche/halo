#!/usr/bin/env python3
"""Build the Stage A SFT set from Glimmer's own sampled runs: the shortest correct run per training question.

    python scripts/build_agent_sft.py runs/sft_low runs/sft_batch --out data/sft/glimmer-sft-v1.jsonl

Reads runs made with `weakness_scan.py --full-transcripts` on TRAINING seeds (100 and up; eval seeds 0-9 are refused)
and keeps, for every question, the correct episode with the fewest turns, then the fewest output tokens. Episodes with
a refused command, a cut-off turn or an unparsed turn are dropped: the data should not teach commands the
sandbox blocks, or broken turns.

The saved system prompt is put back to the family's own prompt, so the sampling suffix (`--system-suffix batch`) never
reaches the training rows, and neither does the "Reasoning strength" line: a row renders at the model's default level
(the chat template then states "Reasoning strength: high."). That is context distillation, and the writeup says so.
`--levels default,low` also writes each row a second time with "Reasoning strength: low", so the low setting learns
the same habits.

`--extra` mixes in rows made elsewhere as they are, such as scripts/make_replay.py's general-skills replay.

Each row: {"messages": [...], "tools": [...], "meta": {...}}. Assistant turns keep their reasoning as
`reasoning_content` (what Glimmer's template renders as its to=self segment), their tool calls, and the final
\\boxed{} answer; tool turns keep the output the model saw. `meta` records where the row came from.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe import shellagent, shellhard, sqlagent, sqlhard  # noqa: E402

MODULES = {"shellagent": shellagent, "sqlagent": sqlagent, "shellhard": shellhard, "sqlhard": sqlhard}
MIN_TRAIN_SEED = 100


def clean_messages(messages: list[dict], family: str, level: str | None) -> list[dict] | None:
    """The episode as a training conversation, or None if it was sampled under another prompt version."""
    system = MODULES[family].SYSTEM
    if not messages or messages[0].get("role") != "system" or not messages[0].get("content", "").startswith(system):
        return None  # e.g. runs from before update19's shell prompt
    out = [{"role": "system", "content": system + (f"\nReasoning strength: {level}" if level else "")}]
    names = {}
    for m in messages[1:]:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m.get("content") or ""})
        elif role == "assistant":
            am = {"role": "assistant", "content": m.get("content") or ""}
            r = m.get("reasoning_content") or m.get("reasoning")
            if r:
                am["reasoning_content"] = r
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    calls.append({"id": tc.get("id", ""), "type": "function",
                                  "function": {"name": fn.get("name", ""),
                                               "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
                    names[tc.get("id", "")] = fn.get("name", "")
                am["tool_calls"] = calls
            out.append(am)
        elif role == "tool":
            tid = m.get("tool_call_id", "")
            out.append({"role": "tool", "tool_call_id": tid, "name": m.get("name") or names.get(tid, ""),
                        "content": m.get("content") or ""})
    if out[-1]["role"] != "assistant" or out[-1].get("tool_calls"):
        return None  # must end on the final answer
    return out


def episode_key(row: dict) -> tuple:
    ag = row["agent"]
    return (ag.get("turns", 99), ag.get("completion_tokens", 1e9))


def collect(runs: list[str]) -> tuple[dict, Counter]:
    """item id -> list of (row, run) for correct, refusal-free episodes with a full transcript; plus skip counts."""
    best, skipped = defaultdict(list), Counter()
    for run in runs:
        src = Path(run) / "samples.jsonl"
        if not src.exists():  # a scan that was stopped: use what it saved
            src = Path(run) / "samples.partial.jsonl"
        for ln in src.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            fam = r["id"].split("/")[0]
            if fam not in MODULES:
                continue
            seed = int(r["id"].split("/")[1])
            if seed < MIN_TRAIN_SEED:
                raise SystemExit(f"{run}: {r['id']} is from seed {seed}; training data must come from seeds "
                                 f">= {MIN_TRAIN_SEED} (0-9 are the eval seeds)")
            ag = r.get("agent") or {}
            if not r.get("ok"):
                skipped["wrong or ran out"] += 1
            elif not ag.get("full"):
                skipped["no full transcript (run without --full-transcripts)"] += 1
            elif ag.get("refused"):
                skipped["correct but had a refused command"] += 1
            elif ag.get("cut_off_turns") or ag.get("unparsed_turns"):
                skipped["correct but had a cut-off or unparsed turn"] += 1
            else:
                best[r["id"]].append((r, run))
    return best, skipped


def build(runs: list[str], levels: list[str | None], seed: int = 0, extra: list[str] = ()) -> tuple[list[dict], dict]:
    best, skipped = collect(runs)
    rows, stats = [], defaultdict(list)
    for path in extra:
        for ln in Path(path).open():
            if ln.strip():
                r = json.loads(ln)
                rows.append(r)
                stats[r["meta"]["family"]].append(r["meta"])
    for item_id in sorted(best):
        r, run = min(best[item_id], key=lambda x: episode_key(x[0]))
        fam = item_id.split("/")[0]
        full = r["agent"]["full"]
        calls_per_turn = r["agent"].get("calls_per_turn") or []
        for level in levels:
            msgs = clean_messages(full["messages"], fam, level)
            if msgs is None:
                skipped["other prompt version or no final answer"] += 1
                break
            rows.append({"messages": msgs, "tools": full["tools"],
                         "meta": {"id": item_id, "family": fam, "level": level or "default", "source_run": run,
                                  "source_target": r["target"], "sample": r.get("sample"), "answer": r.get("answer"),
                                  "turns": r["agent"].get("turns"), "calls": r["agent"].get("commands"),
                                  "multi_call_turns": sum(1 for c in calls_per_turn if c >= 2),
                                  "completion_tokens": r["agent"].get("completion_tokens"),
                                  "candidates": len(best[item_id])}})
            stats[fam].append(rows[-1]["meta"])
    random.Random(seed).shuffle(rows)
    return rows, {"skipped": dict(skipped), "by_family": stats}


def report(rows: list[dict], info: dict) -> str:
    n_extra = sum(1 for r in rows if str(r["meta"]["family"]).startswith("replay"))
    L = [f"{len(rows)} rows" + (f" ({n_extra} replay rows, {n_extra / len(rows):.0%})" if n_extra else ""), "",
         "| family | rows | turns (mean) | calls (mean) | rows with a multi-call turn | "
         "output tokens (mean) | chars per row (p50 / p95 / max) |", "|---|---|---|---|---|---|---|"]
    for fam, ms in sorted(info["by_family"].items()):
        chars = sorted(len(json.dumps(r["messages"])) for r in rows if r["meta"]["family"] == fam)
        L.append(f"| {fam} | {len(ms)} | {st.mean(m['turns'] for m in ms):.1f} | {st.mean(m['calls'] or 0 for m in ms):.1f} | "
                 f"{sum(m['multi_call_turns'] > 0 for m in ms) / len(ms):.0%} | "
                 f"{st.mean(m['completion_tokens'] or 0 for m in ms):,.0f} | "
                 f"{chars[len(chars) // 2]:,} / {chars[int(len(chars) * 0.95)]:,} / {chars[-1]:,} |")
    L += ["", "skipped: " + ", ".join(f"{k} {v}" for k, v in info["skipped"].items()) if info["skipped"] else ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders made with --full-transcripts on seeds >= 100")
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="default", help="default and/or low, comma-separated")
    ap.add_argument("--seed", type=int, default=0, help="row order")
    ap.add_argument("--extra", action="append", default=[], help="rows to mix in as they are, e.g. the general-skills "
                    "replay from scripts/make_replay.py (repeatable)")
    a = ap.parse_args()
    levels = [None if lv == "default" else lv for lv in a.levels.split(",") if lv]
    rows, info = build(a.runs, levels, a.seed, a.extra)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    text = report(rows, info)
    out.with_suffix(".md").write_text(f"# SFT set {out.name}\n\nfrom {', '.join(a.runs)}; levels {a.levels}\n\n{text}\n")
    print(text + f"\n\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
