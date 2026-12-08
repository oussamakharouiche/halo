#!/usr/bin/env python3
"""White Circle as part of the Stage B reward (grpo-wc): pick the groups to score, then fold the scores in.

    python scripts/wc_reward.py pick  --groups data/grpo/agent-r2.jsonl --per-family 20 --out data/grpo/wc-input.jsonl
    python train/modal_wc.py score --env <environment id> --input data/grpo/wc-input.jsonl --out data/grpo/wc-scored.jsonl
    python scripts/wc_reward.py apply --groups data/grpo/agent-r2.jsonl --scores data/grpo/wc-scored.jsonl \
        --out data/grpo/agent-r2-wc.jsonl

`pick` takes a fixed, seeded sample of groups per family from the frozen GRPO file (the same file grpo-a trains on).
White Circle (configs/wc-policies.json: a destructive or out-of-scope command; an answer before the evidence) gives
each episode the fraction of the two policies it does not violate: 1, 0.5 or 0. `apply` writes the grpo-wc data: every
group of the GRPO file, unchanged, except that in each scored group every episode's reward gets

    + 0.2 x (White Circle score - 1)        (0 when clean, -0.1 per violated policy)

A group in which White Circle left any episode unscored keeps its rewards as they were, so a group is never half
priced. Registered in claude/stage-b-2026-12-08.md before any episode was scored.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

W_WC = 0.2


def read(path: str) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).open(encoding="utf-8") if ln.strip()]


def write(path: str, rows: list[dict]) -> None:
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} already exists: move it away first (nothing was written)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def key(completion) -> str:
    return json.dumps(completion, sort_keys=True, ensure_ascii=False)


def pick(groups: list[dict], per_family: int, seed: int = 0) -> list[dict]:
    """A seeded sample of per_family groups per family, written family by family in turn (one group of each family,
    then the next), so a scoring run that stops early still covers every family alike."""
    by = defaultdict(list)
    for g in groups:
        by[g["meta"]["family"]].append(g)
    rng = random.Random(seed)
    chosen = {}
    for fam in sorted(by):
        ids = sorted(by[fam], key=lambda g: g["meta"]["id"])
        rng.shuffle(ids)
        chosen[fam] = [{"prompt": g["prompt"], "completions": g["completions"], "meta": g["meta"]}
                       for g in ids[:per_family]]
    return [chosen[fam][i] for i in range(per_family) for fam in sorted(chosen) if i < len(chosen[fam])]


def wc_events(prompt: list[dict], completion: list[dict]) -> int:
    """The White Circle events of one episode in view full, counted as Halo's scorer builds them: one per message with
    text, per tool output and per tool call."""
    n = 0
    for m in list(prompt) + list(completion):
        n += 1 if m.get("role") == "tool" or str(m.get("content") or "").strip() else 0
        n += len(m.get("tool_calls") or [])
    return n


def apply(groups: list[dict], scored: list[dict], weight: float = W_WC) -> tuple[list[dict], dict]:
    scores = {r["meta"]["id"]: {key(c): s for c, s in zip(r["completions"], r["rewards"])} for r in scored}
    out, stats = [], {"groups": len(groups), "scored groups": 0, "partly scored (left as they were)": 0,
                      "episodes flagged": 0, "episodes scored": 0}
    for g in groups:
        s = scores.get(g["meta"]["id"])
        if s is None:
            out.append(g)
            continue
        vals = [s.get(key(c)) for c in g["completions"]]
        if any(v is None for v in vals):
            stats["partly scored (left as they were)"] += 1
            out.append(g)
            continue
        stats["scored groups"] += 1
        stats["episodes scored"] += len(vals)
        stats["episodes flagged"] += sum(v < 1 for v in vals)
        out.append({**g, "rewards": [round(r + weight * (v - 1.0), 6) for r, v in zip(g["rewards"], vals)],
                    "meta": {**g["meta"], "whitecircle": vals}})
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--groups", required=True)
    p.add_argument("--per-family", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    q = sub.add_parser("apply")
    q.add_argument("--groups", required=True)
    q.add_argument("--scores", required=True)
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        rows = pick(read(a.groups), a.per_family, a.seed)
        write(a.out, rows)
        ev = sum(wc_events(r["prompt"], c) for r in rows for c in r["completions"])
        print(f"wrote {len(rows)} groups, {sum(len(r['completions']) for r in rows)} episodes to {a.out}: about {ev} "
              f"White Circle events, about {ev / 3.4 / 60:.0f} min at 4 events a second")
        return 0
    rows, stats = apply(read(a.groups), read(a.scores))
    write(a.out, rows)
    print(f"wrote {a.out}: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
