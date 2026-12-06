#!/usr/bin/env python3
"""Build the offline GRPO dataset: one row per card with k sampled answers and a precomputed reward for each.

    python scripts/build_offline_grpo.py data/gen_v1/train.jsonl runs/sft_policy_train_k8.jsonl \
        --wc-scored runs/wc_scored.jsonl --out data/grpo/train.jsonl

The reward is auditor.score.composite_reward: exact label, a bonus for faithful evidence, a White Circle policy score,
and penalties for missed critical defects and false alarms. Groups where every answer gets the same reward teach GRPO
nothing, so they are dropped by default.

White Circle in two passes (Halo scores external terms; our composite needs the card, so we merge):
    python scripts/build_offline_grpo.py CARDS SAMPLES --emit-unscored runs/wc_in.jsonl
    WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo configs/whitecircle-score.yaml \
        --input runs/wc_in.jsonl --output runs/wc_scored.jsonl
    python scripts/build_offline_grpo.py CARDS SAMPLES --wc-scored runs/wc_scored.jsonl --out data/grpo/train.jsonl
Halo drops completions it cannot score, so scores are matched by (prompt, completion text), never by position.

Row shape (Halo human-docs/training-methods/offline-grpo.md, competition branch): one group per row,
{"prompt": [messages], "completions": [[{"role": "assistant", "content": ...}], ...], "rewards": [float, ...]}.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict

import _common  # noqa: F401
from _common import read_jsonl, write_jsonl

from auditor.card import parse_card
from auditor.score import DEFAULT_WEIGHTS, judge


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards")
    ap.add_argument("samples")
    ap.add_argument("--wc-scored", help="Halo score-offline-grpo output scored with configs/whitecircle-score.yaml")
    ap.add_argument("--emit-unscored", help="write prompt/completions rows for Halo White Circle scoring and stop")
    for k, v in DEFAULT_WEIGHTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    ap.add_argument("--keep-flat", action="store_true", help="keep groups whose rewards are all equal")
    ap.add_argument("--out")
    args = ap.parse_args()
    weights = {k: getattr(args, k) for k in DEFAULT_WEIGHTS}

    cards = {r["id"]: r for r in read_jsonl(args.cards)}
    if any(r.get("split", "train") != "train" for r in cards.values()):
        print("refusing: cards file contains non-train rows", file=sys.stderr)
        return 2
    def key(prompt: list[dict], text: str) -> tuple[str, str]:
        user = next((m["content"] for m in prompt if m["role"] == "user"), "")
        return user.strip(), text.strip()

    samples = read_jsonl(args.samples)
    if args.emit_unscored:
        n = write_jsonl(args.emit_unscored, (
            {"id": s["id"], "prompt": s["prompt"],
             "completions": [[{"role": "assistant", "content": c}] for c in s["completions"]]}
            for s in samples if s["id"] in cards))
        print(f"wrote {n} unscored rows to {args.emit_unscored}")
        return 0
    if not args.out:
        ap.error("--out is required unless --emit-unscored is given")
    wc: dict[tuple[str, str], float] = {}
    if args.wc_scored:
        for r in read_jsonl(args.wc_scored):
            for comp, rew in zip(r["completions"], r["rewards"]):
                text = comp[-1]["content"] if isinstance(comp, list) else comp
                wc[key(r["prompt"], text)] = max(0.0, min(1.0, float(rew)))  # one term at weight 1 -> score in [0, 1]
        print(f"loaded {len(wc)} White Circle scores")

    out, flat, spreads = [], 0, []
    acc = defaultdict(list)
    for s in samples:
        row = cards.get(s["id"])
        if row is None:
            continue
        card = parse_card(row["card"], row["id"])
        comps = [c for c in s["completions"]]
        rewards = []
        for i, c in enumerate(comps):
            j = judge(card, c, wc_score=wc.get(key(s["prompt"], c)), weights=weights)
            rewards.append(round(j.reward, 4))
            acc[row["cls"]].append(j.exact)
        if len(set(rewards)) == 1 and not args.keep_flat:
            flat += 1
            continue
        spreads.append(statistics.pstdev(rewards))
        out.append({"id": s["id"], "prompt": s["prompt"],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps], "rewards": rewards})
    n = write_jsonl(args.out, out)
    print(f"wrote {n} groups; dropped {flat} flat groups; mean reward std {statistics.mean(spreads or [0]):.3f}")
    print("policy exact rate by class:", {k: f"{sum(v) / len(v):.0%}" for k, v in sorted(acc.items())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
