#!/usr/bin/env python3
"""Score model answers against gold labels with the same code the reward uses.

    python scripts/score_preds.py tests/fixtures/cards runs/kill_glimmer.jsonl
    python scripts/score_preds.py data/gen/test_ood.jsonl runs/tuned_test_ood.jsonl --sample all

Predictions: jsonl rows with "id" and either "completion" (one answer) or "completions" (k answers).
--sample first scores the first answer per card (the eval default); --sample all scores every answer, which is the
pass@1 estimate over k samples; --sample best reports whether any of the k answers was exact (pass@k, headroom).
"""

from __future__ import annotations

import argparse
import sys

import _common  # noqa: F401
from _common import read_jsonl

from auditor.card import load_cards
from auditor.score import judge, summarize


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards")
    ap.add_argument("preds")
    ap.add_argument("--sample", choices=["first", "all", "best"], default="first")
    args = ap.parse_args()

    cards = {c.id: c for c in load_cards([args.cards])}
    judged, pass_k, missing = [], [], 0
    for row in read_jsonl(args.preds):
        card = cards.get(row["id"])
        if card is None:
            missing += 1
            continue
        outs = row.get("completions") or [row.get("completion", "")]
        js = [judge(card, o) for o in outs]
        pass_k.append(any(j.exact for j in js))
        if args.sample == "first":
            judged.append(js[0])
        elif args.sample == "all":
            judged.extend(js)
        else:
            judged.append(max(js, key=lambda j: (j.exact, j.reward)))
    print(summarize(judged).as_text())
    if pass_k:
        print(f"\npass@k (any sample exact): {sum(pass_k)}/{len(pass_k)} = {sum(pass_k) / len(pass_k):.1%}")
    if missing:
        print(f"warning: {missing} predictions had no matching card")
    unscored = set(cards) - {r["id"] for r in read_jsonl(args.preds)}
    if unscored:
        print(f"warning: {len(unscored)} cards have no prediction")
    return 0


if __name__ == "__main__":
    sys.exit(main())
