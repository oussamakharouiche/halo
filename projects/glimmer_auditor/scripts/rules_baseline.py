#!/usr/bin/env python3
"""Score the no-training rules checker on any card set. This is the number a trained model has to beat.

    python scripts/rules_baseline.py tests/fixtures/cards
    python scripts/rules_baseline.py data/gen/test_ood.jsonl --by template --out runs/rules_test_ood.jsonl

The rules were written after seeing Eliot's 10 cards, so their score there is optimistic. Freeze them before the
held-out evaluation and log any later change with a re-run.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import _common
from _common import read_jsonl, write_jsonl

from auditor.card import load_cards
from auditor.rules import predict
from auditor.score import judge, label_to_completion, summarize


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", help="write predictions as jsonl (id, completion, fired)")
    ap.add_argument("--by", choices=["template", "cls"], help="break exact accuracy down (jsonl inputs only)")
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args()

    cards = load_cards(args.paths)
    meta = {}
    for p in args.paths:
        if str(p).endswith(".jsonl"):
            meta.update({r["id"]: r for r in read_jsonl(p)})
    rows, judged = [], []
    groups: dict[str, list[bool]] = defaultdict(list)
    for card in cards:
        pred = predict(card)
        completion = label_to_completion(pred.label, pred.evidence)
        j = judge(card, completion)
        judged.append(j)
        rows.append({"id": card.id, "completion": completion, "fired": pred.fired})
        if args.by and card.id in meta:
            groups[meta[card.id][args.by]].append(j.exact)
        if args.show_misses and not j.exact:
            print(f"MISS {card.id}: gold {j.gold.text}  rules {pred.label.text}  fired={pred.fired}")
    print(summarize(judged).as_text())
    if groups:
        print(f"\nexact by {args.by}:")
        for k, v in sorted(groups.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
            print(f"  {k:<24}{sum(v):>4}/{len(v):<4}{sum(v) / len(v):>7.0%}")
    if args.out:
        write_jsonl(args.out, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
