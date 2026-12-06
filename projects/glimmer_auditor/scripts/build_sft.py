#!/usr/bin/env python3
"""Build the LoRA SFT dataset (Halo `conversation_field: messages`).

Two sources, mixable:
  --from-gold       write the answer from the card's construction: REASON = the planter's rationale, EVIDENCE = the
                    planted line, box = the gold label. No model calls; every row is correct by construction.
  --samples FILE    rejection sampling: keep a sampled answer only if its label is exact AND its evidence line is
                    found in the card inside the labelled region. Only for samples from a trainable model.

    python scripts/build_sft.py data/gen_v1/train.jsonl --from-gold --out data/sft/train.jsonl
    python scripts/build_sft.py data/gen_v1/train.jsonl --samples runs/glimmer_train_k4.jsonl --from-gold \
        --max-per-card 2 --out data/sft/train.jsonl

Never pass a test split here: the script refuses rows whose split is not "train".
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter

import _common  # noqa: F401
from _common import read_jsonl, write_jsonl

from auditor.card import parse_card
from auditor.prompting import RUBRIC_VERSION, SYSTEM_PROMPT, build_messages
from auditor.score import judge


def gold_answer(row: dict) -> str:
    rationale = (row.get("meta") or {}).get("rationale") or "The run matches the task"
    ev = row.get("evidence") or "NONE"
    reason = rationale.rstrip(".") + "."
    return f"REASON: {reason}\nEVIDENCE: {ev}\n\\boxed{{{row['label']}}}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards", help="train.jsonl from generate_cards.py")
    ap.add_argument("--from-gold", action="store_true")
    ap.add_argument("--samples", help="jsonl from sample_completions.py over the same cards")
    ap.add_argument("--max-per-card", type=int, default=1, help="max accepted samples per card")
    ap.add_argument("--no-system", action="store_true", help="fold the rubric into the user turn instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not (args.from_gold or args.samples):
        ap.error("give --from-gold, --samples or both")

    rows = read_jsonl(args.cards)
    bad = [r["id"] for r in rows if r.get("split", "train") != "train"]
    if bad:
        print(f"refusing: {len(bad)} rows are not in the train split (e.g. {bad[0]})", file=sys.stderr)
        return 2
    by_id = {r["id"]: r for r in rows}
    out, stats = [], Counter()

    def messages(row: dict, answer: str) -> dict:
        msgs = build_messages(row["prompt"])
        if args.no_system:
            msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + row["prompt"].strip()}]
        return {"id": row["id"], "rubric": RUBRIC_VERSION, "cls": row["cls"], "template": row["template"],
                "messages": msgs + [{"role": "assistant", "content": answer}]}

    if args.samples:
        for s in read_jsonl(args.samples):
            row = by_id.get(s["id"])
            if row is None:
                continue
            if not s.get("trainable", True):
                stats["skipped_untrainable_model"] += 1
                continue
            card = parse_card(row["card"], row["id"])
            kept = 0
            for c in s["completions"]:
                j = judge(card, c)
                if j.exact and j.evidence_ok and kept < args.max_per_card:
                    out.append(messages(row, c.strip()))
                    kept += 1
            stats["cards_with_accepted_sample"] += kept > 0
            stats["accepted_samples"] += kept
    if args.from_gold:
        have = {r["id"] for r in out}
        for row in rows:
            if row["id"] not in have:
                out.append(messages(row, gold_answer(row)))
                stats["gold_rows"] += 1
    random.Random(args.seed).shuffle(out)
    n = write_jsonl(args.out, out)
    print(f"wrote {n} SFT rows to {args.out}; {dict(stats)}")
    print("class mix:", dict(Counter(r["cls"] for r in out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
