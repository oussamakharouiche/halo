#!/usr/bin/env python3
"""Check cards for internal consistency before anyone trains or evaluates on them.

    python scripts/validate_cards.py tests/fixtures/cards            # a folder of .txt cards
    python scripts/validate_cards.py data/gen/train.jsonl --batch    # also run batch-level balance checks

Exit code 1 if any card has an error, so it can gate a CI job or a Makefile target.
"""

from __future__ import annotations

import argparse
import sys

import _common  # noqa: F401  (puts the repo on sys.path)

from auditor.card import load_cards
from auditor.validate import check_batch, check_card


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="card folders, .txt files or .jsonl files with id/card")
    ap.add_argument("--batch", action="store_true", help="also check class balance and surface-cue leaks")
    ap.add_argument("--tokenizer", help="HF tokenizer name for exact token counts (default: chars/3.6 estimate)")
    ap.add_argument("--token-cap", type=int, default=3500)
    ap.add_argument("--warnings", action="store_true", help="print warnings as well as errors")
    args = ap.parse_args()

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer  # optional dependency

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cards = load_cards(args.paths)
    n_err = n_warn = 0
    for card in cards:
        for issue in check_card(card, tokenizer=tok, token_cap=args.token_cap):
            if issue.severity == "error":
                n_err += 1
                print(issue)
            else:
                n_warn += 1
                if args.warnings:
                    print(issue)
    if args.batch:
        for issue in check_batch(cards):
            print(issue)
            n_err += issue.severity == "error"
    print(f"\n{len(cards)} cards, {n_err} errors, {n_warn} warnings")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
