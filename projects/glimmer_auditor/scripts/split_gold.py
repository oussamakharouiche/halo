#!/usr/bin/env python3
"""Split authored cards (with a GOLD: line) into gold-free cards plus one gold file, so no model ever sees an answer.

    python scripts/split_gold.py tests/fixtures/cards --out data/handmade

writes data/handmade/cards/card_NN.txt (no GOLD line) and data/handmade/gold.jsonl ({"id", "gold", "gold_text"}).
Authors keep writing cards with GOLD lines (the validator checks quotes against them); runs read the split copy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _common  # noqa: F401

from auditor.card import load_cards, strip_gold


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="folders or .txt files of cards that carry GOLD lines")
    ap.add_argument("--out", required=True, help="output folder: cards/ and gold.jsonl are written inside")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "cards").mkdir(parents=True, exist_ok=True)
    rows = []
    for card in load_cards(args.paths):
        if card.gold is None:
            print(f"refusing: {card.id} has no GOLD line", file=sys.stderr)
            return 2
        (out / "cards" / f"{card.id}.txt").write_text(strip_gold(card.raw), encoding="utf-8")
        rows.append({"id": card.id, "gold": card.gold.text, "gold_text": card.gold_text})
    with (out / "gold.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} gold-free cards to {out / 'cards'} and {out / 'gold.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
