#!/usr/bin/env python3
"""Import a card set where each card_NN.txt has no GOLD line and its gold sits in gold/card_NN.txt (Eliot's layout).

    python scripts/import_cards.py <src_folder> --out data/handmade        # src has card_NN.txt and gold/card_NN.txt
    python scripts/import_cards.py <src_folder>/real --out data/real_adapted

Writes <out>/cards/card_NN.txt (copied, line endings normalised) and <out>/gold.jsonl ({"id","gold","gold_text"}).
Refuses a card with no gold file, a gold file with no or several \\boxed{}, or a card that still carries a GOLD line.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import _common  # noqa: F401

from auditor.card import parse_card
from auditor.labels import parse_label


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    cards = sorted(src.glob("card_*.txt"))
    if not cards:
        print(f"no card_*.txt in {src}", file=sys.stderr)
        return 2
    (out / "cards").mkdir(parents=True, exist_ok=True)
    rows, bad = [], 0
    for p in cards:
        text = p.read_text(encoding="utf-8").replace("\r\n", "\n")
        if re.search(r"^GOLD:", text, flags=re.M):
            print(f"{p.name}: card still has a GOLD line", file=sys.stderr); bad += 1; continue
        g = src / "gold" / p.name
        if not g.is_file():
            print(f"{p.name}: no gold/{p.name}", file=sys.stderr); bad += 1; continue
        gtext = g.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        boxes = re.findall(r"\\boxed\{([^{}]*)\}", gtext)
        if len(boxes) != 1:
            print(f"{p.name}: gold has {len(boxes)} \\boxed{{}}", file=sys.stderr); bad += 1; continue
        label = parse_label(boxes[0])
        parse_card(text, p.stem)  # must parse
        (out / "cards" / p.name).write_text(text, encoding="utf-8")
        rows.append({"id": p.stem, "gold": label.text, "gold_text": gtext.removeprefix("GOLD:").strip()})
    with (out / "gold.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"imported {len(rows)} cards into {out} ({bad} refused)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
