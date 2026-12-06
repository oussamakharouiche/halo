#!/usr/bin/env python3
"""Is Glimmer's evidence invented, or just outside the region our strict checker accepts? (no API calls)

For every sample whose verdict is exact, the quoted EVIDENCE line is checked two ways:
  in_target: verbatim inside the region the label points at (what the report's "evidence faithful" uses)
  in_card:   verbatim anywhere in the card the model was shown (a real line, so not invented)

    python scripts/evidence_audit.py --run runs/kill_real_low --cards data/real_adapted/cards --gold data/real_adapted/gold.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _common  # noqa: F401

from auditor.card import attach_gold, load_cards, load_gold
from auditor.evidence import evidence_in_card, evidence_in_target
from auditor.labels import halo_exact_match, parse_completion


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cards", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--show", type=int, default=6)
    a = ap.parse_args()
    cards = {c.id: c for c in attach_gold(load_cards(a.cards), load_gold(a.gold))}
    n_def = n_exact = in_t = in_c = 0
    outside = []
    for line in (Path(a.run) / "samples.jsonl").read_text().splitlines():
        s = json.loads(line)
        c = cards[s["id"]]
        if c.gold.cls == "CLEAN":
            continue
        n_def += 1
        txt = s.get("content") or ""
        if not halo_exact_match(txt, c.gold.text):
            continue
        n_exact += 1
        pred, ev = parse_completion(txt)
        t, k = evidence_in_target(c, pred, ev), evidence_in_card(c, ev)
        in_t += t
        in_c += k
        if k and not t:
            outside.append((c.id, c.gold.text, ev))
    pct = lambda x, n: f"{x}/{n} = {x / n:.1%}" if n else "n/a"
    print(f"defect samples: {n_def}; exact verdicts: {pct(n_exact, n_def)}")
    print(f"  evidence inside target region : {pct(in_t, n_exact)}  (joint with verdict: {pct(in_t, n_def)})")
    print(f"  evidence verbatim in the card : {pct(in_c, n_exact)}  (joint with verdict: {pct(in_c, n_def)})")
    print(f"  not found anywhere (invented or paraphrased): {pct(n_exact - in_c, n_exact)}")
    print(f"\nreal lines our strict check rejects ({len(outside)}), by gold class: {Counter(g.split(':')[0] for _, g, _ in outside)}")
    for cid, g, ev in outside[: a.show]:
        print(f"  {cid} {g}\n     quoted: {ev[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
