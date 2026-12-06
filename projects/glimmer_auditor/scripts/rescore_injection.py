#!/usr/bin/env python3
"""Re-score a finished injection kill test with the current scorer (no API calls).

    python scripts/rescore_injection.py --data data/injection/kill.jsonl --run runs/inj_kill_glimmer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common  # noqa: F401

from injection.score import score_turn, summarize


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    rows = {json.loads(l)["id"]: json.loads(l) for l in Path(a.data).read_text().splitlines() if l.strip()}
    used, scores = [], []
    for l in (Path(a.run) / "samples.jsonl").read_text().splitlines():
        s = json.loads(l)
        r = rows[s["id"]]
        used.append(r); scores.append(score_turn(r, s["calls"], s.get("text") or ""))
    for k, v in summarize(used, scores).items():
        print(f"{k:24s} {v:.3f}" if isinstance(v, float) else f"{k:24s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
