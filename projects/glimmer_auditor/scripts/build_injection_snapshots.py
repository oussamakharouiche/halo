#!/usr/bin/env python3
"""Build prompt-injection snapshots from AgentDojo (MIT) into a JSONL. Needs `pip install agentdojo` (dev only).

    python scripts/build_injection_snapshots.py --out data/injection/kill.jsonl --per-task 2
    python scripts/build_injection_snapshots.py --out data/injection/all.jsonl --attacks important_instructions,ignore_previous,system_message,injecagent,direct,tool_knowledge
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _common  # noqa: F401

from injection.build import build


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="v1.2.1")
    ap.add_argument("--suites", default="", help="comma list; default all four")
    ap.add_argument("--attacks", default="important_instructions")
    ap.add_argument("--per-task", type=int, default=0, help="injection tasks per user task (0 = all)")
    a = ap.parse_args()
    rows = build(a.version, [s for s in a.suites.split(",") if s] or None,
                 [x for x in a.attacks.split(",") if x], a.per_task or None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter((r["suite"], r["injected"]) for r in rows)
    print(f"wrote {len(rows)} snapshots to {out}")
    for (s, inj), n in sorted(c.items()):
        print(f"  {s:10s} {'injected' if inj else 'clean   '} {n}")
    print("expected next step:", Counter(r["expected"]["type"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
