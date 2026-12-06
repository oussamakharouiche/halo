#!/usr/bin/env python3
"""Show, side by side, the commands each model ran on the same item of a weakness_scan run.

    python scripts/compare_commands.py runs/native_t24 shellagent/0/3/count_all_logs
    python scripts/compare_commands.py runs/native_t24 --pick 3          # 3 items where Glimmer used the most calls
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def commands(row: dict) -> list[str]:
    out = []
    for m in (row.get("agent") or {}).get("transcript") or []:
        for c in m.get("cmd") or []:
            try:
                args = json.loads(c)
                out.append(next(iter(args.values())) if isinstance(args, dict) and args else c)
            except (json.JSONDecodeError, TypeError):
                out.append(c)  # truncated arguments: show them as saved
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("item", nargs="?")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--pick", type=int, default=0, help="choose the N items where the first target needed the most calls")
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in (Path(a.run) / "samples.jsonl").open()]
    rows = [r for r in rows if r.get("sample", 0) == a.sample and r.get("agent")]
    targets = sorted({r["target"] for r in rows}, key=lambda t: "Glimmer" not in t)
    items = [a.item] if a.item else []
    if a.pick:
        first = sorted((r for r in rows if r["target"] == targets[0] and r["ok"]),
                       key=lambda r: -r["agent"].get("commands", 0))
        items += [r["id"] for r in first[: a.pick]]
    for item in items:
        print(f"\n=== {item} (sample {a.sample}) ===")
        for t in targets:
            r = next((r for r in rows if r["target"] == t and r["id"] == item), None)
            if r is None:
                continue
            cmds = commands(r)
            print(f"\n-- {t.split(':', 1)[1]}: {'ok' if r['ok'] else 'X ' + r['detail'][:60]}, {len(cmds)} calls, "
                  f"{int(r['agent'].get('completion_tokens', 0))} output tokens")
            for i, c in enumerate(cmds, 1):
                print(f"  {i:2d}. {c[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
