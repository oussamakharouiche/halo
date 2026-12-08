#!/usr/bin/env python3
"""Give an SFT file a larger general-skills replay share, keeping its agent rows exactly as they are.

    python scripts/swap_replay.py seed --sft data/sft/glimmer-sft-v1.jsonl --replay-out data/sft/replay-v2.jsonl
    python scripts/make_replay.py --math 250 --chat 800 --workers 32 --resume --out data/sft/replay-v2.jsonl
    python scripts/swap_replay.py mix --sft data/sft/glimmer-sft-v1.jsonl --replay data/sft/replay-v2.jsonl \
        --out data/sft/glimmer-sft-v3.jsonl

`seed` copies the SFT file's own replay rows (meta.family "replay-...") into <replay-out>.partial.jsonl, so
make_replay.py --resume keeps them and only adds new prompts: the old rows stay, word for word.
`mix` writes the SFT file's agent rows plus every row of the new replay file, in a fixed shuffled order, and prints the
counts. Both refuse to overwrite a file. This is how sft-v3 is built (pre-registered Dec 8, 10:55 IST): sft-v2's data
and config with the replay share raised from about 20% to about 40% of rows.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def is_replay(row: dict) -> bool:
    return str((row.get("meta") or {}).get("family", "")).startswith("replay-")


def write_rows(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists: move it away first (nothing was written)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def seed(a) -> int:
    rows = [r for r in read_rows(Path(a.sft)) if is_replay(r)]
    if not rows:
        raise SystemExit(f"{a.sft} has no replay rows (meta.family replay-...)")
    dest = Path(a.replay_out).with_suffix(".partial.jsonl")
    write_rows(dest, rows)
    by = Counter(r["meta"].get("source") for r in rows)
    print(f"wrote {len(rows)} replay rows from {a.sft} to {dest}: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    print(f"next: python scripts/make_replay.py ... --resume --out {a.replay_out}")
    return 0


def mix(a) -> int:
    sft = read_rows(Path(a.sft))
    agent = [r for r in sft if not is_replay(r)]
    old = {r["meta"]["id"] for r in sft if is_replay(r)}
    replay = read_rows(Path(a.replay))
    if not replay or not all(is_replay(r) for r in replay):
        raise SystemExit(f"{a.replay} must hold replay rows only (meta.family replay-...)")
    ids = [r["meta"]["id"] for r in replay]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{a.replay} repeats a prompt id: nothing was written")
    rows = agent + replay
    random.Random(a.seed).shuffle(rows)
    write_rows(Path(a.out), rows)
    kept = sum(1 for i in ids if i in old)
    by = Counter(r["meta"].get("source") for r in replay)
    print(f"wrote {len(rows)} rows to {a.out}: {len(agent)} agent rows (unchanged) + {len(replay)} replay rows "
          f"({kept} carried over, {len(replay) - kept} new; " + ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
          + f"); replay share {len(replay) / len(rows):.0%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--sft", required=True)
    s.add_argument("--replay-out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--sft", required=True)
    m.add_argument("--replay", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return seed(a) if a.cmd == "seed" else mix(a)


if __name__ == "__main__":
    raise SystemExit(main())
