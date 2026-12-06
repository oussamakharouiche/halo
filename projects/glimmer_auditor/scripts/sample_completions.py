#!/usr/bin/env python3
"""Sample k answers per card from a model behind an OpenAI-compatible endpoint (kill test, SFT and GRPO data).

Kill test on Eliot's 10 cards (Gate 1: does base Glimmer beat the rules, and is there headroom?):
    export OPENROUTER_API_KEY=...
    python scripts/sample_completions.py tests/fixtures/cards --preset openrouter --model <glimmer slug> -k 4 \
        --out runs/kill_glimmer.jsonl
    python scripts/score_preds.py tests/fixtures/cards runs/kill_glimmer.jsonl

Against Glimmer on Modal (vLLM): --preset local with LOCAL_BASE_URL set to the Modal URL + /v1.
Output rows: {"id", "model", "completions": [...], "prompt": messages}.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import _common  # noqa: F401
from _common import write_jsonl

from auditor.card import load_cards
from auditor.gen.llm import ChatClient
from auditor.prompting import RUBRIC_VERSION, build_messages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--preset", default="openrouter")
    ap.add_argument("--model")
    ap.add_argument("-k", type=int, default=4, help="samples per card")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = ChatClient(preset=args.preset, model=args.model)
    cards = load_cards(args.paths)[: args.limit]

    def one(card):
        msgs = build_messages(card.prompt_text)
        try:
            outs = client.chat(msgs, temperature=args.temperature, max_tokens=args.max_tokens, n=args.k)
        except Exception:  # noqa: BLE001 - some providers ignore n>1; fall back to k single calls
            outs = []
        while len(outs) < args.k:
            outs += client.chat(msgs, temperature=args.temperature, max_tokens=args.max_tokens, n=1)
        return {"id": card.id, "model": client.model, "rubric": RUBRIC_VERSION, "trainable": client.trainable,
                "completions": outs[: args.k], "prompt": msgs}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, cards))
    n = write_jsonl(args.out, rows)
    print(f"wrote {n} rows x {args.k} samples to {args.out}")
    if not client.trainable:
        print("note: this model's outputs are for evaluation only, not training rows (see auditor/gen/llm.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
