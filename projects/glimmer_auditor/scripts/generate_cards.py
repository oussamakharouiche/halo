#!/usr/bin/env python3
"""Generate a card dataset: scenarios (from the seeds or an LLM) -> checked -> planted -> validated -> split.

Offline, no API key (good for testing the pipeline and for Gate 1 smoke data):
    python scripts/generate_cards.py --source seeds --variants 20 --out data/gen_seeds

With an LLM writing new scenarios (each one is executed and repaired up to twice before use):
    export OPENROUTER_API_KEY=...
    python scripts/generate_cards.py --source llm --preset openrouter --model openai/gpt-oss-120b \
        --n-scenarios 60 --out data/gen_v1

Reuse scenarios from an earlier run (no API calls):
    python scripts/generate_cards.py --source file --scenarios data/gen_v1/scenarios.jsonl --out data/gen_v1b
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import _common  # noqa: F401
from _common import write_jsonl

from auditor.gen.pipeline import (cards_for_scenario, feasibility, load_scenarios, write_dataset, write_one_scenario,
                                  write_scenarios)
from auditor.gen.plant import Runs
from auditor.gen.scenario import Scenario, problems
from auditor.gen.seeds import SEEDS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["seeds", "llm", "file"], default="seeds")
    ap.add_argument("--scenarios", help="scenarios.jsonl for --source file")
    ap.add_argument("--preset", default="openrouter", help="openrouter | nebius | local")
    ap.add_argument("--model", help="override the preset's model slug")
    ap.add_argument("--n-scenarios", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4, help="parallel scenario requests")
    ap.add_argument("--variants", type=int, default=4, help="card draws per scenario (different random choices)")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--n-clean", type=int, default=2)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--txt", action="store_true", help="also write each card as a .txt file for reading")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-untrainable", action="store_true",
                    help="allow a generator model whose outputs we decided not to train on (eval-only data)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.source == "seeds":
        scenarios = [Scenario.from_dict(d) for d in SEEDS]
    elif args.source == "file":
        scenarios = load_scenarios(args.scenarios)
    else:
        from auditor.gen.llm import ChatClient

        client = ChatClient(preset=args.preset, model=args.model)
        if not client.trainable and not args.allow_untrainable:
            print(f"refusing: {client.model} is not on the trainable list (see auditor/gen/llm.py); "
                  "pass --allow-untrainable for eval-only data", file=sys.stderr)
            return 2
        scenarios, logs = [], []
        seeds = [rng.randrange(2**31) for _ in range(args.n_scenarios)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(write_one_scenario, client, random.Random(s)) for s in seeds]
            for i, fut in enumerate(as_completed(futs), 1):
                sc, log = fut.result()
                logs.append(log)
                status = "ok" if sc else "rejected"
                print(f"[{i}/{len(futs)}] {status} {log['ctx']} after {len(log['attempts'])} attempt(s)")
                if sc:
                    scenarios.append(sc)
        write_jsonl(f"{args.out}/scenario_log.jsonl", logs)
        print(f"accepted {len(scenarios)}/{args.n_scenarios} scenarios")

    ids = Counter(sc.id for sc in scenarios)
    for sc in scenarios:  # LLMs reuse ids; make them unique so splits stay clean
        if ids[sc.id] > 1:
            sc.id = f"{sc.id}-{abs(hash(sc.before)) % 10**6:06d}"

    rows, dropped = [], Counter()
    kept = []
    for sc in scenarios:
        runs = Runs(sc)
        errs = problems(sc) or feasibility(sc, runs)
        if errs:
            print(f"skip {sc.id}: {errs[:2]}")
            continue
        kept.append(sc)
        for _ in range(args.variants):
            built, d = cards_for_scenario(sc, random.Random(rng.random()), runs, args.per_class, args.n_clean)
            rows += built
            dropped.update(d)
    write_scenarios(kept, f"{args.out}/scenarios.jsonl")
    summary = write_dataset(rows, args.out, test_frac=args.test_frac, write_txt=args.txt)
    print(json.dumps(summary["counts"], indent=1))
    if dropped:
        print("dropped:", dict(dropped.most_common(12)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
