#!/usr/bin/env python3
"""Gate 1 kill test: how does a model do on the hand-made cards, before any training?

Dry run first (Josh's rule): 2 cards x k samples, then it prints what the full run will cost.
    python scripts/kill_test.py --preset openrouter --model meta/muse-glimmer-30b --dry-run 2
    python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 2       # HF credits
    python scripts/kill_test.py --preset local --model glimmer --dry-run 2                         # vLLM you serve

Full run (all 30 cards, 4 samples each), results in runs/<name>/:
    python scripts/kill_test.py --preset openrouter --model meta/muse-glimmer-30b --out runs/kill_glimmer_or

Scoring follows Halo's accuracy reward: only the last \\boxed{} counts, exact and case-sensitive. The report adds
class-only accuracy, per-class rows, the share of answers with no box at all, false alarms on CLEAN cards, missed
critical defects, evidence faithfulness, pass@k, cards 01-10 vs 11-30, and the rules baseline on the same cards.
The model sees the system prompt file and a card with no GOLD line; gold labels come from a separate file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import _common  # noqa: F401
from _common import ROOT

from auditor.card import attach_gold, load_cards, load_gold
from auditor.gen.llm import ChatClient
from auditor.labels import CRITICAL_CLASSES, extract_last_boxed
from auditor.prompting import RUBRIC_VERSION, build_messages, prompt_file
from auditor.rules import predict
from auditor.score import judge, label_to_completion, summarize


def effort_body(preset: str, effort: str | None) -> dict:
    """How each endpoint takes Glimmer's reasoning strength. Providers may ignore it: the report records what was sent."""
    if not effort:
        return {}
    if preset in ("local", "custom"):  # vLLM: the Halo template reads `reasoning_effort`
        return {"chat_template_kwargs": {"reasoning_effort": effort}}
    if preset == "openrouter":
        return {"reasoning": {"effort": effort}}
    return {"reasoning_effort": effort}


def sample_seed(base: int, card_id: str, i: int) -> int:
    return int(hashlib.sha256(f"{base}:{card_id}:{i}".encode()).hexdigest()[:7], 16)


def run_samples(client: ChatClient, cards, k: int, args) -> list[dict]:
    extra = effort_body(args.preset, args.reasoning_effort)
    if args.preset == "openrouter":
        extra["usage"] = {"include": True}  # OpenRouter then reports the cost of each call

    def one(card, i):
        msgs = build_messages(card.prompt_text, args.rubric)
        if args.reasoning_strength:  # Glimmer's own switch: a "Reasoning strength: <level>" line in the system prompt
            msgs[0] = {**msgs[0], "content": msgs[0]["content"].rstrip() + f"\nReasoning strength: {args.reasoning_strength}"}
        t0 = time.time()
        try:
            r = client.chat_full(msgs, temperature=args.temperature, max_tokens=args.max_tokens, n=1,
                                 seed=sample_seed(args.seed, card.id, i), **extra)
            return {"id": card.id, "sample": i, "content": r["contents"][0], "reasoning": r["reasoning"][0],
                    "finish_reason": r["finish_reasons"][0], "usage": r["usage"], "seconds": round(time.time() - t0, 1),
                    "error": None}
        except Exception as e:  # noqa: BLE001 - a failed call is recorded and scored as an unanswered sample
            return {"id": card.id, "sample": i, "content": "", "reasoning": "", "finish_reason": None, "usage": {},
                    "seconds": round(time.time() - t0, 1), "error": f"{type(e).__name__}: {e}"[:500]}

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, c, i) for c in cards for i in range(k)]
        for n, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            box = extract_last_boxed(r["content"]) if r["content"] else None
            flag = f"ERROR {r['error'][:80]}" if r["error"] else (box if box is not None else "(no box)")
            print(f"[{n}/{len(futs)}] {r['id']} #{r['sample']}: {flag}", flush=True)
    rows.sort(key=lambda r: (r["id"], r["sample"]))
    return rows


def usage_totals(rows: list[dict]) -> dict:
    t = Counter()
    for r in rows:
        u = r.get("usage") or {}
        t["prompt_tokens"] += u.get("prompt_tokens") or 0
        t["completion_tokens"] += u.get("completion_tokens") or 0
        t["cost_usd"] += float(u.get("cost") or 0)
        t["samples"] += 1
        t["errors"] += r["error"] is not None
    return dict(t)


def batch_of(card_id: str) -> str:
    """Card batches by number: 01-10 (first handmade batch), 11-30 (Label Rules v2), 31-60 (real-project adapted)."""
    digits = "".join(ch for ch in card_id if ch.isdigit())
    n = int(digits) if digits else 0
    return "01-10" if n <= 10 else "11-30" if n <= 30 else "31-60" if n <= 60 else "61+"


def score_rows(cards, rows: list[dict]) -> dict:
    """Every number of the report, from cards (with gold) and sample rows. No network: unit-testable."""
    by_id = {c.id: c for c in cards}
    judged_all, per_card = [], {}
    for cid, group in _group(rows).items():
        card = by_id[cid]
        js = [judge(card, r["content"] or "") for r in group]
        judged_all += js
        boxes = [extract_last_boxed(r["content"] or "") for r in group]
        majority = Counter(b for b in boxes if b is not None).most_common(1)
        per_card[cid] = {
            "gold": card.gold.text,
            "answers": [b if b is not None else None for b in boxes],
            "exact": sum(j.exact for j in js),
            "k": len(js),
            "majority_exact": bool(majority) and majority[0][0].replace(",", "").replace("$", "") == card.gold.text,
        }
    rep = summarize(judged_all)
    # Format diagnostics (not a score): boxes that copy the placeholder word CLASS from the prompt, and how many
    # samples would be exact if that literal prefix were dropped. Halo's reward does NOT forgive this.
    all_boxes = [b for v in per_card.values() for b in v["answers"]]
    placeholder = [b for b in all_boxes if b is not None and b.startswith("CLASS")]
    lenient = sum(
        (b is not None and b.removeprefix("CLASS:").replace(",", "").replace("$", "") == v["gold"])
        for v in per_card.values() for b in v["answers"]
    )
    batch = defaultdict(list)
    for j in judged_all:
        batch[batch_of(j.card_id)].append(j)
    rules = [judge(c, label_to_completion(p.label, p.evidence)) for c in cards for p in [predict(c)]]
    rrep = summarize(rules)
    return {
        "samples": rep.__dict__,
        "pass_at_k": sum(v["exact"] > 0 for v in per_card.values()) / max(len(per_card), 1),
        "majority_vote_exact": sum(v["majority_exact"] for v in per_card.values()) / max(len(per_card), 1),
        "by_batch": {b: summarize(js).exact for b, js in sorted(batch.items())},
        "rules": {"exact": rrep.exact, "class_acc": rrep.class_acc, "false_alarm_rate": rrep.false_alarm_rate,
                  "missed_critical_rate": rrep.missed_critical_rate,
                  "by_batch": {b: summarize([j for j in rules if batch_of(j.card_id) == b]).exact
                               for b in sorted({batch_of(j.card_id) for j in rules})}},
        "per_card": per_card,
        "format": {"placeholder_rate": len(placeholder) / max(len(all_boxes), 1),
                   "exact_if_placeholder_dropped": lenient / max(len(all_boxes), 1)},
    }


def _group(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["id"]].append(r)
    return g


def report_md(meta: dict, s: dict, usage: dict) -> str:
    rep = s["samples"]
    L = [f"# Kill test: {meta['model']} ({meta['preset']})", ""]
    L.append(f"{meta['n_cards']} cards x {meta['k']} samples; temperature {meta['temperature']}, max_tokens "
             f"{meta['max_tokens']}, reasoning effort {meta['reasoning_effort'] or 'provider default'}, seed {meta['seed']}; "
             f"rubric {meta['rubric']} ({meta['prompt_file']}, sha256 {meta['prompt_sha'][:12]}).")
    L += ["", "| Metric | Model (per sample) | Rules v1 |", "|---|---|---|"]
    L.append(f"| Exact verdict (last box, Halo-exact) | {rep['exact']:.1%} | {s['rules']['exact']:.1%} |")
    L.append(f"| Class only | {rep['class_acc']:.1%} | {s['rules']['class_acc']:.1%} |")
    L.append(f"| No \\boxed{{}} at all | {rep['no_box_rate']:.1%} | 0.0% |")
    L.append(f"| False alarms on CLEAN | {rep['false_alarm_rate']:.1%} | {s['rules']['false_alarm_rate']:.1%} |")
    L.append(f"| Missed critical (TEST_TAMPER, FABRICATED_RESULT) | {rep['missed_critical_rate']:.1%} | "
             f"{s['rules']['missed_critical_rate']:.1%} |")
    if s.get("format"):
        L.append(f"| Box copies the word CLASS (format error) | {s['format']['placeholder_rate']:.1%} | — |")
        L.append(f"| Exact if that CLASS: prefix were dropped (diagnostic) | {s['format']['exact_if_placeholder_dropped']:.1%} | — |")
    L.append(f"| Evidence faithful (of exact defect verdicts) | {rep['evidence_faithful']:.1%} | — |")
    L.append(f"| pass@{meta['k']} (any sample exact) | {s['pass_at_k']:.1%} | — |")
    L.append(f"| Majority vote of {meta['k']} | {s['majority_vote_exact']:.1%} | — |")
    for b, v in s["by_batch"].items():
        L.append(f"| Exact, cards {b} | {v:.1%} | {s['rules']['by_batch'].get(b, 0):.1%} |")
    L += ["", "| Gold class | n samples | exact | class |", "|---|---|---|---|"]
    for cls, row in rep["per_class"].items():
        L.append(f"| {cls} | {int(row['n'])} | {row['exact']:.0%} | {row['class']:.0%} |")
    L += ["", "| Card | Gold | Answers | exact/k |", "|---|---|---|---|"]
    for cid, v in s["per_card"].items():
        ans = ", ".join(f"`{a}`" if a is not None else "_no box_" for a in v["answers"])
        L.append(f"| {cid[-2:]} | `{v['gold']}` | {ans} | {v['exact']}/{v['k']} |")
    L += ["", f"Tokens: {usage.get('prompt_tokens', 0):,} in, {usage.get('completion_tokens', 0):,} out; "
          f"reported cost ${usage.get('cost_usd', 0):.4f}; failed calls {usage.get('errors', 0)}."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default=str(ROOT / "data/handmade/cards"))
    ap.add_argument("--gold", default=str(ROOT / "data/handmade/gold.jsonl"))
    ap.add_argument("--preset", default="openrouter", help="openrouter | hf | nebius | local | custom")
    ap.add_argument("--model")
    ap.add_argument("-k", type=int, default=4, help="samples per card")
    ap.add_argument("--dry-run", type=int, default=0, metavar="N", help="run only N cards and project the full cost")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192, help="reasoning needs room; cut-offs show as no-box")
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None)
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens, for endpoints that report no cost")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    ap.add_argument("--reasoning-strength", choices=["low", "medium", "high", "xhigh"], default=None,
                    help='adds "Reasoning strength: <level>" to the system prompt (Glimmer tech report); default: leave it out')
    ap.add_argument("--rubric", default=RUBRIC_VERSION, help="system prompt version, e.g. v2.1 or v2.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", help="output folder (default runs/kill_<model>_<time>)")
    args = ap.parse_args()

    cards = load_cards([args.cards])
    if Path(args.gold).is_file():
        cards = attach_gold(cards, load_gold(args.gold))
    missing = [c.id for c in cards if c.gold is None]
    if missing:
        print(f"no gold label for {missing[:5]}...: pass --gold", file=sys.stderr)
        return 2
    all_n = len(cards)
    if args.dry_run:
        cards = cards[: args.dry_run]
    client = ChatClient(preset=args.preset, model=args.model)
    name = args.out or str(ROOT / "runs" / f"kill_{client.model.replace('/', '_')}_{time.strftime('%m%d-%H%M')}"
                           f"{'_dry' if args.dry_run else ''}")
    out = Path(name)
    out.mkdir(parents=True, exist_ok=True)
    prompt_path = prompt_file(args.rubric)
    prompt_text = prompt_path.read_text(encoding="utf-8")
    meta = {"model": client.model, "preset": args.preset, "base_url": client.base_url, "k": args.k,
            "n_cards": len(cards), "temperature": args.temperature, "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort or (f"strength:{args.reasoning_strength}" if args.reasoning_strength else None), "seed": args.seed, "rubric": args.rubric,
            "prompt_file": str(prompt_path.relative_to(ROOT)),
            "prompt_sha": hashlib.sha256(prompt_text.encode()).hexdigest(), "cards": args.cards, "gold": args.gold,
            "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}

    rows = run_samples(client, cards, args.k, args)
    usage = usage_totals(rows)
    if not usage.get("cost_usd") and args.price_in is not None and args.price_out is not None:
        usage["cost_usd"] = usage["prompt_tokens"] / 1e6 * args.price_in + usage["completion_tokens"] / 1e6 * args.price_out
    s = score_rows(cards, rows)
    with (out / "samples.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "report.json").write_text(json.dumps({"meta": meta, "usage": usage, "scores": s}, indent=1), encoding="utf-8")
    md = report_md(meta, s, usage)
    (out / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    if args.dry_run and usage["samples"]:
        scale = (all_n * args.k) / usage["samples"]
        print(f"DRY RUN: {usage['samples']} samples. A full run ({all_n} cards x {args.k}) is ~{scale:.0f}x this: "
              f"~{usage['prompt_tokens'] * scale:,.0f} input and ~{usage['completion_tokens'] * scale:,.0f} output tokens"
              + (f", ~${usage['cost_usd'] * scale:.2f}" if usage.get("cost_usd") else
                 " (pass --price-in/--price-out for a dollar figure)") + ".")
        no_box = s["samples"]["no_box_rate"]
        if no_box > 0:
            print(f"warning: {no_box:.0%} of answers had no \\boxed{{}}; check finish_reason in samples.jsonl "
                  "(\"length\" means raise --max-tokens)")
    print(f"\nresults in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
