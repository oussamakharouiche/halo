#!/usr/bin/env python3
"""General-skills check: does a reasoning level (or a trained model) cost math or instruction following?

    python scripts/general_check.py --targets local:glimmer local:glimmer@low --sets math,ifeval --n 250 --workers 32 \
        --out runs/general_base

The judges run a short general set (instruction following, knowledge, math, tool use) on the base model and ours. This
script runs two of those skills on our own server, with the same targets as weakness_scan.py:

  math     MATH-500 (HuggingFaceH4/MATH-500), only the problems whose answer is a plain number, so scoring is exact
           (no LaTeX matching). The prompt asks for the answer in \\boxed{}.
  ifeval   IFEval (google/IFEval), scored with lm-eval's own IFEval checker (prompt-level strict and loose).

The same items go to every target, so the report also gives the paired difference to the first target, with a 95%
interval. Tool use is covered by `weakness_scan.py --families toolargs,precise`.

Needs `pip install datasets "lm-eval[ifeval]"` (the IFEval checker downloads NLTK's punkt_tab the first time).
Evaluation only: nothing here is ever training data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.gen.llm import PRESETS, require_local_url  # noqa: E402
from probe.client import chat  # noqa: E402

MATH_SUFFIX = "\n\nPut your final answer in \\boxed{}."
NUM = re.compile(r"^-?\d+(?:\.\d+)?$")


def parse_target(t: str):
    preset, _, rest = t.partition(":")
    model, _, strength = rest.partition("@")
    return preset, model, strength or None


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} in the text, nested braces allowed."""
    i = (text or "").rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(text):
        ch = text[j]
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return "".join(out)
        out.append(ch)
        j += 1
    return None


def clean_number(s: str | None) -> str | None:
    """'1,234', '$12', '\\text{12 cm}' style answers reduced to a plain number string, or None."""
    if s is None:
        return None
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    for junk in ("\\!", "\\,", "$", ",", "^{\\circ}", "^\\circ", "\\%", "%"):
        s = s.replace(junk, "")
    s = s.strip().rstrip(".")
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*[a-zA-Z ]*$", s)
    return m.group(1) if m else (s if NUM.match(s) else None)


def math_correct(text: str, want: str) -> bool:
    got = clean_number(last_boxed(text))
    if got is None:
        return False
    try:
        return math.isclose(float(got), float(want), rel_tol=1e-6, abs_tol=1e-9)
    except ValueError:
        return False


def load_items(sets: list[str], n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    items = []
    if "math" in sets:
        rows = [r for r in load_dataset("HuggingFaceH4/MATH-500", split="test", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be") if NUM.match(str(r["answer"]).strip())]
        random.Random(seed).shuffle(rows)
        for r in rows[:n]:
            items.append({"set": "math", "id": f"math/{r.get('unique_id', len(items))}", "answer": str(r["answer"]).strip(),
                          "messages": [{"role": "user", "content": r["problem"] + MATH_SUFFIX}]})
    if "ifeval" in sets:
        rows = list(load_dataset("google/IFEval", split="train", revision="966cd89545d6b6acfd7638bc708b98261ca58e84"))
        random.Random(seed).shuffle(rows)
        for r in rows[:n]:
            items.append({"set": "ifeval", "id": f"ifeval/{r['key']}", "doc": dict(r),
                          "messages": [{"role": "user", "content": r["prompt"]}]})
    return items


def score(item: dict, text: str) -> dict:
    if item["set"] == "math":
        return {"ok": math_correct(text, item["answer"])}
    from lm_eval.tasks.ifeval.utils import process_results

    r = process_results(item["doc"], [text or ""])
    return {"ok": bool(r["prompt_level_strict_acc"]), "loose": bool(r["prompt_level_loose_acc"])}


def with_strength(messages: list[dict], strength: str | None) -> list[dict]:
    msgs = [dict(m) for m in messages]
    if strength:
        msgs.insert(0, {"role": "system", "content": f"Reasoning strength: {strength}"})
    return msgs


class Stopped(RuntimeError):
    """Too many API errors in a row: the server is gone (or the connection is). What finished is in the sink."""


def run(items: list[dict], targets: list[str], call, k: int = 1, workers: int = 8, log=print, sink=None,
        done: set | None = None, max_consecutive_errors: int = 0) -> list[dict]:
    """call(target, messages, sample) -> (text, finish_reason, completion_tokens, error). Returns one row per answer;
    sink(row), if given, gets each row as soon as it is scored (so an interrupted run keeps what it has). `done` holds
    (target, id, sample) keys to skip; after `max_consecutive_errors` API errors in a row (0: never) it raises Stopped."""
    jobs = [(t, it, s) for t in targets for it in items for s in range(k) if (t, it["id"], s) not in (done or set())]
    rows = []

    def one(job):
        t, it, s = job
        text, fin, toks, err = call(t, with_strength(it["messages"], parse_target(t)[2]), s)
        row = {"target": t, "set": it["set"], "id": it["id"], "sample": s, "finish": fin, "tokens": toks, "error": err}
        row.update({"ok": False} if err else score(it, text))
        row["text"] = (text or "")[-1500:]
        return row

    consecutive = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            if sink:
                sink(r)
            log(f"[{n}/{len(jobs)}] {r['target'].split(':', 1)[-1]} {r['id']} #{r['sample']}: "
                f"{'ok' if r['ok'] else 'X'}{' ' + r['error'][:80] if r['error'] else ''}"
                f"{' (cut off)' if r['finish'] == 'length' else ''}")
            consecutive = consecutive + 1 if r["error"] else 0
            if max_consecutive_errors and consecutive >= max_consecutive_errors:
                for ff in futs:
                    ff.cancel()
                raise Stopped(f"{consecutive} API errors in a row (last: {str(r['error'])[:120]})")
    return rows


def summarize(rows: list[dict], targets: list[str]) -> tuple[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["target"], r["set"])].append(r)
    sets = sorted({r["set"] for r in rows})
    L = ["| target | set | n | score | loose | output tokens (mean) | cut off | api errors | paired diff vs first (95%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for s in sets:
        base = {(r["id"], r["sample"]): r["ok"] for r in by[(targets[0], s)] if not r["error"]}
        for t in targets:
            rs = by[(t, s)]
            good = [r for r in rs if not r["error"]]
            acc = sum(r["ok"] for r in good) / len(good) if good else float("nan")
            loose = [r["loose"] for r in good if "loose" in r]
            toks = [r["tokens"] for r in good if r.get("tokens")]
            diffs = [int(r["ok"]) - int(base[(r["id"], r["sample"])]) for r in good if (r["id"], r["sample"]) in base]
            if t != targets[0] and len(diffs) > 1:
                d, se = st.mean(diffs), st.stdev(diffs) / math.sqrt(len(diffs))
                diff = f"{d * 100:+.1f} pts (±{1.96 * se * 100:.1f})"
            else:
                diff = "-"
            L.append(f"| {t.split(':', 1)[-1]} | {s} | {len(good)} | {acc:.1%} | "
                     f"{(sum(loose) / len(loose)) if loose else float('nan'):.1%} | "
                     f"{st.mean(toks) if toks else 0:,.0f} | {sum(r['finish'] == 'length' for r in good)} | "
                     f"{len(rs) - len(good)} | {diff} |")
            out[f"{t}|{s}"] = {"n": len(good), "acc": acc, "tokens": st.mean(toks) if toks else None, "diffs": diffs}
    return "\n".join(L).replace("| nan% |", "| - |"), out


def stop_on_interrupt(note: str = "finished work is saved; run the same command with --resume") -> None:
    """Ctrl-C (or SIGTERM) ends the process at once. Without this, a thread pool's shutdown keeps running every queued
    request after Ctrl-C, unsaved, for hours. Saved rows are flushed as they finish, so nothing finished is lost."""
    import signal

    def _stop(signum, frame):
        print(f"\ninterrupted ({signal.Signals(signum).name}): {note}", flush=True)
        os._exit(130)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--sets", default="math,ifeval")
    ap.add_argument("--n", type=int, default=250, help="items per set (the same items for every target)")
    ap.add_argument("-k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=16384, help="high reasoning on math needs room; cut-offs are reported")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="keep the answers already saved in --out/samples.partial.jsonl "
                    "(API errors are asked again)")
    ap.add_argument("--max-consecutive-errors", type=int, default=25, help="stop early when this many API errors come "
                    "in a row (the server or the connection is gone); what finished is kept for --resume")
    ap.add_argument("--report-only", action="store_true", help="no API calls: summarize the rows already saved in --out "
                    "(samples.jsonl, or samples.partial.jsonl from an interrupted run)")
    a = ap.parse_args()
    stop_on_interrupt()
    if a.report_only:
        src = next((Path(a.out) / f for f in ("samples.jsonl", "samples.partial.jsonl") if (Path(a.out) / f).exists()), None)
        if not src:
            raise SystemExit(f"no saved rows in {a.out}")
        rows = [json.loads(ln) for ln in src.open() if ln.strip()]
        print(f"{len(rows)} rows from {src}\n\n" + summarize(rows, a.targets)[0])
        return 0
    require_local_url(a.targets)
    sets = [s for s in a.sets.split(",") if s]
    items = load_items(sets, a.n, a.seed)

    def call(t, msgs, s):
        preset, model, _ = parse_target(t)
        key = os.environ.get(PRESETS[preset]["key_env"], "")
        body = {"model": model, "messages": msgs, "temperature": a.temperature, "max_tokens": a.max_tokens,
                "seed": 1000 + s}
        r = chat(PRESETS[preset]["base_url"], key, body, timeout=1200)
        if "error" in r:
            return None, None, None, r["error"]
        ch = r["choices"][0]
        return ch["message"].get("content") or "", ch.get("finish_reason"), (r.get("usage") or {}).get("completion_tokens"), None

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "samples.partial.jsonl"
    kept = []
    if a.resume and partial.exists():
        wanted = {(t, it["id"], s) for t in a.targets for it in items for s in range(a.k)}
        for ln in partial.open():
            if ln.strip():
                r = json.loads(ln)
                if not r.get("error") and (r["target"], r["id"], r["sample"]) in wanted:
                    kept.append(r)
        print(f"resume: {len(kept)} answers already saved, {len(wanted) - len(kept)} to ask")
    with partial.open("w") as part:
        def sink(r):
            part.write(json.dumps(r, ensure_ascii=False) + "\n")
            part.flush()
        for r in kept:
            sink(r)
        try:
            rows = kept + run(items, a.targets, call, a.k, a.workers, sink=sink,
                              done={(r["target"], r["id"], r["sample"]) for r in kept},
                              max_consecutive_errors=a.max_consecutive_errors)
        except Stopped as e:
            print(f"\nSTOPPED: {e}. The server is probably down or the connection dropped: run the same command "
                  f"with --resume once it is back.")
            return 2
    table, js = summarize(rows, a.targets)
    with (out / "samples.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    head = f"# General check\n\nsets {sets}; {a.n} items each; k={a.k}; seed {a.seed}; temperature {a.temperature}\n"
    (out / "summary.md").write_text(head + "\n" + table + "\n")
    (out / "summary.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "diffs"} for k, v in js.items()}, indent=1))
    print("\n" + head + "\n" + table + f"\n\nresults in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
