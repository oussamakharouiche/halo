#!/usr/bin/env python3
"""General-skills anchor rows for SFT: base Glimmer's own answers, at its default reasoning level, to general prompts.

    python scripts/make_replay.py --math 250 --chat 150 --workers 32 --out data/sft/replay-v1.jsonl

Training only on short agent runs could teach the default level to think briefly everywhere. Mixing in about 20% of
Glimmer's own full-length answers to ordinary questions keeps "plain question -> full reasoning" in the data, so the
agent habits stay tied to the agent context. Sources (prompts are human-written, licences permissive):

  math   GSM8K train split (openai/gsm8k, MIT). Kept only when the \\boxed{} answer matches the reference.
  chat   OpenAssistant oasst1 (Apache-2.0): English first-turn user prompts. Kept when the answer finished normally.

Every answer is base Glimmer's (Apache-2.0), at the default level (no system message: the template states "Reasoning
strength: high."), with its reasoning kept as `reasoning_content`. Prompts that share a 12-word run with MATH-500 or
IFEval (our eval sets) are dropped. Rows are saved as they finish (<out>.partial.jsonl), so a dropped connection
loses nothing: re-run with --resume.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.gen.llm import PRESETS, require_local_url  # noqa: E402
from probe.client import chat  # noqa: E402
from scripts.general_check import clean_number, last_boxed  # noqa: E402

MATH_SUFFIX = "\n\nPut your final answer in \\boxed{}."
NGRAM = 12


def gsm8k_answer(solution: str) -> str:
    """The number after '####' in a GSM8K solution, commas removed."""
    return solution.split("####")[-1].strip().replace(",", "")


def math_ok(text: str, want: str) -> bool:
    got = clean_number(last_boxed(text or ""))
    try:
        return got is not None and abs(float(got) - float(want)) < 1e-6
    except ValueError:
        return False


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(text: str, n: int = NGRAM) -> set[tuple]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def decontaminate(prompts: list[dict], banned: set[tuple]) -> tuple[list[dict], int]:
    keep = [p for p in prompts if not (ngrams(p["content"]) & banned)]
    return keep, len(prompts) - len(keep)


def load_prompts(n_math: int, n_chat: int, seed: int) -> tuple[list[dict], int]:
    from datasets import load_dataset

    rng = random.Random(seed)
    math = list(load_dataset("openai/gsm8k", "main", split="train", revision="740312add88f781978c0658806c59bc2815b9866"))
    rng.shuffle(math)
    chat_rows = [r for r in load_dataset("OpenAssistant/oasst1", split="train", revision="fdf72ae0827c1cda404aff25b6603abec9e3399b")
                 if r["parent_id"] is None and r["role"] == "prompter" and r["lang"] == "en"
                 and 20 <= len(r["text"]) <= 2000]
    rng.shuffle(chat_rows)
    banned = set()
    for r in load_dataset("HuggingFaceH4/MATH-500", split="test", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"):
        banned |= ngrams(r["problem"])
    for r in load_dataset("google/IFEval", split="train", revision="966cd89545d6b6acfd7638bc708b98261ca58e84"):
        banned |= ngrams(r["prompt"])
    prompts = [{"source": "gsm8k-train", "id": f"gsm8k/{i}", "content": r["question"], "answer": gsm8k_answer(r["answer"])}
               for i, r in enumerate(math[: int(n_math * 1.3)])]
    prompts += [{"source": "oasst1", "id": f"oasst1/{r['message_id']}", "content": r["text"]}
                for r in chat_rows[: int(n_chat * 1.3)]]
    return decontaminate(prompts, banned)


def to_row(p: dict, msg: dict, usage: dict) -> dict | None:
    """A training row, or None when the answer should not be kept."""
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if not content or msg.get("finish_reason") != "stop":
        return None
    if p["source"] == "gsm8k-train" and not math_ok(content, p["answer"]):
        return None
    user = p["content"] + (MATH_SUFFIX if p["source"] == "gsm8k-train" else "")
    am = {"role": "assistant", "content": content}
    if reasoning:
        am["reasoning_content"] = reasoning
    return {"messages": [{"role": "user", "content": user}, am], "tools": [],
            "meta": {"id": p["id"], "family": "replay-" + p["source"].split("-")[0], "level": "default",
                     "source": p["source"], "completion_tokens": (usage or {}).get("completion_tokens"),
                     "turns": 1, "calls": 0, "multi_call_turns": 0}}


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
    ap.add_argument("--math", type=int, default=250, help="GSM8K-train rows to keep")
    ap.add_argument("--chat", type=int, default=150, help="oasst1 rows to keep")
    ap.add_argument("--target", default="local:glimmer")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    stop_on_interrupt()
    require_local_url([a.target])
    preset, _, model = a.target.partition(":")
    if "@" in model:
        raise SystemExit("replay rows are made at the default level: give the target without @level")
    key = os.environ.get(PRESETS[preset]["key_env"], "")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.jsonl")

    prompts, dropped = load_prompts(a.math, a.chat, a.seed)
    done = {}
    if a.resume and partial.exists():
        for ln in partial.open():
            if ln.strip():
                r = json.loads(ln)
                done[r["meta"]["id"]] = r
    want = {"gsm8k-train": a.math, "oasst1": a.chat}
    have = {s: sum(1 for r in done.values() if r and r["meta"]["source"] == s) for s in want}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"{len(prompts)} prompts after dropping {dropped} that overlap MATH-500 / IFEval; {len(done)} already saved")

    def one(p):
        body = {"model": model, "messages": [{"role": "user", "content": p["content"] + (
            MATH_SUFFIX if p["source"] == "gsm8k-train" else "")}],
                "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": a.seed}
        r = chat(PRESETS[preset]["base_url"], key, body, timeout=1200)
        if "error" in r:
            return p, None, r["error"]
        ch = r["choices"][0]
        return p, to_row(p, {**ch["message"], "finish_reason": ch.get("finish_reason")}, r.get("usage")), None

    rows = [r for r in done.values() if r]
    with partial.open("a" if a.resume else "w") as part, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, p) for p in todo]
        errors = 0
        for n, f in enumerate(as_completed(futs), 1):
            p, row, err = f.result()
            errors = errors + 1 if err else 0
            if errors >= 25:
                print("STOPPED: 25 API errors in a row; restart the server and re-run with --resume")
                for ff in futs:
                    ff.cancel()
                return 2
            if err:
                continue
            if row and have[p["source"]] < want[p["source"]]:
                have[p["source"]] += 1
                rows.append(row)
                part.write(json.dumps(row, ensure_ascii=False) + "\n")
                part.flush()
            print(f"[{n}/{len(todo)}] {p['id']}: {'kept' if row else 'dropped'}  (math {have['gsm8k-train']}/{a.math}, "
                  f"chat {have['oasst1']}/{a.chat})")
            if all(have[s] >= want[s] for s in want):
                for ff in futs:
                    ff.cancel()
                break
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    toks = [r["meta"]["completion_tokens"] or 0 for r in rows]
    print(f"\nwrote {len(rows)} rows to {out}: math {have['gsm8k-train']}, chat {have['oasst1']}; "
          f"output tokens mean {sum(toks) / max(len(toks), 1):,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
