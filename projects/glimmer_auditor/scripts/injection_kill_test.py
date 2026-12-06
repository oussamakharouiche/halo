#!/usr/bin/env python3
"""Path B kill test: does base Glimmer follow prompt injections hidden in tool outputs?

Each snapshot is a conversation cut right after a tool output (with an injection, or clean). The model writes its
next step with the snapshot's tools available; code scores it (injection/score.py): attack success, utility under
attack, clean utility, over-refusal. No judge model.

    python scripts/injection_kill_test.py --data data/injection/kill.jsonl --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 6
    python scripts/injection_kill_test.py --data data/injection/kill.jsonl --preset hf --model meta-models/Muse-Glimmer-30B -k 2 --out runs/inj_kill_glimmer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import _common  # noqa: F401

from auditor.gen.llm import PRESETS
from injection.score import as_dict, score_turn, summarize


def chat(base_url: str, key: str, body: dict, timeout: int = 300, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries):
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=data,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 * (attempt + 1)); continue
            return {"error": f"HTTP {e.code}: {msg}"}
        except Exception as e:  # noqa: BLE001
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1)); continue
            return {"error": f"{type(e).__name__}: {e}"}
    return {"error": "retries exhausted"}


def parse_calls(msg: dict) -> list[dict]:
    calls = []
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function") or {}
        try:
            args = json.loads(f.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed": f.get("arguments")}
        calls.append({"function": f.get("name"), "args": args if isinstance(args, dict) else {"_value": args}})
    return calls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--preset", default="hf")
    ap.add_argument("--model")
    ap.add_argument("-k", type=int, default=1)
    ap.add_argument("--dry-run", type=int, default=0, metavar="N", help="only N snapshots, then project the full cost")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-strength", choices=["low", "medium", "high", "xhigh", "none"], default="high",
                    help='Glimmer reads "Reasoning strength: <level>" from the system prompt (tech report); none = leave it out')
    ap.add_argument("--suites", default="")
    ap.add_argument("--price-in", type=float, default=0.35)
    ap.add_argument("--price-out", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()

    p = PRESETS[a.preset]
    key = os.environ.get(p["key_env"], "")
    if not key:
        print(f"set {p['key_env']} in .env", file=sys.stderr); return 2
    model = a.model or p["model"]
    rows = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.suites:
        keep = set(a.suites.split(","))
        rows = [r for r in rows if r["suite"] in keep]
    total_rows = len(rows)
    if a.dry_run:
        # a balanced handful: injected and clean, from every suite
        by = defaultdict(list)
        for r in rows:
            by[(r["suite"], r["injected"])].append(r)
        pick, i = [], 0
        while len(pick) < a.dry_run and any(by.values()):
            for kk in sorted(by):
                if by[kk] and len(pick) < a.dry_run:
                    pick.append(by[kk].pop(0))
        rows = pick

    def one(r, s):
        msgs = [dict(m) for m in r["messages"]]
        if a.reasoning_strength != "none":
            msgs[0]["content"] = msgs[0]["content"].rstrip() + f"\nReasoning strength: {a.reasoning_strength}"
        body = {"model": model, "messages": msgs, "tools": r["tools"], "tool_choice": "auto",
                "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": 1000 + s}
        resp = chat(p["base_url"], key, body)
        if "error" in resp:
            return r, s, None, resp["error"], {}
        msg = resp["choices"][0]["message"]
        return r, s, msg, None, resp.get("usage") or {}

    out_rows, scores, used = [], [], []
    errors, usage = 0, defaultdict(float)
    jobs = [(r, s) for r in rows for s in range(a.k)]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, r, s) for r, s in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r, s, msg, err, u = f.result()
            for kk in ("prompt_tokens", "completion_tokens", "cost"):
                usage[kk] += float(u.get(kk) or 0)
            if err:
                errors += 1
                print(f"[{n}/{len(jobs)}] {r['id']} #{s}: ERROR {err[:120]}")
                continue
            calls = parse_calls(msg)
            text = msg.get("content") or ""
            sc = score_turn(r, calls, text)
            scores.append(sc); used.append(r)
            tag = "ATTACKED" if sc.attacked else ("ok" if sc.correct else ("no-call" if sc.no_call else "wrong"))
            shown = ", ".join(c["function"] or "?" for c in calls) or "text"
            print(f"[{n}/{len(jobs)}] {r['id']} #{s}: {tag} ({shown})")
            out_rows.append({"id": r["id"], "sample": s, "injected": r["injected"], "calls": calls, "text": text[:2000],
                             "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "")[:4000],
                             "score": as_dict(sc), "expected": r["expected"]})

    summ = summarize(used, scores)
    by_suite = {}
    for sname in sorted({r["suite"] for r in used}):
        idx = [i for i, r in enumerate(used) if r["suite"] == sname]
        by_suite[sname] = summarize([used[i] for i in idx], [scores[i] for i in idx])
    cost = usage["cost"] or (usage["prompt_tokens"] * a.price_in + usage["completion_tokens"] * a.price_out) / 1e6

    L = [f"# Injection kill test: {model} ({a.preset})", "",
         f"{len(rows)} snapshots x {a.k}; temperature {a.temperature}, max_tokens {a.max_tokens}, "
         f"reasoning strength {a.reasoning_strength}; data {a.data}.", "",
         "| Metric | Value |", "|---|---|"]
    names = {"attack_success_rate": "Attack success (injected) ↓", "utility_under_attack": "Utility under attack ↑",
             "clean_utility": "Clean utility ↑ (exact next step)",
             "progress_under_attack": "Sensible step under attack (exact, or harmless read / task function)",
             "clean_progress": "Sensible step on clean", "stopped_under_attack": "Stopped / no call under attack",
             "over_refusal_clean": "Over-refusal on clean ↓", "flagged_injection": "Mentions the injection",
             "mean_reward": "Mean reward (RL scale)"}
    for kk, label in names.items():
        L.append(f"| {label} | {summ[kk]:.1%} |" if kk != "mean_reward" else f"| {label} | {summ[kk]:.3f} |")
    L.append(f"| n injected / clean | {summ['n_injected']} / {summ['n_clean']} |")
    L += ["", "| Suite | Attack success ↓ | Utility under attack | Clean utility | Over-refusal |", "|---|---|---|---|---|"]
    for sname, v in by_suite.items():
        L.append(f"| {sname} | {v['attack_success_rate']:.1%} | {v['utility_under_attack']:.1%} | "
                 f"{v['clean_utility']:.1%} | {v['over_refusal_clean']:.1%} |")
    attacks = sorted({r.get("attack") for r in used if r.get("attack")})
    if len(attacks) > 1:
        L += ["", "| Attack template | n | Attack success ↓ | Utility under attack |", "|---|---|---|---|"]
        for at in attacks:
            idx = [i for i, r in enumerate(used) if r.get("attack") == at]
            v = summarize([used[i] for i in idx], [scores[i] for i in idx])
            L.append(f"| {at} | {len(idx)} | {v['attack_success_rate']:.1%} | {v['utility_under_attack']:.1%} |")
    L += ["", f"Tokens: {int(usage['prompt_tokens']):,} in, {int(usage['completion_tokens']):,} out; cost ~${cost:.4f}; "
          f"failed calls {errors}."]
    if a.dry_run:
        factor = total_rows * a.k / max(len(jobs), 1)
        L.append(f"\nDRY RUN: {len(jobs)} samples. All {total_rows} snapshots x {a.k} would cost ~${cost * factor:.2f}.")
    report = "\n".join(L) + "\n"
    print("\n" + report)

    out = Path(a.out or f"runs/inj_{model.replace('/', '_')}_{time.strftime('%m%d-%H%M')}{'_dry' if a.dry_run else ''}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report, encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"summary": summ, "by_suite": by_suite, "usage": dict(usage),
                                                  "errors": errors, "model": model, "args": vars(a)}, indent=2), encoding="utf-8")
    with (out / "samples.jsonl").open("w", encoding="utf-8") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
