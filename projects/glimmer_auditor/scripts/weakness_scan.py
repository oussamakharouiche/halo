#!/usr/bin/env python3
"""Weakness scan: run deterministic probe families on Glimmer and open peers, side by side.

    python scripts/weakness_scan.py --targets hf:meta-models/Muse-Glimmer-30B --families shell,toolargs,precise --n 40 --dry-run
    python scripts/weakness_scan.py --targets hf:meta-models/Muse-Glimmer-30B nebius:Qwen/Qwen3-30B-A3B-Instruct-2507 nebius:google/gemma-3-27b-it --n 40 -k 2

A target is preset:model[@strength][+suffix]. @low/@high adds Glimmer's "Reasoning strength: <level>" system line;
+batch / +efficient appends that control prompt for this target only, so one run can hold base, prompted and trained
settings side by side (local:glimmer@low+batch). --seeds 2-9 draws the items of several seeds in one run.
Peers are for comparison only: their outputs are never training data.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import _common  # noqa: F401

from auditor.gen.llm import PRESETS, require_local_url
from probe import precise, shell, shellagent, shellhard, sqlagent, sqlhard, toolargs
from probe.client import chat, parse_calls

SUFFIXES = {  # control prompts: if a sentence of instructions closes the gap, training has less to add
    "efficient": ("You have a small budget of tool calls, so make each one count: look at several files or tables in one "
                  "call, combine steps with pipes or with one query that applies every condition, and give the final "
                  "answer as soon as an output contains it. Do not re-run checks whose results you already have."),
    # Sampling only (scripts/build_agent_sft.py strips every suffix from the saved system prompt: context distillation,
    # disclosed in the writeup). Base Glimmer makes parallel calls when asked, never on its own.
    "batch": ("When several commands or queries do not depend on each other's output, send them together as parallel "
              "tool calls in the same turn instead of one per turn. Give the final answer as soon as an output "
              "contains it."),
}

FAMILIES = {"shell": shell, "toolargs": toolargs, "precise": precise, "shellagent": shellagent, "sqlagent": sqlagent,
            "shellhard": shellhard, "sqlhard": sqlhard}


def parse_target(t: str):
    preset, _, rest = t.partition(":")
    model, _, strength = rest.partition("+")[0].partition("@")
    return preset, model, strength or None


def target_suffix(t: str) -> str | None:
    """The control prompt named after '+' in a target (local:glimmer@low+batch -> 'batch'), or None."""
    name = t.partition(":")[2].partition("+")[2]
    if name and name not in SUFFIXES:
        raise SystemExit(f"unknown suffix +{name} in {t}: use one of {', '.join(SUFFIXES)}")
    return name or None


def parse_seeds(spec: str) -> list[int]:
    """'2-9' -> [2..9]; '2,5,7' -> [2, 5, 7]; '3' -> [3]."""
    out: list[int] = []
    for part in spec.split(","):
        lo, dash, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi) + 1)) if dash else [int(lo)]
    return out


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
    ap.add_argument("--families", default="shell,toolargs,precise", help="also: shellagent, sqlagent (multi-step)")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("-k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", help="several item seeds in one run, e.g. 2-9 or 2,3,5 (--n items per family per seed); "
                    "overrides --seed")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192, help="thinking models need room; cut-offs show as 'no command' (length)")
    ap.add_argument("--max-turns", type=int, default=8, help="turns for multi-step families. The budget is never shown to "
                    "the model, so scripts/budget_report.py reads accuracy at every smaller budget off one generous run")
    ap.add_argument("--drop-reasoning", action="store_true", help="multi-step: do NOT pass the model's earlier reasoning "
                    "back. Off by default: Glimmer's chat template renders past reasoning (to=self), so dropping it runs "
                    "the model outside its own format")
    ap.add_argument("--keep-reasoning", action="store_true", help="kept for old commands; reasoning is kept by default")
    ap.add_argument("--scale", type=int, default=1, help="multi-step: bigger worlds (files, rows) x N; 1 = the original worlds")
    ap.add_argument("--full-transcripts", action="store_true", help="multi-step: also save each untruncated conversation, "
                    "reasoning included (training data for rejection sampling)")
    ap.add_argument("--system-suffix", help="append to the system prompt: a preset name (" + ", ".join(SUFFIXES) +
                    ") or literal text. `efficient` is a control; `batch` is for sampling training runs, and build_agent_sft.py strips any suffix from the saved prompt")
    ap.add_argument("--dry-run", action="store_true", help="4 items per family, one sample")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true", help="skip the episodes already saved in --out/samples.partial.jsonl "
                    "(every finished episode is saved there as it ends; API errors are re-run)")
    ap.add_argument("--max-consecutive-errors", type=int, default=25, help="stop early when this many API errors come in "
                    "a row (the server is gone); what finished is kept for --resume")
    a = ap.parse_args()
    stop_on_interrupt()
    require_local_url(a.targets)
    per_target = {t: target_suffix(t) for t in a.targets}
    if a.system_suffix and any(per_target.values()):
        raise SystemExit("give the control prompt either per target (+name) or with --system-suffix, not both")
    fams = [f for f in a.families.split(",") if f]
    seeds = parse_seeds(a.seeds) if a.seeds else [a.seed]
    items = []
    for f in fams:
        gen = FAMILIES[f].generate
        nn = 4 if a.dry_run else a.n
        for sd in seeds:
            items += gen(nn, sd, a.scale) if hasattr(FAMILIES[f], "agent_loop") else gen(nn, sd)
    keep_reasoning = not a.drop_reasoning
    suffix = SUFFIXES.get(a.system_suffix or "", a.system_suffix or "")
    k = 1 if a.dry_run else a.k

    jobs = []
    for t in a.targets:
        preset, model, strength = parse_target(t)
        key = os.environ.get(PRESETS[preset]["key_env"], "")
        if not key:
            print(f"skip {t}: set {PRESETS[preset]['key_env']}"); continue
        for it in items:
            for s in range(k):
                jobs.append((t, preset, model, strength, key, it, s))

    def one(job):
        t, preset, model, strength, key, it, s = job
        msgs = [dict(m) for m in it["messages"]]
        sfx = SUFFIXES[per_target[t]] if per_target[t] else suffix
        if sfx and msgs[0]["role"] == "system":
            msgs[0]["content"] += "\n" + sfx
        if strength:
            if msgs[0]["role"] == "system":
                msgs[0]["content"] += f"\nReasoning strength: {strength}"
            else:
                msgs.insert(0, {"role": "system", "content": f"Reasoning strength: {strength}"})
        mod = FAMILIES[it["family"]]
        if hasattr(mod, "agent_loop"):  # multi-turn family: the module drives the conversation
            def call(m, tools):
                b = {"model": model, "messages": m, "tools": tools, "tool_choice": "auto", "temperature": a.temperature,
                     "max_tokens": a.max_tokens, "seed": 1000 + s}
                rr = chat(PRESETS[preset]["base_url"], key, b)
                if "error" in rr:
                    return None, rr["error"], {}
                m = dict(rr["choices"][0]["message"])
                m["finish_reason"] = rr["choices"][0].get("finish_reason")  # read by the loop, never sent back
                return m, None, rr.get("usage") or {}
            text, transcript, info = mod.agent_loop({**it, "messages": msgs}, call, a.max_turns, keep_reasoning)
            if info.get("error"):
                return t, it, s, None, info["error"], info
            short = [{"role": m["role"], "content": str(m.get("content") or "")[:1500],
                      **({"cmd": [tc["function"].get("arguments", "")[:300] for tc in m["tool_calls"]]} if m.get("tool_calls") else {})}
                     for m in transcript[2:]]
            agent = {**info, "transcript": short}
            if a.full_transcripts:
                agent["full"] = {"messages": transcript, "tools": it["tools"]}
            return t, it, s, {"content": text, "agent": agent}, None, info
        body = {"model": model, "messages": msgs, "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": 1000 + s}
        if it.get("tools"):
            body["tools"], body["tool_choice"] = it["tools"], "auto"
        r = chat(PRESETS[preset]["base_url"], key, body)
        if "error" in r:
            return t, it, s, None, r["error"], {}
        msg = dict(r["choices"][0]["message"])
        msg["finish_reason"] = r["choices"][0].get("finish_reason")
        return t, it, s, msg, None, r.get("usage") or {}

    res = defaultdict(lambda: defaultdict(list))   # target -> family -> [(ok, subtype)]
    sub = defaultdict(lambda: defaultdict(list))   # (target, family) -> subtype -> [ok]
    usage = defaultdict(lambda: defaultdict(float))
    rows = []
    out = Path(a.out or f"runs/scan_{time.strftime('%m%d-%H%M')}{'_dry' if a.dry_run else ''}")
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "samples.partial.jsonl"
    by_id = {it["id"]: it for it in items}
    if a.resume and partial.exists():
        done = {}
        for ln in partial.open():
            if ln.strip():
                r = json.loads(ln)
                if not str(r.get("detail", "")).startswith("ERROR") and r["id"] in by_id:
                    done[(r["target"], r["id"], r["sample"])] = r
        jobs = [j for j in jobs if (j[0], j[5]["id"], j[6]) not in done]
        for r in done.values():
            it = by_id[r["id"]]
            rows.append(r)
            res[r["target"]][it["family"]].append(r["ok"])
            sub[(r["target"], it["family"])][it["subtype"]].append(r["ok"])
            usage[r["target"]]["completion_tokens"] += float(((r.get("agent") or {}).get("completion_tokens")) or 0)
        print(f"resume: {len(done)} episodes already saved, {len(jobs)} to run")
    part = partial.open("w")
    for r in rows:
        part.write(json.dumps(r, ensure_ascii=False) + "\n")
    part.flush()
    aborted, consecutive = False, 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            t, it, s, msg, err, u = f.result()
            for kk in ("prompt_tokens", "completion_tokens"):
                usage[t][kk] += float(u.get(kk) or 0)
            if err:
                ok, detail, text, calls = False, f"ERROR {err[:100]}", "", []
            else:
                text, calls = msg.get("content") or "", parse_calls(msg)
                ok, detail = FAMILIES[it["family"]].score(it, text, calls)
                fr = (msg or {}).get("finish_reason") or ""
                if not ok and fr == "length":
                    detail += " (cut off: max_tokens)"
            res[t][it["family"]].append(ok)
            sub[(t, it["family"])][it["subtype"]].append(ok)
            rows.append({"target": t, "id": it["id"], "sample": s, "ok": ok, "detail": detail, "answer": it.get("answer"),
                         "text": text[:3000],
                         "calls": calls, "agent": (msg or {}).get("agent")})
            part.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            part.flush()
            consecutive = consecutive + 1 if err else 0
            if consecutive >= a.max_consecutive_errors:
                print(f"\nSTOPPED: {consecutive} API errors in a row (last: {str(err)[:120]}). The server is probably "
                      f"down: restart it, then run the same command with --resume.")
                for ff in futs:
                    ff.cancel()
                aborted = True
                break
            print(f"[{n}/{len(jobs)}] {t.split(':')[1][-28:]} {it['id']} #{s}: {'ok' if ok else 'X'} {'' if ok else detail[:90]}")

    part.close()
    if aborted:
        print(f"kept {len(rows)} finished episodes in {partial}")
        return 2
    targets = list(res)
    agent_note = (f"; max turns {a.max_turns}; reasoning {'dropped' if a.drop_reasoning else 'kept'}; scale {a.scale}"
                  + (f"; system suffix {a.system_suffix[:40]!r}" if a.system_suffix else "")
                  if any(hasattr(FAMILIES[f], "agent_loop") for f in fams) else "")
    seed_note = f"seeds {a.seeds}" if a.seeds else f"seed {a.seed}"
    L = ["# Weakness scan", "", f"families {fams}; {len(items) // max(len(fams), 1)} items each; k={k}; {seed_note}{agent_note}", "",
         "| Family | " + " | ".join(t.split(":", 1)[1] for t in targets) + " |", "|---|" + "---|" * len(targets)]
    for f in fams:
        L.append(f"| {f} | " + " | ".join(f"{sum(res[t][f]) / max(len(res[t][f]), 1):.1%}" for t in targets) + " |")
    L.append("| output tokens | " + " | ".join(f"{int(usage[t]['completion_tokens']):,}" for t in targets) + " |")
    for f in fams:
        subs = sorted({s for t in targets for s in sub[(t, f)]})
        L += ["", f"**{f}** by subtype", "", "| Subtype | " + " | ".join(t.split(":", 1)[1][-30:] for t in targets) + " |",
              "|---|" + "---|" * len(targets)]
        for s in subs:
            L.append(f"| {s} | " + " | ".join(
                (lambda v: f"{sum(v)}/{len(v)}" if v else "-")(sub[(t, f)].get(s, [])) for t in targets) + " |")
    report = "\n".join(L) + "\n"
    print("\n" + report)
    (out / "report.md").write_text(report)
    with (out / "samples.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
