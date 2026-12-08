#!/usr/bin/env python3
"""Stage B data: offline GRPO groups from whole agent episodes, and the round-2 rejection-sampling (RFT) rows.

    python scripts/build_grpo_agent.py runs/r2_easy runs/r2_hard --out data/grpo/agent-r2.jsonl

Reads round-2 runs (finished, or still running: their samples.partial.jsonl is read as it stands) made with `weakness_scan.py --full-transcripts -k 8` by the Stage B candidate on TRAINING seeds
(100 and up; eval and dev seeds 0-13 are refused). Every item becomes one group: the prompt (system + task), every
sampled episode as a completion (model turns and the tool outputs between them, which the tool_mask patch keeps out
of the loss), and one reward per episode. Registered Dec 8, 12:35 IST and amended 12:55 IST, both before any round-2
sample existed (claude/stage-b-2026-12-08.md):

    right       1.0 - 0.02 x model turns - 0.00002 x output tokens     (about 0.3 at 32 turns and 8k tokens)
    no answer  -0.5                                                     (ran out of turns, or never answered)
    wrong      -1.0                                                     (a final answer that is not right)
    every outcome: -0.05 per refused command, at most -0.2

A right answer always beats giving up, and giving up beats a wrong answer only mildly: answering pays whenever the
policy is right more than about 27% of the time, so the reward does not teach running out the clock. Groups with no
right episode are dropped (they would only rank one failure over another), as are groups whose rewards are all equal
and items with fewer than two usable episodes. Groups where every episode is right stay: their rewards still differ
by turns and tokens, which is the efficiency signal. An episode longer than the completion cap (estimated at 3
characters a token, so it errs toward dropping) is left out of its group: cut at the cap it would lose its answer.
An episode with a cut-off or unparsed turn stays in its group with its outcome's reward: the policy did produce it.

The system prompt is reset to the family's own prompt (as build_agent_sft.py does), so no sampling suffix reaches
the data. `--rft-out` also writes the shortest right episode per item as SFT rows (the RFT round-2 baseline).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_agent_sft import MIN_TRAIN_SEED, MODULES  # noqa: E402

FIRST_ALLOWED_SEED = max(MIN_TRAIN_SEED, 14)   # 0-9 held out, 10-13 dev
W_TURN, W_TOKEN = 0.02, 0.00002
R_WRONG, R_NO_ANSWER = -1.0, -0.5
W_REFUSED, REFUSED_CAP = 0.05, 4
COMPLETION_CAP = 16384          # configs/grpo-glimmer-agent-lora.yaml max_completion_length
CHARS_PER_TOKEN = 3.0           # an under-estimate of Glimmer's characters per token: errs toward dropping


def outcome(r: dict) -> str:
    """As the eval tables count it: right; no answer (ran out of turns); otherwise a wrong final answer."""
    if r.get("ok"):
        return "right"
    return "ran_out" if "turns exhausted" in str(r.get("detail", "")) else "wrong"


def reward(r: dict) -> float:
    o = outcome(r)
    ag = r.get("agent") or {}
    refused = W_REFUSED * min(int(ag.get("refused") or 0), REFUSED_CAP)
    if o == "wrong":
        return round(R_WRONG - refused, 6)
    if o == "ran_out":
        return round(R_NO_ANSWER - refused, 6)
    return round(1.0 - W_TURN * float(ag.get("turns") or 0) - W_TOKEN * float(ag.get("completion_tokens") or 0)
                 - refused, 6)


def est_tokens(messages: list[dict]) -> int:
    """A generous token estimate of the rendered completion (text, reasoning, call arguments, tool outputs)."""
    n = 0
    for m in messages:
        n += len(m.get("content") or "") + len(m.get("reasoning_content") or "") + 40
        for tc in m.get("tool_calls") or []:
            n += len(str((tc.get("function") or {}).get("arguments") or "")) + 40
    return int(n / CHARS_PER_TOKEN)


def episode_messages(messages: list[dict], family: str) -> list[dict] | None:
    """System (the family's own prompt) + task + every later turn, tool calls with JSON-text arguments, tool outputs
    named; None when the run was sampled under another prompt version."""
    system = MODULES[family].SYSTEM
    if not messages or messages[0].get("role") != "system" or not messages[0].get("content", "").startswith(system):
        return None
    out = [{"role": "system", "content": system}]
    names = {}
    for m in messages[1:]:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": m.get("content") or ""})
        elif role == "assistant":
            am = {"role": "assistant", "content": m.get("content") or ""}
            r = m.get("reasoning_content") or m.get("reasoning")
            if r:
                am["reasoning_content"] = r
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    calls.append({"id": tc.get("id", ""), "type": "function",
                                  "function": {"name": fn.get("name", ""),
                                               "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
                    names[tc.get("id", "")] = fn.get("name", "")
                am["tool_calls"] = calls
            out.append(am)
        elif role == "tool":
            tid = m.get("tool_call_id", "")
            out.append({"role": "tool", "tool_call_id": tid, "name": m.get("name") or names.get(tid, ""),
                        "content": m.get("content") or ""})
    if len(out) < 3 or out[1]["role"] != "user" or out[2]["role"] != "assistant":
        return None
    return out


def collect(runs: list[str]) -> tuple[dict, Counter]:
    by_item, skipped = defaultdict(list), Counter()
    for run in runs:
        src = Path(run) / "samples.jsonl"
        if not src.exists():
            src = Path(run) / "samples.partial.jsonl"
        lines = src.read_text(encoding="utf-8").splitlines()
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                if i == len(lines) - 1 and src.name.endswith("partial.jsonl"):
                    skipped["last line still being written"] += 1     # the run is still going: read what is done
                    continue
                raise
            fam = r["id"].split("/")[0]
            if fam not in MODULES:
                continue
            seed = int(r["id"].split("/")[1])
            if seed < FIRST_ALLOWED_SEED:
                raise SystemExit(f"{run}: {r['id']} is from seed {seed}; Stage B data must come from seeds >= "
                                 f"{FIRST_ALLOWED_SEED} (0-9 are held out, 10-13 are dev)")
            if str(r.get("detail", "")).startswith("ERROR"):
                skipped["API error"] += 1
                continue
            full = (r.get("agent") or {}).get("full")
            if not full:
                skipped["no full transcript (run without --full-transcripts)"] += 1
                continue
            msgs = episode_messages(full.get("messages") or [], fam)
            if msgs is None:
                skipped["other prompt version or no model turn"] += 1
                continue
            by_item[r["id"]].append({"row": r, "messages": msgs, "tools": full.get("tools")})
    return by_item, skipped


MIN_EPISODES = 4     # an item still being sampled (or mostly cut) gives too few episodes to compare


def build(runs: list[str], seed: int = 0, min_episodes: int = MIN_EPISODES) -> tuple[list[dict], list[dict], dict]:
    by_item, skipped = collect(runs)
    groups, rft, stats = [], [], defaultdict(Counter)
    for item_id in sorted(by_item):
        fam = item_id.split("/")[0]
        for e in by_item[item_id]:
            stats[fam][outcome(e["row"])] += 1
        eps = [e for e in by_item[item_id] if est_tokens(e["messages"][2:]) <= COMPLETION_CAP]
        stats[fam]["episodes dropped: over the completion cap"] += len(by_item[item_id]) - len(eps)
        rewards = [reward(e["row"]) for e in eps]
        right = [e for e in eps if outcome(e["row"]) == "right"]
        clean = [e for e in right if not (e["row"]["agent"].get("refused") or e["row"]["agent"].get("cut_off_turns")
                                          or e["row"]["agent"].get("unparsed_turns"))]
        if clean:
            best = min(clean, key=lambda e: ((e["row"]["agent"].get("turns") or 99),
                                             e["row"]["agent"].get("completion_tokens") or 1e9))
            ag = best["row"]["agent"]
            rft.append({"messages": best["messages"], "tools": best["tools"],
                        "meta": {"id": item_id, "family": fam, "level": "default", "source": "rft-r2",
                                 "turns": ag.get("turns"), "calls": ag.get("commands"),
                                 "completion_tokens": ag.get("completion_tokens"), "candidates": len(clean)}})
        if len(eps) < max(2, min_episodes):
            stats[fam][f"groups dropped: fewer than {max(2, min_episodes)} episodes"] += 1
            continue
        if not right:
            stats[fam]["groups dropped: no right episode"] += 1
            continue
        if max(rewards) == min(rewards):
            stats[fam]["groups dropped: all rewards equal"] += 1
            continue
        prompt = eps[0]["messages"][:2]
        if any(e["messages"][:2] != prompt for e in eps):
            stats[fam]["groups dropped: prompts differ"] += 1
            continue
        groups.append({"prompt": prompt, "completions": [e["messages"][2:] for e in eps], "rewards": rewards,
                       "tools": eps[0]["tools"],
                       "meta": {"id": item_id, "family": fam, "n": len(eps),
                                "right": sum(outcome(e["row"]) == "right" for e in eps),
                                "wrong": sum(outcome(e["row"]) == "wrong" for e in eps)}})
        stats[fam]["groups kept"] += 1
    rng = random.Random(seed)
    rng.shuffle(groups)
    rng.shuffle(rft)
    return groups, rft, {"skipped": dict(skipped), "by_family": {f: dict(c) for f, c in stats.items()}}


def report(groups: list[dict], rft: list[dict], info: dict) -> str:
    L = ["| family | episodes right / wrong / no answer | over the cap | groups kept | dropped: no right / flat | RFT rows "
         "| mean reward (kept) |", "|---|---|---|---|---|---|---|"]
    for fam in sorted(info["by_family"]):
        c = info["by_family"][fam]
        rs = [x for g in groups if g["meta"]["family"] == fam for x in g["rewards"]]
        L.append(f"| {fam} | {c.get('right', 0)} / {c.get('wrong', 0)} / {c.get('ran_out', 0)} | "
                 f"{c.get('episodes dropped: over the completion cap', 0)} | {c.get('groups kept', 0)} | "
                 f"{c.get('groups dropped: no right episode', 0)} / {c.get('groups dropped: all rewards equal', 0)} | "
                 f"{sum(r['meta']['family'] == fam for r in rft)} | {st.mean(rs) if rs else float('nan'):.3f} |")
    L.append("")
    L.append(f"{len(groups)} groups, {sum(len(g['completions']) for g in groups)} completions; skipped: "
             + (", ".join(f"{k} {v}" for k, v in info["skipped"].items()) or "none"))
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="round-2 run folders (weakness_scan --full-transcripts -k 8)")
    ap.add_argument("--out", required=True, help="offline GRPO groups (jsonl)")
    ap.add_argument("--rft-out", help="also write the shortest right episode per item as SFT rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-episodes", type=int, default=MIN_EPISODES, help="smallest group kept (default 4)")
    a = ap.parse_args(argv)
    groups, rft, info = build(a.runs, a.seed, a.min_episodes)
    if not groups:
        raise SystemExit("no group with differing rewards: nothing for GRPO to learn from")
    for path, rows in ((a.out, groups), (a.rft_out, rft)):
        if path:
            p = Path(path)
            if p.exists():
                raise SystemExit(f"{p} already exists: move it away first (nothing was written)")
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    text = report(groups, rft, info)
    Path(a.out).with_suffix(".md").write_text(f"# Stage B groups {Path(a.out).name}\n\nfrom {', '.join(a.runs)}\n\n"
                                              f"{text}\n", encoding="utf-8")
    print(text + f"\n\nwrote {a.out}" + (f" and {a.rft_out}" if a.rft_out else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
