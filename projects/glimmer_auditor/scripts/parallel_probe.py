#!/usr/bin/env python3
"""Do the adapter's parallel tool calls reach the agent? Whole episodes, every turn: parsed calls against raw tokens.

    python scripts/parallel_probe.py               # dev seed 10: shellagent, shellhard, sqlagent; 6 items each; ~10 min

Why: the training rows render a turn with several calls the way Glimmer's chat template does: one
`<|start|>assistant to=run<|message|><atem:function_calls>...</atem:function_calls>` segment per call, joined by
`<|eom|>`, with `<|eot|>` after the last. Base Glimmer, asked for parallel calls, writes several `<atem:invoke>` blocks
inside one segment instead (wrong: update29's control shows base Glimmer writes the template's own format, one segment
per call, and the server parses every segment). If the server stopped at `<|eom|>`, or its tool parser read only the
first segment, the adapter's later calls would never reach the agent and every turn would look like a single call.

Update28 asked first turns only, where even the base + batch control made one call each: inconclusive. This runs each
episode as the evals do (the same agent loops, temperature 0.7, seed 1000 + sample) and asks every turn once with
`logprobs` on, so the raw tokens come back with the parsed message of the same sample. Per turn:
  parsed    calls in the parsed tool_calls: what the agent runs
  invokes   <atem:invoke blocks the model wrote, read from the raw tokens (its reasoning segment left out)
  blocks    <atem:function_calls> blocks in the raw tokens: one per segment in the template's format; one block holds
            all the calls in base Glimmer's own format
  ends eom  the raw output ends in <|eom|> right after a call: the model meant to go on and was stopped
A turn whose raw output holds 2 or more calls but fewer were parsed was cut by the serving stack. A turn that wrote a
call the parser could not read (an unclosed one, say) is a broken call, not a cut: update29 counted those as cuts.

    python scripts/parallel_probe.py --summarize runs/dev/parallel_probe_episodes.jsonl   # re-read saved rows, no server
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from auditor.gen.llm import PRESETS, require_local_url  # noqa: E402
from probe.client import chat  # noqa: E402
from scripts.weakness_scan import FAMILIES, SUFFIXES, parse_target, stop_on_interrupt, target_suffix  # noqa: E402

SETTINGS = ["local:glimmer@low+batch", "local:auditor", "local:auditor@low"]
CONTROL = SETTINGS[0]


def build_messages(item: dict, target: str) -> list[dict]:
    """The scan's own prompt for this target: the family's system prompt, then the suffix, then the strength line."""
    msgs = [dict(m) for m in item["messages"]]
    sfx, strength = target_suffix(target), parse_target(target)[2]
    if sfx:
        msgs[0]["content"] += "\n" + SUFFIXES[sfx]
    if strength:
        msgs[0]["content"] += f"\nReasoning strength: {strength}"
    return msgs


def calls_part(raw: str) -> str:
    """The raw output after its reasoning segment, so a tag the model only thinks about is not counted as a call."""
    s = raw.lstrip()
    if s.startswith("to=self") and "<|eom|>" in s:
        return s.split("<|eom|>", 1)[1]
    return raw


def raw_stats(choice: dict) -> dict:
    toks = [c.get("token", "") for c in ((choice.get("logprobs") or {}).get("content") or [])]
    raw = "".join(toks)
    part, tail = calls_part(raw), raw.rstrip()
    return {"invokes": part.count("<atem:invoke"), "blocks": part.count("<atem:function_calls>"),
            "ends_eom": tail.endswith("<|eom|>") and "</atem:function_calls>" in tail[-200:],
            "specials": "<|" in raw, "has_raw": bool(toks), "raw_tail": raw[-900:]}


def episode(base_url: str, key: str, item: dict, target: str, sample: int, max_turns: int, max_tokens: int) -> list[dict]:
    """One episode through the family's own agent loop; returns a row per turn (and one error row if it was lost)."""
    model = parse_target(target)[1]
    rows: list[dict] = []
    head = {"target": target, "id": item["id"], "family": item["family"], "sample": sample}

    def call(msgs, tools):
        body = {"model": model, "messages": msgs, "tools": tools, "tool_choice": "auto", "temperature": 0.7,
                "max_tokens": max_tokens, "seed": 1000 + sample, "logprobs": True}
        r = chat(base_url, key, body, timeout=600)
        if "error" in r:
            return None, r["error"], {}
        ch = r["choices"][0]
        m = dict(ch["message"])
        m["finish_reason"] = ch.get("finish_reason")  # read by the loop, never sent back
        rows.append({**head, "turn": len(rows) + 1, "parsed_calls": len(m.get("tool_calls") or []),
                     "finish": ch.get("finish_reason"), **raw_stats(ch)})
        return m, None, r.get("usage") or {}

    mod = FAMILIES[item["family"]]
    _, _, info = mod.agent_loop({**item, "messages": build_messages(item, target)}, call, max_turns, True)
    if info.get("error"):
        rows.append({**head, "error": str(info["error"])[:200]})
    return rows


def _pct(x: int, n: int) -> str:
    return f"{x / n:.0%} ({x})" if n else "-"


def is_cut(r: dict) -> bool:
    return (r["invokes"] >= 2 and r["invokes"] > r["parsed_calls"]) or r["ends_eom"]


def is_broken(r: dict) -> bool:
    return r["invokes"] > r["parsed_calls"] and not is_cut(r)


def summarize(rows: list[dict]) -> str:
    L = ["| setting | family | turns | parsed 2+ | raw 2+ invokes | raw 2+ blocks | cut | broken call | ends <|eom|> | lost |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    fams = list(dict.fromkeys(r["family"] for r in rows))
    for t in dict.fromkeys(r["target"] for r in rows):
        for f in fams + ["all"]:
            sel = [r for r in rows if r["target"] == t and (f == "all" or r["family"] == f)]
            ok = [r for r in sel if "error" not in r]
            n = len(ok)
            L.append(f"| {t.split(':', 1)[1] if f == fams[0] or f == 'all' else ''} | {f} | {n} | "
                     f"{_pct(sum(r['parsed_calls'] >= 2 for r in ok), n)} | {_pct(sum(r['invokes'] >= 2 for r in ok), n)} | "
                     f"{_pct(sum(r['blocks'] >= 2 for r in ok), n)} | {_pct(sum(is_cut(r) for r in ok), n)} | "
                     f"{_pct(sum(is_broken(r) for r in ok), n)} | "
                     f"{_pct(sum(r['ends_eom'] for r in ok), n)} | {sum('error' in r for r in sel)} |")
    return "\n".join(L)


def verdict(rows: list[dict]) -> str:
    ok = [r for r in rows if "error" not in r]
    ctrl = [r for r in ok if r["target"] == CONTROL]
    tr = [r for r in ok if "auditor" in r["target"]]
    notes = []
    if ok and not any(r["has_raw"] for r in ok):
        return ("Verdict: UNREADABLE. The server sent no logprobs, so the raw tokens cannot be read. Nothing is settled; "
                "send me this output.")
    if ok and not any(r["specials"] for r in ok):
        notes.append("Note: the raw tokens came back without special tokens, so `ends <|eom|>` cannot be read here. "
                     "The call counts can.")
    if not ctrl or not tr:
        return "Verdict: no turns to read: the episodes were lost (see the lost column)."
    cut_tr, cut_ctrl = [r for r in tr if is_cut(r)], [r for r in ctrl if is_cut(r)]
    broken = sum(is_broken(r) for r in tr)
    if broken:
        notes.append(f"Note: {broken} trained turn(s) wrote a call the parser could not read (a broken call, not a cut).")
    if cut_ctrl:
        notes.append(f"Note: the serving stack also cut {len(cut_ctrl)} of the control's {len(ctrl)} turns.")
    ctrl_par = sum(r["parsed_calls"] >= 2 for r in ctrl)
    tr_raw = sum(r["invokes"] >= 2 for r in tr)
    tr_par = sum(r["parsed_calls"] >= 2 for r in tr)
    if cut_tr:
        v = (f"Verdict: SERVING CUTS CALLS. In {len(cut_tr)} of {len(tr)} trained turns the raw output holds more calls "
             "than reached the agent. Fix serving first, then re-run the sft-v1 dev gate. Hold Step D.")
    elif ctrl_par == 0:
        v = (f"Verdict: INCONCLUSIVE. The control made no parallel calls in its {len(ctrl)} turns either, so a 0 for the "
             "trained model says nothing. Run again with --n 12.")
    elif tr_raw == 0:
        v = (f"Verdict: NOT LEARNED. The control's parallel calls reached the agent in {_pct(ctrl_par, len(ctrl))} of its "
             f"{len(ctrl)} turns. The trained model wrote one call per turn in all {len(tr)} of its turns, in the raw "
             "tokens too. Serving is fine; the adapter did not learn parallel calls. Step D can run.")
    else:
        v = (f"Verdict: the trained model made parallel calls that reached the agent in {_pct(tr_par, len(tr))} of its "
             f"{len(tr)} turns, which the dev gate did not see. Hold Step D and send me this output.")
    return "\n".join([v] + notes)


def example(rows: list[dict], pick, label: str) -> str:
    r = next((r for r in rows if "error" not in r and pick(r)), None)
    if not r:
        return ""
    return f"\n{label} ({r['target'].split(':', 1)[1]}, {r['id']}, turn {r['turn']}): the raw output ends with\n...{r['raw_tail']}\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="shellagent,shellhard,sqlagent")
    ap.add_argument("--n", type=int, default=6, help="items per family")
    ap.add_argument("--seed", type=int, default=10, help="world seed: 10 and 11 are the dev seeds")
    ap.add_argument("-k", type=int, default=1, help="samples per item")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="runs/dev/parallel_probe_episodes.jsonl")
    ap.add_argument("--summarize", metavar="ROWS", help="print the table and verdict for saved rows; asks no server")
    a = ap.parse_args(argv)
    if a.summarize:
        rows = [json.loads(ln) for ln in Path(a.summarize).read_text().splitlines() if ln.strip()]
        print(summarize(rows) + "\n\n" + verdict(rows))
        print(example(rows, lambda r: "auditor" in r["target"] and is_broken(r), "trained turn with a broken call"), end="")
        return 0
    stop_on_interrupt("nothing is saved; run the same command again")
    require_local_url(["local:"])
    base_url = PRESETS["local"]["base_url"]
    key = os.environ.get(PRESETS["local"]["key_env"], "")
    fams = [f for f in a.families.split(",") if f]
    bad = [f for f in fams if not hasattr(FAMILIES.get(f), "agent_loop")]
    if bad:
        raise SystemExit(f"not a multi-step family: {', '.join(bad)}")
    items = [it for f in fams for it in FAMILIES[f].generate(a.n, a.seed, 1)]
    jobs = [(it, t, s) for t in SETTINGS for it in items for s in range(a.k)]
    print(f"{len(jobs)} episodes: {len(items)} items x {len(SETTINGS)} settings x {a.k}; up to {a.max_turns} turns each",
          flush=True)
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(episode, base_url, key, it, t, s, a.max_turns, a.max_tokens) for it, t, s in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows += f.result()
            if i % 10 == 0 or i == len(futs):
                print(f"  episodes {i}/{len(futs)}", flush=True)
    order = {t: i for i, t in enumerate(SETTINGS)}
    rows.sort(key=lambda r: (order[r["target"]], r["id"], r["sample"], r.get("turn", 99)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("\n" + summarize(rows) + "\n\n" + verdict(rows))
    print(example(rows, lambda r: r["target"] == CONTROL and r["parsed_calls"] >= 2, "control turn with parallel calls"), end="")
    print(example(rows, lambda r: "auditor" in r["target"] and is_cut(r), "trained turn the server cut"), end="")
    print(example(rows, lambda r: "auditor" in r["target"] and is_broken(r), "trained turn with a broken call"), end="")
    print(f"\nrows in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
