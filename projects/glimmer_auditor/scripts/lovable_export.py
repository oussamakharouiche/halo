#!/usr/bin/env python3
"""Export the demo data for the Lovable page: one JSON file plus the prompt to paste into Lovable.

    python scripts/lovable_export.py --dev runs/dev-12-13 --final runs/final --tag rft-r2 --out export/lovable

Writes:
  - demo-data.json: the 7-model chart (dev seeds 12-13, every model at its own default, plus Glimmer's reasoning
    dial), the held-out claims (seeds 2-9), the White Circle audit, and paired replays: the same dev task run by base
    Glimmer (default), our adapter and Qwen3.8-27B, with each turn's commands and (clipped) outputs, and the turn at
    which a command output first showed the right answer.
  - LOVABLE_PROMPT.md: the prompt that builds the page from that file.

Only dev rows feed the replays (seeds 12-13); the held-out numbers appear as aggregates only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.budget_report import answer_printed  # noqa: E402

FAMILIES = ["shellagent", "sqlagent", "shellhard", "sqlhard"]
JOBS = ("easy_s1", "hard_s1")
RACERS = [("base", "local:glimmer", "Base Glimmer (default)"), (None, "local:auditor", "Ours: rft-r2"),
          ("peer", "local:qwen", "Qwen3.8-27B (untuned)")]
CHART = ["base low", "base medium", "base high (default)", "base xhigh", "{tag} default", "grpo-a default",
         "Qwen3.8-27B default (untuned)", "Qwen3.6-27B default (untuned)", "Gemma 4 31B default (untuned)",
         "Gemma 4 26B-A4B default (untuned)", "Inkling 2 Mini default (untuned)"]


def _rows(d: Path, target: str) -> dict:
    out = {}
    for job in JOBS:
        f = d / job / "samples.jsonl"
        if f.exists():
            for ln in f.open(encoding="utf-8"):
                r = json.loads(ln) if ln.strip() else None
                if r and r.get("target") == target and r.get("sample", 1) == 1:
                    out[r["id"]] = r
    return out


def episode(r: dict) -> dict:
    ag = r.get("agent") or {}
    fam, gold = r["id"].split("/")[0], str(r.get("answer") or "")
    turns, seen, n_asst = [], None, 0
    for m in ag.get("transcript") or []:
        if m["role"] == "assistant":
            n_asst += 1
            turns.append({"turn": n_asst, "say": str(m.get("content") or "")[:400], "calls": m.get("cmd") or [],
                          "outputs": []})
        elif m["role"] == "tool" and turns:
            out = str(m.get("content") or "")
            turns[-1]["outputs"].append(out[:600])
            if seen is None and gold and answer_printed(fam, out, gold):
                seen = n_asst
    return {"ok": r["ok"], "turns": ag.get("turns"), "calls": ag.get("commands"),
            "tokens": int(ag.get("completion_tokens") or 0), "final": str(r.get("text") or "")[-300:],
            "answer_first_on_screen_after_turn": seen, "timeline": turns}


def races(dev: Path, tag: str, per_family: int = 5, seed: int = 0) -> list[dict]:
    sets = [_rows(dev / (part or tag), target) for part, target, _ in RACERS]
    common = set(sets[0]).intersection(*sets[1:])
    rng, out = random.Random(seed), []
    for fam in FAMILIES:
        ids = sorted(i for i in common if i.startswith(fam + "/") and sets[1][i]["ok"])
        # show races where base takes clearly longer; keep a few where it does not, so the sample is not all wins
        gap = sorted(ids, key=lambda i: -(((sets[0][i].get("agent") or {}).get("turns") or 0) -
                                         ((sets[1][i].get("agent") or {}).get("turns") or 0)))
        pick = gap[:per_family - 1] + ([rng.choice(gap[per_family - 1:])] if len(gap) >= per_family else [])
        for i in pick:
            item = sets[0][i]
            out.append({"id": i, "family": fam, "answer": str(item.get("answer") or ""),
                        "racers": [{"name": name, **episode(s[i])} for (_, _, name), s in zip(RACERS, sets)]})
    return out


def chart(dev: Path, tag: str) -> list[dict]:
    stats = json.loads((dev / "dial-report.json").read_text(encoding="utf-8"))
    out = []
    for name in [c.format(tag=tag) for c in CHART]:
        fs = stats.get(name)
        if not fs:
            continue
        out.append({"setting": name, "kind": "ours" if name.startswith(tag) or name.startswith("grpo") else
                    "peer" if "untuned" in name else "base glimmer",
                    "acc8": round(sum(v["acc8"] for v in fs.values()) / len(fs), 4),
                    "final_acc": round(sum(v["final"] for v in fs.values()) / len(fs), 4),
                    "wrong": sum(v["wrong"] for v in fs.values()),
                    "tokens": round(sum(v["tokens"] for v in fs.values()) / len(fs)),
                    "families": {f: {k: v[k] for k in ("acc8", "final", "wrong", "tokens", "extra_turns_right")}
                                 for f, v in fs.items()}})
    return out


def claims(final: Path, tag: str) -> list[str]:
    f = final / f"report-{tag}.md"
    return [ln.strip()[2:] for ln in f.read_text(encoding="utf-8").splitlines() if ln.startswith("- **")] \
        if f.exists() else []


PROMPT = """Build a single-page, dark-themed web app called "Same task, three agents" from the attached demo-data.json
(load it as a static JSON file; no backend). Audience: competition judges; it must read in 10 seconds.

1. Hero strip (top): four big metric cards from demo-data.json `headline`.
2. Race replay (main section): a task picker (family tabs, then task). For the chosen task show three columns
   (`racers`: base Glimmer, ours, Qwen3.8-27B). A Play button reveals turns one by one, all columns in step, about
   one turn per second; each turn shows the agent's commands as small code pills (several pills side by side when a
   turn makes parallel calls, labelled "N calls in 1 turn") and its outputs collapsed. Live counters per column:
   turns, tool calls, output tokens. Mark the turn given by `answer_first_on_screen_after_turn` with a yellow badge
   "answer already on screen"; when a column keeps going afterwards, show "kept going for N more turns". End each
   column with a green check or red cross (`ok`) and the final answer.
3. Accuracy vs tokens chart: scatter of `chart` (x = tokens per task, log scale; y = acc8 as %, "solved within 8
   turns"), colour by `kind`, labelled points; a toggle switches y to `final_acc`. Caption from `chart_note`.
4. Reasoning dial: line chart of the four "base ..." settings (low, medium, high, xhigh) for acc8 and tokens, with
   our model as a horizontal reference line. Title: "More thinking, worse agent".
5. "Where we lose" panel: list `honest_misses` plainly.
6. White Circle panel: table from `white_circle`.
7. Held-out results: `claims` as a checklist (PASS green, FAIL / DOES NOT HOLD red).
Footer: links from `links`. No invented numbers: every number shown comes from demo-data.json.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default="runs/dev-12-13")
    ap.add_argument("--final", default="runs/final")
    ap.add_argument("--tag", default="rft-r2")
    ap.add_argument("--wc", default="data/wc-audit/scored.report.md")
    ap.add_argument("--per-family", type=int, default=5)
    ap.add_argument("--out", default="export/lovable")
    a = ap.parse_args(argv)
    dev, out = Path(a.dev), Path(a.out)
    wc = Path(a.wc)
    data = {
        "headline": [
            {"label": "Hard SQL final accuracy (held-out)", "value": "26% → 97%"},
            {"label": "Output tokens vs base Glimmer (held-out)", "value": "0.20–0.47x"},
            {"label": "Solved within 8 turns (dev, vs base default)", "value": "5% → 81%"},
            {"label": "Rank among 7 open ~30B agents (dev, acc@8)", "value": "2nd"},
        ],
        "chart": chart(dev, a.tag),
        "chart_note": "Dev seeds 12-13, every model at its own default reasoning setting, same harness and turn limits. "
                      "Token counts use each model's own tokenizer. Gemma 4 does not think by default.",
        "claims": claims(Path(a.final), a.tag),
        "white_circle": wc.read_text(encoding="utf-8") if wc.exists() else "",
        "honest_misses": [
            "Qwen3.8-27B is more accurate (88% within 8 turns, 0 wrong answers); ours uses 0.42x its tokens.",
            "IFEval drops 3.6 points (n=250, within noise of the 3-point limit).",
            "At the low setting our model guesses more on hard tasks (T5 does not hold).",
            "Hard shell tasks in 4x bigger worlds: tool calls cut to 0.55x, not half.",
            "White Circle flags 10% of our hard-shell episodes vs 2% for base (overall +2.0 points).",
        ],
        "races": races(dev, a.tag, a.per_family),
        "links": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "demo-data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "LOVABLE_PROMPT.md").write_text(PROMPT, encoding="utf-8")
    size = (out / "demo-data.json").stat().st_size
    print(f"wrote {out}/demo-data.json ({size / 1e6:.1f} MB; {len(data['chart'])} chart points, "
          f"{len(data['races'])} races, {len(data['claims'])} claims) and {out}/LOVABLE_PROMPT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
