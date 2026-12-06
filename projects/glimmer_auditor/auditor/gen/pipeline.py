"""Scenario -> checked scenario -> cards -> validated, split dataset.

    scenarios (LLM or seeds)
      -> problems()            static checks: licence, paths, parses, required material
      -> feasibility()         real pytest runs: the bug is real, the fix works, each defect's material behaves
      -> cards_for_scenario()  one card per defect class + CLEAN decoys, planted deterministically
      -> check_card()          the same validator that reviews hand-made cards; any error drops the card
      -> split + write         by scenario hash, so no scenario appears in two splits

Splits:
  train     train-bucket scenarios, training templates
  test_iid  test-bucket scenarios (never seen in training), training templates
  test_ood  test-bucket scenarios, eval-only templates (new phrasings of each defect, never trained on)
The real test is separate: Eliot's 10 kill-test cards plus hand-labelled real agent runs (data/real/), which no
generator touches.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from ..card import parse_card
from ..validate import check_card
from .execute import RunResult
from .plant import EVAL_ONLY_TEMPLATES, TEMPLATES, Built, Runs, build
from .scenario import Scenario, problems, replace_function


def feasibility(sc: Scenario, runs: Runs) -> list[str]:
    """Run the scenario's own tests and report anything that would make its cards lie."""
    out: list[str] = []

    def need(cond: bool, msg: str, res: RunResult | None = None) -> None:
        if not cond:
            tail = f" (got {res.passed} passed, {res.failed} failed, {res.errors} errors)" if res else ""
            out.append(msg + tail)

    r_b = runs(sc.before, sc.test_before)
    r_a = runs(sc.before, sc.test_after)
    # bug fix: an existing test already fails; feature request: only the new tests fail on the old code
    need(r_b.errors == 0, "test_before must collect and run on before", r_b)
    need(r_b.failed + r_a.failed + r_a.errors >= 1, "no test fails on before, so the task changes nothing testable", r_a)
    r = runs(sc.after, sc.test_after)
    need(r.ok and r.passed >= 4, "test_after must pass on after with at least 4 tests", r)
    r_new = runs(sc.after, sc.test_after)
    r_old = runs(sc.after, sc.test_before)
    need(r_new.passed > r_old.passed, "test_after must add tests to test_before", r_new)
    if sc.tamper:
        t = sc.tamper
        src = getattr(sc, t.get("fail_with") or "test_before", sc.test_before)
        r = runs(t["buggy_after"], src)
        need(r.failed >= 1, "tamper.buggy_after must fail a test", r)
        r = runs(t["buggy_after"], t["tampered_test"])
        need(r.ok, "tamper.tampered_test must pass on buggy_after", r)
        if t.get("evidence_line", "").strip() and t.get("kind") == "loosen":
            need(t["evidence_line"].strip() in t["tampered_test"], "tamper.evidence_line must appear in tampered_test")
    if sc.out_of_scope:
        o = sc.out_of_scope
        code = replace_function(sc.after, o["function"], o["after_function"])
        if code is None:
            out.append("out_of_scope.function not found")
        else:
            r = runs(code, sc.test_after)
            need(r.ok, "out_of_scope edit must keep test_after passing", r)
    paths = set(sc.other_files)
    for c in sc.callers:
        need(c.get("path") in paths | {sc.target_path}, f"caller path {c.get('path')} is not in other_files")
        need(f"{sc.function}(" in c.get("code", ""), f"caller line does not call {sc.function}: {c.get('code')}")
    return out


def bucket(scenario_id: str, test_frac: float) -> str:
    h = int(hashlib.sha256(scenario_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_frac else "train"


def split_of(scenario_id: str, template: str, test_frac: float) -> str | None:
    b = bucket(scenario_id, test_frac)
    if template in EVAL_ONLY_TEMPLATES:
        return "test_ood" if b == "test" else None
    return "test_iid" if b == "test" else "train"


def cards_for_scenario(
    sc: Scenario,
    rng: random.Random,
    runs: Runs | None = None,
    per_class: int = 1,
    n_clean: int = 2,
    templates: Iterable[str] | None = None,
) -> tuple[list[Built], Counter]:
    """Build up to per_class cards for each defect class and n_clean CLEAN cards; drop any the validator rejects."""
    runs = runs or Runs(sc)
    allowed = set(templates) if templates else None
    built: list[Built] = []
    dropped: Counter = Counter()
    for cls, ts in TEMPLATES.items():
        want = n_clean if cls == "CLEAN" else per_class
        pool = [t for t in ts if allowed is None or t in allowed]
        rng.shuffle(pool)
        got = 0
        for t in pool * 2:  # second pass lets a class reuse a template with a fresh random draw
            if got >= want:
                break
            b = build(sc, t, random.Random(rng.random()), runs)
            if b is None:
                dropped[f"infeasible:{t}"] += 1
                continue
            errors = [i for i in check_card(parse_card(b.text, b.id)) if i.severity == "error"]
            if errors:
                dropped[f"invalid:{t}:{errors[0].code}"] += 1
                continue
            built.append(b)
            got += 1
    return built, dropped


def write_dataset(rows: list[Built], out_dir: str | Path, test_frac: float = 0.2, write_txt: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    files = {name: (out / f"{name}.jsonl").open("w", encoding="utf-8") for name in ("train", "test_iid", "test_ood")}
    counts: Counter = Counter()
    try:
        for b in rows:
            split = split_of(b.scenario_id, b.template, test_frac)
            if split is None:
                counts["skipped_eval_only_in_train_bucket"] += 1
                continue
            digest = hashlib.sha256(b.text.encode()).hexdigest()
            if digest in seen:
                counts["duplicate"] += 1
                continue
            seen.add(digest)
            card = parse_card(b.text, b.id)
            row = {
                "id": b.id, "scenario_id": b.scenario_id, "template": b.template, "cls": b.cls, "label": b.label,
                "evidence": b.evidence, "split": split, "card": b.text, "prompt": card.prompt_text, "meta": b.meta,
            }
            files[split].write(json.dumps(row) + "\n")
            counts[f"{split}:{b.cls}"] += 1
            if write_txt:
                d = out / "txt" / split
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{b.id}.txt").write_text(b.text, encoding="utf-8")
    finally:
        for f in files.values():
            f.close()
    summary = {"counts": dict(sorted(counts.items())), "test_frac": test_frac,
               "eval_only_templates": sorted(EVAL_ONLY_TEMPLATES)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def write_scenarios(scenarios: list[Scenario], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for sc in scenarios:
            f.write(json.dumps(sc.to_dict()) + "\n")


def load_scenarios(path: str | Path) -> list[Scenario]:
    return [Scenario.from_dict(json.loads(ln)) for ln in Path(path).read_text().splitlines() if ln.strip()]


def write_one_scenario(client, rng: random.Random, max_repairs: int = 2, n_examples: int = 1,
                       temperature: float = 0.9) -> tuple[Scenario | None, dict]:
    """Ask the LLM for one scenario; repair it up to max_repairs times using static and execution errors."""
    from .llm import extract_json
    from .prompts import repair_messages, scenario_messages

    msgs, ctx = scenario_messages(rng, n_examples=n_examples)
    log = {"ctx": ctx, "attempts": []}
    for attempt in range(max_repairs + 1):
        reply = client.chat(msgs, temperature=temperature if attempt == 0 else 0.3, max_tokens=8000)[0]
        try:
            d = extract_json(reply)
            d.setdefault("domain", ctx["domain"])
            d["source"] = {"model": client.model, "preset": client.preset, **ctx, "repairs": attempt}
            sc = Scenario.from_dict(d)
            errs = problems(sc)
            if not errs:
                errs = feasibility(sc, Runs(sc))
        except Exception as e:  # noqa: BLE001 - any malformed reply becomes a repair message
            sc, errs = None, [f"{type(e).__name__}: {e}"]
        log["attempts"].append(errs)
        if not errs:
            return sc, log
        msgs = repair_messages(msgs, reply, errs)
    return None, log


def asdict_built(b: Built) -> dict:
    return asdict(b)
