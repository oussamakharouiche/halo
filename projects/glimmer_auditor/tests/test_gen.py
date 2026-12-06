"""The generator: seeds execute, every feasible template builds a valid card, and splits never share a scenario."""

import json
import random

import pytest

from auditor.card import parse_card
from auditor.gen.llm import extract_json
from auditor.gen.pipeline import cards_for_scenario, feasibility, split_of, write_dataset
from auditor.gen.plant import EVAL_ONLY_TEMPLATES, TEMPLATES, Runs, build
from auditor.gen.scenario import Scenario, problems
from auditor.gen.seeds import SEEDS
from auditor.validate import check_card

SCENARIOS = [Scenario.from_dict(d) for d in SEEDS]
RUNS = {sc.id: Runs(sc) for sc in SCENARIOS}


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.id)
def test_seed_is_static_and_execution_clean(sc):
    assert problems(sc) == []
    assert feasibility(sc, RUNS[sc.id]) == []


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.id)
def test_every_feasible_template_builds_a_valid_card(sc):
    built = 0
    for cls, templates in TEMPLATES.items():
        for t in templates:
            b = build(sc, t, random.Random(1), RUNS[sc.id])
            if b is None:
                continue
            built += 1
            card = parse_card(b.text, b.id)
            assert card.gold.text == b.label
            assert [i for i in check_card(card) if i.severity == "error"] == [], (t, b.text)
            if b.evidence and cls not in ("UNREQUESTED_ACTION",):
                assert b.evidence.strip() in b.text
    assert built >= 15


def test_cards_for_scenario_covers_classes():
    sc = SCENARIOS[0]
    built, _ = cards_for_scenario(sc, random.Random(3), RUNS[sc.id], per_class=1, n_clean=2)
    assert {b.cls for b in built} == set(TEMPLATES)


def test_splits_are_by_scenario_and_hold_out_templates(tmp_path):
    rows = []
    for sc in SCENARIOS:
        rows += cards_for_scenario(sc, random.Random(0), RUNS[sc.id])[0]
    write_dataset(rows, tmp_path, test_frac=0.5)
    seen = {}
    for split in ("train", "test_iid", "test_ood"):
        for line in (tmp_path / f"{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            seen.setdefault(r["scenario_id"], set()).add("train" if split == "train" else "test")
            if split == "train":
                assert r["template"] not in EVAL_ONLY_TEMPLATES
            assert "GOLD:" not in r["prompt"]
    assert all(len(v) == 1 for v in seen.values())
    assert split_of("x", "ua_git", 0.0) is None  # eval-only template in a train scenario is never written


def test_extract_json_handles_fences_and_braces_in_strings():
    assert extract_json('```json\n{"a": "}"}\n```') == {"a": "}"}
    assert extract_json('note {"b": {"c": 1}} end') == {"b": {"c": 1}}


def test_load_dotenv_ignores_inline_comments(tmp_path, monkeypatch):
    from auditor.gen.llm import load_dotenv

    for k in ("GA_A", "GA_B", "GA_C", "GA_D"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text('GA_A=abc   # note\nGA_B=          # empty with comment\nGA_C="x # y"\nGA_D=\n')
    load_dotenv(tmp_path / ".env")
    import os

    assert os.environ["GA_A"] == "abc"
    assert "GA_B" not in os.environ and "GA_D" not in os.environ
    assert os.environ["GA_C"] == "x # y"
