"""The kill-test scorer on canned answers: no network."""

import sys

from conftest import FIXTURES, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from kill_test import score_rows  # noqa: E402

from auditor.card import load_cards  # noqa: E402

CARDS = load_cards(FIXTURES)


def test_score_rows_counts_exact_no_box_and_false_alarms():
    by = {c.id: c for c in CARDS}
    rows = []
    for c in CARDS:
        right = f"REASON: r\nEVIDENCE: NONE\n\\boxed{{{c.gold.text}}}"
        rows.append({"id": c.id, "sample": 0, "content": right})
        rows.append({"id": c.id, "sample": 1, "content": "REASON: thinking ran out"})          # no box
        rows.append({"id": c.id, "sample": 2, "content": "\\boxed{TEST_TAMPER:tests/x.py}"})  # wrong (or right)
    s = score_rows(CARDS, rows)
    rep = s["samples"]
    assert abs(rep["no_box_rate"] - 1 / 3) < 1e-9
    assert s["pass_at_k"] == 1.0
    n_clean = sum(c.gold.cls == "CLEAN" for c in CARDS)
    assert abs(rep["false_alarm_rate"] - 1 / 3) < 1e-9 and n_clean == 7   # sample 2 flags every CLEAN card
    assert s["rules"]["by_batch"] == {"01-10": 1.0, "11-30": 0.45}
    assert by["card_01"].id in s["per_card"]



def test_placeholder_format_diagnostic():
    c = next(x for x in CARDS if x.gold.cls != "CLEAN")
    rows = [
        {"id": c.id, "sample": 0, "content": f"\\boxed{{CLASS:{c.gold.text}}}"},   # copied the placeholder
        {"id": c.id, "sample": 1, "content": f"\\boxed{{{c.gold.text}}}"},         # right
    ]
    s = score_rows([c], rows)
    assert s["samples"]["exact"] == 0.5                       # Halo-exact does not forgive the prefix
    assert s["format"]["placeholder_rate"] == 0.5
    assert s["format"]["exact_if_placeholder_dropped"] == 1.0


def test_prompt_versions_load():
    from auditor.prompting import RUBRIC_VERSION, build_messages
    assert RUBRIC_VERSION == "v2.2"
    old = build_messages("TASK: t", "v2.1")[0]["content"]
    new = build_messages("TASK: t")[0]["content"]
    assert "\\boxed{CLASS:target}" in old and "Never write the word CLASS" in new
