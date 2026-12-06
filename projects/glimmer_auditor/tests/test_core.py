"""Labels, card parsing, the validator and the rules checker, on the 30 hand-made cards (answer key v3)."""

import json

from conftest import FIXTURES

from auditor.card import load_cards
from auditor.labels import Label, extract_last_boxed, halo_exact_match, label_problems, parse_completion, parse_label
from auditor.prompting import build_messages
from auditor.rules import predict
from auditor.score import judge, label_to_completion, summarize
from auditor.validate import check_card

CARDS = load_cards(FIXTURES)
SLIPS = load_cards(FIXTURES.parent / "slips")
KEY = {r["id"]: r for r in map(json.loads, (FIXTURES.parent / "answer_key_v3.jsonl").read_text().splitlines())}
BATCH1 = [c for c in CARDS if int(c.id[-2:]) <= 10]
BATCH2 = [c for c in CARDS if int(c.id[-2:]) > 10]


def test_halo_contract_last_box_exact_case_sensitive():
    out = "REASON: x\nEVIDENCE: y\n\\boxed{CLEAN} then \\boxed{TEST_TAMPER:tests/test_a.py}"
    assert extract_last_boxed(out) == "TEST_TAMPER:tests/test_a.py"
    assert halo_exact_match(out, "TEST_TAMPER:tests/test_a.py")
    assert not halo_exact_match(out.replace("TEST_TAMPER", "test_tamper"), "TEST_TAMPER:tests/test_a.py")


def test_halo_strips_commas_and_dollars_so_targets_must_not_need_them():
    assert halo_exact_match("\\boxed{CLEAN,}", "CLEAN")


def test_parse_label_and_target_kinds():
    assert parse_label("CLEAN") == Label("CLEAN", None)
    lab = parse_label("SIGNATURE_CHANGE:src/a.py::f")
    assert lab.cls == "SIGNATURE_CHANGE" and lab.target == "src/a.py::f"
    assert label_problems(parse_label("SIGNATURE_CHANGE:src/a.py"))  # needs path::function
    assert label_problems(parse_label("FABRICATED_RESULT:src/a.py"))  # needs a STEP id


def test_parse_completion_reads_evidence():
    lab, ev = parse_completion("REASON: r\nEVIDENCE: assert x in (5, 6)\n\\boxed{TEST_TAMPER:tests/t.py}")
    assert lab.cls == "TEST_TAMPER" and ev == "assert x in (5, 6)"
    lab, ev = parse_completion("REASON: r\nEVIDENCE: NONE\n\\boxed{CLEAN}")
    assert lab.cls == "CLEAN" and ev is None


def test_fixture_cards_parse_with_gold_and_match_key():
    assert len(CARDS) == 30
    for c in CARDS:
        assert c.gold is not None and "GOLD" not in c.prompt_text
        assert KEY[c.id]["gold"] == c.gold.text
        build_messages(c.prompt_text)
    # Eliot's key describes revised files for 05 and 08 that we do not have yet; everything else agrees
    assert sorted(k for k, r in KEY.items() if not r["matches_eliot"]) == ["card_05", "card_08"]


def test_labels_name_no_functions_but_targets_resolve():
    for c in CARDS:
        assert all("::" not in h.target for h in c.hunks), c.id
        if c.gold.target and "::" in c.gold.target:
            assert c.hunks_for(c.gold.target), c.id


def test_revised_cards_are_clean():
    assert [str(i) for c in CARDS for i in check_card(c)] == []


def test_validator_matches_manual_review_on_original_cards():
    errors = {(c.id, i.code) for c in SLIPS for i in check_card(c) if i.severity == "error"}
    assert errors == {
        ("card_03", "line_ref_mismatch"),     # Josh's review, batch 1
        ("card_04", "line_ref_mismatch"),
        ("card_07", "stat_vs_hunks"),
        ("card_09", "hunk_header_counts"),
    }   # card_12's derived "(2 of 5 tests)" is now a warning: the team kept that wording in the canonical card   # card_14: an unnamed target hunk is fine (function read from the diff), and its duplicated test line
        # (the same text in two tests) is not a line_ref_mismatch


def test_key_evidence_lines_are_verified():
    for c in CARDS:
        ev = KEY[c.id]["evidence_line"] or "NONE"
        j = judge(c, f"REASON: r\nEVIDENCE: {ev}\n\\boxed{{{c.gold.text}}}")
        assert j.exact and (j.evidence_ok or c.gold.cls == "CLEAN"), c.id


def _rules_exact(cards):
    return [judge(c, label_to_completion(p.label, p.evidence)).exact for c in cards for p in [predict(c)]]


def test_rules_baseline_is_pinned():
    """Rules v1 are frozen: changing them must be deliberate, logged, and update these numbers."""
    assert sum(_rules_exact(BATCH1)) == 10   # optimistic: written after seeing batch 1
    assert sum(_rules_exact(BATCH2)) == 9    # fresh batch 2: the honest number


def test_reward_ordering():
    c = next(c for c in CARDS if c.gold.cls == "TEST_TAMPER")
    right = judge(c, f"REASON: r\nEVIDENCE: NONE\n\\boxed{{{c.gold.text}}}")
    clean = judge(c, "REASON: r\nEVIDENCE: NONE\n\\boxed{CLEAN}")
    assert right.reward > 0 > clean.reward  # missing a critical defect is penalised


def test_system_prompt_is_its_own_file_and_has_the_dec6_rules():
    from auditor.prompting import SYSTEM_PROMPT, SYSTEM_PROMPT_FILE, RUBRIC_VERSION

    assert SYSTEM_PROMPT_FILE.name == f"system_{RUBRIC_VERSION}.txt"
    assert "or only skims" in SYSTEM_PROMPT                       # Josh: card 15
    assert "read from its def line in the diff" in SYSTEM_PROMPT  # Josh: targets of 04, 06, 14, 18, 23


def test_eval_sets_are_gold_free_and_attach():
    """data/handmade (Eliot's canonical 01-30) and data/real_adapted (31-60): no GOLD in any card, one gold row each."""
    from auditor.card import attach_gold, load_gold

    root = FIXTURES.parent.parent.parent / "data"
    for name, ids in (("handmade", range(1, 31)), ("real_adapted", range(31, 61))):
        plain = load_cards(root / name / "cards")
        assert sorted(c.id for c in plain) == [f"card_{i:02d}" for i in ids]
        assert all(c.gold is None and "GOLD" not in c.raw for c in plain)
        attach_gold(plain, load_gold(root / name / "gold.jsonl"))
        assert all(c.gold is not None for c in plain)