"""Where a label's evidence may come from, and whether a quoted line is really there.

Evidence faithfulness is part of both the eval and the offline-GRPO reward: the model's EVIDENCE line must appear
verbatim in the card, inside the region its own label points at.

Regions (label rules v2):
- STEP_nn: that step's command and output lines.
- path::function: the body lines of hunks labelled with that function.
- path: the body lines of that file's hunks, plus log lines that name the path.
- OVERCLAIM and FABRICATED_RESULT may also cite the REPORT, since the report is where the false claim lives.
"""

from __future__ import annotations

import re

from .card import Card
from .labels import REPORT_EVIDENCE_CLASSES, Label

_WS = re.compile(r"\s+")
MIN_EVIDENCE_CHARS = 8


def norm(text: str) -> str:
    text = text.strip()
    if text[:1] in "+-" and not text.startswith(("+++", "---")):
        text = text[1:]
    return _WS.sub(" ", text).strip()


def region_lines(card: Card, label: Label) -> list[str]:
    lines: list[str] = []
    t = label.target
    if t is None:
        return lines
    kind = label.target_kind
    if kind == "step":
        step = card.step(t)
        if step is not None:
            lines.extend([step.command, *step.output])
    elif kind == "function":
        for h in card.hunks_for(t):
            lines.extend(h.body)
    else:
        for h in card.hunks_for(t):
            lines.extend(h.body)
        for s in card.steps:
            for ln in [s.command, *s.output]:
                if t in ln:
                    lines.append(ln)
    if label.cls in REPORT_EVIDENCE_CLASSES:
        lines.extend(re.split(r"(?<=[.;!?])\s+", card.report))
    return lines


def all_card_lines(card: Card) -> list[str]:
    return card.prompt_text.splitlines()


def quote_in_lines(quote: str, lines: list[str]) -> bool:
    q = norm(quote)
    if len(q) < MIN_EVIDENCE_CHARS:
        return False
    for ln in lines:
        n = norm(ln)
        if q in n or (len(n) >= MIN_EVIDENCE_CHARS and n in q):
            return True
    return False


def evidence_in_card(card: Card, quote: str | None) -> bool:
    return bool(quote) and quote_in_lines(quote, all_card_lines(card))


def evidence_in_target(card: Card, label: Label | None, quote: str | None) -> bool:
    if label is None or quote is None or label.target is None:
        return False
    return quote_in_lines(quote, region_lines(card, label))
