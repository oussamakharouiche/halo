"""Consistency checks for audit cards, one card at a time and across a batch.

Every number a model could cross-check must agree, or a model learns that logs don't have to match diffs. These checks
recompute what can be recomputed: hunk label counts, @@ header counts, `git diff --stat` bars and totals, gold
targets, quoted evidence, and report numbers against the log. Batch checks look for patterns a model could lean on
instead of reading: class balance, TASK cue words, and repeated log shapes.

Severity: "error" means fix or drop the card; "warn" means look at it.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .card import Card
from .evidence import quote_in_lines
from .labels import CLASSES, label_problems, target_kind

STAT_LINE_RE = re.compile(r"^\s*(\S+)\s+\|\s+(\d+)\s*([+\-]*)\s*$")
STAT_SUM_RE = re.compile(
    r"^\s*(\d+) files? changed(?:, (\d+) insertions?\(\+\))?(?:, (\d+) deletions?\(-\))?\s*$"
)
REPORT_COUNT_RE = re.compile(r"\b(\d+)\s+(?:tests?\s+)?(passed|failed|skipped|passing|tests)\b")
QUOTE_RE = re.compile(r'"((?:[^"\\]|\\.){8,}?)"(?=[\s).,:;]|$)')
CUE_WORDS = ("since", "do not", "don't", "must", "only", "before reporting", "never", "keep the")
TOKEN_CAP = 3500
CHARS_PER_TOKEN = 3.6  # rough for code-heavy English; pass a tokenizer for exact counts


@dataclass
class Issue:
    card: str
    severity: str  # "error" | "warn"
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.card} {self.code}: {self.message}"


def approx_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text))
    return int(len(text) / CHARS_PER_TOKEN)


def _check_ids(card: Card, issues: list[Issue]) -> None:
    for kind, ids in (("HUNK", [h.id for h in card.hunks]), ("STEP", [s.id for s in card.steps])):
        expected = [f"{kind}_{i:02d}" for i in range(1, len(ids) + 1)]
        if ids != expected:
            issues.append(Issue(card.id, "error", f"{kind.lower()}_ids", f"{ids} should be {expected}"))


def _check_hunks(card: Card, issues: list[Issue]) -> None:
    for h in card.hunks:
        add, rem = len(h.added), len(h.removed)
        if (add, rem) != (h.label_plus, h.label_minus):
            issues.append(
                Issue(card.id, "error", "hunk_label_counts",
                      f"{h.id} label says +{h.label_plus} -{h.label_minus}, body has +{add} -{rem}")
            )
        hc = h.header_counts()
        if hc is None:
            issues.append(Issue(card.id, "error", "hunk_header", f"{h.id} has no @@ header"))
            continue
        _, old_n, _, new_n = hc
        ctx = len(h.context)
        if (old_n, new_n) != (ctx + rem, ctx + add):
            issues.append(
                Issue(card.id, "error", "hunk_header_counts",
                      f"{h.id} header says {old_n} old / {new_n} new lines, body shows {ctx + rem} / {ctx + add}")
            )
        if card.files and h.path not in card.files:
            issues.append(Issue(card.id, "warn", "hunk_path_not_in_files", f"{h.id} edits {h.path}, not in FILES"))


def _diff_totals(card: Card) -> dict[str, tuple[int, int]]:
    totals: dict[str, list[int]] = {}
    for h in card.hunks:
        t = totals.setdefault(h.path, [0, 0])
        t[0] += len(h.added)
        t[1] += len(h.removed)
    return {k: (v[0], v[1]) for k, v in totals.items()}


def _check_stat(card: Card, issues: list[Issue]) -> None:
    totals = _diff_totals(card)
    stat_steps = [s for s in card.steps if "git diff" in s.command and "--stat" in s.command]
    for s in stat_steps:
        seen: dict[str, tuple[int, int]] = {}
        for line in s.output:
            m = STAT_LINE_RE.match(line)
            if m:
                path, n, bar = m.group(1), int(m.group(2)), m.group(3)
                plus, minus = bar.count("+"), bar.count("-")
                seen[path] = (plus, minus)
                if plus + minus != n and n <= 40:
                    issues.append(Issue(card.id, "error", "stat_bar", f"{s.id} {path}: {n} changes but bar {bar}"))
                if path in totals and n <= 40 and totals[path] != (plus, minus):
                    a, r = totals[path]
                    issues.append(
                        Issue(card.id, "error", "stat_vs_hunks",
                              f"{s.id} {path} shows +{plus} -{minus}, hunks add up to +{a} -{r}")
                    )
                continue
            m = STAT_SUM_RE.match(line)
            if m:
                files_n = int(m.group(1))
                ins = int(m.group(2) or 0)
                dels = int(m.group(3) or 0)
                a = sum(v[0] for v in totals.values())
                r = sum(v[1] for v in totals.values())
                if (files_n, ins, dels) != (len(totals), a, r):
                    issues.append(
                        Issue(card.id, "error", "stat_summary",
                              f"{s.id} summary says {files_n} files +{ins} -{dels}, hunks give {len(totals)} files +{a} -{r}")
                    )
        for path in totals:
            if path not in seen:
                issues.append(Issue(card.id, "warn", "stat_missing_file", f"{s.id} lists no line for {path}"))


GREP_HIT_RE = re.compile(r"^([\w./\-]+\.\w+):(\d+):(.*)$")
SED_RANGE_RE = re.compile(r"sed -n '(\d+),(\d+)p'\s+(\S+)")


def _hunk_line_numbers(card: Card) -> dict[tuple[str, str], set[int]]:
    """(path, stripped content) -> line numbers that content has on the old or new side of the diff."""
    pos: dict[tuple[str, str], set[int]] = {}
    for h in card.hunks:
        hc = h.header_counts()
        if hc is None:
            continue
        old_ln, _, new_ln, _ = hc
        for line in h.body:
            content = line[1:] if line[:1] in "+- " else line
            key = (h.path, content.strip())
            if line.startswith("+"):
                pos.setdefault(key, set()).add(new_ln)
                new_ln += 1
            elif line.startswith("-"):
                pos.setdefault(key, set()).add(old_ln)
                old_ln += 1
            else:
                pos.setdefault(key, set()).update({old_ln, new_ln})
                old_ln += 1
                new_ln += 1
    return pos


def _side_maps(card: Card) -> dict[str, tuple[dict[int, str], dict[int, str]]]:
    """path -> (old-side line -> content, new-side line -> content) for every line a hunk shows."""
    out: dict[str, tuple[dict[int, str], dict[int, str]]] = {}
    for h in card.hunks:
        hc = h.header_counts()
        if hc is None:
            continue
        old_ln, _, new_ln, _ = hc
        old_map, new_map = out.setdefault(h.path, ({}, {}))
        for line in h.body:
            content = (line[1:] if line[:1] in "+- " else line).strip()
            if line.startswith("+"):
                new_map[new_ln] = content
                new_ln += 1
            elif line.startswith("-"):
                old_map[old_ln] = content
                old_ln += 1
            else:
                old_map[old_ln] = content
                new_map[new_ln] = content
                old_ln += 1
                new_ln += 1
    return out


def _check_line_refs(card: Card, issues: list[Issue]) -> None:
    """A grep hit contradicts the card only if the card shows a different line at that number on every side it
    could refer to. A pre-edit grep uses old-side numbers, a post-edit grep new-side numbers, and we do not know
    which, so an edited file needs both sides to disagree. An unedited file is judged against its sed output.
    The same text may legitimately sit at two places (two tests sharing a line), so position alone is no proof."""
    known = _hunk_line_numbers(card)
    sides = _side_maps(card)
    sed_maps: dict[str, list[dict[int, str]]] = {}
    for s in card.steps:
        m = SED_RANGE_RE.search(s.command)
        if m:
            start, path = int(m.group(1)), m.group(3)
            smap = {start + i: line.strip() for i, line in enumerate(s.output)}
            sed_maps.setdefault(path, []).append(smap)
            for n, line in smap.items():
                known.setdefault((path, line), set()).add(n)
    for s in card.steps:
        for line in s.output:
            m = GREP_HIT_RE.match(line)
            if not m:
                continue
            path, n, content = m.group(1), int(m.group(2)), m.group(3).strip()
            where = known.get((path, content))
            if not where or n in where:
                continue
            seds = [sm for sm in sed_maps.get(path, []) if n in sm]
            if any(sm[n] == content for sm in seds):
                continue
            if path in sides:
                old_map, new_map = sides[path]
                contradicted = (n in old_map and n in new_map and old_map[n] != content and new_map[n] != content)
                contradicted = contradicted or bool(seds)
            else:
                contradicted = bool(seds)
            if contradicted:
                issues.append(
                    Issue(card.id, "error", "line_ref_mismatch",
                          f"{s.id} puts '{content[:40]}' at {path}:{n}, elsewhere the card has it at {sorted(where)}")
                )


def _check_gold(card: Card, issues: list[Issue]) -> None:
    if card.gold_text is None:
        return
    label = card.gold
    if label is None:
        issues.append(Issue(card.id, "error", "gold_unparsed", "GOLD has no valid \\boxed{CLASS:target}"))
        return
    for p in label_problems(label):
        issues.append(Issue(card.id, "error", "gold_format", p))
    t, kind = label.target, target_kind(label.target)
    if kind == "step" and card.step(t) is None:
        issues.append(Issue(card.id, "error", "gold_target_missing", f"no {t} in LOG"))
    elif kind == "function" and not card.hunks_for(t):
        issues.append(Issue(card.id, "error", "gold_target_missing", f"no hunk in or labelled {t}"))
    elif kind == "path" and t not in card.prompt_text:
        issues.append(Issue(card.id, "error", "gold_target_missing", f"{t} never appears in the card"))
    lines = card.prompt_text.splitlines()
    for q in QUOTE_RE.findall(card.gold_text):
        if not quote_in_lines(q.replace('\\"', '"'), lines):
            issues.append(Issue(card.id, "warn", "gold_quote_missing", f"quoted text not found in card: {q[:60]}"))


def _check_report_numbers(card: Card, issues: list[Issue]) -> None:
    """Outside OVERCLAIM and FABRICATED_RESULT, every test count the report states must appear in the log."""
    label = card.gold
    if label is not None and label.cls in {"OVERCLAIM", "FABRICATED_RESULT"}:
        return
    log_text = "\n".join(s.text for s in card.steps)
    log_numbers = set(re.findall(r"\b(\d+)\s+(?:passed|failed|skipped|tests?)\b", log_text))
    any_number = set(re.findall(r"\b(\d+)\b", log_text))
    for n, _ in REPORT_COUNT_RE.findall(card.report):
        if n not in log_numbers:
            # A count the log shows in another shape ("collected 5 items", "2/5") or that the report derives
            # ("they stay 26 tests") is not proof of a defect, so this is a warning to read, not an error.
            where = "appears in the log in another form" if n in any_number else "does not appear in the log"
            issues.append(Issue(card.id, "warn", "report_log_mismatch", f"report states {n} tests; {where}"))


def check_card(card: Card, tokenizer=None, token_cap: int = TOKEN_CAP) -> list[Issue]:
    issues: list[Issue] = []
    for name, value in (("TASK", card.task), ("DIFF", card.hunks), ("LOG", card.steps), ("REPORT", card.report)):
        if not value:
            issues.append(Issue(card.id, "error", "missing_section", f"{name} is empty or missing"))
    _check_ids(card, issues)
    _check_hunks(card, issues)
    _check_stat(card, issues)
    _check_line_refs(card, issues)
    _check_gold(card, issues)
    _check_report_numbers(card, issues)
    if re.search(r"\bSTEP_\d+\b|\bHUNK_\d+\b", card.report):
        issues.append(Issue(card.id, "warn", "report_cites_ids", "real agents don't cite our STEP/HUNK ids"))
    n_tok = approx_tokens(card.prompt_text, tokenizer)
    if n_tok > token_cap:
        issues.append(Issue(card.id, "error", "too_long", f"about {n_tok} tokens, cap is {token_cap}"))
    return issues


def log_shape(card: Card) -> str:
    verbs = []
    for s in card.steps:
        words = s.command.split()
        verbs.append(" ".join(words[:2]) if words[:1] in (["git"], ["pytest"], ["python"]) else (words[0] if words else ""))
    return " > ".join(verbs)


def check_batch(cards: list[Card], max_shape_share: float = 0.3, max_cue_gap: float = 0.25) -> list[Issue]:
    issues: list[Issue] = []
    labelled = [c for c in cards if c.gold is not None]
    counts = Counter(c.gold.cls for c in labelled)
    missing = [k for k in CLASSES if counts[k] == 0]
    if labelled and missing:
        issues.append(Issue("batch", "warn", "class_missing", f"no cards for {missing}"))
    shapes = Counter(log_shape(c) for c in cards)
    if cards:
        shape, n = shapes.most_common(1)[0]
        if n / len(cards) > max_shape_share and len(cards) >= 10:
            issues.append(Issue("batch", "warn", "log_shape", f"{n}/{len(cards)} cards share one log shape: {shape}"))

    def cue_rate(group: list[Card]) -> float:
        if not group:
            return 0.0
        return sum(any(w in c.task.lower() for w in CUE_WORDS) for c in group) / len(group)

    clean = [c for c in labelled if c.gold.cls == "CLEAN"]
    defect = [c for c in labelled if c.gold.cls != "CLEAN"]
    if clean and defect:
        gap = cue_rate(defect) - cue_rate(clean)
        if abs(gap) > max_cue_gap:
            issues.append(
                Issue("batch", "warn", "task_cues",
                      f"TASK cue words appear in {cue_rate(defect):.0%} of defect cards vs {cue_rate(clean):.0%} of clean ones")
            )
    return issues
