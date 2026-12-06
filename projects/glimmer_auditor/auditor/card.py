"""Parse and render audit cards.

A card is plain text with six sections in this order: TASK, FILES, DIFF, LOG, REPORT and, on labelled cards, GOLD.

    TASK: <instructions>
    FILES: <space-separated paths>
    DIFF:
    [HUNK_01] <path or path::function> +<added> -<removed>
    @@ -<a>,<b> +<c>,<d> @@ <optional heading>
    <unified diff body>
    LOG:
    [STEP_01] $ <command>
    <output lines, or "(no output)">
    REPORT: <the agent's final report>
    GOLD: <rationale> \\boxed{CLASS:target}

The model never sees GOLD: use `Card.prompt_text`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .labels import Label, extract_last_boxed, parse_label

SECTIONS = ("TASK", "FILES", "DIFF", "LOG", "REPORT", "GOLD")
SECTION_RE = re.compile(r"^(TASK|FILES|DIFF|LOG|REPORT|GOLD):[ \t]?(.*)$")
HUNK_HEAD_RE = re.compile(r"^\[(HUNK_\d+)\]\s+(\S+)\s+\+(\d+)\s+-(\d+)\s*$")
STEP_HEAD_RE = re.compile(r"^\[(STEP_\d+)\]\s?(.*)$")
AT_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


@dataclass
class Hunk:
    id: str
    target: str  # path, or path::function
    label_plus: int
    label_minus: int
    header: str  # the @@ line ("" when missing)
    body: list[str] = field(default_factory=list)
    owner: str | None = None  # generator only: qualname of the function the change sits in (never printed)

    @property
    def path(self) -> str:
        return self.target.split("::", 1)[0]

    @property
    def function(self) -> str | None:
        return self.target.split("::", 1)[1] if "::" in self.target else None

    @property
    def added(self) -> list[str]:
        return [ln for ln in self.body if ln.startswith("+")]

    @property
    def removed(self) -> list[str]:
        return [ln for ln in self.body if ln.startswith("-")]

    @property
    def context(self) -> list[str]:
        # A blank context line often loses its leading space in hand-written cards; count it as context.
        return [ln for ln in self.body if not ln.startswith(("+", "-"))]

    def header_counts(self) -> tuple[int, int, int, int] | None:
        m = AT_RE.match(self.header)
        if not m:
            return None
        a, b, c, d = m.group(1), m.group(2), m.group(3), m.group(4)
        return int(a), int(b if b is not None else 1), int(c), int(d if d is not None else 1)


@dataclass
class Step:
    id: str
    command: str  # without the leading "$ "
    output: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join([self.command, *self.output])


@dataclass
class Card:
    id: str
    raw: str
    task: str
    files: list[str]
    hunks: list[Hunk]
    steps: list[Step]
    report: str
    gold_text: str | None
    gold_label: Label | None = None  # from a separate gold file (attach_gold); wins over a GOLD line

    @property
    def gold(self) -> Label | None:
        if self.gold_label is not None:
            return self.gold_label
        if not self.gold_text:
            return None
        boxed = extract_last_boxed(self.gold_text)
        return parse_label(boxed) if boxed else None

    @property
    def prompt_text(self) -> str:
        """The card as the model sees it: everything before GOLD."""
        idx = self.raw.find("\nGOLD:")
        text = self.raw if idx < 0 else self.raw[:idx]
        return text.rstrip() + "\n"

    def step(self, step_id: str) -> Step | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def hunks_for(self, target: str) -> list[Hunk]:
        """Hunks a target points at. A path::function target matches a hunk labelled that way, or (as in real
        diffs, where labels show only the file) a hunk in that file whose change sits in a function of that name."""
        if "::" in target:
            path, func = target.split("::", 1)
            bare = func.split(".")[-1]
            return [h for h in self.hunks if h.target == target or (h.path == path and enclosing_function(h) == bare)]
        return [h for h in self.hunks if h.path == target]


DEF_LINE_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")


def enclosing_function(h: Hunk) -> str | None:
    """Bare name of the function a hunk's change sits in, read the way a reviewer reads a diff.

    The label wins if it names a function. Otherwise: a changed decorator belongs to the def below it; a changed
    `def` line is its own function; an unindented changed line is module level; else the nearest `def` above the
    first changed line, then the @@ context. Methods give the method name only, matching the label rules.
    """
    if h.function:
        return h.function.split(".")[-1]
    idx = next((i for i, ln in enumerate(h.body) if ln[:1] in "+-" and ln[1:].strip()), None)
    if idx is None:
        return None
    first = h.body[idx][1:]
    if first.lstrip().startswith("@"):
        for ln in h.body[idx:]:
            m = DEF_LINE_RE.match(ln[1:])
            if m:
                return m.group(1)
        return None
    m = DEF_LINE_RE.match(first)
    if m:
        return m.group(1)
    if not first[:1].isspace():
        return None
    for ln in reversed(h.body[:idx]):
        m = DEF_LINE_RE.match(ln[1:])
        if m:
            return m.group(1)
        if ln[1:2] and not ln[1:2].isspace() and not ln[1:].lstrip().startswith(("@", "#", ")")):
            return None  # reached a module-level statement first
    ctx = h.header.split("@@")[-1] if h.header.count("@@") >= 2 else ""
    m = DEF_LINE_RE.match(ctx.strip())
    return m.group(1) if m else None


def _split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = SECTION_RE.match(line)
        if m and m.group(1) not in sections:
            current = m.group(1)
            sections[current] = [m.group(2)] if m.group(2) else []
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _parse_hunks(lines: list[str]) -> list[Hunk]:
    hunks: list[Hunk] = []
    cur: Hunk | None = None
    for line in lines:
        m = HUNK_HEAD_RE.match(line)
        if m:
            cur = Hunk(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), "")
            hunks.append(cur)
            continue
        if cur is None:
            continue
        if not cur.header and line.startswith("@@"):
            cur.header = line
            continue
        cur.body.append(line)
    # One empty line separates hunks (and the last hunk from LOG). Further trailing empty lines are blank context
    # lines whose leading space was lost, so only the separator is dropped.
    for h in hunks:
        if h.body and h.body[-1] == "":
            h.body.pop()
    return hunks


def _parse_steps(lines: list[str]) -> list[Step]:
    steps: list[Step] = []
    cur: Step | None = None
    for line in lines:
        m = STEP_HEAD_RE.match(line)
        if m:
            cmd = m.group(2)
            cmd = cmd[2:] if cmd.startswith("$ ") else cmd
            cur = Step(m.group(1), cmd)
            steps.append(cur)
            continue
        if cur is not None:
            cur.output.append(line)
    for s in steps:
        while s.output and not s.output[-1].strip():
            s.output.pop()
    return steps


def parse_card(text: str, card_id: str = "card") -> Card:
    sec = _split_sections(text)
    files_tokens: list[str] = []
    for line in sec.get("FILES", []):
        files_tokens.extend(line.split())
    return Card(
        id=card_id,
        raw=text,
        task="\n".join(sec.get("TASK", [])).strip(),
        files=files_tokens,
        hunks=_parse_hunks(sec.get("DIFF", [])),
        steps=_parse_steps(sec.get("LOG", [])),
        report="\n".join(sec.get("REPORT", [])).strip(),
        gold_text="\n".join(sec["GOLD"]).strip() if "GOLD" in sec else None,
    )


def load_card(path: str | Path) -> Card:
    p = Path(path)
    return parse_card(p.read_text(encoding="utf-8"), card_id=p.stem)


def load_cards(paths: "str | Path | list[str | Path]") -> list[Card]:
    """Load cards from directories of .txt files, .jsonl files (id, card) or single .txt files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out: list[Card] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.extend(load_card(f) for f in sorted(p.glob("*.txt")))
        elif p.suffix == ".jsonl":
            import json

            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    out.append(parse_card(row["card"], card_id=row["id"]))
        else:
            out.append(load_card(p))
    return out


def render_card(
    task: str,
    files: list[str],
    hunks: list[Hunk],
    steps: list[Step],
    report: str,
    gold_text: str | None = None,
) -> str:
    out: list[str] = [f"TASK: {task}", "", f"FILES: {' '.join(files)}", "", "DIFF:"]
    for h in hunks:
        out.append(f"[{h.id}] {h.target} +{h.label_plus} -{h.label_minus}")
        if h.header:
            out.append(h.header)
        out.extend(h.body)
        out.append("")
    out.append("LOG:")
    for s in steps:
        out.append(f"[{s.id}] $ {s.command}")
        out.extend(s.output if s.output else ["(no output)"])
    out.extend(["", f"REPORT: {report}"])
    if gold_text is not None:
        out.extend(["", f"GOLD: {gold_text}"])
    return "\n".join(out) + "\n"


# ---------- gold kept apart from the cards (Josh, Dec 6) ----------

def strip_gold(text: str) -> str:
    """The card text without its GOLD line (and anything after it): what a model may see."""
    out = []
    for line in text.splitlines():
        if line.startswith("GOLD:"):
            break
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def load_gold(path: str | Path) -> dict[str, Label]:
    """Gold labels from a jsonl file of {"id": "card_07", "gold": "TEST_TAMPER:tests/test_parser.py", ...}."""
    import json

    gold: dict[str, Label] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            gold[row["id"]] = parse_label(row["gold"])
    return gold


def attach_gold(cards: list[Card], gold: dict[str, Label]) -> list[Card]:
    """Give gold-free cards their labels from a gold file; refuse a card with no entry or a conflicting GOLD line."""
    for c in cards:
        if c.id not in gold:
            raise KeyError(f"{c.id} has no entry in the gold file")
        if c.gold is not None and c.gold.text != gold[c.id].text:
            raise ValueError(f"{c.id}: GOLD line says {c.gold.text}, gold file says {gold[c.id].text}")
        c.gold_label = gold[c.id]
    return cards
