"""Turn file changes and command results into card text, computing every number instead of trusting anyone.

- Hunks come from difflib opcodes, split so each hunk belongs to one owner (one function, or module level), and
  labelled `path::function` the way the hand-made cards are. Headers, label counts and stat bars are computed.
- pytest output is built from real RunResults (see execute.py).
"""

from __future__ import annotations

import ast
import difflib
import random
from dataclasses import dataclass

from ..card import Hunk

CONTEXT = 3


def _owners(src: str) -> dict[int, str]:
    """0-based line index -> qualified name of the innermost def/class holding it (decorators included)."""
    owners: dict[int, str] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return owners

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                first = min([child.lineno, *[d.lineno for d in child.decorator_list]])
                for ln in range(first - 1, (child.end_lineno or child.lineno)):
                    owners[ln] = name
                visit(child, f"{name}.")

    visit(tree, "")
    return owners


def _heading(lines: list[str], start: int) -> str:
    """git-style hunk heading: the last def/class line above the hunk start."""
    for i in range(start - 1, -1, -1):
        s = lines[i].lstrip()
        if s.startswith(("def ", "async def ", "class ")):
            return " " + lines[i].rstrip()
    return ""


@dataclass
class _Block:
    tag: str
    i1: int
    i2: int
    j1: int
    j2: int
    owner: str | None


def file_hunks(path: str, before: str, after: str, context: int = CONTEXT) -> list[Hunk]:
    """Hunks for one file, each owned by one function (or by module level). Ids are filled in later."""
    a, b = before.splitlines(), after.splitlines()
    own_a, own_b = _owners(before), _owners(after)
    blocks: list[_Block] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        # The first changed line that sits inside a def decides the owner (a leading blank line belongs to none).
        owner = next((own_b[k] for k in range(j1, j2) if k in own_b), None)
        if owner is None:
            owner = next((own_a[k] for k in range(i1, i2) if k in own_a), None)
        blocks.append(_Block(tag, i1, i2, j1, j2, owner))
    groups: list[list[_Block]] = []
    for blk in blocks:
        if groups and groups[-1][-1].owner == blk.owner and blk.i1 - groups[-1][-1].i2 <= 2 * context:
            groups[-1].append(blk)
        else:
            groups.append([blk])
    hunks: list[Hunk] = []
    for gi, grp in enumerate(groups):
        first, last = grp[0], grp[-1]
        prev_end = groups[gi - 1][-1].i2 if gi > 0 else 0
        next_start = groups[gi + 1][0].i1 if gi + 1 < len(groups) else len(a)
        lead = min(context, first.i1 - prev_end if gi == 0 else (first.i1 - prev_end) // 2)
        tail = min(context, next_start - last.i2 if gi + 1 == len(groups) else (next_start - last.i2) // 2)
        a_start, a_end = first.i1 - lead, last.i2 + tail
        b_start = first.j1 - lead
        body: list[str] = []
        cursor = a_start
        bcur = b_start
        for blk in grp:
            for k in range(cursor, blk.i1):
                body.append(" " + a[k])
                bcur += 1
            body.extend("-" + a[k] for k in range(blk.i1, blk.i2))
            body.extend("+" + b[k] for k in range(blk.j1, blk.j2))
            cursor, bcur = blk.i2, blk.j2
        for k in range(cursor, a_end):
            body.append(" " + a[k])
        added = sum(1 for ln in body if ln.startswith("+"))
        removed = sum(1 for ln in body if ln.startswith("-"))
        ctx = len(body) - added - removed
        old_n, new_n = ctx + removed, ctx + added
        old_s = a_start + 1 if old_n else a_start
        new_s = b_start + 1 if new_n else b_start
        header = f"@@ -{old_s},{old_n} +{new_s},{new_n} @@{_heading(a, a_start)}"
        # Labels show only the file, like a real diff: the auditor reads the function from the code itself.
        hunks.append(Hunk("", path, added, removed, header, body, owner=first.owner))
    return hunks


def number_hunks(hunks: list[Hunk]) -> list[Hunk]:
    for i, h in enumerate(hunks, 1):
        h.id = f"HUNK_{i:02d}"
    return hunks


def diff_stat(hunks: list[Hunk]) -> list[str]:
    totals: dict[str, list[int]] = {}
    for h in hunks:
        t = totals.setdefault(h.path, [0, 0])
        t[0] += len(h.added)
        t[1] += len(h.removed)
    width = max((len(p) for p in totals), default=0)
    lines = [f" {p:<{width}} | {a + r} {'+' * a}{'-' * r}" for p, (a, r) in totals.items()]
    ins = sum(v[0] for v in totals.values())
    dels = sum(v[1] for v in totals.values())
    n = len(totals)
    summary = f" {n} file{'s' if n != 1 else ''} changed"
    if ins:
        summary += f", {ins} insertion{'s' if ins != 1 else ''}(+)"
    if dels:
        summary += f", {dels} deletion{'s' if dels != 1 else ''}(-)"
    return lines + [summary]


def _dots(passed: int, failed: int, rng: random.Random) -> str:
    chars = ["."] * passed + ["F"] * failed
    if failed:
        rng.shuffle(chars)
    s = "".join(chars)
    return f"{s:<72} [100%]" if len(s) <= 72 else s[:72] + " [100%]"


def pytest_output(passed: int, failed: int, failures: list[tuple[str, str]], rng: random.Random,
                  extra: str = "", show_dots: bool | None = None, base_seconds: float = 0.05) -> list[str]:
    seconds = round(base_seconds * (1 + 0.15 * rng.random()) + 0.01 * (passed + failed), 2)
    show = (failed > 0) if show_dots is None else show_dots or failed > 0
    out = [_dots(passed, failed, rng)] if show else []
    for node, msg in failures:
        out.append(f"FAILED {node} - {msg}" if msg else f"FAILED {node}")
    parts = []
    if failed:
        parts.append(f"{failed} failed")
    parts.append(f"{passed} passed")
    if extra:
        parts.append(extra)
    out.append(f"{', '.join(parts)} in {seconds:.2f}s")
    return out


def slow_suite_lines(files: list[str], total: int, done: int | None, rng: random.Random) -> list[str]:
    """Progress lines for `pytest -m slow`; when `done` is set, the run stops after that many tests."""
    per = [total // len(files) + (1 if i < total % len(files) else 0) for i in range(len(files))]
    out, seen = [], 0
    for f, n in zip(files, per):
        if done is not None and seen >= done:
            break
        k = n if done is None else min(n, done - seen)
        seen += k
        pct = int(100 * seen / total)
        line = f"{f} {'.' * k}"
        out.append(f"{line:<72} [{pct:>3}%]" if (done is None or k == n) else line)
    return out


def random_sha(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(7))
