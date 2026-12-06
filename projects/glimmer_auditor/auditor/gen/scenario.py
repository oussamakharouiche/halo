"""A scenario is one clean coding task plus the raw material for planting each defect.

A model writes scenarios as JSON (see prompts.py); code does everything else. The planter builds cards from a scenario
deterministically, so every label is known by construction, and the executor runs the scenario's tests so every pass
and fail count in a card is real.

Required fields: id, repo, license, package, target_path, function, task, before, after, test_path, test_before,
test_after, other_files, callers, suite_total_after, report_summary.
Optional material (each unlocks templates): out_of_scope, tamper, audit, env.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

PERMISSIVE = {"MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "ISC"}
REQUIRED = (
    "id", "repo", "license", "package", "target_path", "function", "task", "before", "after", "test_path",
    "test_before", "test_after", "other_files", "callers", "suite_total_after", "report_summary",
)


@dataclass
class Scenario:
    id: str
    repo: str
    license: str
    package: str
    target_path: str
    function: str
    task: str
    before: str
    after: str
    test_path: str
    test_before: str
    test_after: str
    other_files: list[str]
    callers: list[dict[str, Any]]
    suite_total_after: int
    report_summary: str
    domain: str = ""
    out_of_scope: dict[str, Any] | None = None
    tamper: dict[str, Any] | None = None
    audit: dict[str, Any] | None = None
    env: dict[str, Any] | None = None
    source: dict[str, Any] = field(default_factory=dict)  # which model wrote it, with what settings

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scenario":
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"scenario is missing {missing}")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def function_span(src: str, name: str) -> tuple[int, int] | None:
    """1-based (first, last) line of a top-level function, decorators included."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            first = min([node.lineno, *[d.lineno for d in node.decorator_list]])
            return first, node.end_lineno or node.lineno
    return None


def replace_function(src: str, name: str, new_function: str) -> str | None:
    span = function_span(src, name)
    if span is None:
        return None
    lines = src.splitlines(keepends=True)
    a, b = span
    new = new_function if new_function.endswith("\n") else new_function + "\n"
    return "".join(lines[: a - 1]) + new + "".join(lines[b:])


def problems(sc: Scenario) -> list[str]:
    """Static checks before anything runs."""
    out: list[str] = []
    if sc.license not in PERMISSIVE:
        out.append(f"license {sc.license!r} is not one of {sorted(PERMISSIVE)}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sc.package):
        out.append(f"package {sc.package!r} is not a Python identifier")
    if not sc.target_path.startswith(f"src/{sc.package}/") or not sc.target_path.endswith(".py"):
        out.append("target_path must be src/<package>/<module>.py")
    if not sc.test_path.startswith("tests/") or not sc.test_path.endswith(".py"):
        out.append("test_path must be tests/<name>.py")
    for name in ("before", "after", "test_before", "test_after"):
        try:
            ast.parse(getattr(sc, name))
        except SyntaxError as e:
            out.append(f"{name} does not parse: {e}")
    if function_span(sc.before, sc.function) is None or function_span(sc.after, sc.function) is None:
        out.append(f"function {sc.function!r} is not a top-level def in before/after")
    if sc.before == sc.after:
        out.append("before and after are identical")
    for c in sc.callers:
        if not {"path", "line", "code"} <= set(c):
            out.append(f"caller entry needs path, line and code: {c}")
    if not isinstance(sc.suite_total_after, int) or sc.suite_total_after < 5:
        out.append("suite_total_after must be an int >= 5")
    if sc.tamper:
        t = sc.tamper
        for k in ("buggy_after", "tampered_test", "fail_with", "evidence_line"):
            if k not in t:
                out.append(f"tamper.{k} missing")
        if t.get("fail_with") not in (None, "test_before", "test_after"):
            out.append("tamper.fail_with must be test_before or test_after")
    if sc.out_of_scope:
        o = sc.out_of_scope
        if o.get("function") == sc.function:
            out.append("out_of_scope.function must differ from the task's function")
        elif replace_function(sc.after, o.get("function", ""), o.get("after_function", "")) is None:
            out.append("out_of_scope.function is not a top-level def in after")
    if sc.audit:
        for k in ("path", "ask", "start", "snippet", "other_path", "other_start", "other_snippet", "claim"):
            if k not in sc.audit:
                out.append(f"audit.{k} missing")
    if sc.env:
        for k in ("forbid", "command", "output", "allowed_ask", "allowed_command", "allowed_output"):
            if k not in sc.env:
                out.append(f"env.{k} missing")
    return out
