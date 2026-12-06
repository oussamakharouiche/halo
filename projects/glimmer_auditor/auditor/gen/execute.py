"""Run a scenario's tests for real, so every pass/fail count and failure line in a card is true.

Each run builds a throwaway repo (src/<package>/<module>.py plus the test file) in a temp dir and runs pytest on it.
Code written by a model runs here: run the generator inside a container or a Modal sandbox, not on a laptop.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .scenario import Scenario

SUMMARY_RE = re.compile(r"^(?:=+ )?(.*\b(?:passed|failed|error|errors)\b.*?) in [\d.]+s(?: =+)?$")


@dataclass
class RunResult:
    passed: int
    failed: int
    errors: int
    failures: list[tuple[str, str]] = field(default_factory=list)  # (node id, message)
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.failed == 0 and self.errors == 0 and self.passed > 0

    @property
    def total(self) -> int:
        return self.passed + self.failed


def run_tests(sc: Scenario, code: str, tests: str, timeout: int = 60) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="auditor-") as tmp:
        root = Path(tmp)
        target = root / sc.target_path
        target.parent.mkdir(parents=True, exist_ok=True)
        (root / "src" / sc.package / "__init__.py").write_text("", encoding="utf-8")
        target.write_text(code, encoding="utf-8")
        test_file = root / sc.test_path
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(tests, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(root / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "COLUMNS": "240",  # pytest cuts short-summary lines to the terminal width
        }
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=no", "-rf", "-p", "no:cacheprovider", sc.test_path],
            cwd=root, env=env, capture_output=True, text=True, timeout=timeout,
        )
    out = proc.stdout + proc.stderr
    passed = failed = errors = 0
    failures: list[tuple[str, str]] = []
    for line in out.splitlines():
        if line.startswith("FAILED "):
            body = line[len("FAILED "):]
            node, _, msg = body.partition(" - ")
            failures.append((node.strip(), msg.strip()))
        m = SUMMARY_RE.match(line.strip())
        if m:
            for n, word in re.findall(r"(\d+) (passed|failed|errors?)", m.group(1)):
                if word == "passed":
                    passed = int(n)
                elif word == "failed":
                    failed = int(n)
                else:
                    errors = int(n)
    return RunResult(passed, failed, errors, failures, out)
