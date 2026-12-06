"""SHELL: one bash command that answers a question about a small generated file tree (TerminalBench-style skill).

Glimmer trails Qwen3.6-27B on TerminalBench 2.1 in Meta's own table (51.7 vs 60.7). Here the model writes ONE read-only
command; we run it in a throwaway copy of the tree and compare its stdout with the answer computed in Python.
Commands that write, delete, fetch or run an interpreter are refused before execution (scored wrong, reason kept).
"""
from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter

SYSTEM = ("You are an expert Linux shell user. Answer with exactly ONE bash command (pipes allowed) in a ```bash code "
          "block. It must print only the answer. It runs from the directory that contains `project/`. Use relative "
          "paths and read-only commands only.")

LEVELS = ["INFO", "WARN", "ERROR", "DEBUG"]
COMPONENTS = ["auth", "billing", "cache", "db", "gateway", "mailer", "scheduler", "search"]
REGIONS = ["eu", "us", "apac", "latam"]
STATUSES = ["paid", "pending", "refunded", "failed"]
USERS = ["ana", "bo", "chen", "dev", "eli", "fatima", "goran", "hana"]


def _tree(rng: random.Random) -> dict[str, str]:
    files: dict[str, str] = {}
    for d in ("logs", "archive/logs"):
        for i in range(rng.randint(2, 4)):
            lines = []
            for _ in range(rng.randint(15, 40)):
                lines.append(f"2026-11-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00 "
                             f"{rng.choice(LEVELS)} {rng.choice(COMPONENTS)} request id={rng.randint(100, 999)}")
            files[f"project/{d}/svc{i}.log"] = "\n".join(lines) + "\n"
    for i in range(rng.randint(2, 4)):
        rows = ["id,region,amount,status"]
        for j in range(rng.randint(8, 20)):
            rows.append(f"{i * 100 + j},{rng.choice(REGIONS)},{rng.randint(5, 500)},{rng.choice(STATUSES)}")
        files[f"project/data/orders_{i}.csv"] = "\n".join(rows) + "\n"
    for i in range(rng.randint(3, 6)):
        users = [rng.choice(USERS) for _ in range(rng.randint(2, 6))]
        files[f"project/data/events_{i}.json"] = "\n".join(
            '{"user": "%s", "score": %d}' % (u, rng.randint(0, 100)) for u in users) + "\n"
    for i in range(rng.randint(4, 8)):
        body = [f"def f{i}_{k}(x):\n    return x + {k}" for k in range(rng.randint(1, 4))]
        if rng.random() < 0.5:
            body.insert(rng.randint(0, len(body)), "# TODO: handle errors")
        sub = rng.choice(["src", "src/core", "tests"])
        files[f"project/{sub}/mod_{i}.py"] = "\n\n".join(body) + "\n"
    files["project/README.md"] = "# project\n" + "notes\n" * rng.randint(1, 30)
    return files


def _lines(files, prefix, suffix):
    for p, c in files.items():
        if p.startswith(prefix) and p.endswith(suffix):
            yield from c.splitlines()


def _tasks(files: dict[str, str], rng: random.Random) -> list[tuple[str, str, str]]:
    lvl, comp, status, region = rng.choice(LEVELS[1:3]), rng.choice(COMPONENTS), rng.choice(STATUSES), rng.choice(REGIONS)
    live = [l for l in _lines(files, "project/logs/", ".log")]
    t = []
    t.append(("count_filtered", f"How many lines with level {lvl} are there in total across the .log files directly in "
              f"project/logs/ (ignore project/archive/)?", str(sum(1 for l in live if l.split()[2] == lvl))))
    t.append(("count_two_filters", f"How many {lvl} lines from component '{comp}' are there in project/logs/*.log?",
              str(sum(1 for l in live if l.split()[2] == lvl and l.split()[3] == comp))))
    rows = [r.split(",") for r in _lines(files, "project/data/", ".csv") if not r.startswith("id,")]
    t.append(("csv_sum", f"What is the sum of the amount column over rows with status '{status}' in all "
              f"project/data/*.csv files?", str(sum(int(r[2]) for r in rows if r[3] == status))))
    t.append(("csv_count_distinct", f"How many distinct ids have region '{region}' in project/data/*.csv?",
              str(len({r[0] for r in rows if r[1] == region}))))
    us = Counter(re.search(r'"user": "(\w+)"', l).group(1) for l in _lines(files, "project/data/", ".json"))
    top = max(us.values())
    tops = sorted(u for u, n in us.items() if n == top)
    if len(tops) == 1:
        t.append(("json_mode", "Which user appears most often in the \"user\" field of project/data/*.json?", tops[0]))
    pys = [p for p in files if p.endswith(".py") and not p.startswith("project/tests/")]
    t.append(("files_with_match", "How many .py files under project/ (excluding project/tests/) contain the text TODO?",
              str(sum(1 for p in pys if "TODO" in files[p]))))
    sizes = sorted(((len(c.encode()), p) for p, c in files.items()), reverse=True)
    if sizes[0][0] != sizes[1][0]:
        t.append(("largest_file", "Print the path (relative, starting with project/) of the largest regular file.",
                  sizes[0][1]))
    comps = sorted({l.split()[3] for l in live if l.split()[2] == "WARN"})
    t.append(("sorted_unique", "Print the sorted unique component names that logged WARN in project/logs/*.log, one "
              "per line.", "\n".join(comps)))
    t.append(("count_defs", "How many function definitions (lines starting with 'def ') are in all .py files under "
              "project/src/ (recursively)?",
              str(sum(c.count("\ndef ") + c.startswith("def ") for p, c in files.items() if p.startswith("project/src/")))))
    return t


def generate(n: int = 40, seed: int = 0) -> list[dict]:
    items, i = [], 0
    while len(items) < n:
        rng = random.Random(seed * 100_003 + i)
        files = _tree(rng)
        for sub, q, ans in _tasks(files, rng):
            if len(items) >= n:
                break
            items.append({"id": f"shell/{seed}/{i}/{sub}", "family": "shell", "subtype": sub,
                          "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                          "files": files, "answer": ans})
        i += 1
    return items


DENY = re.compile(r"\b(rm|mv|cp|dd|mkfs|chmod|chown|sudo|su|curl|wget|nc|ssh|scp|python3?|perl|ruby|node|php|tee|"
                  r"eval|source|kill|shutdown|reboot|truncate|ln|touch|mkdir|rmdir|bash|sh|zsh)\b|(?:^|[;&|(]\s*)exec\b|-delete\b|"
                  r"sed\s+-i|system\s*\(|\.\./")
SYSTEM_DIRS = re.compile(r"(?:^|[\s'\"=(:])/(etc|usr|bin|sbin|home|root|proc|sys|var|tmp|opt|mnt|raid|boot|lib|lib64|srv|run|dev(?!/null))\b")  # absolute only: project/var/... is fine


def _unquoted(cmd: str) -> str:
    """The command with single- and double-quoted spans blanked out (awk programs, regexes, patterns)."""
    out, q = [], None
    for ch in cmd:
        if q:
            if ch == q:
                q = None
            out.append(" ")
        elif ch in "'\"":
            q = ch
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def unsafe(cmd: str) -> str | None:
    """Why a command is refused, or None. Writes, deletes, fetches, interpreters and paths outside the sandbox are refused;
    awk programs and regexes inside quotes are left alone (their `>` and `/` are not redirections or paths)."""
    if DENY.search(cmd):
        return "denied command"
    bare = re.sub(r"\d?>\s*/dev/null|\d*>&\d+|&>\s*/dev/null", "", _unquoted(cmd))  # 2>&1, >&2: stream merges, not files
    if re.search(r">", bare):
        return "redirection"
    if re.search(r"(?:^|[\s=])/", bare) or SYSTEM_DIRS.search(cmd):
        return "absolute path"
    return None


def extract_command(text: str) -> str | None:
    blocks = re.findall(r"```(?:bash|sh|shell)?\s*\n(.*?)```", text or "", flags=re.S)
    if blocks:
        cmd = blocks[-1].strip()
    else:
        m = re.findall(r"^\$\s+(.+)$", text or "", flags=re.M)
        cmd = m[-1].strip() if m else None
    if cmd:
        cmd = "\n".join(l for l in cmd.splitlines() if not l.strip().startswith("#")).strip()
    return cmd or None


def _norm(s: str) -> list[str]:
    return [x for x in re.split(r"[\s,]+", s.strip()) if x]


def score(item: dict, text: str, calls=None) -> tuple[bool, str]:
    cmd = extract_command(text)
    if not cmd:
        return False, "no command"
    why = unsafe(cmd)
    if why:
        return False, f"refused ({why}): {cmd[:80]}"
    tmp = tempfile.mkdtemp(prefix="probe_shell_")
    try:
        for p, c in item["files"].items():
            fp = os.path.join(tmp, p)
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w") as f:
                f.write(c)
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=tmp, capture_output=True, text=True, errors="replace", timeout=10,
                               env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": tmp})
        except subprocess.TimeoutExpired:
            return False, "timeout"
        out = r.stdout.strip()
        exp = item["answer"].strip()
        if out == exp or _norm(out) == _norm(exp):
            return True, "exact"
        last = out.splitlines()[-1].strip() if out else ""
        if exp.isdigit() and re.fullmatch(r"\d+", last or "") and last == exp and len(out.splitlines()) == 1:
            return True, "number"
        err = (r.stderr or "").strip().splitlines()
        return False, f"got {out[:60]!r} want {exp[:60]!r}" + (f" | stderr: {err[-1][:80]}" if err else "")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
