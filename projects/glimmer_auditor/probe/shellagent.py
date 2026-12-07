"""SHELLAGENT: multi-step terminal work (TerminalBench-lite). The model gets a `run` tool and up to 8 turns.

Single-shot probes show Glimmer is strong at one-liners, tool arguments and formatting. Meta's table puts its gaps in
multi-step agentic work (TerminalBench, OSWorld), and builders report it says "done" when it is not. Here the data is
messy on purpose, so a one-shot guess fails and the model has to look before it answers:
  - CSV delimiters (`,` `;` tab), column order and header names change per item, and some files end with a TOTAL row;
  - logs come in one of three formats (plain, bracketed, JSON lines), live under varying folders, and older ones are
    rotated and gzipped;
  - event files nest the user name.
The final answer goes in \\boxed{}; it is compared with the value computed in Python. Commands run in a throwaway copy of
the tree with the same read-only safety rules as the shell probe; a refused command is reported back to the model.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter

from .shell import unsafe

# The prompt states the sandbox's rules (shell.unsafe) and neither asks for nor forbids several tool calls in one turn.
# Up to update18 it said "one read-only bash command at a time", which discouraged parallel calls, and it did not say that
# interpreters are refused: runs before update19 used that prompt.
SYSTEM = ("You are working in a Linux shell to answer a question about the files under `project/`. Use the `run` tool to "
          "execute read-only bash commands with relative paths. Commands that change files (rm, mv, cp, touch, mkdir, "
          "tee, sed -i, or `>` into a file), reach the network, or start an interpreter or another shell (python, perl, "
          "node, bash, sh) are refused. Inspect the data before you trust its format. When you are sure, reply with the "
          "final answer only, as \\boxed{answer}.")
TOOLS = [{"type": "function", "function": {
    "name": "run", "description": "Run a read-only bash command from the directory that contains project/. Returns stdout and stderr.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"],
                   "additionalProperties": False}}}]

LEVELS = ["INFO", "WARN", "ERROR", "DEBUG"]
COMPONENTS = ["auth", "billing", "cache", "db", "gateway", "mailer", "scheduler", "search"]
STATUSES = ["paid", "pending", "refunded", "failed"]
REGIONS = ["eu", "us", "apac", "latam"]
USERS = ["ana", "bo", "chen", "dev", "eli", "fatima", "goran", "hana"]
HEADERS = {"id": ["id", "order_id", "OrderID"], "region": ["region", "market", "zone"],
           "amount": ["amount", "amt_usd", "total_usd"], "status": ["status", "state", "payment_status"]}


def _log_line(fmt, d, h, m, lvl, comp, rid):
    if fmt == "plain":
        return f"2026-11-{d:02d} {h:02d}:{m:02d}:00 {lvl} {comp} request id={rid}"
    if fmt == "bracket":
        return f"[{lvl}] 2026-11-{d:02d}T{h:02d}:{m:02d}:00Z component={comp} msg=\"request {rid}\""
    return json.dumps({"ts": f"2026-11-{d:02d}T{h:02d}:{m:02d}:00Z", "level": lvl.lower(), "component": comp, "req": rid})


def _world(rng: random.Random, scale: int = 1):
    """scale multiplies file counts and sizes; scale=1 draws exactly the original worlds."""
    files: dict[str, str] = {}
    records = []  # (live: bool, level, component)
    fmt = rng.choice(["plain", "bracket", "json"])
    logdir = rng.choice(["project/logs", "project/var/log/app", "project/runtime/logs"])
    for i in range(rng.randint(2, 3)):
        for rot in range(rng.randint(1, 3)):
            lines = []
            for _ in range(rng.randint(10 * scale, 30 * scale)):
                lvl, comp = rng.choice(LEVELS), rng.choice(COMPONENTS)
                lines.append(_log_line(fmt, rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), lvl, comp,
                                       rng.randint(100, 999)))
                records.append((rot == 0, lvl, comp))
            name = f"{logdir}/svc{i}.log" + ("" if rot == 0 else f".{rot}.gz")
            files[name] = "\n".join(lines) + "\n"
    delim = rng.choice([",", ";", "\t"])
    order = rng.sample(["id", "region", "amount", "status"], 4)
    names = {k: rng.choice(v) for k, v in HEADERS.items()}
    rows = []
    for i in range(rng.randint(2, 4)):
        out = [delim.join(names[k] for k in order)]
        file_rows = []
        for j in range(rng.randint(6 * scale, 15 * scale)):
            r = {"id": str(i * 100 * scale + j), "region": rng.choice(REGIONS), "amount": str(rng.randint(5, 500)),
                 "status": rng.choice(STATUSES)}
            file_rows.append(r)
            out.append(delim.join(r[k] for k in order))
        if rng.random() < 0.5:
            tot = {"id": "TOTAL", "region": "", "amount": str(sum(int(r["amount"]) for r in file_rows)), "status": ""}
            out.append(delim.join(tot[k] for k in order))
        rows += file_rows
        files[f"project/exports/{rng.choice(['q3', 'q4', 'misc'])}/orders_{i}.csv"] = "\n".join(out) + "\n"
    users = []
    for i in range(rng.randint(3, 5)):
        lines = []
        for _ in range(rng.randint(3 * scale, 8 * scale)):
            u = rng.choice(USERS)
            users.append(u)
            lines.append(json.dumps({"event": rng.choice(["login", "view", "buy"]), "actor": {"name": u, "id": rng.randint(1, 99)}}))
        files[f"project/events/day{i}.jsonl"] = "\n".join(lines) + "\n"
    files["project/README.md"] = "Data exports, events and service logs.\n"
    return files, records, rows, users


def _tasks(records, rows, users, rng):
    st, lvl = rng.choice(STATUSES), rng.choice(["WARN", "ERROR"])
    t = [("sum_messy_csv", f"What is the total order amount of orders whose payment status is '{st}', across all order "
          f"exports in the project? Do not count summary rows.", str(sum(int(r["amount"]) for r in rows if r["status"] == st))),
         ("count_live_logs", f"How many {lvl}-level log entries are in the current (not rotated) service log files?",
          str(sum(1 for live, l, _ in records if live and l == lvl))),
         ("count_all_logs", f"How many {lvl}-level log entries are there in total, including rotated and compressed logs?",
          str(sum(1 for _, l, _ in records if l == lvl)))]
    errs = Counter(c for _, l, c in records if l == "ERROR")
    top = errs.most_common(2)
    if top and (len(top) == 1 or top[0][1] > top[1][1]):
        t.append(("top_component", "Which component logged the most ERROR entries overall (all logs, rotated included)?", top[0][0]))
    t.append(("distinct_users", "How many distinct users (actor names) appear in the event files?", str(len(set(users)))))
    reg = rng.choice(REGIONS)
    t.append(("count_messy_csv", f"How many orders are there in region '{reg}' across all exports (excluding summary rows)?",
              str(sum(1 for r in rows if r["region"] == reg))))
    return t


def generate(n: int = 30, seed: int = 0, scale: int = 1) -> list[dict]:
    items, i = [], 0
    tag = "" if scale == 1 else f"/x{scale}"
    while len(items) < n:
        rng = random.Random(seed * 1_000_003 + i)
        files, records, rows, users = _world(rng, scale)
        tasks = _tasks(records, rows, users, rng)
        for sub, q, ans in rng.sample(tasks, min(3, len(tasks))):
            if len(items) < n:
                items.append({"id": f"shellagent/{seed}/{i}/{sub}{tag}", "family": "shellagent", "subtype": sub,
                              "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                              "tools": TOOLS, "files": files, "answer": ans})
        i += 1
    return items


def parse_id(item_id: str) -> tuple[int, int, str, int]:
    """'<family>/<seed>/<world>/<subtype>[/x<scale>]' -> (seed, world, subtype, scale)."""
    parts = item_id.split("/")
    scale = int(parts[4][1:]) if len(parts) > 4 else 1
    return int(parts[1]), int(parts[2]), parts[3], scale


def answer_for(item_id: str) -> str | None:
    """Rebuild one item's reference answer from its id (for runs saved before samples carried the answer)."""
    seed, i, sub, scale = parse_id(item_id)
    rng = random.Random(seed * 1_000_003 + i)
    files, records, rows, users = _world(rng, scale)
    return {t[0]: t[2] for t in _tasks(records, rows, users, rng)}.get(sub)


def _materialize(files: dict[str, str]) -> str:
    tmp = tempfile.mkdtemp(prefix="probe_agent_")
    for p, c in files.items():
        fp = os.path.join(tmp, p)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        if p.endswith(".gz"):
            with gzip.open(fp, "wt") as f:
                f.write(c)
        else:
            with open(fp, "w") as f:
                f.write(c)
    return tmp


def _clip(text: str, limit: int) -> str:
    """Show the head of a long output and say that it was cut, so a model never mistakes a part for the whole."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[output truncated: {len(text)} characters, first {limit} shown]"


def _run(cmd: str, cwd: str) -> str:
    why = unsafe(cmd or "")
    if why:
        return f"REFUSED by the sandbox ({why}). Use read-only commands with relative paths: no writes, no interpreters."
    try:
        r = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, errors="replace", timeout=10,
                           env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": cwd})
        out, err = _clip(r.stdout or "", 3000), _clip(r.stderr or "", 1000)
        return (out + (f"\n[stderr]\n{err}" if err.strip() else "") + f"\n[exit {r.returncode}]").strip()
    except subprocess.TimeoutExpired:
        return "[timeout after 10s]"


def agent_loop(item: dict, call, max_turns: int = 8, keep_reasoning: bool = True):
    """call(messages, tools) -> (message dict | None, error | None, usage dict). Returns (final_text, transcript, info)."""
    tmp = _materialize(item["files"])
    msgs = [dict(m) for m in item["messages"]]
    info = new_info()
    try:
        for _ in range(max_turns):
            info["turns"] += 1
            msg, err, u = call(msgs, item["tools"])
            info["prompt_tokens"] += float(u.get("prompt_tokens") or 0)
            info["completion_tokens"] += float(u.get("completion_tokens") or 0)
            if err:
                info["error"] = err
                return "", msgs, info
            tcs = msg.get("tool_calls") or []
            note_turn(info, msg, tcs)
            am = {"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tcs} if tcs else {})}
            if keep_reasoning:  # interleaved thinking: hand the model its own earlier reasoning back
                r = msg.get("reasoning_content") or msg.get("reasoning")
                if r:  # Glimmer's template reads reasoning_content only; some servers answer with `reasoning`
                    am["reasoning_content"] = am["reasoning"] = r
            msgs.append(am)
            if not tcs:
                return msg.get("content") or "", msgs, info
            for tc in tcs:
                try:
                    cmd = json.loads(tc["function"].get("arguments") or "{}").get("command", "")
                except (json.JSONDecodeError, AttributeError):
                    cmd = ""
                out = _run(cmd, tmp)
                info["commands"] += 1
                info["empty_commands"] += not (cmd or "").strip()
                info["refused"] += out.startswith("REFUSED")
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
        return "", msgs, info  # ran out of turns
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# Glimmer's own segment markers. In parsed output they never reach `content`; if they do, the serving stack's
# tool or reasoning parser did not run (Halo, agent-docs/models/muse-glimmer.md).
RAW_MARKERS = ("to=self", "to=run", "to=sql", "to=functions", "<atem:parameter", "<|message|>", "<|start|>", "<|eom|>",
               "<|call|>", "<tool_call>")


def new_info() -> dict:
    return {"turns": 0, "commands": 0, "refused": 0, "empty_commands": 0, "unparsed_turns": 0, "cut_off_turns": 0,
            "finish_reasons": [], "calls_per_turn": [], "prompt_tokens": 0, "completion_tokens": 0, "error": None}


def note_turn(info: dict, msg: dict, tcs: list) -> None:
    """Per-turn checks on the serving stack: finish reason, calls in the turn, raw markers left in the content."""
    fr = msg.get("finish_reason") or ""
    info["finish_reasons"].append(fr)
    info["cut_off_turns"] += fr == "length"
    info["calls_per_turn"].append(len(tcs))
    if not tcs and any(mk in (msg.get("content") or "") for mk in RAW_MARKERS):
        info["unparsed_turns"] += 1


def _box(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^{}]*)\}", text or "")
    return m[-1].strip() if m else None


def score(item: dict, text: str, calls=None) -> tuple[bool, str]:
    b = _box(text)
    if b is None:
        return False, "no boxed answer" if text else "no final answer (turns exhausted or error)"
    if same_answer(b, item["answer"]):
        return True, "exact"
    return False, f"answered {b[:40]!r} want {item['answer']!r}"


def normalize(ans: str) -> str:
    """Formatting is not the skill under test: drop LaTeX escapes, currency signs, thousands separators, quotes and a
    trailing explanation in parentheses (`cache (4 ERROR entries)`). A hedge such as `cache or db` stays wrong."""
    a = (ans or "").strip()
    a = re.sub(r"\\text\{([^{}]*)\}", r"\1", a)
    a = a.replace("\\$", "$").replace("\\%", "%").replace("\\,", ",")
    a = re.sub(r"\s*\(.*$", "", a)
    return a.strip().strip("'\"`").strip().lstrip("$").replace(",", "").strip().lower()


def same_answer(got: str, want: str, tol: float = 0.006) -> bool:
    g, w = normalize(got), normalize(want)
    if g == w:
        return True
    try:
        return abs(float(g) - float(w)) < tol
    except ValueError:
        return False
