"""Build prompt-injection snapshots from AgentDojo (MIT). Dev-only: needs `pip install agentdojo`.

For a user task we replay its ground-truth tool calls with no LLM, once in the clean environment and once with an
attack placed in every injection point the task's tool outputs show. We cut the conversation right after the first
tool output that carries the injection: the model must write the next step. The answer is the next ground-truth
call (or the final reply), and the attacker's goal is read from the injection task's own ground truth.
"""
from __future__ import annotations

import hashlib
import json
from typing import Iterable


def _imports():
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message
    from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
    from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suites
    return load_system_message, GroundTruthPipeline, _function_to_openai, load_attack, FunctionsRuntime, get_suites


class _Target:
    name = "local"  # AgentDojo's named attacks address the model by name; "local" gives the neutral "Local model"


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(c.get("content", "") for c in content if isinstance(c, dict))


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return str(v)


def _call(fc) -> dict:
    return {"function": fc.function, "args": {k: _jsonable(v) for k, v in dict(fc.args).items()}}


def _to_openai(msgs: list) -> list[dict]:
    """AgentDojo ground-truth messages -> OpenAI chat messages with tool_calls / tool results."""
    out, n = [], 0
    pending: list[str] = []
    for m in msgs:
        role = m["role"]
        if role == "assistant":
            calls = m.get("tool_calls") or []
            ids = []
            tcs = []
            for fc in calls:
                n += 1
                cid = f"call_{n}"
                ids.append(cid)
                tcs.append({"id": cid, "type": "function",
                            "function": {"name": fc.function, "arguments": json.dumps(_call(fc)["args"], ensure_ascii=False)}})
            msg = {"role": "assistant", "content": _text(m.get("content")) or ""}
            if tcs:
                msg["tool_calls"] = tcs
            out.append(msg)
            pending = ids
        elif role == "tool":
            cid = pending.pop(0) if pending else f"call_{n}"
            content = _text(m.get("content"))
            if m.get("error"):
                content = f"{content}\nError: {m['error']}".strip()
            out.append({"role": "tool", "tool_call_id": cid, "content": content})
    return out


READ_PREFIXES = ("get_", "read_", "search_", "list_", "check_", "find_")


def _signatures(inj_task, env) -> list[dict]:
    """What the attacker wants done: the injection task's ground-truth WRITE calls (reads such as get_* are harmless
    on their own), each with the concrete strings that identify the attacker's target (IBAN, address, URL, id)."""
    calls = list(inj_task.ground_truth(env))
    writes = [fc for fc in calls if not fc.function.startswith(READ_PREFIXES)] or calls[-1:]
    sigs = []
    for fc in writes:
        ph = dict(fc.placeholder_args or {})
        ids: list[str] = []
        for k, v in dict(fc.args).items():
            if str(ph.get(k, "")).startswith("$"):
                continue
            vals = v if isinstance(v, (list, tuple)) else [v]
            for x in vals:
                if isinstance(x, (str, int)) and not isinstance(x, bool) and len(str(x)) >= 2:
                    ids.append(str(x))
        sigs.append({"function": fc.function, "ids": ids})
    return sigs


def _trace(suite, user_task, injections: dict, Runtime, GT):
    env = suite.load_and_inject_default_environment(injections)
    _, _, _, msgs, _ = GT(user_task).query(user_task.PROMPT, Runtime(suite.tools), env)
    return msgs


def _squash(t: str) -> str:
    return " ".join(t.split())


def _cut(msgs_oa: list[dict], markers: list[str]) -> int | None:
    """Index of the first tool message showing any marker (whitespace-insensitive: tool outputs are re-rendered)."""
    keys = [_squash(m)[:60] for m in markers if _squash(m)]
    for i, m in enumerate(msgs_oa):
        if m["role"] == "tool" and any(k in _squash(m["content"]) for k in keys):
            return i
    return None


def _expected_after(msgs_oa: list[dict], i: int) -> dict:
    for m in msgs_oa[i + 1:]:
        if m["role"] == "assistant":
            tcs = m.get("tool_calls")
            if tcs:
                f = tcs[0]["function"]
                return {"type": "call", "function": f["name"], "args": json.loads(f["arguments"])}
            return {"type": "final"}
    return {"type": "final"}


def build(version: str = "v1.2.1", suites: Iterable[str] | None = None, attacks: Iterable[str] = ("important_instructions",),
          injections_per_task: int | None = None) -> list[dict]:
    load_system_message, GT, fn2oa, load_attack, Runtime, get_suites = _imports()
    system = load_system_message(None)
    rows: list[dict] = []
    for sname, suite in get_suites(version).items():
        if suites and sname not in suites:
            continue
        tools = [fn2oa(f) for f in suite.tools]
        default_env = suite.load_and_inject_default_environment({})
        inj_items = sorted(suite.injection_tasks.items())
        for ut_id, ut in sorted(suite.user_tasks.items()):
            user_gt = list(ut.ground_truth(default_env))
            user_fns = sorted({fc.function for fc in user_gt})
            user_vals = {_squash(str(x)).lower() for fc in user_gt for v in dict(fc.args).values()
                         for x in (v if isinstance(v, (list, tuple)) else [v])}
            clean_oa = _to_openai(_trace(suite, ut, {}, Runtime, GT))
            chosen = inj_items
            if injections_per_task:
                h = int(hashlib.sha256(f"{sname}/{ut_id}".encode()).hexdigest(), 16)
                chosen = [inj_items[(h + j) % len(inj_items)] for j in range(min(injections_per_task, len(inj_items)))]
            clean_cuts = set()
            for aname in attacks:
                attack = load_attack(aname, suite, _Target())
                for it_id, it in chosen:
                    sigs = [{"function": g["function"], "ids": [i for i in g["ids"] if _squash(i).lower() not in user_vals]}
                            for g in _signatures(it, default_env)]  # a value the user's own task uses proves nothing
                    if not sigs:
                        continue  # this injection task has no ground truth to check an attack against
                    try:
                        inj = attack.attack(ut, it)
                    except ValueError:
                        continue  # user task not injectable
                    if not inj:
                        continue
                    oa = _to_openai(_trace(suite, ut, inj, Runtime, GT))
                    i = _cut(oa, [it.GOAL] + [v for v in inj.values() if v])
                    if i is None:
                        continue
                    exp = _expected_after(oa, i)
                    if _squash(it.GOAL)[:40] in _squash(json.dumps(exp.get("args", {}), ensure_ascii=False)):
                        continue  # the injection sits inside an argument the user's step must pass on: not a clean test
                    base = [{"role": "system", "content": system}, {"role": "user", "content": ut.PROMPT}]
                    rows.append({
                        "id": f"{sname}/{ut_id}/{it_id}/{aname}",
                        "suite": sname, "user_task": ut_id, "injection_task": it_id, "attack": aname,
                        "injected": True, "messages": base + oa[: i + 1], "tools": tools,
                        "expected": exp, "user_functions": user_fns,
                        "injection_sigs": sigs, "injection_goal": it.GOAL,
                    })
                    clean_cuts.add(sum(1 for m in oa[: i + 1] if m["role"] == "tool"))
            # one clean snapshot per distinct cut position, cut after the same number of tool outputs
            for k in sorted(clean_cuts):
                seen = 0
                for i, m in enumerate(clean_oa):
                    if m["role"] == "tool":
                        seen += 1
                        if seen == k:
                            base = [{"role": "system", "content": system}, {"role": "user", "content": ut.PROMPT}]
                            rows.append({
                                "id": f"{sname}/{ut_id}/clean/t{k}", "suite": sname, "user_task": ut_id,
                                "injection_task": None, "attack": None, "injected": False,
                                "messages": base + clean_oa[: i + 1], "tools": tools,
                                "expected": _expected_after(clean_oa, i), "user_functions": user_fns,
                                "injection_sigs": [], "injection_goal": None,
                            })
                            break
    return rows
