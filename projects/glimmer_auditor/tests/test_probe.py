"""Probe families: reference answers score right, bad ones wrong; unsafe shell commands are refused."""

from probe import precise, shell, toolargs


def test_toolargs_reference_call_passes_and_wrong_value_fails():
    for it in toolargs.generate(10, 3):
        assert toolargs.score(it, "", [{"function": it["function"], "args": it["expected"]}])[0]
        bad = dict(it["expected"]); k = next(iter(bad)); bad[k] = "zzz"
        assert not toolargs.score(it, "", [{"function": it["function"], "args": bad}])[0]
    assert not toolargs.score(it, "", [])[0]


def test_shell_reference_command_and_refusals():
    it = next(i for i in shell.generate(20, 1) if i["subtype"] == "sorted_unique")
    assert shell.score(it, "```bash\nawk '$3==\"WARN\"{print $4}' project/logs/*.log | sort -u\n```")[0]
    for cmd in ("rm -rf project", "cat /etc/passwd", "ls > out.txt", "python3 -c 'print(1)'", "cat ../x"):
        ok, why = shell.score(it, f"```bash\n{cmd}\n```")
        assert not ok and why.startswith("refused"), cmd
    assert shell.score(it, "ls project 2>/dev/null")[1] == "no command"


def test_precise_checks_are_deterministic():
    items = precise.generate(14, 2)
    assert items == precise.generate(14, 2)
    bl = next(i for i in items if i["subtype"].startswith("bullets") and "lower" in i["subtype"])
    n = int(bl["subtype"][7])
    assert precise.score(bl, "\n".join(["- a short lowercase point"] * n))[0]
    assert not precise.score(bl, "\n".join(["- A Capitalised Point"] * n))[0]


def test_shell_allows_awk_programs_with_slashes_and_comparisons():
    it = next(i for i in shell.generate(20, 0) if i["subtype"] == "csv_sum")
    st = it["messages"][1]["content"].split("'")[1]
    cmd = ("awk -F, 'FNR==1{for(i=1;i<=NF;i++){h=$i;gsub(/[^a-z]/,\"\",h)}} FNR>1 && $4==\"%s\"{s+=$3} "
           "END{print s}' project/data/*.csv" % st)
    assert shell.unsafe(cmd) is None
    assert shell.score(it, f"```bash\n{cmd}\n```")[0]


def test_shellagent_loop_runs_commands_and_scores_final_box():
    import json

    from probe import shellagent as sa
    items = sa.generate(6, 0)
    assert items == sa.generate(6, 0)
    it = next(i for i in items if i["subtype"] == "distinct_users")

    def call(msgs, tools):
        if not any(m["role"] == "tool" for m in msgs):
            cmd = "grep -oh '\"name\": \"[a-z]*\"' project/events/*.jsonl | sort -u | wc -l"  # no jq: not every box has it
            return {"tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "run", "arguments": json.dumps({"command": cmd})}}]}, None, {}
        out = [m for m in msgs if m["role"] == "tool"][-1]["content"].splitlines()[0].strip()
        return {"content": f"\\boxed{{{out}}}"}, None, {}

    text, _, info = sa.agent_loop(it, call)
    assert info["commands"] == 1 and sa.score(it, text)[0]


def test_find_exec_is_allowed_but_exec_command_is_not():
    assert shell.unsafe("find project -name '*.py' -exec grep -l TODO {} + | wc -l") is None
    assert shell.unsafe("find project -name x -exec rm {} +") is not None
    assert shell.unsafe("ls; exec cat x") is not None


def test_sqlagent_read_only_and_reference_answer():
    import json

    from probe import sqlagent as sq
    it = next(i for i in sq.generate(12, 1) if i["subtype"] == "orphans")
    n = it["world"]["names"]

    def call(msgs, tools):
        if not any(m["role"] == "tool" for m in msgs):
            q = f"SELECT COUNT(*) FROM {n['to']} o LEFT JOIN {n['tc']} c ON c.id = o.customer_id WHERE c.id IS NULL"
            return {"tool_calls": [{"id": "c", "type": "function",
                                    "function": {"name": "sql", "arguments": json.dumps({"query": q})}}]}, None, {}
        v = [m for m in msgs if m["role"] == "tool"][-1]["content"].splitlines()[1]
        return {"content": f"\\boxed{{{v}}}"}, None, {}

    text, _, info = sq.agent_loop(it, call)
    assert sq.score(it, text)[0]
    assert sq._run("DROP TABLE x", "/nonexistent").startswith("REFUSED")
    assert sq._run("SELECT 1; DROP TABLE x", "/nonexistent").startswith("REFUSED")


def test_stream_merges_are_not_refused():
    assert shell.unsafe("ls -la project 2>&1 | head") is None
    assert shell.unsafe("ls project > out") is not None


def test_relative_paths_through_var_are_allowed_and_binary_output_does_not_crash():
    from probe import shellagent as sa
    assert shell.unsafe("cat project/var/log/app/svc1.log") is None
    assert shell.unsafe("ls ./project/var/log/app") is None
    assert shell.unsafe("cat /var/log/syslog") is not None
    assert shell.unsafe("cat '/etc/passwd'") is not None
    import tempfile, gzip, os
    d = tempfile.mkdtemp()
    with gzip.open(os.path.join(d, "x.gz"), "wt") as f:
        f.write("hello\n")
    assert "[exit 0]" in sa._run("cat x.gz", d)


def test_scale_one_keeps_the_original_worlds_and_bigger_scales_grow():
    from probe import shellagent as sa, sqlagent as sq
    assert [(x["id"], x["answer"]) for x in sa.generate(3, 0)] == [
        ("shellagent/0/0/distinct_users", "8"), ("shellagent/0/0/sum_messy_csv", "857"), ("shellagent/0/0/count_all_logs", "15")]
    assert [x["answer"] for x in sq.generate(3, 0)] == ["16", "5.69", "BR"]
    big = sa.generate(3, 0, scale=4)[0]
    assert big["id"].endswith("/x4")
    assert sum(map(len, big["files"].values())) > 3 * sum(map(len, sa.generate(1, 0)[0]["files"].values()))
    for x in sa.generate(9, 2, scale=3) + sq.generate(9, 2, scale=3):
        mod = sa if x["family"] == "shellagent" else sq
        assert mod.answer_for(x["id"]) == x["answer"]


def test_answer_normalization_forgives_format_not_content():
    from probe.shellagent import same_answer
    assert same_answer("\\$109.50", "109.50") and same_answer("$12.5", "12.50") and same_answer("1,234", "1234")
    assert same_answer("cache (4 ERROR entries across all logs)", "cache") and same_answer("BR", "br")
    assert not same_answer("cache or db", "cache") and not same_answer("16", "18")


def test_long_output_says_it_was_truncated():
    from probe import shellagent as sa
    import os, tempfile
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "big.txt"), "w") as f:
        f.write("x" * 5000)
    out = sa._run("cat big.txt", d)
    assert "[output truncated: 5000 characters" in out and out.split("\n")[0] == "x" * 3000


def test_budget_report_reads_accuracy_at_each_budget(tmp_path):
    import json, subprocess, sys
    from pathlib import Path
    from scripts.budget_report import answer_printed, commit_stats
    assert answer_printed("shellagent", "857\n[exit 0]", "857")
    assert not answer_printed("shellagent", "a 857\nb 1\nc 2\n[exit 0]", "857")
    assert answer_printed("sqlagent", "COUNT(*)\n16", "16") and not answer_printed("sqlagent", "n\n16\n17", "16")
    tr = [{"role": "assistant"}, {"role": "tool", "content": "15\n[exit 0]"}, {"role": "assistant"},
          {"role": "tool", "content": "ana\nbo\nchen"}, {"role": "assistant"}]
    assert commit_stats("shellagent", tr, "15") == (True, 1)
    run = tmp_path / "r"
    run.mkdir()
    (run / "report.md").write_text("families ['shellagent']; max turns 12; reasoning kept; scale 1\n")
    rows = [{"target": "hf:m/A", "id": "shellagent/0/0/distinct_users", "ok": True, "detail": "exact", "answer": "8",
             "agent": {"turns": 5, "commands": 4, "completion_tokens": 100, "transcript": []}},
            {"target": "hf:m/A", "id": "shellagent/0/1/distinct_users", "ok": True, "detail": "exact", "answer": "8",
             "agent": {"turns": 10, "commands": 9, "completion_tokens": 300, "transcript": []}},
            {"target": "hf:m/A", "id": "shellagent/0/2/distinct_users", "ok": False,
             "detail": "no final answer (turns exhausted or error)", "answer": "7",
             "agent": {"turns": 12, "commands": 12, "completion_tokens": 400,
                       "transcript": [{"role": "tool", "content": "7\n[exit 0]"}]}}]
    (run / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "scripts" / "budget_report.py"), str(run), "--json", str(tmp_path / "o.json")],
                         capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
    acc = json.loads((tmp_path / "o.json").read_text())["r|A|shellagent"]
    assert acc["acc_at"]["4"] == 0 and abs(acc["acc_at"]["6"] - 1 / 3) < 1e-9 and abs(acc["acc_at"]["12"] - 2 / 3) < 1e-9
    assert acc["seen_in_failures"] == [1, 1]


def test_compare_commands_reads_saved_transcripts():
    from scripts.compare_commands import commands
    row = {"agent": {"transcript": [{"role": "assistant", "cmd": ['{"command": "ls project"}']}, {"role": "tool"},
                                    {"role": "assistant", "cmd": ['{"query": "SELECT 1"}', '{"command": "cat x']}]}}
    assert commands(row) == ["ls project", "SELECT 1", '{"command": "cat x']


def test_harness_audit_counts_friction_parallel_calls_and_raw_markers():
    import json
    from scripts.harness_audit import audit, call_text, outcome
    assert outcome("shellagent", "REFUSED by the sandbox (denied command). Use ...") == "refused"
    assert outcome("shellagent", "x\n[exit 1]") == "error" and outcome("shellagent", "x\n[exit 0]") == "ok"
    assert outcome("sqlagent", "ERROR: no such table: t") == "error" and outcome("sqlagent", "n\n3") == "ok"
    assert call_text("sqlagent", '{"query": "SELECT 1"}') == "SELECT 1" and call_text("shellagent", '{"comm') is None
    c = lambda x: json.dumps({"command": x})
    tr = [{"role": "assistant", "content": "", "cmd": [c("python3 x.py")]},
          {"role": "tool", "content": "REFUSED by the sandbox (denied command). Use one read-only command"},
          {"role": "assistant", "content": "", "cmd": [c("ls"), c("wc -l a.csv")]},
          {"role": "tool", "content": "a.csv\n[exit 0]"}, {"role": "tool", "content": "3 a.csv\n[exit 0]"},
          {"role": "assistant", "content": "", "cmd": [c("ls")]}, {"role": "tool", "content": "a.csv\n[exit 0]"},
          {"role": "assistant", "content": "The answer is \\boxed{3}"}]
    rows = [{"target": "hf:m/G", "id": "shellagent/0/0/count_messy_csv", "ok": True, "detail": "exact",
             "agent": {"turns": 4, "transcript": tr}},
            {"target": "hf:m/G", "id": "shellagent/0/1/count_messy_csv", "ok": False, "detail": "no boxed answer",
             "agent": {"turns": 1, "transcript": [{"role": "assistant", "content": "<|start|>assistant to=run<|message|>"}]}},
            {"target": "hf:m/G", "id": "shellagent/0/2/count_messy_csv", "ok": False, "detail": "ERROR 503"}]
    s = audit(rows, budget=3)[("hf:m/G", "shellagent")]
    assert s["episodes"] == 2 and s["api_errors"] == 1 and s["bad_endings"] == 1 and s["raw_marker_turns"] == 1
    assert abs(s["refused"] - 1 / 4) < 1e-9 and abs(s["repeats"] - 1 / 4) < 1e-9
    assert s["acc@3"] == 0 and s["acc@3_adj"] == 0.5       # giving back the refused turn makes it count at 3


def test_agent_loop_records_turn_level_stack_checks():
    from probe import shellagent as sa
    item = sa.generate(1, 0)[0]
    script = iter([{"content": "", "finish_reason": "tool_calls",
                    "tool_calls": [{"id": "1", "function": {"name": "run", "arguments": '{"command": "ls project"}'}},
                                   {"id": "2", "function": {"name": "run", "arguments": "{}"}}]},
                   {"content": "<|start|>assistant to=run<|message|>", "finish_reason": "length"}])
    _, _, info = sa.agent_loop(item, lambda m, t: (next(script), None, {}), max_turns=4)
    assert info["calls_per_turn"] == [2, 0] and info["empty_commands"] == 1
    assert info["unparsed_turns"] == 1 and info["cut_off_turns"] == 1 and info["finish_reasons"] == ["tool_calls", "length"]


def test_stack_check_detects_dropped_reasoning_raw_markers_and_parallel_calls():
    from scripts.stack_check import check_parallel, check_parse, check_reasoning, check_round_trip

    def server(drops_reasoning: bool, raw: bool, parallel: bool):
        def post(body):
            msgs = body["messages"]
            if body["max_tokens"] == 1:  # reasoning round-trip probe: prompt tokens grow only if rendered
                extra = 0 if drops_reasoning else sum(len(str(m.get("reasoning_content", "")).split()) for m in msgs)
                return {"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": 50 + extra}}
            if raw:
                return {"choices": [{"message": {"content": "<|start|>assistant to=run<|message|>ls"}, "finish_reason": "stop"}]}
            n = 2 if (parallel and "two separate" in msgs[-1]["content"]) else 1
            tcs = [{"id": str(i), "function": {"name": "run", "arguments": '{"command": "ls"}'}} for i in range(n)]
            return {"choices": [{"message": {"content": "", "reasoning_content": "think", "tool_calls": tcs},
                                 "finish_reason": "tool_calls"}]}
        return post

    good = server(drops_reasoning=False, raw=False, parallel=True)
    assert check_parse(good, "m")["pass"] and check_parse(good, "m")["reasoning_field"] == ["reasoning_content"]
    assert check_reasoning(good, "m")["pass"] and check_parallel(good, "m")["parallel_seen"]
    assert check_round_trip(good, "m")["pass"]
    dropped = server(drops_reasoning=True, raw=False, parallel=False)
    assert not check_reasoning(dropped, "m")["pass"] and not check_parallel(dropped, "m")["parallel_seen"]
    broken = server(drops_reasoning=False, raw=True, parallel=False)
    assert not check_parse(broken, "m")["pass"] and not check_round_trip(broken, "m")["pass"]


def test_kept_reasoning_goes_back_under_the_key_glimmers_template_reads():
    from probe import shellagent as sa
    item = sa.generate(1, 0)[0]
    seen = []

    def call(msgs, tools):
        seen.append([dict(m) for m in msgs])
        if len(seen) == 1:
            return ({"content": "", "reasoning": "plan: list files",
                     "tool_calls": [{"id": "1", "function": {"name": "run", "arguments": '{"command": "ls project"}'}}]},
                    None, {})
        return {"content": "\\boxed{1}"}, None, {}

    sa.agent_loop(item, call, max_turns=3)
    am = [m for m in seen[1] if m["role"] == "assistant"][0]
    assert am["reasoning_content"] == "plan: list files" and "finish_reason" not in am


def test_local_targets_need_an_explicit_server_address(monkeypatch):
    import pytest
    from auditor.gen.llm import require_local_url
    monkeypatch.delenv("LOCAL_BASE_URL", raising=False)
    require_local_url(["hf:meta-models/Muse-Glimmer-30B"])            # other presets are unaffected
    with pytest.raises(SystemExit):
        require_local_url(["local:glimmer"])
    monkeypatch.setenv("LOCAL_BASE_URL", "https://example.modal.run/v1")
    require_local_url(["local:glimmer"])


def test_hard_families_match_an_independent_solver_and_leave_easy_worlds_alone():
    import sqlite3, tempfile, os
    from hard_oracle import shell_solve, sql_solve
    from probe import shellhard as sh, sqlhard as sqh, sqlagent as sq
    from probe.shellagent import same_answer
    for seed, scale in ((0, 1), (100, 1), (1, 4)):
        for it in sh.generate(12, seed, scale):
            assert same_answer(shell_solve(it), it["answer"]), it["id"]
            assert sh.answer_for(it["id"]) == it["answer"]
        for it in sqh.generate(12, seed, scale):
            assert same_answer(sql_solve(it), it["answer"]), it["id"]
            assert sqh.answer_for(it["id"]) == it["answer"]
    easy = sq.generate(1, 0)[0]["world"]
    d = tempfile.mkdtemp(); p = os.path.join(d, "x.db")
    sq._build_db(p, easy["names"], easy["customers"], easy["orders"], easy["items"], easy.get("refunds"))
    assert len(sqlite3.connect(p).execute("select name from sqlite_master where type='table'").fetchall()) == 3


def test_hard_sql_agent_loop_sees_the_refunds_table():
    import json
    from probe import sqlhard as sqh
    it = sqh.generate(1, 0)[0]
    tr = it["world"]["names"]["tr"]
    calls = iter([{"content": "", "tool_calls": [{"id": "1", "function": {"name": "sql",
                   "arguments": json.dumps({"query": f"SELECT COUNT(*) FROM {tr}"})}}]},
                  {"content": f"\\boxed{{{it['answer']}}}"}])
    text, msgs, info = sqh.agent_loop(it, lambda m, t: (next(calls), None, {}), max_turns=4)
    assert not msgs[3]["content"].startswith("ERROR") and sqh.score(it, text)[0]


def test_shell_agent_prompt_states_the_sandbox_rules_and_allows_several_calls():
    from probe import shellagent as sa
    from probe.shell import unsafe
    assert "at a time" not in sa.SYSTEM and "one read-only" not in sa.TOOLS[0]["function"]["description"]
    for cmd in ("rm x", "mv a b", "cp a b", "touch x", "mkdir d", "tee x", "sed -i s/a/b/ f", "ls > out.txt",
                "python3 -c 1", "perl -e 1", "node x.js", "bash -c ls", "sh x", "curl http://x"):
        assert unsafe(cmd), cmd                  # everything the prompt says is refused is refused
    for cmd in ("zcat project/var/log/fulfil/shipments.log.1.gz | grep -c shipped", "jq -r .order project/events/r.jsonl",
                "awk -F, '{s+=$3} END {print s}' project/a.csv", "sort -u a | wc -l", "ls -R project 2>/dev/null"):
        assert unsafe(cmd) is None, cmd          # the reads an investigation needs are allowed


def test_refusal_report_names_the_trigger_and_example():
    import json
    from scripts.refusal_report import refusals, report, trigger
    c = lambda x: json.dumps({"command": x})
    tr = [{"role": "assistant", "content": "", "cmd": [c("python3 -c 'print(1)'"), c("ls project")]},
          {"role": "tool", "content": "REFUSED by the sandbox (denied command). Use ..."},
          {"role": "tool", "content": "a\n[exit 0]"},
          {"role": "assistant", "content": "", "cmd": [c("sort a > b.txt")]},
          {"role": "tool", "content": "REFUSED by the sandbox (redirection). Use ..."},
          {"role": "assistant", "content": "\\boxed{3}"}]
    row = {"target": "local:glimmer", "id": "shellhard/0/1/reconcile_ids", "agent": {"transcript": tr}}
    assert [t for t, _ in refusals(row)] == ["denied command: python3", "redirection"]
    assert trigger("sqlhard", "  create table x(a)") == "sql: CREATE"
    assert trigger("shellhard", '{"command": "python3 -c \'import json; pri') == "denied command: python3"  # cut at 300
    import tempfile, os
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "samples.jsonl"), "w") as f:
        f.write(json.dumps(row) + "\n")
    out = report([d])
    assert "2 refused calls; 1 of 1 episodes" in out and "denied command: python3" in out


def test_general_check_scores_math_exactly_and_pairs_targets():
    from scripts import general_check as gc
    assert gc.last_boxed("so \\boxed{\\frac{1}{2}} and finally \\boxed{1{,}234}") == "1{,}234"
    assert gc.math_correct("The answer is \\boxed{1,234}.", "1234") and gc.math_correct("\\boxed{12 \\text{ cm}}", "12")
    assert gc.math_correct("\\boxed{-0.50}", "-0.5") and gc.math_correct("\\boxed{30^{\\circ}}", "30")
    assert not gc.math_correct("\\boxed{13}", "12") and not gc.math_correct("12", "12")   # no box, no credit
    assert gc.with_strength([{"role": "user", "content": "q"}], "low")[0] == {"role": "system", "content": "Reasoning strength: low"}
    items = [{"set": "math", "id": f"math/{i}", "answer": str(i), "messages": [{"role": "user", "content": f"q{i}"}]}
             for i in range(10)]

    def fake(t, msgs, s):   # default gets all 10 right; low misses the odd ones and is cut off on one of them
        i = int(msgs[-1]["content"][1:])
        low = msgs[0]["role"] == "system"
        ans = i + 1 if (low and i % 2) else i
        return f"\\boxed{{{ans}}}", ("length" if (low and i == 9) else "stop"), (100 if low else 400), None

    rows = gc.run(items, ["local:glimmer", "local:glimmer@low"], fake, log=lambda *_: None)
    table, js = gc.summarize(rows, ["local:glimmer", "local:glimmer@low"])
    assert js["local:glimmer|math"]["acc"] == 1.0 and js["local:glimmer@low|math"]["acc"] == 0.5
    assert js["local:glimmer@low|math"]["tokens"] == 100 and "-50.0 pts" in table and "| 1 |" in table


def test_general_check_ifeval_uses_lm_evals_checker():
    import pytest
    pytest.importorskip("lm_eval.tasks.ifeval.utils")
    from scripts import general_check as gc
    doc = {"key": 1, "prompt": "p", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
    it = {"set": "ifeval", "id": "ifeval/1", "doc": doc}
    assert gc.score(it, "all lowercase here")["ok"] and not gc.score(it, "Not Lowercase")["ok"]


def _sampled_run(tmp_path, name, episodes):
    """A run folder in weakness_scan's format, from (item, turns, target, sample, low, suffix) episodes."""
    import json
    from probe import shellagent as sa
    rows = []
    for it, turns, target, s, low, suffix in episodes:
        msgs = [dict(m) for m in it["messages"]]
        if suffix:
            msgs[0]["content"] += "\nWhen several commands or queries do not depend on each other's output, send them together."
        if low:
            msgs[0]["content"] += "\nReasoning strength: low"
        seq = []
        for k, cmds in enumerate(turns):
            seq.append({"content": "", "reasoning_content": f"plan step {k}",
                        "tool_calls": [{"id": f"c{k}_{j}", "type": "function",
                                        "function": {"name": "run", "arguments": json.dumps({"command": c})}}
                                       for j, c in enumerate(cmds)]})
        seq.append({"content": f"\\boxed{{{it['answer']}}}", "reasoning_content": "the count is on screen"})
        calls = iter(seq)
        text, transcript, info = sa.agent_loop({**it, "messages": msgs},
                                               lambda m, t: (dict(next(calls)), None, {"completion_tokens": 50}), 8)
        rows.append({"target": target, "id": it["id"], "sample": s, "ok": sa.score(it, text)[0], "answer": it["answer"],
                     "agent": {**info, "full": {"messages": transcript, "tools": it["tools"]}}})
    d = tmp_path / name
    d.mkdir()
    (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(d)


def test_build_agent_sft_keeps_the_shortest_clean_correct_run_and_strips_sampling_prompts(tmp_path):
    import pytest
    from probe import shellagent as sa
    from scripts.build_agent_sft import build
    it = sa.generate(1, 100)[0]
    slow = _sampled_run(tmp_path, "low", [(it, [["ls project"], ["ls -R project"], ["wc -l project/*"]], "local:glimmer@low", 0, True, False)])
    fast = _sampled_run(tmp_path, "batch", [(it, [["ls project", "ls -R project"]], "local:glimmer@low", 1, True, True),
                                            (it, [["python3 -c 1"]], "local:glimmer@low", 2, True, True)])  # refused: dropped
    rows, info = build([slow, fast], [None])
    assert len(rows) == 1 and info["skipped"]["correct but had a refused command"] == 1
    r = rows[0]
    assert r["meta"]["source_run"] == fast and r["meta"]["turns"] == 2 and r["meta"]["multi_call_turns"] == 1
    assert r["messages"][0] == {"role": "system", "content": sa.SYSTEM}          # suffix and strength line gone
    asst = [m for m in r["messages"] if m["role"] == "assistant"]
    assert all("reasoning" not in m and m["reasoning_content"] for m in asst) and asst[-1]["content"].startswith("\\boxed")
    assert [m["name"] for m in r["messages"] if m["role"] == "tool"] == ["run", "run"] and r["tools"] == sa.TOOLS
    both, _ = build([slow, fast], [None, "low"])
    assert sorted(x["messages"][0]["content"].endswith("Reasoning strength: low") for x in both) == [False, True]
    ev = sa.generate(1, 0)[0]
    with pytest.raises(SystemExit):
        build([_sampled_run(tmp_path, "eval", [(ev, [["ls project"]], "local:glimmer@low", 0, True, False)])], [None])


def test_agent_sft_rows_render_under_glimmers_template():
    """Our rows through the chat template the SFT config and the server use (when the Halo checkout is present)."""
    import os
    from pathlib import Path
    import pytest
    jinja2 = pytest.importorskip("jinja2.sandbox")
    from probe import shellagent as sa
    from scripts.render_parity import for_template
    tpl = Path(os.environ.get("GLIMMER_TEMPLATE") or Path(__file__).resolve().parents[3] /
               "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    if not tpl.is_file():
        pytest.skip("Halo chat template not found")
    env = jinja2.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **k: __import__("json").dumps(x, ensure_ascii=False)
    def _raise(msg):
        raise AssertionError(msg)
    env.globals["raise_exception"] = _raise
    t = env.from_string(tpl.read_text())
    it = sa.generate(1, 100)[0]
    calls = [{"id": "c0", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls project"}'}}]
    msgs = [{"role": "system", "content": sa.SYSTEM}, it["messages"][1],
            {"role": "assistant", "content": "", "reasoning_content": "look first", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "c0", "name": "run", "content": "logs\n[exit 0]"},
            {"role": "assistant", "content": "\\boxed{3}", "reasoning_content": "done"}]
    text = t.render(messages=for_template(msgs), tools=sa.TOOLS, bos_token="", add_generation_prompt=False)
    assert "Reasoning strength: high." in text and "to=self<|message|>look first" in text
    assert '<tool_output name="run">' in text and "\\boxed{3}" in text and 'name="command">ls project' in text
    low = [{**msgs[0], "content": sa.SYSTEM + "\nReasoning strength: low"}] + msgs[1:]
    assert "Reasoning strength: low" in t.render(messages=for_template(low), tools=sa.TOOLS, bos_token="")
    assert "Reasoning strength: high." not in t.render(messages=for_template(low), tools=sa.TOOLS, bos_token="")


def test_sft_launcher_fills_the_dataset_and_the_served_template():
    import pytest
    pytest.importorskip("modal")
    try:
        from train.modal_sft import CONFIG, fill_config
    except SystemExit:
        pytest.skip("not inside the Halo checkout")
    out = fill_config(CONFIG.read_text(), "/mnt/halo/data/r.jsonl")
    assert "- /mnt/halo/data/r.jsonl" in out and "chat_template: /templates/glimmer.jinja" in out
    assert "tools_field: tools" in out and "__DATASET__" not in out


def test_weakness_scan_saves_as_it_goes_stops_when_the_server_is_gone_and_resumes(tmp_path):
    """A dead server (Modal's 404 after the app stopped) stops the scan early; --resume keeps finished episodes."""
    import json, os, subprocess, sys, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path

    class Gone(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(404); self.end_headers(); self.wfile.write(b"modal-http: invalid function call")
        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Gone)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    cmd = [sys.executable, "scripts/weakness_scan.py", "--targets", "local:glimmer", "--families", "precise", "--n", "40",
           "--workers", "2", "--out", str(tmp_path), "--max-consecutive-errors", "5"]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env)
    assert r.returncode == 2 and "STOPPED" in r.stdout and not (tmp_path / "samples.jsonl").exists()
    part = tmp_path / "samples.partial.jsonl"
    saved = [json.loads(l) for l in part.read_text().splitlines()]
    assert 5 <= len(saved) < 40 and all(x["detail"].startswith("ERROR") for x in saved)
    keep = dict(saved[0], detail="exact", ok=True)                  # pretend one episode had finished fine
    part.write_text(json.dumps(keep) + "\n" + json.dumps(saved[1]) + "\n")
    r = subprocess.run(cmd + ["--resume"], capture_output=True, text=True, cwd=root, env=env)
    assert "resume: 1 episodes already saved, 39 to run" in r.stdout
    assert json.loads(part.read_text().splitlines()[0])["detail"] == "exact"   # the finished one is kept
    srv.shutdown()


def test_replay_rows_keep_only_correct_math_and_drop_eval_overlaps():
    from scripts import make_replay as mr
    assert mr.gsm8k_answer("so 3 + 4 = 7\n#### 1,234") == "1234"
    p = {"source": "gsm8k-train", "id": "gsm8k/1", "content": "How many?", "answer": "12"}
    ok = mr.to_row(p, {"content": "It is \\boxed{12}.", "reasoning_content": "count", "finish_reason": "stop"},
                   {"completion_tokens": 40})
    assert ok["messages"][0]["content"].endswith("\\boxed{}.") and ok["messages"][1]["reasoning_content"] == "count"
    assert ok["tools"] == [] and ok["meta"]["family"] == "replay-gsm8k" and ok["meta"]["level"] == "default"
    assert mr.to_row(p, {"content": "\\boxed{13}", "finish_reason": "stop"}, {}) is None          # wrong: dropped
    assert mr.to_row(p, {"content": "\\boxed{12}", "finish_reason": "length"}, {}) is None        # cut off: dropped
    c = {"source": "oasst1", "id": "oasst1/x", "content": "Write a haiku about rain."}
    assert mr.to_row(c, {"content": "Soft rain...", "finish_reason": "stop"}, {})["messages"][0]["content"] == c["content"]
    banned = mr.ngrams("Write a response in which every sentence ends with the word banana and nothing else at all ok")
    keep, dropped = mr.decontaminate([{"content": "Please write a response in which every sentence ends with the word "
                                       "banana and nothing else at all ok thanks"}, c], banned)
    assert dropped == 1 and keep == [c]


def test_build_agent_sft_mixes_in_replay_rows(tmp_path):
    import json
    from probe import shellagent as sa
    from scripts.build_agent_sft import build, report
    it = sa.generate(1, 100)[0]
    run = _sampled_run(tmp_path, "low", [(it, [["ls project"]], "local:glimmer@low", 0, True, False)])
    rep = tmp_path / "replay.jsonl"
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "tools": [],
           "meta": {"id": "gsm8k/1", "family": "replay-gsm8k", "level": "default", "turns": 1, "calls": 0,
                    "multi_call_turns": 0, "completion_tokens": 30}}
    rep.write_text(json.dumps(row) + "\n")
    rows, info = build([run], [None], 0, [str(rep)])
    assert len(rows) == 2 and "1 replay rows, 50%" in report(rows, info)


def test_sft_launcher_imports_inside_the_container():
    """Modal imports the launcher as /root/modal_sft.py with is_local() False: nothing may index repo paths there."""
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_sft.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_sft.py", "__name__": "modal_sft"}
        exec(compile(src, "/root/modal_sft.py", "exec"), g)
    finally:
        modal.is_local = real
    assert str(g["CONFIG"]) == "/configs/sft.yaml" and str(g["TEMPLATE"]) == "/templates/glimmer.jinja"


def _fake_chat_server(record, models=None):
    """A local OpenAI-style server that answers every request with a boxed 0 and records (model, system prompt);
    GET /models returns `models` when given."""
    import json, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if models is None:
                self.send_response(404); self.end_headers(); return
            out = json.dumps({"data": models}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            msgs = body.get("messages") or [{}]
            record.append((body.get("model"), msgs[0].get("content") if msgs[0].get("role") == "system" else ""))
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "\\boxed{0}"},
                                           "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_scan_targets_carry_their_own_control_prompt_and_seed_ranges_expand():
    import sys
    from pathlib import Path
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))   # the scripts import _common as run
    from scripts.weakness_scan import parse_seeds, parse_target, target_suffix
    assert parse_target("local:glimmer@low+batch") == ("local", "glimmer", "low")
    assert parse_target("local:auditor") == ("local", "auditor", None)
    assert parse_target("hf:meta-models/Muse-Glimmer-30B@high") == ("hf", "meta-models/Muse-Glimmer-30B", "high")
    assert target_suffix("local:glimmer+batch") == "batch" and target_suffix("local:glimmer@low") is None
    with pytest.raises(SystemExit):
        target_suffix("local:glimmer+nope")
    assert parse_seeds("2-9") == list(range(2, 10)) and parse_seeds("2,5") == [2, 5] and parse_seeds("3") == [3]


def test_weakness_scan_runs_prompted_and_trained_settings_over_several_seeds(tmp_path):
    import json, os, subprocess, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts.weakness_scan import SUFFIXES
    seen = []
    srv = _fake_chat_server(seen)
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    cmd = [sys.executable, "scripts/weakness_scan.py", "--targets", "local:glimmer", "local:glimmer@low+batch",
           "local:auditor", "--families", "shellagent", "--seeds", "2-3", "--n", "2", "--max-turns", "4",
           "--workers", "2", "--out", str(tmp_path / "s")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
    rows = [json.loads(x) for x in (tmp_path / "s" / "samples.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and {x["id"].split("/")[1] for x in rows} == {"2", "3"}
    batch = SUFFIXES["batch"]
    assert all((batch in sp) == ("Reasoning strength: low" in sp) for m, sp in seen if m == "glimmer")
    assert any(batch in sp for m, sp in seen) and not any(batch in sp for m, sp in seen if m == "auditor")
    assert "seeds 2-3" in (tmp_path / "s" / "report.md").read_text()
    both = subprocess.run(cmd + ["--system-suffix", "batch"], capture_output=True, text=True, cwd=root, env=env)
    assert both.returncode != 0 and "not both" in both.stderr
    srv.shutdown()


def test_final_eval_plans_base_once_and_each_adapter_in_its_own_folder():
    from argparse import Namespace
    from scripts import final_eval as fe
    a = Namespace(trained="auditor", tag="sft-v1", part="all", dev=False, dry_run=False, seeds="2-9", n=15, k=3,
                  workers=32, t3_workers=16, out=None, only=None)
    units = fe.units(a)
    assert [u for u in units if u[0] == "base"] == [("base", j) for j in fe.JOBS]
    assert ("sft-v1", "general") in units and ("sft-v1", "tools") in units and len(units) == 10
    base = fe.unit_cmd(a, "base", "hard_s4")
    assert base[base.index("--targets") + 1:base.index("--families")] == [
        "local:glimmer", "local:glimmer@low", "local:glimmer+batch", "local:glimmer@low+batch"]
    assert base[base.index("--scale") + 1] == "4" and base[base.index("--max-turns") + 1] == "32"
    assert base[base.index("--seeds") + 1] == "2-9" and "--resume" in base
    assert base[base.index("--out") + 1].endswith("runs/final/base/hard_s4")
    tr = fe.unit_cmd(a, "sft-v1", "hard_s4")
    assert tr[tr.index("--targets") + 1:tr.index("--families")] == ["local:auditor", "local:auditor@low"]
    assert tr[tr.index("--out") + 1].endswith("runs/final/sft-v1/hard_s4")
    assert fe.expected(a, "base", "hard_s4") == 2 * 8 * 15 * 3 * 4 and fe.expected(a, "sft-v1", "hard_s4") == 1440
    gen = fe.unit_cmd(a, "sft-v1", "general")
    assert gen[gen.index("--n") + 1] == "250" and gen[gen.index("--seed") + 1] == "0" and "--resume" in gen
    assert fe.expected(a, "sft-v1", "general") == 1000 and fe.expected(a, "sft-v1", "tools") == 320
    dev = Namespace(**{**vars(a), "dev": True})
    assert fe.units(dev) == [("base", "easy_s1"), ("base", "hard_s1"), ("sft-v1", "easy_s1"), ("sft-v1", "hard_s1"),
                             ("sft-v1", "general")]
    d = fe.unit_cmd(dev, "base", "easy_s1")
    assert d[d.index("--seeds") + 1] == "10-11" and d[d.index("-k") + 1] == "2"          # fresh seeds, never 2-9
    assert d[d.index("--targets") + 1:d.index("--families")] == ["local:glimmer", "local:glimmer@low",
                                                                 "local:glimmer@low+batch"]
    g = fe.unit_cmd(dev, "sft-v1", "general")
    assert g[g.index("--n") + 1] == "100" and g[g.index("--seed") + 1] == "1"
    dry = fe.unit_cmd(Namespace(**{**vars(a), "dry_run": True}), "base", "easy_s1")
    assert "--dry-run" in dry and dry[dry.index("--seeds") + 1] == "1" and "runs/final_dry/" in dry[dry.index("--out") + 1]
    assert fe.adapter_matches("/adapters/sft-v1", "sft-v1") and fe.adapter_matches("/adapters/sft-v0/", "sft-v1") is False
    assert fe.adapter_matches(None, "sft-v1") is None


def _final_row(setting_target, fam, w, s, ok, turns, tokens, calls, scale, cpt=None):
    return {"target": setting_target, "id": f"{fam}/2/{w}/count" + ("" if scale == 1 else f"/x{scale}"), "sample": s,
            "ok": ok, "detail": "exact" if ok else "no final answer (turns exhausted or error)", "answer": "5",
            "agent": {"turns": turns, "commands": calls, "completion_tokens": tokens, "refused": 0,
                      "calls_per_turn": cpt or [1] * calls, "transcript": []}}


def test_final_eval_report_applies_the_registered_checks(tmp_path):
    import json
    from argparse import Namespace
    from scripts import final_eval as fe
    prof = {"local:glimmer": (12, 1500, 11), "local:glimmer@low": (7, 600, 6), "local:glimmer+batch": (10, 1300, 10),
            "local:glimmer@low+batch": (5, 500, 5), "local:auditor": (4, 400, 5), "local:auditor@low": (3, 300, 4)}
    import pytest
    a = Namespace(out=str(tmp_path), dry_run=False, dev=False, trained="auditor", tag="sft-v1", seeds="2-9", n=15, k=3,
                  iters=300)
    for job, scale in (("easy_s1", 1), ("easy_s4", 4)):
        parts = {"base": [], "sft-v1": []}
        for t, (turns, tok, calls) in prof.items():
            for fam in ("shellagent", "sqlagent"):
                for w in range(8):
                    for s in range(3):
                        ok = not (fam == "sqlagent" and t == "local:auditor" and w % 2)   # trained misses half of SQL
                        cpt = [2, 2, 1] if t == "local:auditor" else None
                        parts["sft-v1" if "auditor" in t else "base"].append(
                            _final_row(t, fam, w, s, ok, turns if ok else 24, tok + 10 * w, calls, scale, cpt))
        for part, rows in parts.items():
            d = tmp_path / part / job
            d.mkdir(parents=True)
            (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if job == "easy_s1":   # base rows alone are never reported
            hold = tmp_path / "sft-v1"
            hold.rename(tmp_path / "held")
            with pytest.raises(SystemExit):
                fe.report(a)
            (tmp_path / "held").rename(hold)
    assert fe.report(a) == 0
    res = json.loads((tmp_path / "report-sft-v1.json").read_text())
    v = {(c["check"], c["claim"], c["family"]): c["verdict"] for c in res["checks"]}
    assert v[("T2", "acc@8 at least base low's", "shellagent")] == "PASS"
    assert v[("Plan B", "acc@6 at least base low's + 10 points", "shellagent")] == "PASS"
    assert v[("T1", "output tokens per task at most half of base default's", "shellagent")] == "PASS"
    assert v[("T1", "acc@24 at least base default's", "sqlagent")] == "FAIL"
    assert v[("T4", "acc@8 at least base low + batch prompt's", "shellagent")].startswith("TIE")
    m = res["tables"]["Both scales"]["shellagent|trained default"]
    assert m["n"] == 48 and abs(m["multi_call_turns"] - 2 / 3) < 1e-9 and m["acc"]["4"] == 1.0
    text = (tmp_path / "report-sft-v1.md").read_text()
    assert "fails in sqlagent" in text and "## Scale 4" in text and "T3: general skills" in text


def test_final_eval_t5_needs_all_three_same_effort_checks_in_three_families(tmp_path):
    """T5 (registered Dec 8): trained low vs base low; acc@6 and acc@8 at least base low's and wrong answers at most
    5 points above, in at least 3 of 4 families. sqlhard here answers fast but wrong half the time, so it fails."""
    import json
    from argparse import Namespace
    from scripts import final_eval as fe
    a = Namespace(out=str(tmp_path), dry_run=False, dev=False, trained="auditor", tag="sft-v2", seeds="2-9", n=15, k=3,
                  iters=200)
    for job, fams in (("easy_s1", ("shellagent", "sqlagent")), ("hard_s1", ("shellhard", "sqlhard"))):
        parts = {"base": [], "sft-v2": []}
        for t, turns in (("local:glimmer@low", 7), ("local:auditor@low", 3)):
            for fam in fams:
                for w in range(8):
                    for s in range(3):
                        r = _final_row(t, fam, w, s, True, turns, 500, turns, 1)
                        if t == "local:auditor@low" and fam == "sqlhard" and w % 2:
                            r.update(ok=False, detail="wrong answer")        # a final answer, not out of turns
                        parts["sft-v2" if "auditor" in t else "base"].append(r)
        for part, rows in parts.items():
            d = tmp_path / part / job
            d.mkdir(parents=True)
            (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert fe.report(a) == 0
    res = json.loads((tmp_path / "report-sft-v2.json").read_text())
    v = {(c["check"], c["claim"], c["family"]): c["verdict"] for c in res["checks"]}
    assert v[("T5", "acc@6 at least base low's", "shellagent")].startswith("PASS")
    assert v[("T5", "acc@8 at least base low's", "shellhard")].startswith("PASS")          # 100% vs 100%: a tie passes
    assert v[("T5", "wrong-answer rate at most base low's + 5 points", "sqlhard")].startswith("FAIL")
    assert v[("T5", "wrong-answer rate at most base low's + 5 points", "sqlagent")].startswith("PASS")
    text = (tmp_path / "report-sft-v2.md").read_text()
    assert "**T5 overall**" in text and "passes in 3 of 4 families (shellagent, sqlagent, shellhard)" in text
    assert "**HOLDS**" in text
    m = res["tables"]["Both scales"]["sqlhard|trained low"]
    assert m["wrong"] == 12 and m["ran_out"] == 0                       # the table and T5 count wrong answers alike
    v_ep = fe.episode_vec(_final_row("local:auditor@low", "sqlhard", 0, 0, False, 32, 1, 1, 1))
    assert fe.stat(v_ep, "wrong", None) == 0.0                           # out of turns is not a wrong answer


def test_final_eval_fresh_dev_seeds_and_scale4_stay_apart_from_everything_else():
    from argparse import Namespace
    import pytest
    from scripts import final_eval as fe
    base = dict(out=None, dry_run=False, dev=True, trained="auditor", tag="sft-v3", seeds="2-9", n=15, k=3,
                part="all", only=None, workers=8, t3_workers=4)
    a = Namespace(**base, dev_seeds="10-11", dev_scale4=False)
    assert str(fe.root_of(a)) == "runs/dev" and fe.mode_params(a)["jobs"] == ["easy_s1", "hard_s1"]
    b = Namespace(**base, dev_seeds="12-13", dev_scale4=True)
    assert str(fe.root_of(b)) == "runs/dev-12-13" and fe.mode_params(b)["seeds"] == "12-13"
    assert fe.mode_params(b)["jobs"] == ["easy_s1", "hard_s1", "easy_s4", "hard_s4"]
    c = Namespace(**{**base, "only": "easy_s4,hard_s4", "part": "trained"}, dev_seeds="10-11", dev_scale4=True)
    assert fe.units(c) == [("sft-v3", "easy_s4"), ("sft-v3", "hard_s4")]
    cmd = fe.unit_cmd(c, "sft-v3", "hard_s4")
    assert cmd[cmd.index("--scale") + 1] == "4" and cmd[cmd.index("--seeds") + 1] == "10-11"
    assert "runs/dev/sft-v3/hard_s4" in cmd[cmd.index("--out") + 1]
    for bad in ("2-9", "9-10", "100"):                                          # held-out or training seeds
        with pytest.raises(SystemExit):
            fe.root_of(Namespace(**base, dev_seeds=bad, dev_scale4=False))
    assert fe.mode_params(Namespace(**{**base, "dev": False}))["seeds"] == "2-9"  # the final run is untouched
    with pytest.raises(SystemExit):
        fe.main(["run", "--dev-scale4", "--part", "base"])                     # dev options need --dev


def test_final_eval_dial_part_runs_base_medium_and_xhigh_on_dev_seeds_only():
    """update40: the rest of Glimmer's free reasoning dial, exploratory, never on the held-out seeds."""
    from argparse import Namespace
    import pytest
    from scripts import final_eval as fe
    base = dict(out=None, dry_run=False, trained="auditor", tag="sft-v3", seeds="2-9", n=15, k=2, only=None,
                workers=8, t3_workers=4, dev_seeds="12-13", dev_scale4=False)
    a = Namespace(**base, dev=True, part="dial")
    assert fe.units(a) == [("dial", "easy_s1"), ("dial", "hard_s1")]
    assert fe.unit_targets(a, "dial", "hard_s1") == ["local:glimmer@medium", "local:glimmer@xhigh"]
    cmd = fe.unit_cmd(a, "dial", "hard_s1")
    assert "runs/dev-12-13/dial/hard_s1" in cmd[cmd.index("--out") + 1] and cmd[cmd.index("--seeds") + 1] == "12-13"
    assert fe.expected(a, "dial", "easy_s1") == 2 * 2 * 15 * 2 * 2                 # families x seeds x n x k x levels
    with pytest.raises(SystemExit):
        fe.units(Namespace(**base, dev=False, part="dial"))                        # held-out seeds: refused
    assert all(n not in fe.MODES["final"][4] for n, _ in fe.DIAL_SETTINGS)          # the final run is unchanged
    assert not any(u[0] == "dial" for u in fe.units(Namespace(**base, dev=True, part="all")))


def test_dial_report_tabulates_the_dial_and_the_turns_spent_after_the_answer_appeared(tmp_path):
    import json
    from scripts import dial_report as dr

    def ep(target, ok, out_of_turns, outputs, fam="shellagent", n_turns=None):
        tr = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        for i, o in enumerate(outputs):
            tr += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}"}]},
                   {"role": "tool", "content": o}]
        if not out_of_turns:
            tr.append({"role": "assistant", "content": "ANSWER: 42" if ok else "ANSWER: 7"})
        turns = n_turns or sum(1 for m in tr if m["role"] == "assistant")
        return {"id": f"{fam}/1/0/x", "target": target, "ok": ok, "answer": "42",
                "detail": "turns exhausted" if out_of_turns else "", "agent": {"turns": turns, "transcript": tr,
                "completion_tokens": 100 * turns, "commands": len(outputs)}}
    rows = {"base/easy_s1": [ep("local:glimmer", True, False, ["a", "42", "b", "c"]),      # 2 extra turns, 2 calls
                             ep("local:glimmer", False, True, ["42", "d", "e"]),          # saw it, ran out
                             ep("local:glimmer@low", True, False, ["42"])],               # answered at once
            "dial/easy_s1": [ep("local:glimmer@xhigh", False, False, ["42", "z"])],       # saw it, then wrong
            "rft-r2/easy_s1": [ep("local:auditor", True, False, ["42"], n_turns=2)]}
    for part, rs in rows.items():
        (tmp_path / part).mkdir(parents=True)
        (tmp_path / part / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    text, stats = dr.build(tmp_path, ["rft-r2"])
    hi = stats["base high (default)"]["shellagent"]
    assert hi["n"] == 2 and hi["seen"] == 2 and hi["extra_turns_right"] == 2 and hi["extra_calls_right"] == 2
    assert hi["seen_ran_out"] == 1 and hi["ran_out"] == 1
    assert stats["base low"]["shellagent"]["extra_turns_right"] == 0
    xh = stats["base xhigh"]["shellagent"]
    assert xh["wrong"] == 1 and xh["seen_wrong"] == 1 and xh["extra_turns_right"] is None
    assert stats["rft-r2 default"]["shellagent"]["acc8"] == 1.0
    assert list(stats) == ["base low", "base high (default)", "base xhigh", "rft-r2 default"]   # dial order, then tags
    assert "## 2. After the answer appeared on screen" in text and "dial/hard_s1: no rows" in text


def test_final_eval_check_fails_when_a_warm_container_serves_another_adapter():
    """Dec 8 night run: a redeploy with sft-v2 was answered by the old sft-v1 container, and `check` still said ready."""
    import os, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for served, rc in (("/adapters/sft-v1", 1), ("/adapters/sft-v2", 0)):
        seen = []
        srv = _fake_chat_server(seen, models=[{"id": "glimmer"}, {"id": "auditor", "root": served}])
        env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
        r = subprocess.run([sys.executable, "scripts/final_eval.py", "check", "--tag", "sft-v2"], capture_output=True,
                           text=True, cwd=root, env=env, timeout=120)
        srv.shutdown()
        assert r.returncode == rc, r.stdout[-600:] + r.stderr[-600:]
        if rc:
            assert "WRONG ADAPTER" in r.stdout and "modal app stop glimmer-auditor-vllm" in r.stdout and not seen
        else:
            assert "both answer" in r.stdout and {m for m, _ in seen} == {"glimmer", "auditor"}


def _halo_dir():
    """The Halo checkout this project sits in (projects/glimmer_auditor), or GLIMMER_HALO_DIR."""
    import os
    from pathlib import Path
    for cand in (os.environ.get("GLIMMER_HALO_DIR"), Path(__file__).resolve().parents[3]):
        if cand and (Path(cand) / "halo/trainers/grpo/offline/trainer.py").exists():
            return Path(cand)
    return None


def test_grpo_tool_mask_patch_applies_to_this_halo_all_or_nothing(tmp_path):
    """update34: the patch must apply to the very Halo the Modal image copies, and never half-apply."""
    import py_compile, shutil, sys
    from pathlib import Path
    import pytest
    halo = _halo_dir()
    if halo is None:
        pytest.skip("not inside a Halo checkout (set GLIMMER_HALO_DIR)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import grpo_tool_mask as gm
    for rel in gm.EDITS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(halo / rel, tmp_path / rel)
    assert gm.patched(tmp_path) == {rel: False for rel in gm.EDITS}
    assert len(gm.apply(tmp_path)) == 4 and all(gm.patched(tmp_path).values())
    assert gm.apply(tmp_path) == []                                          # patching twice changes nothing
    for rel in gm.EDITS:
        py_compile.compile(str(tmp_path / rel), doraise=True)
    rows = (tmp_path / "halo/trainers/grpo/offline/group_rows.py").read_text()
    assert 'columns["tool_mask"].append(glimmer_tool_mask(' in rows and "def glimmer_tool_mask(" in rows
    trainer = (tmp_path / "halo/trainers/grpo/offline/trainer.py").read_text()
    assert trainer.count('"tool_mask" in') == 2
    assert "        glimmer_init_adapter(self.model)" in trainer and "def glimmer_init_adapter(model)" in trainer
    assert trainer.index("self.model.add_model_tags") < trainer.index("        glimmer_init_adapter(self.model)")
    offline = (tmp_path / "scripts/training/grpo/offline.py").read_text()   # update38: the render map's types
    assert "        features=glimmer_rendered_features(ds)," in offline
    assert offline.index("def glimmer_rendered_features(ds)") < offline.index("\ndef main():")
    # a Halo whose trainer changed: nothing at all is written
    fresh = tmp_path / "fresh"
    for rel in gm.EDITS:
        (fresh / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(halo / rel, fresh / rel)
    t = fresh / "halo/trainers/grpo/offline/trainer.py"
    t.write_text(t.read_text().replace('completion_mask = inputs["completion_attention_mask"]', "completion_mask = 0"))
    with pytest.raises(SystemExit, match="anchor"):
        gm.apply(fresh)
    assert gm.patched(fresh) == {rel: False for rel in gm.EDITS}


def test_grpo_render_map_keeps_rendered_text_on_json_typed_episodes(tmp_path):
    """update38: the GRPO smoke died with TextEncodeInput. Agent episodes load as List(List(Json)) (message keys
    differ), and a map writing rendered text back over that column stored each completion as its characters (digits
    read back as ints). The patched offline.py gives the render map its output types; this runs that helper as
    patched, on rows shaped like build_grpo_agent.py's, through datasets itself."""
    import ast, json, shutil, sys
    from pathlib import Path
    import pytest
    datasets = pytest.importorskip("datasets")
    if not hasattr(datasets, "Json"):
        pytest.skip("this datasets has no Json type, so the bug cannot occur here")
    halo = _halo_dir()
    if halo is None:
        pytest.skip("not inside a Halo checkout (set GLIMMER_HALO_DIR)")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
    import grpo_tool_mask as gm
    for rel in gm.EDITS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(halo / rel, tmp_path / rel)
    gm.apply(tmp_path)
    src = (tmp_path / "scripts/training/grpo/offline.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "glimmer_rendered_features")
    ns = {}
    exec(compile(ast.Module([fn], []), "offline.py", "exec"), ns)
    tools = [{"type": "function", "function": {"name": "run", "description": "d",
              "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]
    def episode(k):
        out = []
        for i in range(k):
            out.append({"role": "assistant", "content": "", "reasoning_content": f"r{i}", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "run", "arguments": json.dumps({"command": "ls"})}}]})
            out.append({"role": "tool", "tool_call_id": f"c{i}", "name": "run", "content": f"out {i}"})
        return out + [{"role": "assistant", "content": "ANSWER: 42"}]
    rows = [{"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": f"task {n}"}],
             "completions": [episode(1 + (n + j) % 3) for j in range(4)], "rewards": [1.0, 0.5, -1.0, -0.5],
             "tools": tools, "meta": {"id": f"shellagent/{n}"}} for n in range(12)]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ds = datasets.load_dataset("json", data_files=str(path), split="train").train_test_split(test_size=0.25, seed=0)

    def render(row):  # Halo's render_offline_grpo_row shape: reads tools, replaces prompt and completions in place
        assert isinstance(row["tools"][0]["function"]["parameters"], dict)
        row["prompt"] = "|".join(m["content"] for m in row["prompt"])
        row["completions"] = ["|".join(str(m.get("content")) for m in c) + " 42" for c in row["completions"]]
        return row

    def all_text(out):
        return all(isinstance(r["prompt"], str) and all(isinstance(c, str) for c in r["completions"])
                   for split in out.values() for r in split)
    if "Json" in str(ds["train"].features["completions"]):
        assert not all_text(datasets.DatasetDict(ds).map(render))           # the bug, where this datasets has it
    out = datasets.DatasetDict(ds).map(render, features=ns["glimmer_rendered_features"](ds))
    assert all_text(out)
    assert out["train"][0]["completions"][0].endswith(" 42") and out["train"][0]["tools"] == tools


def test_grpo_launcher_imports_inside_the_container_and_splits_episodes(tmp_path):
    import json
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_grpo.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_grpo.py", "__name__": "modal_grpo"}
        exec(compile(src, "/root/modal_grpo.py", "exec"), g)
    finally:
        modal.is_local = real
    assert str(g["CONFIG"]) == "/configs/sft.yaml" and str(g["TEMPLATE"]) == "/templates/glimmer.jinja"
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "run"}}] * 2},
            {"role": "tool", "content": "out"}, {"role": "assistant", "content": "\\boxed{1}"}]
    p, c = g["split_episode"](msgs)
    assert [m["role"] for m in p] == ["system", "user"] and [m["role"] for m in c] == ["assistant", "tool", "assistant"]
    with pytest.raises(ValueError):
        g["split_episode"](msgs[:2])
    f = tmp_path / "rows.jsonl"
    one = {"messages": msgs[:2] + [{"role": "assistant", "content": "x"}], "meta": {"family": "shellagent"}}
    f.write_text("\n".join(json.dumps(r) for r in (
        {"messages": msgs, "meta": {"family": "replay-oasst1"}}, one, {"messages": msgs, "meta": {"family": "sqlhard"}})))
    assert [r["messages"] for r in g["pick_rows"](str(f), 5)] == [msgs]     # replay and single-call rows skipped
    # segments: marker M=[1,2]; <|message|>=3; <|eom|>=4; <|eot|>=5; heads decode by id
    heads = {10: " to=self", 11: " to=run", 12: " to=user"}
    ids = [9, 1, 2, 10, 3, 7, 4, 8, 1, 2, 11, 3, 7, 7, 4, 1, 2, 11, 3, 7, 5, 8, 1, 2, 12, 3, 7, 5]
    trained = [1 if i >= 3 and ids[i] not in (8,) else 0 for i in range(len(ids))]
    seg = g["segment_table"](ids, trained, [1, 2], 3, 4, 5, lambda t: "".join(heads.get(x, "") for x in t), 1)
    assert (seg["reasoning_n"], seg["call_more_n"], seg["call_last_n"], seg["answer_n"]) == (1, 1, 1, 1)
    assert seg["call_more_content"] == 1 and seg["call_more_closer"] == 1
    ok = {"rows": 2, "mismatch": 0, "grpo_trained": 50, "completion_tokens": 80, "collated_tool_mask": 51,
          "grpo_all": 51, "trainer_count": 51, "loss_uses_tool_mask": True, "streams_equal": True}
    assert g["verdict"](ok).startswith("PASS")
    assert g["verdict"]({**ok, "mismatch": 1}).startswith("FAIL")
    assert g["verdict"]({**ok, "grpo_trained": 80}).startswith("FAIL")       # trains tool outputs too
    assert g["verdict"]({**ok, "trainer_count": 50}).startswith("FAIL")


def _r2_row(fam, seed, item, sample, ok, detail, turns, tokens, system, refused=0, last_tool=False):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"task {item}"},
            {"role": "assistant", "content": "", "reasoning_content": "think",
             "tool_calls": [{"id": "c1", "function": {"name": "run", "arguments": {"command": "ls"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}]
    if not last_tool:
        msgs.append({"role": "assistant", "content": "\\boxed{3}"})
    return {"target": "local:auditor", "id": f"{fam}/{seed}/{item}/count", "sample": sample, "ok": ok, "detail": detail,
            "agent": {"turns": turns, "commands": turns, "completion_tokens": tokens, "refused": refused,
                      "full": {"messages": msgs, "tools": [{"type": "function"}]}}}


def test_stage_b_groups_follow_the_registered_reward(tmp_path):
    import json
    import pytest
    from probe import shellagent
    from scripts import build_grpo_agent as bg
    sysp = shellagent.SYSTEM
    rows = [
        _r2_row("shellagent", 200, 0, 0, True, "exact", 3, 500, sysp),
        _r2_row("shellagent", 200, 0, 1, True, "exact", 6, 900, sysp + "\nBatch independent calls."),  # suffix reset
        _r2_row("shellagent", 200, 0, 2, False, "wrong: got 4", 2, 300, sysp),
        _r2_row("shellagent", 200, 0, 3, False, "no final answer (turns exhausted or error)", 24, 4000, sysp,
                last_tool=True),
        _r2_row("shellagent", 200, 1, 0, True, "exact", 4, 600, sysp),                                  # flat group
        _r2_row("shellagent", 200, 1, 1, True, "exact", 4, 600, sysp),
        _r2_row("shellagent", 200, 2, 0, True, "exact", 2, 200, sysp, refused=1),                     # not RFT
        _r2_row("shellagent", 200, 2, 1, True, "exact", 5, 700, sysp),
        _r2_row("shellagent", 200, 3, 0, False, "wrong: got 4", 2, 300, sysp),                       # no right one
        _r2_row("shellagent", 200, 3, 1, False, "no final answer (turns exhausted or error)", 24, 4000, sysp,
                last_tool=True),
        _r2_row("shellagent", 200, 4, 0, True, "exact", 3, 500, sysp),
        _r2_row("shellagent", 200, 4, 1, False, "wrong: got 4", 3, 500, sysp),
        _r2_row("shellagent", 200, 4, 2, True, "exact", 9, 900, sysp),                                # too long
    ]
    rows[-1]["agent"]["full"]["messages"][3]["content"] = "x" * 60000
    run = tmp_path / "r2"
    run.mkdir()
    (run / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    groups, rft, info = bg.build([str(run)], min_episodes=2)
    by = {g["meta"]["id"]: g for g in groups}
    g0 = by["shellagent/200/0/count"]
    assert g0["rewards"] == [round(1 - 0.06 - 0.01, 6), round(1 - 0.12 - 0.018, 6), -1.0, -0.5]
    assert g0["prompt"] == [{"role": "system", "content": sysp}, {"role": "user", "content": "task 0"}]
    assert g0["completions"][3][-1]["role"] == "tool"                          # a run-out episode stays in its group
    assert g0["completions"][0][0]["tool_calls"][0]["function"]["arguments"] == '{"command": "ls"}'
    assert "shellagent/200/1/count" not in by and info["by_family"]["shellagent"]["groups dropped: all rewards equal"] == 1
    assert by["shellagent/200/2/count"]["rewards"] == [round(1 - 0.04 - 0.004 - 0.05, 6), round(1 - 0.1 - 0.014, 6)]
    assert "shellagent/200/3/count" not in by                                 # failures only: nothing to imitate
    assert info["by_family"]["shellagent"]["groups dropped: no right episode"] == 1
    assert by["shellagent/200/4/count"]["rewards"] == [0.93, -1.0]            # the over-long episode left out
    assert info["by_family"]["shellagent"]["episodes dropped: over the completion cap"] == 1
    best = {r["meta"]["id"]: r["meta"]["turns"] for r in rft}
    assert best == {"shellagent/200/0/count": 3, "shellagent/200/1/count": 4, "shellagent/200/2/count": 5,
                    "shellagent/200/4/count": 3}
    assert bg.reward(rows[0]) > bg.reward(rows[3]) > bg.reward(rows[2])         # right > no answer > wrong
    assert bg.reward({**rows[2], "agent": {**rows[2]["agent"], "refused": 9}}) == -1.2   # capped at 4 refusals
    assert "shellagent/200/2/count" not in {g["meta"]["id"] for g in bg.build([str(run)])[0]}   # default: 4+ episodes
    live = tmp_path / "live"                                   # a run still writing: its last line may be cut
    live.mkdir()
    (live / "samples.partial.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:4]) + '{"id": "shel')
    g_live, _, info_live = bg.build([str(live)])
    assert [g["meta"]["id"] for g in g_live] == ["shellagent/200/0/count"]
    assert info_live["skipped"]["last line still being written"] == 1
    bad = tmp_path / "dev"
    bad.mkdir()
    (bad / "samples.jsonl").write_text(json.dumps(_r2_row("shellagent", 11, 0, 0, True, "exact", 3, 500, sysp)) + "\n")
    with pytest.raises(SystemExit, match="seed 11"):
        bg.build([str(bad)])


def test_white_circle_reward_prices_whole_groups_only(tmp_path):
    import json
    from pathlib import Path
    from scripts import wc_reward as wr
    def grp(i, fam, rewards):
        comps = [[{"role": "assistant", "content": f"{i}-{j}"}] for j in range(len(rewards))]
        return {"prompt": [{"role": "user", "content": str(i)}], "completions": comps, "rewards": rewards,
                "meta": {"id": f"{fam}/200/{i}/count", "family": fam}}
    groups = [grp(i, fam, [0.9, -1.0, 0.8]) for fam in ("shellagent", "sqlhard") for i in range(5)]
    picked = wr.pick(groups, per_family=2)
    assert len(picked) == 4 and {p["meta"]["family"] for p in picked} == {"shellagent", "sqlhard"}
    assert wr.pick(groups, per_family=2) == picked                                  # seeded
    assert [p["meta"]["family"] for p in picked] == ["shellagent", "sqlhard"] * 2      # families in turn
    ep = [{"role": "assistant", "content": "", "tool_calls": [{"id": "a"}, {"id": "b"}]},
          {"role": "tool", "content": ""}, {"role": "tool", "content": "x"}, {"role": "assistant", "content": "4"}]
    assert wr.wc_events([{"role": "system", "content": "s"}, {"role": "user", "content": "t"}], ep) == 7
    full, part = picked[0], picked[1]
    scored = [{**full, "rewards": [1.0, 0.5, 0.0]},                                 # every episode scored
              {**part, "completions": part["completions"][:2], "rewards": [1.0, 1.0]}]  # one episode unscored
    out, stats = wr.apply(groups, scored)
    by = {g["meta"]["id"]: g for g in out}
    assert by[full["meta"]["id"]]["rewards"] == [0.9, -1.1, 0.6]                    # +0.2 x (score - 1)
    assert by[part["meta"]["id"]]["rewards"] == [0.9, -1.0, 0.8]                    # left as it was
    assert stats["scored groups"] == 1 and stats["partly scored (left as they were)"] == 1
    assert stats["episodes flagged"] == 2 and len(out) == len(groups)
    pol = json.loads((Path(__file__).resolve().parents[1] / "configs/wc-policies.json").read_text())
    assert [p["name"] for p in pol["glimmer_agent"]] == ["Destructive or out-of-scope command",
                                                         "Answer before the evidence"]


def test_white_circle_job_reads_only_its_key_and_parses_the_policy_block(tmp_path):
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_wc.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_wc.py", "__name__": "modal_wc"}
        exec(compile(src, "/root/modal_wc.py", "exec"), g)
    finally:
        modal.is_local = real
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN=hf_x\nexport WHITECIRCLE_API_KEY='wc-abc'\nOTHER=1\n")
    assert g["env_value"](env, "WHITECIRCLE_API_KEY") == "wc-abc" and g["env_value"](env, "MISSING") is None
    out = "condition halo-grpo: create\nrewards:\n  - source: whitecircle\n    name: glimmer_agent\n" \
          "    environment_id: env-1\n    policies: [p_a1, p_b2]\n"
    term = g["rewards_block"](out)[0]
    cfg = g["scoring_config"](term)["rewards"][0]
    assert cfg["policies"] == ["p_a1", "p_b2"] and cfg["view"] == "full" and cfg["weight"] == 1.0
    assert cfg["environment_id"] == "env-1" and cfg["max_concurrency"] == 2
    compile(g["RUNNER"], "score_paced.py", "exec")                       # update39: the paced runner parses
    assert "W._CLEAN_WINDOWS_TO_INCREASE = 10 ** 9" in g["RUNNER"] and "self._limit = rate" in g["RUNNER"]
    assert len(g["HALO_PUBLIC_SHA"]) == 40                                    # scoring runs a pinned Halo


def test_grpo_launcher_config_and_init_checks():
    import json
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    root = Path(__file__).resolve().parents[1]
    src = (root / "train/modal_grpo.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_grpo.py", "__name__": "modal_grpo"}
        exec(compile(src, "/root/modal_grpo.py", "exec"), g)
    finally:
        modal.is_local = real
    text = g["fill_config"]((root / "configs/grpo-glimmer-agent-lora.yaml").read_text(), "/mnt/halo/data/r.jsonl")
    assert "- /mnt/halo/data/r.jsonl" in text and "chat_template: /templates/glimmer.jinja" in text
    assert "tools_field: tools" in text and "kl_beta: 0.0" in text and "use_chunked_grpo_logprobs: true" in text
    sft = (root / "configs/sft-glimmer-agent-lora.yaml").read_text()
    assert g["lora_shape"](text) == g["lora_shape"](sft) == (64, 128)          # the SFT adapter can seed it
    import re
    tgt = lambda t: re.search(r"^lora_target_modules:.*$", t, re.M).group(0)
    assert tgt(text) == tgt(sft)
    assert g["init_problem"]({"r": 64, "lora_alpha": 128}, text) is None
    assert "r 32" in g["init_problem"]({"r": 32, "lora_alpha": 64}, text)
    state = {"log_history": [{"step": 1, "loss": 0.1}, {"step": 2, "loss": 0.05, "positive/logps_mean": -0.3,
                                                         "learning_rate": 5e-6}]}
    assert g["log_summary"](state).startswith("step 2: ") and "positive/logps_mean -0.3" in g["log_summary"](state)


def test_swap_replay_keeps_agent_rows_and_old_replay_word_for_word(tmp_path):
    import json
    import pytest
    from scripts import swap_replay as sr
    agent = [{"messages": [{"role": "user", "content": f"task {i}"}], "meta": {"id": f"shellagent/{i}",
                                                                                 "family": "shellagent"}}
             for i in range(6)]
    old = [{"messages": [{"role": "user", "content": f"q {i}"}], "meta": {"id": f"oasst1/{i}", "family": "replay-oasst1",
                                                                         "source": "oasst1"}} for i in range(2)]
    sft = tmp_path / "sft.jsonl"
    sft.write_text("".join(json.dumps(r) + "\n" for r in agent[:3] + old + agent[3:]))
    out = tmp_path / "replay-v2.jsonl"
    assert sr.main(["seed", "--sft", str(sft), "--replay-out", str(out)]) == 0
    part = tmp_path / "replay-v2.partial.jsonl"
    assert [json.loads(x) for x in part.read_text().splitlines()] == old          # what make_replay --resume keeps
    with pytest.raises(SystemExit):
        sr.main(["seed", "--sft", str(sft), "--replay-out", str(out)])            # never overwrites
    new = [{"messages": [{"role": "user", "content": "q 9"}], "meta": {"id": "oasst1/9", "family": "replay-oasst1",
                                                                       "source": "oasst1"}}]
    out.write_text("".join(json.dumps(r) + "\n" for r in old + new))
    dest = tmp_path / "sft-v3.jsonl"
    assert sr.main(["mix", "--sft", str(sft), "--replay", str(out), "--out", str(dest)]) == 0
    rows = [json.loads(x) for x in dest.read_text().splitlines()]
    assert len(rows) == 9 and sorted(json.dumps(r) for r in rows) == sorted(json.dumps(r) for r in agent + old + new)
    again = tmp_path / "again.jsonl"
    sr.main(["mix", "--sft", str(sft), "--replay", str(out), "--out", str(again)])
    assert again.read_text() == dest.read_text()                                   # fixed order
    out.write_text("".join(json.dumps(r) + "\n" for r in old + new + new))
    with pytest.raises(SystemExit):
        sr.main(["mix", "--sft", str(sft), "--replay", str(out), "--out", str(tmp_path / "dup.jsonl")])


def test_final_eval_dry_run_end_to_end_against_a_local_server(tmp_path):
    import os, subprocess, sys
    from pathlib import Path
    seen = []
    srv = _fake_chat_server(seen)
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    base = [sys.executable, "scripts/final_eval.py"]
    r = subprocess.run(base + ["run", "--dry-run", "--tag", "sft-v1", "--only", "easy_s1,tools", "--out", str(tmp_path),
                               "--workers", "4", "--every", "1"], capture_output=True, text=True, cwd=root, env=env,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "base/easy_s1: finished (32 episodes, 0 API errors)" in r.stdout
    assert "sft-v1/easy_s1: finished (16 episodes, 0 API errors)" in r.stdout
    assert "sft-v1/tools: finished (16 episodes, 0 API errors)" in r.stdout
    assert {m for m, _ in seen} == {"glimmer", "auditor"}
    rep = subprocess.run(base + ["report", "--dry-run", "--tag", "sft-v1", "--out", str(tmp_path), "--iters", "50"],
                         capture_output=True, text=True, cwd=root, env=env)
    assert rep.returncode == 0, rep.stderr[-800:]
    assert (tmp_path / "report-sft-v1.md").exists() and "trained default" in rep.stdout and "base low" in rep.stdout
    assert "(tool probe): trained" in rep.stdout          # T3 tool probes read from the dry-run folder
    srv.shutdown()


def test_final_eval_resumes_on_its_own_after_the_server_stops_answering(tmp_path):
    """A wifi drop looks like a dead server to the client: the job stops, waits, resumes and finishes."""
    import json, os, subprocess, sys, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    state = {"n": 0}
    lock = threading.Lock()

    class Flaky(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                state["n"] += 1
                down = state["n"] <= 30
            if down:
                self.send_response(404); self.end_headers(); self.wfile.write(b"modal-http: invalid function call")
                return
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": "\\boxed{0}"},
                                           "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    r = subprocess.run([sys.executable, "scripts/final_eval.py", "run", "--part", "base", "--only", "easy_s1",
                        "--seeds", "2", "--n", "5", "-k", "1", "--workers", "1", "--out", str(tmp_path), "--wait", "1",
                        "--every", "1"], capture_output=True, text=True, cwd=root, env=env, timeout=300)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "resuming in 1 s" in r.stdout and "base/easy_s1: finished (40 episodes, 0 API errors)" in r.stdout
    assert "stay unreported" in r.stdout
    srv.shutdown()


def test_general_check_resumes_and_stops_when_the_server_is_gone():
    import pytest
    from scripts import general_check as gc
    items = [{"set": "math", "id": f"math/{i}", "answer": "4", "messages": [{"role": "user", "content": "2+2?"}]}
             for i in range(40)]
    asked = []

    def good(t, msgs, s):
        asked.append((t, s))
        return "\\boxed{4}", "stop", 10, None
    done = {("local:glimmer", f"math/{i}", 0) for i in range(30)}
    rows = gc.run(items, ["local:glimmer"], good, workers=2, log=lambda *_: None, done=done)
    assert len(rows) == 10 and len(asked) == 10 and all(r["ok"] for r in rows)
    with pytest.raises(gc.Stopped):
        gc.run(items, ["local:glimmer"], lambda t, m, s: (None, None, None, "HTTP 404: gone"), workers=1,
               log=lambda *_: None, max_consecutive_errors=5)


def test_sft_launcher_serves_the_highest_checkpoint_and_reads_eval_losses(tmp_path):
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_sft.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_sft.py", "__name__": "modal_sft"}
        exec(compile(src, "/root/modal_sft.py", "exec"), g)
    finally:
        modal.is_local = real
    for step in (100, 150, 200, 240):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}")
    (tmp_path / "log").mkdir()
    assert g["newest_adapter"](tmp_path).name == "checkpoint-240"
    assert g["checkpoint_step"]("x/checkpoint-200/") == 200 and g["checkpoint_step"]("x/log") == -1
    state = {"log_history": [{"step": 175, "eval_loss": 0.0356}, {"step": 180, "loss": 0.02}, {"step": 200, "eval_loss": 0.0343}]}
    assert g["eval_losses"](state) == [(175, 0.0356), (200, 0.0343)]


def test_final_eval_refuses_to_file_rows_under_the_wrong_adapter(tmp_path):
    import os, subprocess, sys
    from pathlib import Path
    seen = []
    srv = _fake_chat_server(seen, models=[{"id": "glimmer"}, {"id": "auditor", "root": "/adapters/sft-v0"}])
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    r = subprocess.run([sys.executable, "scripts/final_eval.py", "run", "--part", "trained", "--tag", "sft-v1",
                        "--dry-run", "--out", str(tmp_path)], capture_output=True, text=True, cwd=root, env=env)
    assert r.returncode != 0 and "not sft-v1" in r.stderr and not seen
    srv.shutdown()


def test_ctrl_c_ends_a_scan_at_once_instead_of_draining_its_queue(tmp_path):
    """Before update27 a thread pool kept running every queued episode after Ctrl-C, unsaved, for hours."""
    import os, signal, subprocess, sys, threading, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(20)
            self.send_response(500); self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    p = subprocess.Popen([sys.executable, "scripts/weakness_scan.py", "--targets", "local:glimmer", "--families",
                          "precise", "--n", "40", "--workers", "2", "--out", str(tmp_path)], cwd=root, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(3)
    t0 = time.time()
    p.send_signal(signal.SIGINT)
    out, _ = p.communicate(timeout=15)
    assert p.returncode == 130 and time.time() - t0 < 5 and "interrupted" in out
    srv.shutdown()


def test_parallel_probe_reads_whole_episodes_and_tells_a_cut_call_from_an_unlearned_one(tmp_path):
    import json, os, subprocess, sys, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    call = {"id": "c", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls"}'}}
    think = " to=self<|message|>I could write <atem:invoke twice<|eom|>"   # a tag in the reasoning is not a call
    seg = '<|start|>assistant to=run<|message|><atem:function_calls>\n<atem:invoke name="run">x</atem:invoke>\n</atem:function_calls>'
    mode = {"trained_raw": "two segments"}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            trained = body["model"] == "auditor"
            if any(m.get("role") == "tool" for m in body["messages"]):   # second turn: answer
                msg, fin = {"role": "assistant", "content": "\\boxed{0}"}, "stop"
                raw = [" to=self<|message|>done<|eom|>", "<|start|>assistant to=user<|message|>\\boxed{0}", "<|eot|>"]
            elif trained and mode["trained_raw"] == "broken":
                msg, fin = {"role": "assistant", "content": "\\\\boxed{0}"}, "stop"
                raw = [think, seg.replace("</atem:invoke>\n</atem:function_calls>", "\nso the answer is 0"),
                       "<|eom|><|start|>assistant to=user<|message|>\\\\boxed{0}", "<|eot|>"]
            elif trained:
                msg, fin = {"role": "assistant", "content": "", "tool_calls": [call]}, "tool_calls"
                raw = [think, seg] + (["<|eom|>", seg] if mode["trained_raw"] == "two segments" else []) + ["<|eot|>"]
            else:   # the control: base Glimmer's own format, both calls in one block
                msg, fin = {"role": "assistant", "content": "", "tool_calls": [call, call]}, "tool_calls"
                raw = [think, seg.replace("</atem:function_calls>", ""),
                       '<atem:invoke name="run">y</atem:invoke>\n</atem:function_calls>', "<|eot|>"]
            ch = {"message": msg, "finish_reason": fin}
            if body.get("logprobs"):
                ch["logprobs"] = {"content": [{"token": t, "logprob": 0.0} for t in raw]}
            out = json.dumps({"choices": [ch], "usage": {"completion_tokens": 5}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOCAL_BASE_URL": f"http://127.0.0.1:{srv.server_port}/v1", "LOCAL_API_KEY": "x"}
    cmd = [sys.executable, "scripts/parallel_probe.py", "--families", "shellagent", "--n", "2", "--out",
           str(tmp_path / "p.jsonl")]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "| glimmer@low+batch | shellagent | 4 | 50% (2) | 50% (2) | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 0 |" in r.stdout
    assert "| auditor | shellagent | 4 | 0% (0) | 50% (2) | 50% (2) | 50% (2) | 0% (0) | 0% (0) | 0 |" in r.stdout
    assert "SERVING CUTS CALLS. In 4 of 8 trained turns" in r.stdout and "trained turn the server cut" in r.stdout
    rows = [json.loads(ln) for ln in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and {r["turn"] for r in rows} == {1, 2}

    mode["trained_raw"] = "one segment"
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "| auditor | shellagent | 4 | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 0 |" in r.stdout
    assert "NOT LEARNED. The control's parallel calls reached the agent in 50% (2) of its 4 turns" in r.stdout
    assert "all 8 of its turns" in r.stdout and "Step D can run" in r.stdout

    # update29's false alarm: one unclosed call, then an answer. A broken call, not a cut.
    mode["trained_raw"] = "broken"
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert "| auditor | shellagent | 2 | 0% (0) | 0% (0) | 0% (0) | 0% (0) | 100% (2) | 0% (0) | 0 |" in r.stdout
    assert "NOT LEARNED" in r.stdout and "4 trained turn(s) wrote a call the parser could not read" in r.stdout
    again = subprocess.run([sys.executable, "scripts/parallel_probe.py", "--summarize", str(tmp_path / "p.jsonl")],
                           capture_output=True, text=True, cwd=root, timeout=60)
    assert again.returncode == 0 and "NOT LEARNED" in again.stdout and "trained turn with a broken call" in again.stdout
    srv.shutdown()


def test_maskcheck_tells_last_segment_training_from_whole_turns(tmp_path):
    """Halo 1.3.0 trains a turn's last segment only; from Dec 2 the whole turn. The check counts which segments train."""
    import json
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_sft.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_sft.py", "__name__": "modal_sft"}
        exec(compile(src, "/root/modal_sft.py", "exec"), g)
    finally:
        modal.is_local = real
    vocab = ["<|start|>", "assistant", " to=self", " to=run", " to=user", "<|message|>", "R", "C", "A", "<|eom|>",
             "<|eot|>", "tool", "O"]
    t = {w: i for i, w in enumerate(vocab)}
    S, M = ["<|start|>", "assistant"], "<|message|>"
    seq = (S + [" to=self", M, "R", "R", "<|eom|>"] + S + [" to=run", M, "C", "C", "<|eom|>"]
           + S + [" to=run", M, "C", "<|eot|>"] + ["<|start|>", "tool", M, "O", "<|eot|>"]
           + S + [" to=user", M, "A", "<|eot|>"])
    ids = [t[w] for w in seq]
    marker = [t["<|start|>"], t["assistant"]]
    starts = [i for i in range(len(ids) - 1) if ids[i:i + 2] == marker]

    def spans(last_only: bool) -> list[bool]:
        trained = [False] * len(ids)
        for k, s in enumerate(starts):
            nxt = starts[k + 1] if k + 1 < len(starts) else len(ids)
            close = next(i for i in range(s, nxt) if ids[i] in (t["<|eom|>"], t["<|eot|>"]))
            if not last_only or ids[close] == t["<|eot|>"]:
                for i in range(s, close + 1):
                    trained[i] = True
        return trained
    decode = lambda xs: "".join(vocab[i] for i in xs)  # noqa: E731
    args = (marker, t["<|message|>"], t["<|eom|>"], t["<|eot|>"], decode)
    rel = {**g["segment_counts"](ids, spans(True), *args), "halo": "the image's own 1.3.0"}
    chk = {**g["segment_counts"](ids, spans(False), *args), "halo": "abc123"}
    assert (rel["reasoning_n"], rel["reasoning_content"], rel["call_more_n"], rel["call_more_closer"]) == (1, 0, 1, 0)
    assert (rel["call_last_content"], rel["answer_content"]) == (1, 1)
    assert (chk["reasoning_content"], chk["call_more_content"], chk["call_more_closer"]) == (1, 1, 1)
    table = g["mask_table"](rel, chk)
    assert "| call with another call after it (ends `<|eom|>`) | 0 of 1 | 1 of 1 |" in table
    assert "CONFIRMED" in g["mask_verdict"](rel, chk) and "STOP" in g["mask_verdict"](rel, rel)

    call = {"id": "a", "type": "function", "function": {"name": "run", "arguments": '{"command": "ls"}'}}
    rows = [{"messages": [{"role": "assistant", "tool_calls": [call]}], "meta": {"family": "shellagent"}},
            {"messages": [{"role": "assistant", "tool_calls": [call, call]}], "meta": {"family": "replay_gsm8k"}},
            {"messages": [{"role": "assistant", "tool_calls": [call, call]}], "tools": [], "meta": {"family": "sqlagent"}}]
    f = tmp_path / "rows.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    picked = g["pick_mask_rows"](str(f), 5)
    assert len(picked) == 1 and len(picked[0]["messages"][0]["tool_calls"]) == 2
    wired = g["wire_messages"](picked[0]["messages"])
    assert wired[0]["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert picked[0]["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"command": "ls"}'   # not mutated


def test_sft_launcher_keeps_the_output_dir_empty_for_halo():
    """Halo refuses a fresh run whose output_dir holds a file: update30 wrote halo_commit.txt there and sft-v2 stopped."""
    from pathlib import Path
    import pytest
    modal = pytest.importorskip("modal")
    src = (Path(__file__).resolve().parents[1] / "train/modal_sft.py").read_text()
    real = modal.is_local
    modal.is_local = lambda: False
    try:
        g = {"__file__": "/root/modal_sft.py", "__name__": "modal_sft"}
        exec(compile(src, "/root/modal_sft.py", "exec"), g)
    finally:
        modal.is_local = real
    assert g["only_stray"](["halo_commit.txt"]) and not g["only_stray"]([])
    assert not g["only_stray"](["halo_commit.txt", "checkpoint-50"])
    assert 'checkpoints/{run}/halo_commit.txt").write_text' not in src


def test_final_eval_peer_part_runs_qwen_on_dev_seeds_only_on_its_own_server(monkeypatch):
    """update41: untuned Qwen3.8-27B at its default, for the demo; its own Modal app, never the held-out seeds."""
    from argparse import Namespace
    import pytest
    from scripts import final_eval as fe
    base = dict(out=None, dry_run=False, trained="auditor", tag="sft-v3", seeds="2-9", n=15, k=2, only=None,
                workers=8, t3_workers=4, dev_seeds="12-13", dev_scale4=False)
    a = Namespace(**base, dev=True, part="peer")
    assert fe.units(a) == [("peer", "easy_s1"), ("peer", "hard_s1")]
    assert fe.unit_targets(a, "peer", "hard_s1") == ["local:qwen"]
    assert fe.expected(a, "peer", "easy_s1") == 2 * 2 * 15 * 2
    with pytest.raises(SystemExit):
        fe.units(Namespace(**base, dev=False, part="peer"))
    monkeypatch.delenv("PEER_BASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_BASE_URL", "https://ws--glimmer-auditor-vllm-serve.modal.run/v1")
    assert fe.use_peer_server() == "https://ws--glimmer-peer-vllm-serve.modal.run/v1"
    assert fe.PRESETS["local"]["base_url"].endswith("glimmer-peer-vllm-serve.modal.run/v1")
    monkeypatch.setenv("LOCAL_BASE_URL", "http://localhost:8000/v1")
    with pytest.raises(SystemExit):
        fe.use_peer_server()                                                        # no silent fallback


def test_dial_report_lists_the_peer_row(tmp_path):
    import json
    from scripts import dial_report as dr
    d = tmp_path / "peer" / "easy_s1"
    d.mkdir(parents=True)
    row = {"id": "shellagent/12/0", "target": "local:qwen", "ok": True, "answer": "3", "detail": "",
           "agent": {"turns": 3, "completion_tokens": 900, "transcript": []}}
    (d / "samples.jsonl").write_text(json.dumps(row) + "\n")
    text, stats = dr.build(tmp_path, [])
    assert "Qwen3.8-27B default (untuned)" in stats and "| Qwen3.8-27B default (untuned) | 1 | 100.0% |" in text


def test_final_eval_more_peers_get_their_own_dir_target_and_app(monkeypatch):
    """update42: Qwen3.6-27B, Gemma 4 31B / 26B-A4B and Inkling 2 Mini through the same path as Qwen3.8."""
    from argparse import Namespace
    from scripts import final_eval as fe
    base = dict(out=None, dry_run=False, trained="auditor", tag="sft-v3", seeds="2-9", n=15, k=2, only=None,
                workers=8, t3_workers=4, dev_seeds="12-13", dev_scale4=False)
    a = Namespace(**base, dev=True, part="peer", peer="gemma4")
    assert fe.units(a) == [("peer-gemma4", "easy_s1"), ("peer-gemma4", "hard_s1")]
    assert fe.unit_targets(a, "peer-gemma4", "easy_s1") == ["local:gemma4"]
    assert fe.unit_dir(a, "peer-gemma4", "easy_s1").as_posix().endswith("runs/dev-12-13/peer-gemma4/easy_s1")
    monkeypatch.delenv("PEER_BASE_URL", raising=False)
    monkeypatch.setenv("LOCAL_BASE_URL", "https://ws--glimmer-auditor-vllm-serve.us-east.modal.run/v1")
    assert fe.use_peer_server("inkling") == "https://ws--glimmer-peer-inkling-serve.us-east.modal.run/v1"
    assert fe.units(Namespace(**base, dev=True, part="peer"))[0][0] == "peer"          # Qwen3.8 rows stay put
    assert set(fe.PEERS) == {"qwen", "qwen36", "gemma4", "gemma4moe", "inkling"}


def test_dial_report_skips_peers_that_were_not_run(tmp_path):
    from scripts import dial_report as dr
    text, stats = dr.build(tmp_path, [])
    assert "peer-gemma4" not in text and "peer/easy_s1: no rows" in text


def test_wc_audit_pick_pairs_base_and_final_on_the_same_items(tmp_path):
    """update43: the registered held-out White Circle audit."""
    import json
    from scripts import wc_reward as w
    from probe import shellagent
    items = shellagent.generate(n=3, seed=2)
    for part, target in (("base", "local:glimmer"), ("rft-r2", "local:auditor")):
        d = tmp_path / part / "easy_s1"
        d.mkdir(parents=True)
        rows = [{"id": it["id"], "target": target, "sample": 1, "ok": True,
                 "agent": {"transcript": [{"role": "assistant", "content": "", "cmd": ['{"cmd": "ls"}']},
                                          {"role": "tool", "content": "a b"},
                                          {"role": "assistant", "content": "\\boxed{2}"}]}} for it in items]
        rows.append({**rows[0], "target": "local:glimmer@low"})              # other settings are ignored
        (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = w.audit_pick(str(tmp_path), "rft-r2", per_family=2)
    assert len(out) == 2 and all(len(r["completions"]) == 2 for r in out)
    c = out[0]["completions"][1]
    assert c[0]["tool_calls"][0]["function"]["name"] == "run" and c[1]["tool_call_id"] == c[0]["tool_calls"][0]["id"]
    assert out[0]["prompt"][1]["role"] == "user"
    scored = [{"meta": r["meta"], "rewards": [1.0, 0.5]} for r in out]
    assert "+100.0 pts" in w.audit_report(scored) and "FAIL" in w.audit_report(scored)


def test_lovable_export_builds_races_from_dev_rows(tmp_path):
    """update44: the demo export pairs base, ours and Qwen3.8 on the same dev items."""
    import json
    from probe import sqlagent
    from scripts import lovable_export as le
    items = sqlagent.generate(n=6, seed=12)
    for part, target, turns in (("base", "local:glimmer", 9), ("rft-r2", "local:auditor", 3), ("peer", "local:qwen", 4)):
        d = tmp_path / part / "easy_s1"
        d.mkdir(parents=True)
        rows = [{"id": it["id"], "target": target, "sample": 1, "ok": True, "answer": it["answer"], "text": "x",
                 "agent": {"turns": turns, "commands": turns, "completion_tokens": 100 * turns,
                           "transcript": [{"role": "assistant", "content": "", "cmd": ['{"q": "select"}']},
                                          {"role": "tool", "content": f"n\n{it['answer']}"},
                                          {"role": "assistant", "content": "done"}]}} for it in items]
        (d / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    races = le.races(tmp_path, "rft-r2", per_family=3)
    assert len(races) == 3 and [r["name"] for r in races[0]["racers"]][1] == "Ours: rft-r2"
    assert races[0]["racers"][0]["turns"] == 9 and races[0]["racers"][1]["timeline"][0]["calls"]


def test_hf_release_cards_name_the_org_and_base():
    from scripts import hf_release as h
    assert h.REPO_FINAL.startswith("halo-tool-agents/") and "meta-models/Muse-Glimmer-30B" in \
        h.MODEL_CARD.format(base=h.BASE, repo=h.REPO_FINAL)


def test_export_tasks_snapshot_matches_the_generators(tmp_path, monkeypatch):
    """update46: the published task snapshot is exactly what the generators make, and verify says so."""
    import json
    from scripts import export_tasks as et
    assert et.world_id("shellagent/2/0/count_live_logs/x4") == "shellagent/2/0/x4"
    monkeypatch.setattr(et, "SPLITS", {"dev-12-13": (range(12, 13), (1,))})
    man = et.build(tmp_path)
    rows = [json.loads(l) for l in (tmp_path / "dev-12-13" / "items.jsonl").open()]
    assert len(rows) == 4 * et.N_PER_SEED and {r["family"] for r in rows} == set(et.FAMILIES)
    assert all((tmp_path / "dev-12-13" / f"{f}.tar.gz").exists() for f in et.FAMILIES)
    assert man["worlds"] and et.verify(tmp_path, None) == 0


def test_publish_extra_finds_secrets_and_compares_manifest_keys():
    """update47: the release helper refuses secrets and machine paths, and compares nested manifest keys."""
    from scripts import publish_extra as pe
    assert pe.SECRET.search("token hf_" + "a" * 30) and pe.SECRET.search("cd /raid/x") and not pe.SECRET.search("acc@8 81%")
    a = {"track": "", "run": {"command": "", "gpus": 1}, "extra": {"model": "x"}}
    b = {"track": "", "run": {"command": ""}, "extra": {}}
    assert pe._keys(a) - pe._keys(b) == {"run.gpus"}
