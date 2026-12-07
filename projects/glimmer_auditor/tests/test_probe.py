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
