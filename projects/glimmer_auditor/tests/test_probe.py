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
