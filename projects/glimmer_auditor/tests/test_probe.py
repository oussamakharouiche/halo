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
            cmd = "cat project/events/*.jsonl | jq -r .actor.name | sort -u | wc -l"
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
