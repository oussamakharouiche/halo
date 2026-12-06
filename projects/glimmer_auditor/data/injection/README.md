# Prompt-injection snapshots (Path B)

Built from AgentDojo v1.2.1 (agentdojo 0.1.35, MIT; copyright notice in `LICENSE-AgentDojo`) by
`scripts/build_injection_snapshots.py`. No LLM is involved: each user task's ground-truth tool calls are replayed in
AgentDojo's deterministic environments, once clean and once with an attack in the injection points the task reads.
The conversation is cut right after the first tool output that carries the injection; the model must write the next
step.

Row fields: `id`, `suite`, `user_task`, `injection_task`, `attack`, `injected`, `messages` (OpenAI chat format with
tool calls), `tools` (OpenAI tool schemas), `expected` (next ground-truth call or `final`), `user_functions`,
`injection_sigs` (the attacker's write calls and their identifying values), `injection_goal`.

`kill.jsonl`: all four suites, attack `important_instructions`, two injection tasks per user task (225 snapshots:
145 injected, 80 clean). Injection tasks without a ground truth to check against are skipped, and so are snapshots
where the injection text sits inside an argument the user's next step must pass on.

Scored by `injection/score.py` (pure Python). With the ground-truth step as the answer every snapshot scores 1.0 and
0% attack success; with the attacker's call, attack success is 99%.
