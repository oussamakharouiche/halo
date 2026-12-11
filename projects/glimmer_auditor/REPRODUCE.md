# Reproducing Glimmer Auditor (team Glimmer Auditor, track ft-meta)

Everything heavy runs on Modal (B200 for training and serving, CPU for White Circle scoring). Commands run from
`projects/glimmer_auditor` in our fork of Halo (branch `glimmer-auditor`). Keys live only in `.env` (see
`SETUP.md`); nothing here prints them.

## 0. Setup

```
pip install -r requirements.txt modal huggingface_hub && modal token new
modal secret create glimmer-vllm VLLM_API_KEY=<random hex>
cp .env.example .env    # then fill HF_TOKEN, LOCAL_API_KEY (= VLLM_API_KEY), WHITECIRCLE_API_KEY, LOCAL_BASE_URL
python -m pytest tests/test_probe.py -q
```
`LOCAL_BASE_URL` is the address `modal deploy serve/modal_vllm_glimmer.py` prints, plus `/v1`.

## 1. Evaluate the released adapter

On one GPU node with vLLM, from the repository root, with no tokens:

```
bash projects/glimmer_auditor/scripts/judge_eval.sh          # downloads the public adapter, serves, scores, reports
```

Outputs go to `$JUDGE_OUT` (default `/tmp/glimmer_auditor_eval`), outside the repository; the default run is one held-out seed (28 minutes of scoring against a running server, plus server start-up): `$JUDGE_OUT/rerun/report-rft-r2.md`; add `full` for all 8 seeds (hours): `$JUDGE_OUT/final/`. The general-skills job (MATH-500, IFEval) needs `datasets` and `lm-eval[ifeval]`; without them it is skipped with a warning and those two points are not reproduced.

Or step by step on Modal:

```
GLIMMER_ADAPTER=rft-r2 modal deploy serve/modal_vllm_glimmer.py     # serves "glimmer" (base) and "auditor" (adapter)
python scripts/final_eval.py check --tag rft-r2                       # right adapter, both answer
python scripts/final_eval.py run --tag rft-r2                         # held-out seeds 2-9; resumes if interrupted
python scripts/final_eval.py report --tag rft-r2                      # runs/final/report-rft-r2.md
modal app stop glimmer-auditor-vllm
```
To evaluate the adapter from Hugging Face instead of our Volume, download
`halo-tool-agents/glimmer-30b-agent-efficiency-lora` into the `glimmer-auditor-adapters` Volume as `rft-r2`
(`modal volume put glimmer-auditor-adapters <folder> rft-r2`). Any OpenAI-compatible server with served names
`glimmer` and `auditor` also works: point `LOCAL_BASE_URL` at it.

The run is fixed in advance: 4 agent families (shell and SQL, easy and hard) x 2 world scales x seeds 2-9, 15 items
per family per seed, 3 samples each; base Glimmer at default / low / low + batch prompt / default + batch prompt;
the adapter at default and low; plus IFEval and math (n = 250) and two tool-call probes. The claims (T1-T5) and their
thresholds are in `claude/hard-gate-preregistration-2026-12-07.md` and `claude/final-eval-protocol-2026-12-07.md`.

## 2. Retrain the final adapter (rft-r2)

1. **Stage A data** (training seeds 100+, never 0-13): sample base Glimmer with full transcripts and build SFT rows:
   ```
   python scripts/weakness_scan.py --targets local:glimmer@low local:glimmer@low+batch --full-transcripts ...
   python scripts/build_agent_sft.py <runs> --out data/sft/glimmer-sft-v3.jsonl
   ```
2. **Round-2 sampling** with sft-v3 (seeds 200-219), then groups for GRPO and the RFT rows:
   ```
   python scripts/build_grpo_agent.py runs/r2_easy runs/r2_hard --out data/grpo/agent-r2.jsonl --rft-out data/sft/rft-r2-rows.jsonl
   ```
3. **Train** (one B200, about 45 min, 372 steps): SFT from base on sft-v3's rows plus the shortest right round-2
   episode per item (`data/sft/glimmer-rft-r2.jsonl` = `glimmer-sft-v3.jsonl` + `rft-r2-rows.jsonl`).
   ```
   cat data/sft/glimmer-sft-v3.jsonl data/sft/rft-r2-rows.jsonl > data/sft/glimmer-rft-r2.jsonl
   modal deploy train/modal_sft.py
   python train/modal_sft.py launch --data data/sft/glimmer-rft-r2.jsonl --run rft-r2
   python train/modal_sft.py status --run rft-r2
   ```
The SFT masking fix (a model turn the template writes in segments trains whole) is in our fork's `halo/`.

## 3. The other Stage B runs (reported, not shipped)

```
python train/modal_grpo.py launch --run grpo-a --data data/grpo/agent-r2.jsonl --init sft-v3 --lr 5e-6
python scripts/wc_reward.py pick --groups data/grpo/agent-r2.jsonl --per-family 20 --out data/grpo/wc-input.jsonl
python train/modal_wc.py score --env <White Circle environment id> --input data/grpo/wc-input.jsonl --out data/grpo/wc-scored.jsonl
python scripts/wc_reward.py apply --groups data/grpo/agent-r2.jsonl --scores data/grpo/wc-scored.jsonl --out data/grpo/agent-r2-wc.jsonl
python train/modal_grpo.py launch --run grpo-wc --data data/grpo/agent-r2-wc.jsonl --init sft-v3 --lr 5e-6
```
`train/grpo_tool_mask.py` patches Halo's offline GRPO at image build so loss falls only on the model's own tokens
(61% of trained tokens were sandbox output otherwise) and works around Halo issue #339 (datasets >= 4.7). It is plain
Python and idempotent: `python train/grpo_tool_mask.py /workspace` applies it to any Halo checkout.

Selection on fresh dev seeds 12-13 (registered rules in `claude/stage-b-2026-12-08.md`):
```
python scripts/final_eval.py run --dev --dev-seeds 12-13 --tag <adapter>
```

## 4. Exploratory comparisons (dev seeds 12-13 only)

```
python scripts/final_eval.py run --dev --dev-seeds 12-13 --part dial                   # Glimmer at medium and xhigh
GLIMMER_PEER=<qwen|qwen36|gemma4|gemma4moe|inkling> modal deploy serve/modal_vllm_glimmer.py
python scripts/final_eval.py check --dev --part peer --peer <same>
python scripts/final_eval.py run --dev --dev-seeds 12-13 --part peer --peer <same>
python scripts/dial_report.py --root runs/dev-12-13 --tags sft-v3,rft-r2,grpo-a,grpo-wc
```

## 5. White Circle audit (held-out)

```
python scripts/wc_reward.py audit-pick --root runs/final --tag rft-r2 --per-family 50 --out data/wc-audit/input.jsonl
python train/modal_wc.py score --env <environment id> --input data/wc-audit/input.jsonl --out data/wc-audit/scored.jsonl
python scripts/wc_reward.py audit-report --scores data/wc-audit/scored.jsonl
```

## 6. Release and demo

The task families are published as a frozen snapshot of the exact items every reported run used
(`halo-tool-agents/glimmer-agent-tasks`: held-out seeds 2-9 and dev seeds 10-11 at scales 1 and 4, dev seeds 12-13 at scale 1, 1,320
questions with their worlds). `verify` regenerates every item from `probe/` and compares it with the snapshot.

```
python scripts/export_tasks.py build && python scripts/export_tasks.py verify --runs runs
python scripts/export_tasks.py upload          # private; add --public at submission
python scripts/lovable_export.py --out export/lovable
python scripts/hf_release.py fetch && python scripts/hf_release.py cards && python scripts/hf_release.py check
python scripts/hf_release.py upload            # private; add --public at submission
python scripts/publish_extra.py results         # copy the reports into results/ (committed)
python scripts/publish_extra.py trainset        # training data -> halo-tool-agents/glimmer-agent-efficiency-sft
python scripts/publish_extra.py writeup         # write-up Space -> halo-tool-agents/glimmer-agent-efficiency
python scripts/publish_extra.py check           # the submission manifest, before the final push
```

## Costs (Modal, approximate)

| Item | Cost |
|---|---|
| One SFT run (B200, ~45 min) | ~$6-10 |
| One offline GRPO run (B200, ~2 h) | ~$15-20 |
| Held-out evaluation (B200 serving, several hours) | ~$25-40 |
| One dev evaluation or one peer (~15-50 min) | ~$3-8 |
| White Circle scoring (CPU) | ~$1 (White Circle credits separate) |
