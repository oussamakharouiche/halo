# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, lovable
- Team lead: @ritvik412
- Branch of the public fork that holds the final code: glimmer-auditor

## What changed and why

Muse Glimmer 30B answers multi-step shell and SQL tasks correctly but wastes turns: it reads one file per call, re-checks results it already has and keeps going after the answer is on screen. We post-trained it with Halo: a LoRA trained by SFT on its own shortest right episodes, in two rejection-sampling rounds, on four exact-scored task families we built (`projects/glimmer_auditor/probe/`). On held-out seeds the adapter is more accurate in every family and spends a fraction of base Glimmer's output tokens and tool calls; within 8 turns it also beats base Glimmer at its free low reasoning level and with a "batch your calls" prompt. We also fixed two Halo issues that silently change what is trained: Halo 1.3.0 in the training image masks every model-turn segment but the last (`train/modal_sft.py` overlays the checkout's Halo and refuses to train without the segment rule), and offline GRPO trains on tool outputs (`train/grpo_tool_mask.py`). All claims and model choices were registered before their data existed; the held-out seeds were scored only with the final model (held-out seed 2 a second time as the default eval run).

## Result

Final accuracy (acc@24), mean of the 4 families, from the default `eval_command` run (held-out seed 2, world scale 1, 60 questions, 3 samples each, 45 episodes per family and setting): base Glimmer 69.0%, ours 97.75%. Seed 42 for training, one vLLM 0.32 server on B200 serving both models at the default reasoning level, 1,080 episodes in 28 minutes. The larger run over all eight held-out seeds at both scales is reported separately in the write-up.

| Point (shellagent / sqlagent / shellhard / sqlhard) | Base Glimmer | Ours |
|---|---|---|
| acc@24 % | 96 / 98 / 44 / 38 | 100 / 100 / 91 / 100 |
| Output tokens per task | 1806 / 2298 / 8366 / 6897 | 716 / 472 / 2464 / 1584 |
| Tool calls per solved task | 12.6 / 13.7 / 21.5 / 23.6 | 6.3 / 3.9 / 7.8 / 8.9 |
| acc@8 % against base at low reasoning | 58 / 93 / 49 / 13 | 98 / 98 / 82 / 44 |
| acc@8 % against base low + batch prompt | 89 / 98 / 69 / 13 | 98 / 98 / 82 / 44 |
| Output tokens per task against base at low reasoning (higher is a regression) | 705 / 600 / 2110 / 1665 | 716 / 472 / 2464 / 1584 |
| Output tokens per task against base low + batch prompt | 840 / 628 / 2582 / 1992 | 716 / 472 / 2464 / 1584 |
| Wrong answers %, both at low reasoning (regression) | 0 / 2 / 22 / 0 | 4 / 4 / 16 / 9 |

## How to reproduce

```bash
bash projects/glimmer_auditor/scripts/train_local.sh   # run.command: trains the adapter
bash projects/glimmer_auditor/scripts/judge_eval.sh    # eval_command: scores base Glimmer and the adapter
```

One B200. Both download only public files. `train_local.sh` trains the adapter with Halo from the public SFT dataset (about 150 minutes, an estimate). `judge_eval.sh` serves base Glimmer and the adapter with vLLM and scores both on the same held-out items: by default one seed (28 minutes of scoring against a running server, plus server start-up), which is where the Result numbers come from; `full` runs all eight held-out seeds at both scales, reported separately in the write-up. Retraining, data, task snapshot and every other step: `projects/glimmer_auditor/REPRODUCE.md`.

## What it builds on

- Halo (whitecircle/halo, competition branch): training, Glimmer chat template, White Circle scoring
- meta-models/Muse-Glimmer-30B, revision 1297fd7, the base model
- vLLM 0.32 with the muse_glimmer parsers, in Halo's vLLM image
- GSM8K train questions and OpenAssistant oasst1 prompts, as replay prompts answered by base Glimmer
- HuggingFaceH4/MATH-500 and google/IFEval with lm-eval's IFEval checker, for the general-skills check

## Limits

Four synthetic task families with read-only shell and SQL tools and one tool schema; transfer to other tools, real databases or external benchmarks was not measured. At low reasoning the adapter answers wrong more often on the hard families, so serve it at its default level. In the default eval, the gain over base at low with the batch prompt is a tie in three of four families, and the adapter at low answers wrong more often in sqlhard. In the larger 8-seed run, IFEval falls just past our registered limit, in the hard-shell family tool calls do not fall to half of base Glimmer's, and White Circle flags more of its episodes than of base Glimmer's.

## Acknowledgment

- Rules read and accepted by: @ritvik412 — 2026-12-09
