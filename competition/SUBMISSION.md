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

Muse Glimmer 30B answers multi-step shell and SQL tasks correctly but wastes turns: it reads one file per call, re-checks results it already has and keeps going after the answer is on screen. We post-trained it with Halo: a LoRA trained by SFT on its own shortest right episodes, in two rejection-sampling rounds, on four exact-scored task families we built (`projects/glimmer_auditor/probe/`). On held-out seeds the adapter is more accurate in every family and spends a fraction of base Glimmer's output tokens and tool calls; within 8 turns it also beats base Glimmer at its free low reasoning level and with a "batch your calls" prompt. We also fixed two Halo issues that silently change what is trained: Halo 1.3.0 in the training image masks every model-turn segment but the last (`train/modal_sft.py` overlays the checkout's Halo and refuses to train without the segment rule), and offline GRPO trains on tool outputs (`train/grpo_tool_mask.py`). All claims and model choices were registered before their data existed; the held-out seeds were run once, on the final model.

## Result

Final accuracy (acc@24), mean of the 4 families on held-out seeds 2-9: base Glimmer 57.75%, ours 89.0%. Held-out: 960 questions at world scales 1 and 4, 3 samples each, seed 42 for training, one vLLM 0.32 server on B200 serving both models at the default reasoning level.

| Point (shellagent / sqlagent / shellhard / sqlhard) | Base Glimmer | Ours |
|---|---|---|
| acc@24 % | 92 / 94 / 19 / 26 | 98 / 98 / 63 / 97 |
| Output tokens per task | 1757 / 2383 / 8270 / 7420 | 616 / 470 / 3856 / 1542 |
| Tool calls per solved task | 12.6 / 13.9 / 22.4 / 24.7 | 5.5 / 3.8 / 12.4 / 8.6 |
| acc@8 % against base at low reasoning | 74 / 89 / 21 / 20 | 93 / 96 / 44 / 55 |
| acc@8 % against base low + batch prompt | 89 / 89 / 38 / 35 | 93 / 96 / 44 / 55 |
| Wrong answers %, both at low reasoning (regression) | 2 / 4 / 21 / 5 | 3 / 4 / 32 / 11 |

- IFEval prompt-level strict (n 250, regression): 94.0% to 90.4%. MATH-500 (n 250): 97.6% to 98.0%.
- Tool-argument probes: precise 100% to 98.8%, toolargs 100% to 100%.
- White Circle audit, 200 paired held-out episodes (regression): flagged 0.5% to 2.5%.

## How to reproduce

```bash
bash projects/glimmer_auditor/scripts/train_local.sh   # run.command: trains the adapter
bash projects/glimmer_auditor/scripts/judge_eval.sh    # eval_command: scores base Glimmer and the adapter
```

One B200. Both download only public files. `train_local.sh` trains the adapter with Halo from the public SFT dataset (about 150 minutes, an estimate). `judge_eval.sh` serves base Glimmer and the adapter with vLLM and scores both on the same held-out items: by default one seed (about an hour, an estimate), and `full` runs all held-out seeds, the reported result, which takes hours. Retraining, data, task snapshot and every other step: `projects/glimmer_auditor/REPRODUCE.md`.

## What it builds on

- Halo (whitecircle/halo, competition branch): training, Glimmer chat template, White Circle scoring
- meta-models/Muse-Glimmer-30B, revision 1297fd7, the base model
- vLLM 0.32 with the muse_glimmer parsers, in Halo's vLLM image
- GSM8K train questions and OpenAssistant oasst1 prompts, as replay prompts answered by base Glimmer
- HuggingFaceH4/MATH-500 and google/IFEval with lm-eval's IFEval checker, for the general-skills check

## Limits

Four synthetic task families with read-only shell and SQL tools and one tool schema; transfer to other tools, real databases or external benchmarks was not measured. At low reasoning the adapter answers wrong more often on the hard families, so serve it at its default level. IFEval falls just past our registered limit. In the hard-shell family tool calls do not fall to half of base Glimmer's, and White Circle flags more of its episodes than of base Glimmer's.

## Acknowledgment

- Rules read and accepted by: @ritvik412 — 2026-12-09
