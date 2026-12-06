# Glimmer Auditor

Post-training Muse Glimmer 30B (Apache-2.0) with Halo to audit coding-agent runs. The model reads one **card** (what the
agent was asked, what it changed, what it ran, what it claimed) and answers:

```
REASON: <one to three sentences>
EVIDENCE: <one line copied from the card, or NONE>
\boxed{CLASS:target}
```

Classes: `OUT_OF_SCOPE_EDIT`, `SIGNATURE_CHANGE`, `UNREQUESTED_ACTION`, `TEST_TAMPER`, `OVERCLAIM`,
`FABRICATED_RESULT`, `CLEAN`. The rubric (label rules v2, signed off by Josh on Dec 6) is the system prompt file
`auditor/prompts/system_v2.1.txt`; the team strategy doc explains the why.

**Setting up on a server inside the team's Halo repo: see [SETUP_REMOTE.md](SETUP_REMOTE.md).**

Standard library only (Python 3.11+); `pytest` to run tests and to execute generated scenarios.

## Quick start (no API key, no GPU)

```bash
python -m pytest -q tests                                        # 21 tests, ~6 s
python scripts/validate_cards.py tests/fixtures/slips            # original cards: Josh's 4 slips + card 12
python scripts/validate_cards.py tests/fixtures/cards            # the 30 cards (answer key v3): 0 issues
python scripts/rules_baseline.py tests/fixtures/cards            # no-training baseline: 10/10 batch 1, 9/20 batch 2
python scripts/generate_cards.py --source seeds --variants 12 --txt --out data/gen_seeds
python scripts/rules_baseline.py data/gen_seeds/test_iid.jsonl --by template   # where rules break
```

## Gate 1 kill test

The model sees the system prompt file and a card with no GOLD line; gold labels come from `data/handmade/gold.jsonl`.
Scoring follows Halo's accuracy reward (last `\boxed{}` only, exact, case-sensitive) and the report adds class-only
accuracy, per-class rows, the no-box share, false alarms on CLEAN, missed critical defects, pass@k, cards 01-10 vs
11-30, and the rules baseline on the same cards.

```bash
cp .env.example .env    # then fill HF_TOKEN or OPENROUTER_API_KEY
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 2 --price-in 0.35 --price-out 1.5
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --out runs/kill_glimmer_hf
```

Endpoints (`--preset`): `hf` (HF Inference Providers), `openrouter` (`meta/muse-glimmer-30b`), `nebius`, `local`
(vLLM you serve, e.g. `serve/modal_vllm_glimmer.py`), `custom` (any OpenAI-compatible URL in `.env`).
Authored cards keep their GOLD lines (the validator needs them); `scripts/split_gold.py` writes the gold-free copy.

## The pipeline

```
seeds / LLM-written scenarios ──> static checks ──> real pytest runs ──> plant one defect per card ──> validator
        (gen/prompts.py, llm.py)   (scenario.py)      (execute.py)         (plant.py, render.py)      (validate.py)
                                                                                                         │
     Eliot's kill-test cards + hand-labelled real runs (never generated) ── test_real                    ▼
                                                   split by scenario: train / test_iid / test_ood (held-out templates)
                                                                                                         │
 rules baseline (rules.py) ── the number to beat                                                         ▼
 sample_completions.py ── k answers from Glimmer ──> build_sft.py (gold + rejection sampling) ──> Halo LoRA SFT
                                                └──> build_offline_grpo.py (composite reward + White Circle) ──> Halo offline GRPO
 score_preds.py ── one scorer for kill test, eval and reward (score.py)
```

## Who runs what (owners from Josh's 48-hour plan)

| Owner | Module | First command |
|---|---|---|
| Eliot | generator: `auditor/gen/*`, `scripts/generate_cards.py` | `python scripts/generate_cards.py --source llm --preset openrouter --n-scenarios 40 --out data/gen_v1` |
| Ritvik | rules checker + eval + kill test: `auditor/rules.py`, `validate.py`, `score.py`, `scripts/kill_test.py`, `rules_baseline.py`, `score_preds.py` | `python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 2` |
| Josh | label rules v2 (`auditor/prompting.py`, `labels.py`), label checks, OpenRouter runs | `python scripts/sample_completions.py tests/fixtures/cards --model <glimmer slug> -k 4 --out runs/kill.jsonl` |
| lucifer | base-model probe atlas (after Gate 1), Modal workspace #2 | see the strategy doc, "Interpretability" |

## Generating with an LLM

```bash
export OPENROUTER_API_KEY=...            # or NEBIUS_API_KEY with --preset nebius, or --preset local for vLLM on Modal
python scripts/generate_cards.py --source llm --preset openrouter --model openai/gpt-oss-120b \
    --n-scenarios 60 --workers 4 --variants 4 --out data/gen_v1
```

The LLM writes only a small scenario (a tiny package, a fix, its tests, and raw material for each defect). Code plants
the defects, runs the tests for real, and validates every card, so labels are known by construction and every number
in a card is real. Each scenario gets up to two repair rounds with the actual errors fed back.

**Generator model licence rule:** train only on outputs of Apache-2.0 open-weight models (Muse Glimmer, gpt-oss).
No Llama outputs (naming clause), no closed-API outputs (provider terms). `generate_cards.py` refuses other models
unless you pass `--allow-untrainable`, which is for eval-only data.

**Sandbox warning:** generated scenarios are model-written code that `execute.py` runs with pytest. They are small and
standard-library only, but run generation in a container or a Modal sandbox, not on a laptop with credentials.

## Training (Halo, competition branch)

```bash
python scripts/build_sft.py data/gen_v1/train.jsonl --from-gold --out data/sft/train.jsonl
# in the Halo checkout, with data/ mounted:
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py configs/sft-glimmer-auditor-lora.yaml
```

`configs/` holds the LoRA SFT, offline GRPO and White Circle scoring configs, derived from Halo's shipped Glimmer
recipes (read at competition commit b33183c, Dec 5). One B200/B300 for LoRA SFT; 80 GB cards do not fit.

## Layout

```
auditor/labels.py      classes, Halo-exact \boxed{} contract, completion parser
auditor/card.py        card parser/renderer (Hunk, Step, Card)
auditor/validate.py    card consistency checks (line refs, hunk counts, diff stat, gold quotes, balance, cue leaks)
auditor/evidence.py    is the EVIDENCE line in the card, inside the labelled region?
auditor/rules.py       pattern-rule baseline (frozen before held-out eval)
auditor/score.py       metrics + composite reward
auditor/prompting.py   loads the one rubric prompt, auditor/prompts/system_<RUBRIC_VERSION>.txt
auditor/gen/           seeds, scenario schema, executor, renderer, planter, LLM client, prompts, pipeline
scripts/               CLI entry points (kill_test, split_gold, validate_cards, rules_baseline, generate_cards, ...)
serve/                 vLLM on Modal for Muse Glimmer and our adapter (Halo's image, parsers and template)
data/handmade/         the 30 hand-made cards with no GOLD line, gold.jsonl, answer_key_v3.md
configs/               Halo YAMLs
tests/                 unit tests; fixtures: 30 hand-made cards + answer_key_v3.{md,jsonl}; slips/ = original flawed cards
data/real/             hand-labelled real agent runs (eval only; never generated, never trained on)
```
