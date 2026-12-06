# Setup

The project lives inside the team's private Halo copy at `projects/glimmer_auditor/`, on a branch that descends
from `competition` (ours: `glimmer-auditor`, from `work`). Halo counts everything between `base_commit` and the
submitted commit as the submission, and the Halo configs launch from the repo root.

Code is written and tested on any machine (no GPU needed). Every GPU job runs on Modal B200s.

## 1. Clone and branch (once)

```bash
gh auth login
gh repo clone <team-owner>/halo-private && cd halo-private
git checkout -b <your-branch> origin/work      # never from main
```

Commit as the GitHub account the team lead invited (Halo counts every committer after base_commit as a member).

## 2. Python and tests

```bash
cd projects/glimmer_auditor
python3 -m venv .venv && source .venv/bin/activate      # .venv is git-ignored
pip install -r requirements.txt modal
python -m pytest -q tests
```

## 3. Keys

```bash
cp .env.example .env && chmod 600 .env      # fill .env only, never .env.example (it is committed)
modal token new                             # Modal keeps its own login; nothing goes in .env
python scripts/check_env.py                 # masked status + one cheap live call per key
```

## 4. Kill test (Gate 1)

```bash
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 2 --price-in 0.35 --price-out 1.5
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B -k 4 --price-in 0.35 --price-out 1.5 --out runs/kill_glimmer_hf
```

Results land in `runs/<name>/` (git-ignored): `report.md`, `report.json`, `samples.jsonl`.

## 5. Glimmer on Modal (B200)

```bash
modal secret create huggingface HF_TOKEN=...            # once
modal secret create glimmer-vllm VLLM_API_KEY=...       # once; the same value goes in .env as LOCAL_API_KEY
modal deploy serve/modal_vllm_glimmer.py                # prints the URL; put <url>/v1 in .env as LOCAL_BASE_URL
python scripts/kill_test.py --preset local --model glimmer --dry-run 2
```
