# Setting up on the remote server

Target: `/raid/ritvik/orion_tb/post-training`. The project lives **inside the team's private Halo copy**, because
Halo counts everything between `base_commit` and the submitted commit as the submission, and the configs launch
from the Halo root.

## Layout

```
/raid/ritvik/orion_tb/post-training/
├── halo-private/                          # the team repo (Eliot's private Halo copy), branch ft-meta
│   ├── competition/submission.yaml        # filled at the end: track ft-meta, partner tracks, eval_command
│   ├── competition/SUBMISSION.md
│   ├── jinja-templates/muse-glimmer/      # Halo's Glimmer chat template (configs and the vLLM server use it)
│   └── projects/glimmer_auditor/          # <- this zip unpacks here
│       ├── auditor/        package: labels, cards, validator, rules, scorer, prompt file, generator
│       ├── scripts/        kill_test, validate_cards, rules_baseline, generate_cards, build_sft, ...
│       ├── configs/        Halo YAMLs (paths are relative to the Halo root)
│       ├── serve/          vLLM on Modal for Muse Glimmer (+ adapter)
│       ├── data/handmade/  30 cards with no GOLD line, gold.jsonl, answer_key_v3.md
│       ├── tests/          18 tests; fixtures keep the authored cards with GOLD lines
│       ├── .env            your keys (copy .env.example; git-ignored)
│       └── runs/           kill-test and eval outputs (git-ignored)
├── docs/                                  # the strategy .docx: team-internal, keep it out of the repo
└── .hf_cache/                             # optional HF_HOME for large downloads
```

## 1. Clone the team repo (once)

Ask Eliot (team lead) to add your GitHub account as a collaborator on his `halo-private`, if he hasn't. Then:

```bash
cd /raid/ritvik/orion_tb/post-training
gh auth login                         # or an SSH key registered on GitHub
git clone -b work https://github.com/<eliot>/halo-private.git
cd halo-private
git remote add halo https://github.com/whitecircle/halo.git     # Halo upstream, for the competition branch tip
git fetch origin
git checkout -b ft-meta origin/ft-meta 2>/dev/null || git checkout -b ft-meta    # shared branch for this project
```

Only the team lead runs `competition/setup.sh` and moves `base_commit`. Merging Halo's `competition` tip
(`git fetch halo competition && git merge halo/competition`) is the lead's call; if the team merges, move
`base_commit` in `competition/submission.yaml` to that commit in the same change.

## 2. Unpack the project

```bash
mkdir -p projects
unzip ~/glimmer_auditor.zip -d projects/          # creates projects/glimmer_auditor/
mkdir -p ../docs && mv projects/glimmer_auditor/*.docx ../docs/ 2>/dev/null || true
```

## 3. Python environment

The project itself needs Python 3.11+ and pytest; training and serving run in Halo's image on Modal.

```bash
python3 -m venv /raid/ritvik/orion_tb/post-training/.venv
source /raid/ritvik/orion_tb/post-training/.venv/bin/activate
pip install -r projects/glimmer_auditor/requirements.txt modal
cd projects/glimmer_auditor && python -m pytest -q tests && cd ../..
```

## 4. Keys

```bash
cp projects/glimmer_auditor/.env.example projects/glimmer_auditor/.env
chmod 600 projects/glimmer_auditor/.env
nano projects/glimmer_auditor/.env               # fill HF_TOKEN and/or OPENROUTER_API_KEY first
modal token new                                   # headless: modal token set --token-id ... --token-secret ...
```

## 5. Kill test (Gate 1)

Dry run first: 2 cards x 4 samples, then it prints what the full run will cost.

```bash
cd projects/glimmer_auditor
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --dry-run 2 --price-in 0.35 --price-out 1.5
# or: python scripts/kill_test.py --preset openrouter --model meta/muse-glimmer-30b --dry-run 2
python scripts/kill_test.py --preset hf --model meta-models/Muse-Glimmer-30B --out runs/kill_glimmer_hf
```

Results land in `runs/<name>/report.md` (post that table to Discord), `report.json` and `samples.jsonl`.
Check the `finish_reason` of any answer with no box: `length` means raise `--max-tokens`.

API providers may serve Glimmer in FP8 and with their own chat template, so treat this as the Gate 1 signal.
The numbers that go into the submission come from bf16 vLLM with Halo's template (`serve/modal_vllm_glimmer.py`,
or Halo's vLLM image on this server's GPUs), which is also how the judges' `eval_command` will run.

## 6. Commit and push

```bash
cd /raid/ritvik/orion_tb/post-training/halo-private
git add projects/glimmer_auditor
git status --short                                # .env, runs/ and *.docx must NOT appear
git commit -m "Glimmer Auditor: cards, rules baseline, kill test, generator, Halo configs"
git push -u origin ft-meta
```

Personal work goes on a branch off `ft-meta` (e.g. `ritvik/kill-test`) and back in through a pull request on the
private repo. The final code must also reach the team's **public fork** before the cutoff; the lead pushes it there.
