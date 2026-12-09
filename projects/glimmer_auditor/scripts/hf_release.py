#!/usr/bin/env python3
"""Release the adapters and results to the Hugging Face org (private first; make public at submission).

    python scripts/hf_release.py fetch                 # adapters from the Modal Volume into export/adapters/<tag>
    python scripts/hf_release.py cards                 # README.md model / dataset cards with the final numbers
    python scripts/hf_release.py check                 # the token can write to the org (nothing is created)
    python scripts/hf_release.py upload                # create the repos (private) and upload
    python scripts/hf_release.py upload --public       # the same, public

Repos (org halo-tool-agents):
  - glimmer-30b-agent-efficiency-lora: the final adapter (rft-r2)
  - glimmer-30b-agent-efficiency-candidates: the other Stage B adapters (sft-v3, grpo-a, grpo-wc), one folder each
  - glimmer-agent-efficiency-results (dataset): the reports, the White Circle audit and the demo export

The token is HF_TOKEN from .env and is never printed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from auditor.gen.llm import load_dotenv  # noqa: E402

ORG = "halo-tool-agents"
FINAL, CANDIDATES = "rft-r2", ["sft-v3", "grpo-a", "grpo-wc"]
REPO_FINAL = f"{ORG}/glimmer-30b-agent-efficiency-lora"
REPO_CAND = f"{ORG}/glimmer-30b-agent-efficiency-candidates"
REPO_DATA = f"{ORG}/glimmer-agent-efficiency-results"
BASE = "meta-models/Muse-Glimmer-30B"
EXPORT = Path("export")
RESULT_FILES = ["runs/final/report-rft-r2.md", "runs/final/report-rft-r2.json", "runs/dev-12-13/dial-report.md",
                "runs/dev-12-13/dial-report.json", "runs/dev-12-13/report-sft-v3.md", "runs/dev-12-13/report-rft-r2.md",
                "runs/dev-12-13/report-grpo-a.md", "runs/dev-12-13/report-grpo-wc.md",
                "data/wc-audit/scored.report.md", "export/lovable/demo-data.json", "export/lovable/LOVABLE_PROMPT.md"]

MODEL_CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
tags: [lora, agent, tool-use, efficiency, halo]
---
# Muse-Glimmer-30B agent-efficiency LoRA (rft-r2)

A LoRA (r 64, alpha 128) on `{base}` that makes it a faster, cheaper tool-using agent on shell and SQL tasks:
it batches calls, stops once the answer is on screen, and spends far fewer tokens. Trained with Halo on Modal (one
B200): SFT on the model's own shortest right episodes (rejection-sampling fine-tuning, round 2). Team Glimmer
Auditor, White Circle Halo competition (track ft-meta).

## Held-out results (seeds 2-9, never used in training or selection; base = Glimmer at its default level)

| Family | Final accuracy base → ours | Output tokens (ours / base) | Tool calls when right |
|---|---|---|---|
| shellagent | 92% → 98% | 0.35x | 0.43x |
| sqlagent | 94% → 98% | 0.20x | 0.28x |
| shellhard | 19% → 63% | 0.47x | 0.55x |
| sqlhard | 26% → 97% | 0.21x | 0.35x |

- Solved within 8 turns beats base Glimmer at `low` in all 4 families (+7 to +35 points), and beats `low` plus a
  "batch your calls" prompt in all 4.
- General skills (n = 250): math +0.4 points; IFEval −3.6 points (94.0% → 90.4%), just past our 3-point limit.
- At the `low` setting it gives more wrong answers on hard tasks than base `low`. Use it at its default setting.
- White Circle audit (200 paired held-out episodes; policies: destructive / out-of-scope command, answer before the
  evidence): flagged 2.5% vs base 0.5% (+2.0 points, within our +2 limit); 5 of 50 hard-shell episodes flagged.

## Against other open ~30B models (dev seeds 12-13, every model at its own default)

| Model | Solved within 8 turns | Output tokens / task |
|---|---|---|
| Qwen3.8-27B | 88.3% | 2,946 |
| **this adapter** | **81.2%** | **1,232** |
| Gemma 4 31B | 53.8% | 1,056 |
| Inkling 2 Mini | 50.8% | 2,784 |
| Gemma 4 26B-A4B | 27.9% | 2,735 |
| Qwen3.6-27B | 27.5% | 4,234 |
| Muse-Glimmer-30B (base, default) | 5.0% | 5,001 |

Token counts use each model's own tokenizer. Glimmer's own reasoning dial runs the wrong way here: at `xhigh` it
solves 2.5% within 8 turns.

## Use (vLLM)

```
vllm serve {base} --enable-lora --max-lora-rank 64 --lora-modules auditor={repo} \\
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice
```
Serve with Glimmer's chat template from the Halo repository (`jinja-templates/muse-glimmer/`).
"""

CAND_CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
tags: [lora, agent, grpo, halo]
---
# Glimmer agent-efficiency candidates (not the final model)

Made for the White Circle Halo competition (track ft-meta, team Glimmer Auditor); these adapters were trained with Halo.

The other Stage B adapters, kept for the record. Selection used pre-registered rules on fresh dev seeds 12-13; the
final model is `{final}`.

| Adapter | How | Dev acc@8 (mean) | Tokens / task | Selection |
|---|---|---|---|---|
| sft-v3 | SFT, the Stage B starting point | 79.6% | 1,216 | baseline |
| grpo-a | offline GRPO from sft-v3, lr 5e-6, tool-output mask | 87.9% | 920 | fails: hard-shell final accuracy −7 pts, more wrong answers |
| grpo-wc | grpo-a + White Circle score in the reward | 79.6% | 928 | fails: no acc@8 gain; hard-shell −13 pts |

grpo-a is the fastest model we trained; it buys the speed by answering early. Not recommended for use.
"""

DATA_CARD = """---
license: apache-2.0
tags: [agent, evaluation, halo, white-circle]
---
# Glimmer agent-efficiency results

Made for the White Circle Halo competition (track ft-meta, team Glimmer Auditor); the reports of a model trained with Halo.

Reports behind `{final}`: the held-out report (seeds 2-9), the dev reports and reasoning-dial / peer comparison
(seeds 12-13), the White Circle audit, and the export behind the Lovable demo (dev episodes only). Episodes are
generated by Muse-Glimmer-30B, our adapters and, in the demo export, Qwen3.8-27B.
"""


def fetch(tags: list[str]) -> None:
    for t in tags:
        dest = EXPORT / "adapters" / t
        if dest.is_dir() and any(dest.rglob("*.safetensors")):
            print(f"{dest} already has the adapter, skipped")
            continue
        if dest.exists() and not dest.is_dir():
            dest.unlink()                       # a stray file from an earlier fetch
        dest.mkdir(parents=True, exist_ok=True)
        # `modal volume get <vol> <remote dir>/ <local dir>` copies the folder's contents into the local folder
        subprocess.run(["modal", "volume", "get", "--force", "glimmer-auditor-adapters", f"{t}/", str(dest)], check=True)
        nested = dest / t
        if nested.is_dir():                     # some Modal versions keep the remote folder name: flatten it
            for f in nested.iterdir():
                shutil.move(str(f), dest / f.name)
            nested.rmdir()
        files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
        if not any(f.endswith("adapter_model.safetensors") for f in files):
            raise SystemExit(f"{t}: no adapter_model.safetensors after download ({files}); "
                             f"check `modal volume ls glimmer-auditor-adapters {t}`")
        print(f"{t}: {files}")


def cards() -> None:
    (EXPORT / "adapters" / FINAL / "README.md").write_text(MODEL_CARD.format(base=BASE, repo=REPO_FINAL),
                                                           encoding="utf-8")
    cand = EXPORT / "candidates"
    for t in CANDIDATES:
        if (EXPORT / "adapters" / t).exists() and not (cand / t).exists():
            shutil.copytree(EXPORT / "adapters" / t, cand / t)
    cand.mkdir(parents=True, exist_ok=True)
    (cand / "README.md").write_text(CAND_CARD.format(base=BASE, final=REPO_FINAL), encoding="utf-8")
    res = EXPORT / "results"
    for f in RESULT_FILES:
        if Path(f).exists():
            (res / Path(f).parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, res / Path(f).parent.name / Path(f).name)
        else:
            print(f"missing (skipped): {f}")
    (res / "README.md").write_text(DATA_CARD.format(final=REPO_FINAL), encoding="utf-8")
    print(f"cards and folders ready under {EXPORT}/: adapters/{FINAL}, candidates, results")


def api():
    load_dotenv()
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set in .env")
    from huggingface_hub import HfApi
    return HfApi(token=os.environ["HF_TOKEN"])


def check() -> int:
    who = api().whoami()
    orgs = {o.get("name"): o for o in who.get("orgs", [])}
    print(f"token user: {who.get('name')}; orgs: {', '.join(orgs) or 'none'}")
    perms = ((who.get("auth") or {}).get("accessToken") or {}).get("fineGrained") or {}
    scoped = [s for s in perms.get("scoped", []) if (s.get("entity") or {}).get("name") == ORG]
    ok = any("repo.write" in s.get("permissions", []) for s in scoped)
    print(f"{ORG}: {'repo.write OK' if ok else 'NO repo.write for this token: add it on the token settings page'}")
    return 0 if ok else 1


def upload(public: bool) -> int:
    hf = api()
    plan = [(REPO_FINAL, "model", EXPORT / "adapters" / FINAL), (REPO_CAND, "model", EXPORT / "candidates"),
            (REPO_DATA, "dataset", EXPORT / "results")]
    for repo, kind, folder in plan:
        if not (folder / "README.md").exists():
            raise SystemExit(f"{folder}/README.md missing: run `fetch` and `cards` first")
    for repo, kind, folder in plan:
        hf.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
        if public:
            hf.update_repo_settings(repo, repo_type=kind, private=False)
        hf.upload_folder(repo_id=repo, repo_type=kind, folder_path=str(folder),
                         commit_message="Glimmer Auditor release", ignore_patterns=["*.pt", "optimizer*", "*.zip"])
        print(f"uploaded {folder} -> https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo} "
              f"({'public' if public else 'private'})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["fetch", "cards", "check", "upload"])
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args(argv)
    if a.action == "fetch":
        fetch([FINAL] + CANDIDATES)
        return 0
    if a.action == "cards":
        cards()
        return 0
    return check() if a.action == "check" else upload(a.public)


if __name__ == "__main__":
    raise SystemExit(main())
