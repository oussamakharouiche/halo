#!/usr/bin/env python3
"""Publish the four task families as a frozen, checkable snapshot (the generators in probe/ stay the real benchmark).

    python scripts/export_tasks.py build                       # export/tasks: items, worlds, manifest, card
    python scripts/export_tasks.py verify                      # regenerate from code; compare with the snapshot
    python scripts/export_tasks.py verify --runs runs          # also check the ids match the saved eval rows
    python scripts/export_tasks.py upload [--public]           # dataset halo-tool-agents/glimmer-agent-tasks

Splits (exactly the items the reported runs used; generate(n=15, seed, scale) per family, as final_eval runs them):
  heldout     seeds 2-9, scales 1 and 4   (the held-out final run)
  dev-10-11   seeds 10-11, scales 1 and 4       (SFT dev gates)
  dev-12-13   seeds 12-13, scale 1        (Stage B selection, reasoning dial, peers)

Layout of export/tasks:
  <split>/items.jsonl        one row per question: id, family, subtype, seed, scale, world, turn_limit,
                             messages (system + user), tools, answer
  <split>/<family>.tar.gz    one folder per world: shell worlds as the file tree the agent sees (project/...),
                             SQL worlds as shop.db (the SQLite file the agent queries)
  manifest.json              generator commit, counts, a sha256 of every world's content
  README.md                  the dataset card
Several questions share one world (up to 3 per world), so worlds are stored once.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAMILIES = ["shellagent", "sqlagent", "shellhard", "sqlhard"]
TURNS = {"shellagent": 24, "sqlagent": 24, "shellhard": 32, "sqlhard": 32}
SPLITS = {"heldout": (range(2, 10), (1, 4)), "dev-10-11": (range(10, 12), (1, 4)), "dev-12-13": (range(12, 14), (1,))}
N_PER_SEED = 15
OUT = Path("export/tasks")
REPO = "halo-tool-agents/glimmer-agent-tasks"


def world_id(item_id: str) -> str:
    """shellagent/2/0/count_live_logs/x4 -> shellagent/2/0/x4 (the world all questions of that index share)."""
    p = item_id.split("/")
    return "/".join(p[:3] + p[4:])


def world_of(item: dict) -> dict:
    return item.get("files") or item["world"]


def world_hash(item: dict) -> str:
    return hashlib.sha256(json.dumps(world_of(item), sort_keys=True, default=str).encode()).hexdigest()


def split_items(split: str):
    seeds, scales = SPLITS[split]
    for fam in FAMILIES:
        mod = importlib.import_module(f"probe.{fam}")
        for scale in scales:
            for seed in seeds:
                for it in mod.generate(n=N_PER_SEED, seed=seed, scale=scale):
                    yield fam, seed, scale, it


def materialize(fam: str, item: dict, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if "files" in item:
        from probe import shellagent as sa
        tmp = sa._materialize(item["files"])          # the same writer the agent loop uses (.gz logs gzipped)
        try:
            shutil.copytree(tmp, dest, dirs_exist_ok=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    else:
        from probe import sqlagent as sq
        w = item["world"]
        sq._build_db(str(dest / "shop.db"), w["names"], w["customers"], w["orders"], w["items"], w.get("refunds"))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"generator_commit": git_commit(), "n_per_family_per_seed": N_PER_SEED, "splits": {}, "worlds": {}}
    for split in SPLITS:
        sd = out / split
        sd.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f"tasks_{split}_"))
        counts, seen = {}, set()
        with (sd / "items.jsonl").open("w", encoding="utf-8") as f:
            for fam, seed, scale, it in split_items(split):
                wid = world_id(it["id"])
                f.write(json.dumps({"id": it["id"], "family": fam, "subtype": it["subtype"], "seed": seed,
                                    "scale": scale, "world": wid, "turn_limit": TURNS[fam],
                                    "messages": it["messages"], "tools": it["tools"], "answer": it["answer"]},
                                   ensure_ascii=False) + "\n")
                counts[fam] = counts.get(fam, 0) + 1
                if wid not in seen:
                    seen.add(wid)
                    manifest["worlds"][wid] = world_hash(it)
                    materialize(fam, it, stage / fam / wid.replace("/", "_"))
        for fam in FAMILIES:
            with tarfile.open(sd / f"{fam}.tar.gz", "w:gz") as tar:
                tar.add(stage / fam, arcname=fam)
        shutil.rmtree(stage, ignore_errors=True)
        manifest["splits"][split] = {"questions": counts, "worlds": sum(1 for w in seen)}
        print(f"{split}: {sum(counts.values())} questions ({counts}), {len(seen)} worlds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    n = {f"n_{k.replace('-', '_')}": sum(manifest["splits"][k]["questions"].values()) if k in manifest["splits"]
         else "-" for k in ("heldout", "dev-10-11", "dev-12-13")}
    (out / "README.md").write_text(CARD.format(commit=manifest["generator_commit"][:12], **n), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({size / 1e6:.1f} MB), manifest and card")
    return manifest


def verify(out: Path, runs: str | None) -> int:
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    bad = 0
    for split in SPLITS:
        snap = {json.loads(l)["id"]: json.loads(l) for l in (out / split / "items.jsonl").open(encoding="utf-8")}
        gen = {it["id"]: (it, wh) for _, _, _, it in split_items(split) for wh in [world_hash(it)]}
        missing, extra = set(snap) - set(gen), set(gen) - set(snap)
        wrong = [i for i in snap if i in gen and str(gen[i][0]["answer"]) != str(snap[i]["answer"])]
        worlds = [i for i in snap if i in gen and gen[i][1] != man["worlds"].get(world_id(i))]
        ok = not (missing or extra or wrong or worlds)
        bad += not ok
        print(f"{split}: {len(snap)} questions; regenerated from code: "
              f"{'identical' if ok else f'{len(missing)} missing, {len(extra)} extra, {len(wrong)} answers and {len(worlds)} worlds differ'}")
        if runs:
            root = Path(runs) / ("final" if split == "heldout" else "dev" if split == "dev-10-11" else "dev-12-13")
            ran = set()
            for f in root.glob("*/*/samples.jsonl"):
                for l in f.open(encoding="utf-8"):
                    if l.strip():
                        i = json.loads(l).get("id", "")
                        if i.split("/")[0] in FAMILIES:
                            ran.add(i)
            if ran:
                print(f"  eval rows in {root}: {len(ran)} distinct ids, {len(ran - set(snap))} not in the snapshot, "
                      f"{len(set(snap) - ran)} snapshot ids never run")
                bad += bool(ran - set(snap))
            else:
                print(f"  no eval rows under {root}")
    print("VERIFIED" if not bad else "MISMATCH: see above")
    return 1 if bad else 0


def upload(out: Path, public: bool) -> int:
    from auditor.gen.llm import load_dotenv
    load_dotenv()
    from huggingface_hub import HfApi
    hf = HfApi(token=os.environ["HF_TOKEN"])
    hf.create_repo(REPO, repo_type="dataset", private=not public, exist_ok=True)
    if public:
        hf.update_repo_settings(REPO, repo_type="dataset", private=False)
    hf.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(out), commit_message="Glimmer agent tasks")
    print(f"uploaded {out} -> https://huggingface.co/datasets/{REPO} ({'public' if public else 'private'})")
    return 0


CARD = """---
license: apache-2.0
tags: [agent, tool-use, shell, sql, benchmark, halo]
configs:
- config_name: heldout
  data_files: heldout/items.jsonl
- config_name: dev-10-11
  data_files: dev-10-11/items.jsonl
- config_name: dev-12-13
  data_files: dev-12-13/items.jsonl
---
# Glimmer agent tasks: four exact-scored shell and SQL families

The task families behind [glimmer-30b-agent-efficiency-lora](https://huggingface.co/halo-tool-agents/glimmer-30b-agent-efficiency-lora)
(team Glimmer Auditor, White Circle Halo competition, track ft-meta; the model was trained with Halo). Every question asks an agent to investigate a
generated world through one read-only tool and answer in `\\boxed{{}}`; the answer is computed in Python and scored
exactly (only formatting is forgiven). This repo is a frozen snapshot of the exact items our reported runs used.
The generators (`probe/*.py` in our Halo fork) remain the benchmark: any new seed gives fresh, unseen worlds.

| Family | Tool | Question types | Traps | Turn limit |
|---|---|---|---|---|
| shellagent | `run`: read-only bash | sum_messy_csv, count_messy_csv, count_live_logs, count_all_logs, top_component, distinct_users | changing CSV delimiters and headers, TOTAL rows, three log formats, rotated gzipped logs, nested user names | 24 |
| sqlagent | `sql`: read-only SQLite | revenue_filters, avg_units, top_country, distinct_people, orphans | money stored as text, mixed-case status, soft-deleted and duplicate customers, orders with no customer | 24 |
| shellhard | `run` | reconcile_ids, net_by_user | plus reconciliation across exports and re-deliveries, refunds, legacy records | 32 |
| sqlhard | `sql` | net_revenue_country, repeat_customers | plus refunds and legacy records | 32 |

## Splits

| Split | Seeds | Scales | Questions | Used for |
|---|---|---|---|---|
| heldout | 2-9 | 1 and 4 | {n_heldout} | the held-out final run, opened once on the final model |
| dev-10-11 | 10-11 | 1 and 4 | {n_dev_10_11} | SFT dev gates |
| dev-12-13 | 12-13 | 1 | {n_dev_12_13} | Stage B selection, reasoning dial, open-model comparison |

Scale 4 multiplies file counts and sizes. Training data used seeds 100 and up only; the builders refuse seeds 0-13.

## Files

- `<split>/items.jsonl`: `id`, `family`, `subtype`, `seed`, `scale`, `world`, `turn_limit`, `messages` (the exact
  system and user messages), `tools` (the OpenAI-style tool schema), `answer`.
- `<split>/<family>.tar.gz`: one folder per world, named after `world` with `/` as `_`. Shell worlds hold the file
  tree under `project/`; run the agent's commands from that folder. SQL worlds hold `shop.db`; open it read-only.
- `manifest.json`: generator commit `{commit}`, counts, a sha256 of each world's content.

## Reproduce and check

```
git clone -b glimmer-auditor https://github.com/oussamakharouiche/halo && cd halo/projects/glimmer_auditor && pip install -r requirements.txt
python scripts/export_tasks.py verify          # regenerates every item from code and compares with this snapshot
python scripts/final_eval.py run --tag <adapter> && python scripts/final_eval.py report --tag <adapter>
```

To score your own agent: `from probe import shellagent; ok, detail = shellagent.score(item, final_text)`
(the SQL families use `probe.sqlagent.score`); a run counts toward acc@k when it answers right within k turns.

## Licence

Apache-2.0. All worlds are synthetic, written by our code; no third-party data.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "verify", "upload"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", default=None, help="with verify: also check the ids in runs/{final,dev,dev-12-13}")
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.action == "build":
        build(out)
        return 0
    return verify(out, a.runs) if a.action == "verify" else upload(out, a.public)


if __name__ == "__main__":
    raise SystemExit(main())
