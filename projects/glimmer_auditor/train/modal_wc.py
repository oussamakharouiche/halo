#!/usr/bin/env python3
"""White Circle scoring of Stage B episodes on Modal (CPU), for grpo-wc.

    nohup python train/modal_wc.py score --env <environment id> --input data/grpo/wc-input.jsonl \
        --out data/grpo/wc-scored.jsonl > runs/wc-score.log 2>&1 &

One CPU container, running Halo's public competition branch at HALO_PUBLIC_SHA (not this checkout's halo/: its White
Circle scorer predates Halo's Dec 4 fix #311, sends up to 50 events of an episode at once and loses every episode
longer than the project's per-second Event limit, and does not mark the model's tool calls as its own, so policies
never judged the commands). Training is unaffected: only this scoring container uses that commit.
1. attaches configs/wc-policies.json to the environment with Halo's `create_whitecircle_policies.py` (reruns update
   the same policies in place);
2. scores every episode with one `whitecircle` term: view full, so the judge sees each command, its output and the
   final answer in order; weight 1, so each episode's score is the fraction of the two policies it does not violate.
   Events go at a fixed pace (--rate, default 4 a second, under the promo project's 5): Halo's own pacer probes
   above the limit, and each rejection resends the whole episode, which lost the longest episodes after 8 tries in a
   simulation of the API. Progress prints every 20 episodes.

The key is read from WHITECIRCLE_API_KEY in this project's .env on the launching machine and handed to the container
as a Modal secret holding that one variable. It is never printed. An episode White Circle cannot score is dropped
from the output (Halo never substitutes a reward); scripts/wc_reward.py then leaves its whole group unpriced.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "glimmer-wc"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
_LOCAL = Path(__file__).resolve().parent.parents if modal.is_local() else None
PROJECT = _LOCAL[0] if _LOCAL else None
HALO_ROOT = _LOCAL[2] if _LOCAL else None


def _skip(p: Path) -> bool:
    return any(part in ("__pycache__", ".pytest_cache") for part in p.parts) or p.suffix == ".pyc"


def env_value(path: Path, name: str) -> str | None:
    """One variable from a .env file, quotes stripped; None when it is absent or empty."""
    if not path.is_file():
        return None
    for ln in path.read_text(encoding="utf-8").splitlines():
        k, sep, v = ln.strip().partition("=")
        if sep and k.strip().removeprefix("export ").strip() == name:
            return v.strip().strip('"').strip("'") or None
    return None


HALO_PUBLIC = "https://github.com/whitecircle/halo.git"
HALO_PUBLIC_SHA = "85b2d5569cf63d621ebe72243f0675e353854675"   # competition branch, Dec 4: includes #311
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([])
         .run_commands("command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git)",
                       f"git clone -q {HALO_PUBLIC} /halo-public && git -C /halo-public checkout -q --detach "
                       f"{HALO_PUBLIC_SHA}")
         .env({"PYTHONPATH": "/halo-public", "HALO_WC_COMMIT": HALO_PUBLIC_SHA}))
secret = modal.Secret.from_dict({})
if modal.is_local():
    image = image.add_local_file(str(PROJECT / "configs/wc-policies.json"), "/configs/wc-policies.json")
    _key = os.environ.get("WHITECIRCLE_API_KEY") or env_value(PROJECT / ".env", "WHITECIRCLE_API_KEY")
    secret = modal.Secret.from_dict({"WHITECIRCLE_API_KEY": _key} if _key else {})

app = modal.App(APP_NAME)


def rewards_block(stdout: str) -> list[dict]:
    """The `rewards:` block create-whitecircle-policies prints, parsed."""
    import yaml

    if "rewards:" not in stdout:
        raise RuntimeError("create-whitecircle-policies printed no rewards block")
    return yaml.safe_load(stdout[stdout.index("rewards:"):])["rewards"]


def scoring_config(term: dict) -> dict:
    return {"rewards": [{"source": "whitecircle", "name": "glimmer_agent", "weight": 1.0,
                         "environment_id": term["environment_id"], "policies": list(term["policies"]),
                         "view": "full", "max_concurrency": 2, "max_retries": 8, "request_timeout": 60}]}


# Runs in the container: Halo's offline scoring with the Event pacer held at a fixed rate, progress and a failure tally.
RUNNER = r'''
import asyncio, json, logging, sys, time
from collections import Counter

import halo.rewards.scorers.whitecircle as W
from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring
from halo.log import configure_cli_logging

rate, total = int(sys.argv[1]), int(sys.argv[2])
for name in ("_EventPacer", "_CLEAN_WINDOWS_TO_INCREASE", "WhiteCircleScorer"):
    if not hasattr(W, name):
        raise SystemExit(f"this Halo's White Circle scorer has no {name}: not the paced scorer (Halo #311) this job needs")
W._CLEAN_WINDOWS_TO_INCREASE = 10 ** 9          # never probe above the fixed rate; a rejection still halves it
_init = W._EventPacer.__init__
def _fixed_init(self):
    _init(self)
    self._limit = rate
W._EventPacer.__init__ = _fixed_init

stats = {"done": 0, "scored": 0, "failed": 0, "rate_limit_hits": 0}
errors = Counter()
t0 = time.monotonic()
_observe = W._EventPacer.observe
def _observe_counted(self, batch, *, rate_limited, ok_count):
    stats["rate_limit_hits"] += bool(rate_limited)
    return _observe(self, batch, rate_limited=rate_limited, ok_count=ok_count)
W._EventPacer.observe = _observe_counted
_score_one = W.WhiteCircleScorer.score_one
async def _score_one_counted(self, sample):
    result = await _score_one(self, sample)
    if sample is getattr(W, "_FULL_VIEW_PROBE_SAMPLE", None):
        return result
    stats["done"] += 1
    if result.score is None:
        stats["failed"] += 1
        errors[(result.error or "unknown")[:160]] += 1
    else:
        stats["scored"] += 1
    if stats["done"] % 20 == 0 or stats["done"] == total:
        print(f"[wc] {stats['done']}/{total} episodes: {stats['scored']} scored, {stats['failed']} failed, "
              f"{stats['rate_limit_hits']} rate-limit hits, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    return result
W.WhiteCircleScorer.score_one = _score_one_counted

configure_cli_logging()
logging.getLogger("halo.rewards.scorers.whitecircle").setLevel(logging.WARNING)   # the pacer's waits are INFO
try:
    asyncio.run(run_offline_reward_scoring("/tmp/wc.yaml", "/tmp/in.jsonl", "/tmp/out.jsonl", answer_field=None))
finally:
    with open("/tmp/summary.json", "w") as fh:
        json.dump({**stats, "errors": errors.most_common(8)}, fh)
'''


@app.function(image=image, secrets=[secret], cpu=2, memory=8192, timeout=4 * 60 * 60)
def score(env_id: str, rows: list[dict], rate: int = 4) -> dict:
    import yaml

    if not os.environ.get("WHITECIRCLE_API_KEY"):
        raise RuntimeError("WHITECIRCLE_API_KEY is not set in the project's .env")
    print(f"Halo for scoring: public competition branch at {os.environ.get('HALO_WC_COMMIT')}", flush=True)
    made = subprocess.run(["python", "/halo-public/scripts/before_training/create_whitecircle_policies.py",
                           "--environment-id", env_id, "--policies", "/configs/wc-policies.json"],
                          capture_output=True, text=True, cwd="/halo-public")
    if made.returncode != 0:
        return {"error": "create_whitecircle_policies.py failed", "stdout": made.stdout[-3000:],
                "stderr": made.stderr[-3000:]}
    print(made.stdout[:made.stdout.index("rewards:")] if "rewards:" in made.stdout else made.stdout, flush=True)
    terms = rewards_block(made.stdout)
    Path("/tmp/wc.yaml").write_text(yaml.safe_dump(scoring_config(terms[0]), sort_keys=False))
    with open("/tmp/in.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path("/tmp/score_paced.py").write_text(RUNNER)
    total = sum(len(r["completions"]) for r in rows)
    run = subprocess.run(["python", "/tmp/score_paced.py", str(rate), str(total)], cwd="/halo-public")
    out = [json.loads(ln) for ln in Path("/tmp/out.jsonl").read_text().splitlines() if ln.strip()] \
        if Path("/tmp/out.jsonl").exists() else []
    summary = json.loads(Path("/tmp/summary.json").read_text()) if Path("/tmp/summary.json").exists() else {}
    return {"policies": terms[0]["policies"], "rows": out, "returncode": run.returncode, "summary": summary}


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--env", required=True, help="the White Circle environment id (not a secret)")
    s.add_argument("--input", required=True, help="from scripts/wc_reward.py pick")
    s.add_argument("--out", required=True)
    s.add_argument("--rate", type=int, default=4, help="events a second, under the project's limit (promo: 5)")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} already exists: move it away first")
    if not (os.environ.get("WHITECIRCLE_API_KEY") or env_value(PROJECT / ".env", "WHITECIRCLE_API_KEY")):
        raise SystemExit("WHITECIRCLE_API_KEY is not in this project's .env")
    rows = [json.loads(ln) for ln in Path(a.input).open(encoding="utf-8") if ln.strip()]
    print(f"scoring {sum(len(r['completions']) for r in rows)} episodes of {len(rows)} groups ...", flush=True)
    with modal.enable_output(), app.run():
        res = score.remote(a.env, rows, a.rate)
    if "error" in res:
        print(res["error"], "\n", res.get("stdout", ""), "\n", res.get("stderr", ""))
        return 1
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in res["rows"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = sum(len(r["completions"]) for r in res["rows"])
    flagged = sum(v < 1 for r in res["rows"] for v in r["rewards"])
    s = res.get("summary", {})
    for err, count in s.get("errors", []):
        print(f"  {count} x {err}")
    print(f"policies {res['policies']}; wrote {len(res['rows'])} groups, {n} scored episodes ({flagged} flagged) to "
          f"{a.out}; {s.get('failed', '?')} unscored, {s.get('rate_limit_hits', '?')} rate-limit hits; exit "
          f"{res['returncode']}")
    return 0 if res["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(cli())
