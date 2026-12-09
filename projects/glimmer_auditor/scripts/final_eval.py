#!/usr/bin/env python3
"""Final evaluation, as pre-registered on Dec 7: base Glimmer, its free settings, two prompt controls and the trained
adapter, on held-out worlds, all from one serving stack.

    python scripts/final_eval.py check --tag sft-v2          # glimmer and auditor are served, auditor IS sft-v2, both
                                                             # answer; exits 1 on a wrong adapter (an old warm container)
    python scripts/final_eval.py run --dev --tag sft-v1      # dev gate on fresh seeds 10-11 (never the held-out set)
    python scripts/final_eval.py report --dev --tag sft-v1
    python scripts/final_eval.py run --part base             # base rows on the held-out seeds: needed for any final model
    python scripts/final_eval.py run --part trained --tag <final adapter>
    python scripts/final_eval.py report --tag <final adapter>
    python scripts/final_eval.py run --dry-run --tag sft-v1  # a few items of seed 1: an end-to-end test of the plumbing

Design (fixed before any trained-model result; amended Dec 7, 21:15 IST to keep the held-out seeds for the final model):
  items     held-out seeds 2-9 (training used 100 and up), 15 items per family per seed, scales 1 and 4,
            3 samples per item (sampling seeds 1000-1002), temperature 0.7. They are run once, for the final model.
  settings  base default, base low, base default + batch prompt, base low + batch prompt (the "base" part, which does
            not depend on the adapter, so it is run once and kept), and trained default, trained low (the "trained"
            part, one folder per adapter tag). The batch prompt is the sampling suffix the training data was drawn with.
  turns     24 for shellagent and sqlagent, 32 for shellhard and sqlhard; acc@B for smaller B comes from the same run.
  checks    T1, T2, T4, the Plan B claims and T5 (same effort; registered Dec 8, 10:05 IST), per family, on both scales pooled, with each scale's point estimate beside
            it; paired 95% intervals from a bootstrap over worlds. A claim passes on its point estimate, as registered;
            the interval says whether it is clear of noise. T4's accuracy claim is a tie when its interval holds 0.
  T3        general (MATH-500 numeric and IFEval, 250 each, seed 0) and tools (toolargs and precise, 40 x 2), trained
            default vs base default, in the adapter's folder.
  dev gate  --dev: seeds 10-11, scale 1, 15 items per family per seed, 2 samples; base default, base low, base low +
            batch, and both trained settings; general check on 100 items per set (seed 1). For decisions only.

`report` prints nothing until the adapter's own rows exist, so the base results on the held-out seeds stay unseen
until the final model is fixed. Every job saves each episode as it ends; a job whose server stops answering (a dropped
connection looks the same) waits --wait seconds and resumes on its own, up to --restarts times; the same command
resumes after that.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auditor.gen.llm import PRESETS, require_local_url  # noqa: E402
from probe import shellagent, shellhard, sqlagent, sqlhard  # noqa: E402
from probe.client import chat  # noqa: E402
from scripts.budget_report import commit_stats  # noqa: E402

MODULES = {"shellagent": shellagent, "sqlagent": sqlagent, "shellhard": shellhard, "sqlhard": sqlhard}
FAMILY_ORDER = ["shellagent", "sqlagent", "shellhard", "sqlhard"]
JOBS = {  # name: (families, max turns, world scale)
    "easy_s1": (("shellagent", "sqlagent"), 24, 1),
    "hard_s1": (("shellhard", "sqlhard"), 32, 1),
    "easy_s4": (("shellagent", "sqlagent"), 24, 4),
    "hard_s4": (("shellhard", "sqlhard"), 32, 4),
}
T3_JOBS = ("general", "tools")
ALL_JOBS = list(JOBS) + list(T3_JOBS)
BUDGETS = [4, 6, 8, 12, 16, 24, 32]
BASE_MODEL = "glimmer"
BASE_SETTINGS = [("base default", f"local:{BASE_MODEL}"), ("base low", f"local:{BASE_MODEL}@low"),
                 ("base default + batch", f"local:{BASE_MODEL}+batch"),
                 ("base low + batch", f"local:{BASE_MODEL}@low+batch")]
DEV_BASE = ("base default", "base low", "base low + batch")
# Exploratory, dev seeds only (registered Dec 8, 23:30 IST in claude/stage-b-2026-12-08.md): the rest of Glimmer's free
# reasoning dial (low, medium, high = default, xhigh), so the report can place the adapter against every level.
DIAL_SETTINGS = [("base medium", f"local:{BASE_MODEL}@medium"), ("base xhigh", f"local:{BASE_MODEL}@xhigh")]
# An untuned open peer at its own default, served by its own app (GLIMMER_PEER=qwen). Dev seeds only, for the demo.
PEERS = {"qwen": "Qwen3.8-27B", "qwen36": "Qwen3.6-27B", "gemma4": "Gemma 4 31B", "gemma4moe": "Gemma 4 26B-A4B",
         "inkling": "Inkling 2 Mini"}   # keys = GLIMMER_PEER in serve/modal_vllm_glimmer.py = served model name
MAIN_APP = "glimmer-auditor-vllm"


def peer_app(key: str) -> str:
    return "glimmer-peer-vllm" if key == "qwen" else f"glimmer-peer-{key}"


def peer_part(key: str) -> str:
    """Rows of the peer live in <root>/peer (Qwen3.8, the first one) or <root>/peer-<key>."""
    return "peer" if key == "qwen" else f"peer-{key}"


def use_peer_server(key: str = "qwen") -> str:
    """Point local: targets (this process and its jobs) at the peer app's URL, made from the main app's URL."""
    from auditor.gen import llm
    app = peer_app(key)
    url = os.environ.get("PEER_BASE_URL") or os.environ.get("LOCAL_BASE_URL", "").replace(MAIN_APP, app)
    if app not in url:
        raise SystemExit(f"cannot make the peer URL: LOCAL_BASE_URL does not name {MAIN_APP}; set PEER_BASE_URL")
    os.environ["LOCAL_BASE_URL"] = url
    llm.PRESETS["local"]["base_url"] = url
    globals()["PRESETS"]["local"]["base_url"] = url
    return url
MODES = {  # mode: (seeds, items per family per seed, samples, agent jobs, base settings, general n and seed, tools)
    "final": (None, None, None, list(JOBS), [n for n, _ in BASE_SETTINGS], (250, 0), True),
    "dev": ("10-11", 15, 2, ["easy_s1", "hard_s1"], list(DEV_BASE), (100, 1), False),
    "dry": ("1", 4, 1, ["easy_s1"], [n for n, _ in BASE_SETTINGS], (5, 0), True),
}


def trained_settings(trained: str = "auditor") -> list[tuple[str, str]]:
    return [("trained default", f"local:{trained}"), ("trained low", f"local:{trained}@low")]


def settings(trained: str = "auditor") -> list[tuple[str, str]]:
    return BASE_SETTINGS + trained_settings(trained)


# Every pre-registered claim on the agent families: (id, claim, setting, baseline, statistic, budget, mode, threshold, op)
CHECKS = [
    ("T1", "acc@24 at least base default's", "trained default", "base default", "acc", 24, "diff", 0.0, ">="),
    ("T1", "output tokens per task at most half of base default's", "trained default", "base default", "tok", None,
     "ratio", 0.5, "<="),
    ("T1", "calls when right at most half of base default's", "trained default", "base default", "calls", None,
     "ratio", 0.5, "<="),
    ("T2", "acc@8 at least base low's", "trained default", "base low", "acc", 8, "diff", 0.0, ">="),
    ("Plan B", "acc@6 at least base low's + 10 points", "trained default", "base low", "acc", 6, "diff", 0.10, ">="),
    ("Plan B", "output tokens per task no higher than base low's", "trained default", "base low", "tok", None, "diff",
     0.0, "<="),
    ("Plan B", "trained low beats base low at acc@4", "trained low", "base low", "acc", 4, "diff", 0.0, ">"),
    ("Plan B", "trained low beats base low at acc@6", "trained low", "base low", "acc", 6, "diff", 0.0, ">"),
    ("Plan B", "acc@24 within 3 points of base default", "trained default", "base default", "acc", 24, "diff", -0.03,
     ">="),
    ("Plan B", "acc@24 within 3 points of base low", "trained default", "base low", "acc", 24, "diff", -0.03, ">="),
    ("T4", "acc@8 at least base low + batch prompt's", "trained default", "base low + batch", "acc", 8, "diff", 0.0,
     ">="),
    ("T4", "output tokens per task no higher than base low + batch prompt's", "trained default", "base low + batch",
     "tok", None, "diff", 0.0, "<="),
    # T5, registered Dec 8, 10:05 IST (claude/final-eval-protocol-2026-12-07.md), before any held-out trained row:
    # same effort. A family passes when all three hold; the claim holds in at least T5_FAMILIES of the 4 families.
    ("T5", "acc@6 at least base low's", "trained low", "base low", "acc", 6, "diff", 0.0, ">="),
    ("T5", "acc@8 at least base low's", "trained low", "base low", "acc", 8, "diff", 0.0, ">="),
    ("T5", "wrong-answer rate at most base low's + 5 points", "trained low", "base low", "wrong", None, "diff", 0.05,
     "<="),
]
T5_FAMILIES = 3


# ----------------------------------------------------------------------------------------------------------- plan

def mode_of(a) -> str:
    return "dry" if getattr(a, "dry_run", False) else "dev" if getattr(a, "dev", False) else "final"


DEV_SEEDS = "10-11"


def dev_seeds(a) -> str:
    """The dev gate's seeds: 10-11 by default; --dev-seeds picks fresh ones (10-99 only: 0-9 are held out, 100 and
    up are training seeds)."""
    spec = getattr(a, "dev_seeds", None) or DEV_SEEDS
    bad = [s for s in _seeds(spec) if not 10 <= s <= 99]
    if bad:
        raise SystemExit(f"--dev-seeds {spec}: {bad} are not dev seeds (10-99); 0-9 are held out, 100+ are training")
    return spec


def root_of(a) -> Path:
    if a.out:
        return Path(a.out)
    if mode_of(a) == "dev" and dev_seeds(a) != DEV_SEEDS:   # fresh dev seeds keep their own base and adapter rows
        return Path("runs/dev-" + dev_seeds(a).replace(",", "_"))
    return Path({"final": "runs/final", "dev": "runs/dev", "dry": "runs/final_dry"}[mode_of(a)])


def _seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, dash, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi) + 1)) if dash else [int(lo)]
    return out


def mode_params(a) -> dict:
    seeds, n, k, jobs, base, (gen_n, gen_seed), tools = MODES[mode_of(a)]
    if mode_of(a) == "dev":
        seeds = dev_seeds(a)
        if getattr(a, "dev_scale4", False):   # the same dev items in 4x bigger worlds, as the final run also has
            jobs = jobs + ["easy_s4", "hard_s4"]
    return {"seeds": seeds or a.seeds, "n": n or a.n, "k": k or a.k, "jobs": jobs, "base": base, "gen_n": gen_n,
            "gen_seed": gen_seed, "tools": tools}


def units(a) -> list[tuple[str, str]]:
    """(part, job) pairs to run: part is "base" or the adapter tag; T3 jobs live in the adapter's part."""
    p = mode_params(a)
    out = []
    if a.part in ("dial", "peer"):
        if mode_of(a) != "dev":
            raise SystemExit(f"--part {a.part} runs on dev seeds only (--dev): the held-out seeds 0-9 never see it")
        out += [(a.part if a.part == "dial" else peer_part(getattr(a, "peer", "qwen")), j) for j in p["jobs"]]
    if a.part in ("all", "base"):
        out += [("base", j) for j in p["jobs"]]
    if a.part in ("all", "trained"):
        out += [(a.tag, j) for j in p["jobs"]] + [(a.tag, "general")] + ([(a.tag, "tools")] if p["tools"] else [])
    if a.only:
        keep = {j for j in a.only.split(",") if j}
        bad = keep - set(ALL_JOBS)
        if bad:
            raise SystemExit(f"unknown job {sorted(bad)}: use {', '.join(ALL_JOBS)}")
        out = [u for u in out if u[1] in keep]
    return out


def unit_dir(a, part: str, job: str) -> Path:
    return root_of(a) / part / job


def unit_targets(a, part: str, job: str) -> list[str]:
    if job in T3_JOBS:
        return [f"local:{BASE_MODEL}", f"local:{a.trained}"]
    if part == "base":
        names = mode_params(a)["base"]
        return [t for n, t in BASE_SETTINGS if n in names]
    if part == "dial":
        return [t for _, t in DIAL_SETTINGS]
    if part.startswith("peer"):
        return [f"local:{getattr(a, 'peer', 'qwen')}"]
    return [t for _, t in trained_settings(a.trained)]


def unit_cmd(a, part: str, job: str) -> list[str]:
    p, dry, out = mode_params(a), mode_of(a) == "dry", str(unit_dir(a, part, job))
    targets = unit_targets(a, part, job)
    if job == "general":
        cmd = [sys.executable, str(ROOT / "scripts" / "general_check.py"), "--targets", *targets, "--out", out,
               "--workers", str(a.t3_workers), "--n", str(p["gen_n"]), "--seed", str(p["gen_seed"])]
        return cmd + ([] if dry else ["--resume"])
    if job == "tools":
        cmd = [sys.executable, str(ROOT / "scripts" / "weakness_scan.py"), "--targets", *targets, "--families",
               "toolargs,precise", "--n", "40", "-k", "2", "--seed", "0", "--workers", str(a.t3_workers), "--out", out]
        return cmd + (["--dry-run"] if dry else ["--resume"])
    fams, turns, scale = JOBS[job]
    cmd = [sys.executable, str(ROOT / "scripts" / "weakness_scan.py"), "--targets", *targets,
           "--families", ",".join(fams), "--seeds", p["seeds"], "--n", str(p["n"]), "-k", str(p["k"]),
           "--scale", str(scale), "--max-turns", str(turns), "--workers", str(a.workers), "--out", out]
    return cmd + (["--dry-run"] if dry else ["--resume"])


def expected(a, part: str, job: str) -> int:
    p, dry = mode_params(a), mode_of(a) == "dry"
    if job == "general":
        return 2 * 2 * p["gen_n"]
    if job == "tools":
        return 2 * 2 * 4 if dry else 2 * 2 * 40 * 2
    return len(JOBS[job][0]) * len(_seeds(p["seeds"])) * p["n"] * p["k"] * len(unit_targets(a, part, job))


def progress(d: Path) -> tuple[int, int]:
    """(finished episodes, API errors) saved so far in a job folder (weakness_scan marks an error in "detail",
    general_check in "error")."""
    src = d / "samples.jsonl" if (d / "samples.jsonl").exists() else d / "samples.partial.jsonl"
    if not src.exists():
        return 0, 0
    done = errors = 0
    with src.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                if '"detail": "ERROR' in ln or '"error": "' in ln:
                    errors += 1
                else:
                    done += 1
    return done, errors


# --------------------------------------------------------------------------------------------------------- server

def _get(url: str, key: str, timeout: int) -> tuple[int, object]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]
    except Exception as e:  # noqa: BLE001  (network, DNS, timeout)
        return 0, f"{type(e).__name__}: {e}"


def served_models(timeout: int = 1800) -> tuple[int, dict]:
    """(HTTP status, {model id: model card}) from the server's /models (vLLM lists a LoRA with its path as "root")."""
    base = PRESETS["local"]["base_url"].rstrip("/")
    code, body = _get(base + "/models", os.environ.get(PRESETS["local"]["key_env"], ""), timeout)
    cards = {m.get("id"): m for m in body.get("data", [])} if code == 200 and isinstance(body, dict) else {}
    return code, cards


def adapter_matches(root: str | None, tag: str) -> bool | None:
    """True/False when the served adapter's path names the tag; None when the server does not say."""
    if not root:
        return None
    return root.rstrip("/").split("/")[-1] == tag


def check(a) -> int:
    require_local_url(["local:"])
    base = PRESETS["local"]["base_url"].rstrip("/")
    key = os.environ.get(PRESETS["local"]["key_env"], "")
    if not key:
        raise SystemExit(f"{PRESETS['local']['key_env']} is not set in .env")
    print("asking the server for its models (a cold start loads the model first, which can take 10-15 minutes) ...",
          flush=True)
    code, cards = served_models()
    if code != 200:
        print(f"the server answered {code}")
        return 1
    print(f"served models: {', '.join(cards)}")
    if a.part == "peer":
        return peer_check(base, key, cards, a.peer)
    missing = [m for m in (BASE_MODEL, a.trained) if m not in cards]
    if missing:
        print(f"MISSING: {', '.join(missing)}. Deploy with the adapter: GLIMMER_ADAPTER=<run> modal deploy "
              f"serve/modal_vllm_glimmer.py")
        return 1
    root = cards[a.trained].get("root")
    print(f"{a.trained} is the adapter at {root}" if root else f"{a.trained}: the server does not say which adapter")
    if adapter_matches(root, a.tag) is False:
        print(f"WRONG ADAPTER: the server's {a.trained} is {root}, not {a.tag}. A container from an older deployment is "
              f"probably still warm (see `modal container list`). Stop it with `modal app stop glimmer-auditor-vllm`, "
              f"redeploy with GLIMMER_ADAPTER={a.tag}, and check again; or pass the right --tag")
        return 1
    q = "A box holds 17 red and 25 blue marbles. How many marbles are in the box? Answer as \\boxed{n}."
    for m in (BASE_MODEL, a.trained):
        r = chat(base, key, {"model": m, "messages": [{"role": "user", "content": q}], "max_tokens": 2048,
                             "temperature": 0}, timeout=900)
        if "error" in r:
            print(f"{m}: ERROR {r['error'][:200]}")
            return 1
        msg, u = r["choices"][0]["message"], r.get("usage") or {}
        print(f"{m}: {str(msg.get('content') or '').strip()[:80]!r}  ({u.get('completion_tokens')} output tokens)")
    print("both answer: ready for `python scripts/final_eval.py run`")
    return 0


def peer_check(base: str, key: str, cards: dict, peer: str = "qwen") -> int:
    """The peer must answer AND make a parsed tool call, or every agent episode would fail on the parser."""
    PEER_MODEL = peer
    if PEER_MODEL not in cards:
        print(f"MISSING: {PEER_MODEL}. Deploy with GLIMMER_PEER={peer} modal deploy serve/modal_vllm_glimmer.py")
        return 1
    tool = {"type": "function", "function": {"name": "run", "description": "Run a shell command; returns stdout.",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}
    r = chat(base, key, {"model": PEER_MODEL, "tools": [tool], "tool_choice": "auto", "max_tokens": 4096,
                         "temperature": 0, "messages": [{"role": "user", "content":
                         "How many lines does /etc/hosts have? Use the tool."}]}, timeout=900)
    if "error" in r:
        print(f"{PEER_MODEL}: ERROR {r['error'][:200]}")
        return 1
    msg, u = r["choices"][0]["message"], r.get("usage") or {}
    tcs = msg.get("tool_calls") or []
    args = tcs[0]["function"].get("arguments", "") if tcs else ""
    try:
        ok = bool(tcs) and "cmd" in json.loads(args or "{}")
    except ValueError:
        ok = False
    print(f"{PEER_MODEL}: tool call {args[:80]!r}  reasoning {'yes' if msg.get('reasoning_content') or msg.get('reasoning') else 'no'}"
          f"  ({u.get('completion_tokens')} output tokens)")
    if not ok:
        print(f"NO PARSED TOOL CALL. content: {str(msg.get('content') or '')[:200]!r}. Try another parser: "
              f"PEER_TOOL_PARSER=hermes GLIMMER_PEER={peer} modal deploy serve/modal_vllm_glimmer.py")
        return 1
    print("peer makes tool calls: ready for `python scripts/final_eval.py run --dev --part peer ...`")
    return 0


# ----------------------------------------------------------------------------------------------------------- run

def stop_children(procs: list, grace: float = 10.0) -> None:
    """Stop every job: pass on the interrupt, give them `grace` seconds, then kill what is left. A second Ctrl-C
    kills at once. No job may outlive this process (orphaned jobs keep spending GPU time without saving anything)."""
    import signal
    try:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        end = time.time() + grace
        while time.time() < end and any(p.poll() is None for p in procs):
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait()


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def run(a) -> int:
    import signal
    signal.signal(signal.SIGTERM, _raise_interrupt)   # `kill <pid>` stops the jobs too, like Ctrl-C
    require_local_url(["local:"])
    todo = units(a)
    if not todo:
        raise SystemExit("nothing to run")
    if any(part not in ("base", "dial") and not part.startswith("peer") for part, _ in todo):   # no adapter needed
        code, cards = served_models()
        ok = adapter_matches((cards.get(a.trained) or {}).get("root"), a.tag)
        if code == 200 and a.trained not in cards:
            raise SystemExit(f"the server does not serve {a.trained}: deploy with GLIMMER_ADAPTER={a.tag}")
        if ok is False:
            raise SystemExit(f"the server's {a.trained} is {cards[a.trained]['root']}, not {a.tag}: redeploy with "
                             f"GLIMMER_ADAPTER={a.tag}, or pass the right --tag")
        if ok is None:
            print(f"note: could not confirm that {a.trained} is {a.tag} (HTTP {code}); results go under {a.tag}")
    name = {u: f"{u[0]}/{u[1]}" for u in todo}
    procs, restarts, results, pending = {}, defaultdict(int), {}, {}
    dry = mode_of(a) == "dry"

    def start(u) -> None:
        d = unit_dir(a, *u)
        d.mkdir(parents=True, exist_ok=True)
        log = (d / "log.txt").open("a", encoding="utf-8")
        cmd = unit_cmd(a, *u)
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd[1:])}\n")
        log.flush()
        procs[u] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log)

    for u in todo:
        start(u)
    print(f"[{mode_of(a)}] started {', '.join(name[u] for u in todo)} ({sum(expected(a, *u) for u in todo):,} "
          f"episodes; logs in {root_of(a)}/<part>/<job>/log.txt). Progress every {a.every} s; Ctrl-C stops, and the "
          f"same command resumes.", flush=True)
    last = time.time()
    try:
        while procs or pending:
            time.sleep(2)
            for u, at in list(pending.items()):
                if time.time() >= at:
                    del pending[u]
                    start(u)
            for u, (p, log) in list(procs.items()):
                rc = p.poll()
                if rc is None:
                    continue
                log.close()
                del procs[u]
                done, errors = progress(unit_dir(a, *u))
                can_retry = not dry and restarts[u] < a.restarts
                if rc == 0 and errors and can_retry:
                    restarts[u] += 1
                    print(f"{name[u]}: finished with {errors} API errors; running those episodes again", flush=True)
                    start(u)
                    continue
                if rc == 2 and can_retry:   # the server stopped answering: a wifi drop, or a cold start that took long
                    restarts[u] += 1
                    print(f"{name[u]}: the server stopped answering; resuming in {a.wait} s "
                          f"(retry {restarts[u]} of {a.restarts})", flush=True)
                    pending[u] = time.time() + a.wait
                    continue
                results[u] = (rc, done, errors)
                print(f"{name[u]}: {'finished' if rc == 0 else 'STOPPED' if rc == 2 else f'exited with {rc}'} "
                      f"({done:,} episodes, {errors} API errors)", flush=True)
            if time.time() - last >= a.every:
                last = time.time()
                cells = []
                for u in todo:
                    done, errors = progress(unit_dir(a, *u))
                    cells.append(f"{name[u]} {done:,}/{expected(a, *u):,}" + (f" ({errors} err)" if errors else "")
                                 + (" (waiting to resume)" if u in pending else ""))
                print(time.strftime("%H:%M ") + " | ".join(cells), flush=True)
    except KeyboardInterrupt:
        stop_children([p for p, _ in procs.values()])
        print("\nstopped (every job with it). Finished episodes are saved: run the same command to resume.")
        return 130
    stopped = [u for u, (rc, _, _) in results.items() if rc == 2]
    crashed = [u for u, (rc, _, _) in results.items() if rc not in (0, 2)]
    for u in crashed:
        tail = (unit_dir(a, *u) / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print(f"\n--- last lines of {name[u]}/log.txt ---\n" + "\n".join(tail))
    if stopped:
        print(f"\n{', '.join(name[u] for u in stopped)} stopped: the server stopped answering. Check it with "
              f"`python scripts/final_eval.py check` (redeploy if it is gone), then run the same command again.")
    if stopped or crashed:
        return 2
    has_trained = any(part not in ("base", "dial") and not part.startswith("peer") for part, _ in todo)
    if any(part == "dial" or part.startswith("peer") for part, _ in todo) and not has_trained:
        print(f"\nall jobs finished. Next: python scripts/dial_report.py --root {root_of(a)} --tags <adapter tags>")
        return 0
    flags = " --dry-run" if dry else " --dev" if mode_of(a) == "dev" else ""
    if mode_of(a) == "dev":
        flags += (f" --dev-seeds {dev_seeds(a)}" if dev_seeds(a) != DEV_SEEDS else "") + \
            (" --dev-scale4" if getattr(a, "dev_scale4", False) else "")
    print("\nall jobs finished." + (f" Next: python scripts/final_eval.py report{flags} --tag {a.tag}" if has_trained
                                    else " The base rows stay unreported until an adapter's rows exist."))
    return 0


# -------------------------------------------------------------------------------------------------------- report

def _is_error(r: dict) -> bool:
    return str(r.get("detail", "")).startswith("ERROR")


def load(a) -> tuple[list[dict], list[str], int]:
    """Rows of the base part and of the adapter's part, labelled by setting; and how many adapter rows there are."""
    p = mode_params(a)
    label = {t: n for n, t in BASE_SETTINGS if n in p["base"]}
    label.update({t: n for n, t in trained_settings(a.trained)})
    rows, notes, trained_rows = [], [], 0
    for part in ("base", a.tag):
        for job in p["jobs"]:
            _, turns, scale = JOBS[job]
            d = unit_dir(a, part, job)
            src = d / "samples.jsonl"
            if not src.exists():
                if (d / "samples.partial.jsonl").exists():
                    src = d / "samples.partial.jsonl"
                    notes.append(f"{part}/{job}: not finished; read from samples.partial.jsonl")
                else:
                    notes.append(f"{part}/{job}: no results yet")
                    continue
            for ln in src.open(encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("target") in label and (part == "base") == r["target"].startswith(f"local:{BASE_MODEL}"):
                        r["_setting"], r["_scale"], r["_turns"] = label[r["target"]], scale, turns
                        r["_family"] = r["id"].split("/")[0]
                        r["_world"] = "/".join(r["id"].split("/")[:3]) + f"@x{scale}"
                        rows.append(r)
                        trained_rows += part != "base"
    return rows, notes, trained_rows


def _ran_out(r: dict) -> bool:
    return "turns exhausted" in str(r.get("detail", ""))


def episode_vec(r: dict) -> list[float]:
    """[n, tokens, right, calls when right, ok within each budget, wrong] for one finished episode. Wrong = a final
    answer that is not right (the same as the tables' "wrong": not right and not out of turns)."""
    ag = r.get("agent") or {}
    turns = ag.get("turns", 99)
    ok = bool(r["ok"])
    return [1.0, float(ag.get("completion_tokens") or 0), float(ok), float(ag.get("commands") or 0) if ok else 0.0] + \
        [float(ok and turns <= b) for b in BUDGETS] + [float(not ok and not _ran_out(r))]


def _sum(vecs) -> list[float]:
    return [sum(col) for col in zip(*vecs)] if vecs else [0.0] * (5 + len(BUDGETS))


def stat(v: list[float], kind: str, budget: int | None) -> float:
    n, tok, right, calls = v[:4]
    if kind == "acc":
        return v[4 + BUDGETS.index(budget)] / n if n else math.nan
    if kind == "wrong":
        return v[4 + len(BUDGETS)] / n if n else math.nan
    if kind == "tok":
        return tok / n if n else math.nan
    return calls / right if right else math.nan


def cell_metrics(rs: list[dict], max_turns: int) -> dict:
    good = [r for r in rs if not _is_error(r)]
    if not good:
        return {"n": 0, "api_errors": len(rs)}
    n = len(good)
    right = [r for r in good if r["ok"]]
    ran_out = sum(1 for r in good if not r["ok"] and _ran_out(r))
    cpt = [c for r in good for c in (r.get("agent") or {}).get("calls_per_turn") or []]
    calls = sum(float((r.get("agent") or {}).get("commands") or 0) for r in good)
    refused = sum(float((r.get("agent") or {}).get("refused") or 0) for r in good)
    seen_fail = fails = 0
    for r in good:
        if r["ok"] or not r.get("agent"):
            continue
        fam = r["id"].split("/")[0]
        gold = r.get("answer") or MODULES[fam].answer_for(r["id"])
        fails += 1
        seen_fail += commit_stats(fam, r["agent"].get("transcript") or [], gold)[0] if gold is not None else 0
    turns_of = [(r.get("agent") or {}).get("turns", 99) for r in good]
    return {
        "n": n, "api_errors": len(rs) - n,
        "acc": {b: sum(1 for r, t in zip(good, turns_of) if r["ok"] and t <= b) / n for b in BUDGETS if b <= max_turns},
        "right": len(right), "wrong": n - len(right) - ran_out, "ran_out": ran_out,
        "calls_right": st.mean(float(r["agent"]["commands"]) for r in right if r.get("agent")) if right else None,
        "tokens": st.mean(float((r.get("agent") or {}).get("completion_tokens") or 0) for r in good),
        "multi_call_turns": sum(1 for c in cpt if c >= 2) / len(cpt) if cpt else None,
        "refused": refused / calls if calls else None,
        "seen_in_failures": [seen_fail, fails],
    }


def _pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0%}"


def metrics_table(rows: list[dict], scales: tuple[int, ...], order: list[str]) -> tuple[list[str], dict]:
    head = ["family", "setting", "n"] + [f"acc@{b}" for b in BUDGETS] + [
        "right / wrong / ran out", "calls when right", "output tokens / task", "2+ call turns", "refused calls",
        "answer seen in failures", "api errors"]
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out = {}
    for fam in FAMILY_ORDER:
        max_turns = 32 if fam in ("shellhard", "sqlhard") else 24
        for s in order:
            rs = [r for r in rows if r["_family"] == fam and r["_setting"] == s and r["_scale"] in scales]
            if not rs:
                continue
            m = cell_metrics(rs, max_turns)
            out[f"{fam}|{s}"] = m
            if not m["n"]:
                L.append(f"| {fam} | {s} | 0 | " + " | ".join(["-"] * (len(head) - 4)) + f" | {m['api_errors']} |")
                continue
            sf = m["seen_in_failures"]
            L.append("| " + " | ".join(
                [fam, s, str(m["n"])] + [_pct(m["acc"].get(b)) if b in m["acc"] else "" for b in BUDGETS] +
                [f"{m['right']} / {m['wrong']} / {m['ran_out']}",
                 f"{m['calls_right']:.1f}" if m["calls_right"] is not None else "-", f"{m['tokens']:,.0f}",
                 _pct(m["multi_call_turns"]), "-" if m["refused"] is None else f"{m['refused']:.1%}",
                 f"{sf[0]}/{sf[1]}", str(m["api_errors"])]) + " |")
    return L, out


def world_vectors(rows: list[dict]) -> dict:
    """(family, world) -> setting -> summed episode vector, over finished episodes."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not _is_error(r):
            acc[(r["_family"], r["_world"])][r["_setting"]].append(episode_vec(r))
    return {w: {s: _sum(v) for s, v in by.items()} for w, by in acc.items()}


def compare(wv: dict, fam: str, A: str, B: str, kind: str, budget, mode: str, iters: int, seed: int = 0,
            scale: int | None = None) -> dict:
    keys = sorted(w for w, by in wv.items() if w[0] == fam and A in by and B in by
                  and (scale is None or w[1].endswith(f"@x{scale}")))
    if not keys:
        return {}

    def val(ks):
        a = stat(_sum(wv[k][A] for k in ks), kind, budget)
        b = stat(_sum(wv[k][B] for k in ks), kind, budget)
        if mode == "diff":
            return a - b, a, b
        return (a / b if b else math.nan), a, b

    point, va, vb = val(keys)
    if not iters:
        return {"point": point, "a": va, "b": vb, "worlds": len(keys)}
    rng = random.Random(seed)
    sims = sorted(x for x in (val([rng.choice(keys) for _ in keys])[0] for _ in range(iters)) if not math.isnan(x))
    lo, hi = (sims[int(0.025 * len(sims))], sims[max(int(0.975 * len(sims)) - 1, 0)]) if sims else (math.nan, math.nan)
    return {"point": point, "a": va, "b": vb, "lo": lo, "hi": hi, "worlds": len(keys)}


def verdict(c: dict, thr: float, op: str, tie_check: bool) -> str:
    p, lo, hi = c["point"], c.get("lo", math.nan), c.get("hi", math.nan)
    if math.isnan(p):
        return "n/a"
    passes = p > thr if op == ">" else p >= thr if op == ">=" else p <= thr
    if op in (">", ">="):
        clear = (lo > thr if op == ">" else lo >= thr) if passes else hi < thr
    else:
        clear = hi <= thr if passes else lo > thr
    if tie_check and lo <= 0 <= hi:
        return "TIE (interval holds 0)"
    return ("PASS" if passes else "FAIL") + ("" if clear else " (within noise)")


def _fmt(kind: str, x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.0%}" if kind in ("acc", "wrong") else f"{x:,.0f}" if kind == "tok" else f"{x:.1f}"


def _fmt_cmp(kind: str, mode: str, c: dict, with_ci: bool = True) -> str:
    if not c or math.isnan(c["point"]):
        return "-"
    if mode == "ratio":
        s = f"{c['point']:.2f}x"
        return s + (f" ({c['lo']:.2f}-{c['hi']:.2f})" if with_ci and "lo" in c else "")
    if kind in ("acc", "wrong"):
        s = f"{c['point'] * 100:+.1f} pts"
        return s + (f" ({c['lo'] * 100:+.1f} to {c['hi'] * 100:+.1f})" if with_ci and "lo" in c else "")
    s = f"{c['point']:+,.0f}"
    return s + (f" ({c['lo']:+,.0f} to {c['hi']:+,.0f})" if with_ci and "lo" in c else "")


def checks_section(rows: list[dict], iters: int) -> tuple[list[str], list[dict]]:
    wv = world_vectors(rows)
    fams = [f for f in FAMILY_ORDER if any(w[0] == f for w in wv)]
    L = ["| check | claim | family | trained | baseline | difference (95% interval) | scale 1 | scale 4 | verdict |",
         "|---|---|---|---|---|---|---|---|---|"]
    out, summary = [], []
    for cid, claim, A, B, kind, budget, mode, thr, op in CHECKS:
        verdicts = {}
        for fam in fams:
            c = compare(wv, fam, A, B, kind, budget, mode, iters)
            if not c:
                continue
            per = [compare(wv, fam, A, B, kind, budget, mode, 0, scale=s) for s in (1, 4)]
            v = verdict(c, thr, op, tie_check=(cid == "T4" and kind == "acc"))
            verdicts[fam] = v
            L.append(f"| {cid} | {claim} | {fam} | {_fmt(kind, c['a'])} | {_fmt(kind, c['b'])} | "
                     f"{_fmt_cmp(kind, mode, c)} | {_fmt_cmp(kind, mode, per[0], False)} | "
                     f"{_fmt_cmp(kind, mode, per[1], False)} | {v} |")
            out.append({"check": cid, "claim": claim, "family": fam, "setting": A, "baseline": B, **c,
                        "per_scale": per, "verdict": v})
        if verdicts:
            ok = [f for f, v in verdicts.items() if v.startswith("PASS")]
            ties = [f for f, v in verdicts.items() if v.startswith("TIE")]
            failed = [f for f, v in verdicts.items() if v.startswith("FAIL")]
            summary.append(f"- **{cid}**, {claim}: passes in {len(ok)} of {len(verdicts)} families"
                           + (f"; ties in {', '.join(ties)}" if ties else "")
                           + (f"; fails in {', '.join(failed)}" if failed else "") + ".")
    t5_claims = [c[1] for c in CHECKS if c[0] == "T5"]
    t5 = defaultdict(dict)
    for c in out:
        if c["check"] == "T5":
            t5[c["family"]][c["claim"]] = c["verdict"].startswith("PASS")
    if t5:
        held = [f for f in FAMILY_ORDER if f in t5 and all(t5[f].get(cl) for cl in t5_claims)]
        summary.append(f"- **T5 overall** (a family passes when all {len(t5_claims)} T5 checks pass; the claim needs "
                       f"{T5_FAMILIES} of 4 families): passes in {len(held)} of {len(t5)} families"
                       + (f" ({', '.join(held)})" if held else "")
                       + f": **{'HOLDS' if len(held) >= T5_FAMILIES else 'DOES NOT HOLD'}**.")
    return ["### Summary (T1-T4 and Plan B: each claim must hold in every family; T5: all its checks in at least "
            f"{T5_FAMILIES} of 4 families)", ""] + summary + ["", "### Per family", ""] + L, out


def t3_section(a) -> list[str]:
    L = ["## T3: general skills (trained default vs base default; no drop of more than 3 points)", ""]
    targets = [f"local:{BASE_MODEL}", f"local:{a.trained}"]
    gen = unit_dir(a, a.tag, "general") / "samples.jsonl"
    if gen.exists():
        from scripts.general_check import summarize
        rows = [json.loads(ln) for ln in gen.open(encoding="utf-8") if ln.strip()]
        text, res = summarize(rows, targets)
        L += [text, ""]
        for s in sorted({r["set"] for r in rows}):
            d = res.get(f"{targets[1]}|{s}", {}).get("diffs") or []
            if len(d) > 1:
                m, se = st.mean(d), st.stdev(d) / math.sqrt(len(d))
                L.append(f"- {s}: {m * 100:+.1f} pts (95% ±{1.96 * se * 100:.1f}): "
                         f"{'PASS' if m >= -0.03 else 'FAIL'}{'' if abs(m + 0.03) > 1.96 * se else ' (within noise)'}")
    else:
        L.append("General check: no finished results yet (the `general` job).")
    tools = unit_dir(a, a.tag, "tools") / "samples.jsonl"
    if tools.exists():
        rows = [json.loads(ln) for ln in tools.open(encoding="utf-8") if ln.strip()]
        by = defaultdict(list)
        for r in rows:
            if not _is_error(r):
                by[(r["target"], r["id"].split("/")[0])].append(r["ok"])
        L.append("")
        for fam in sorted({f for _, f in by}):
            x, y = by.get((targets[1], fam), []), by.get((targets[0], fam), [])
            if x and y:
                tx, ty = sum(x) / len(x), sum(y) / len(y)
                L.append(f"- {fam} (tool probe): trained {tx:.1%} vs base {ty:.1%}: {'PASS' if tx - ty >= -0.03 else 'FAIL'}")
    elif mode_params(a)["tools"]:
        L.append("\nTool probes: no finished results yet (the `tools` job).")
    return L


def report(a) -> int:
    rows, notes, trained_rows = load(a)
    if not trained_rows:
        raise SystemExit(f"no rows for adapter {a.tag} in {root_of(a)} yet: nothing is reported, so the base results "
                         f"stay unseen until an adapter's rows exist")
    mode = mode_of(a)
    order = [n for n, _ in settings(a.trained)]
    p = mode_params(a)
    what = {"final": f"Held-out seeds {p['seeds']}", "dev": f"DEV seeds {p['seeds']} (not the held-out set; for "
            f"decisions only)", "dry": "Dry run on seed 1 (plumbing only)"}[mode]
    L = [f"# {'Final evaluation' if mode == 'final' else 'Dev gate' if mode == 'dev' else 'Dry run'}: adapter {a.tag}",
         "", f"{what}; {len(rows):,} episodes. Settings from one server: base Glimmer (`glimmer`) and the adapter, at the "
         "default level (no level line) and at low; the batch prompt is the sampling suffix the training data was drawn "
         "with. acc@B: right within B model turns.", ""] + [f"- {n}" for n in notes] + [""]
    tables = {}
    for title, scales in (("Both scales", (1, 4)), ("Scale 1", (1,)), ("Scale 4", (4,))):
        T, m = metrics_table(rows, scales, order)
        if len(T) > 2:
            L += [f"## {title}", ""] + T + [""]
            tables[title] = m
    C, checks = checks_section(rows, a.iters)
    L += ["## Pre-registered checks (both scales pooled)" if mode == "final" else
          "## The pre-registered checks, applied to these rows (not a result)", "",
          "Difference = trained minus baseline (ratio for the T1 halving claims), with a paired 95% bootstrap interval "
          "over worlds. \"Within noise\" means the interval crosses the claim's threshold.", ""] + C + [""]
    L += t3_section(a)
    text = "\n".join(L) + "\n"
    dest = root_of(a) / f"report-{a.tag}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    dest.with_suffix(".json").write_text(json.dumps({"tables": tables, "checks": checks, "notes": notes}, indent=1,
                                                    default=str), encoding="utf-8")
    print(text + f"\nwritten to {dest} (and {dest.with_suffix('.json').name})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["check", "run", "report"])
    ap.add_argument("--tag", default="sft-v1", help="the adapter's name on the Volume (GLIMMER_ADAPTER); its rows go "
                    "in <root>/<tag>/")
    ap.add_argument("--part", choices=["all", "base", "trained", "dial", "peer"], default="all",
                    help="dial (dev only, exploratory): base Glimmer at medium and xhigh, for scripts/dial_report.py; "
                    "peer (dev only, demo): an untuned open model (--peer) at its default, served by GLIMMER_PEER=<peer>")
    ap.add_argument("--peer", choices=sorted(PEERS), default="qwen", help="which peer, with --part peer")
    ap.add_argument("--dev", action="store_true", help="the dev gate: fresh seeds 10-11, never the held-out set")
    ap.add_argument("--dev-seeds", default=DEV_SEEDS, help="dev only: fresh dev seeds (10-99), e.g. 12-13; their rows "
                    "go in runs/dev-<seeds> unless --out is given")
    ap.add_argument("--dev-scale4", action="store_true", help="dev only: also the scale-4 jobs (easy_s4, hard_s4); "
                    "run just those with --only easy_s4,hard_s4")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--trained", default="auditor", help="the adapter's served name (serve/modal_vllm_glimmer.py)")
    ap.add_argument("--seeds", default="2-9")
    ap.add_argument("--n", type=int, default=15, help="items per family per seed")
    ap.add_argument("-k", type=int, default=3, help="samples per item")
    ap.add_argument("--workers", type=int, default=32, help="parallel episodes per agent job")
    ap.add_argument("--t3-workers", type=int, default=16, help="parallel requests for the general and tools jobs")
    ap.add_argument("--only", help=f"comma-separated jobs: {', '.join(ALL_JOBS)}")
    ap.add_argument("--out", help="results root (default runs/final, runs/dev or runs/final_dry)")
    ap.add_argument("--every", type=int, default=120, help="seconds between progress lines")
    ap.add_argument("--restarts", type=int, default=5, help="times a job resumes on its own after the server stops "
                    "answering (or to re-run API errors) before it gives up")
    ap.add_argument("--wait", type=int, default=180, help="seconds to wait before such a resume")
    ap.add_argument("--iters", type=int, default=2000, help="bootstrap resamples")
    a = ap.parse_args(argv)
    if a.dev and a.dry_run:
        raise SystemExit("--dev and --dry-run are separate modes")
    if not a.dev and (a.dev_scale4 or a.dev_seeds != DEV_SEEDS):
        raise SystemExit("--dev-seeds and --dev-scale4 apply to the dev gate only: add --dev")
    if a.part == "peer":
        if a.action == "report":
            raise SystemExit("peer rows go in scripts/dial_report.py, not the gate report")
        print(f"peer server: {use_peer_server(a.peer).split('//')[-1].split('.')[0]}")
    return {"check": check, "run": run, "report": report}[a.action](a)


if __name__ == "__main__":
    raise SystemExit(main())
