#!/usr/bin/env python3
"""Stage B on Modal: offline GRPO on whole agent episodes, with tool outputs kept out of the loss.

    python train/modal_grpo.py maskcheck --data data/sft/glimmer-sft-v3.jsonl --n 20    # CPU, about 5 minutes
    modal deploy train/modal_grpo.py                                                     # once, before launch
    python train/modal_grpo.py launch --run grpo-smoke --data data/grpo/agent-r2.jsonl --init sft-v3 --smoke
    python train/modal_grpo.py launch --run grpo-a --data data/grpo/agent-r2.jsonl --init sft-v3 --lr 5e-6
    python train/modal_grpo.py status --run grpo-a

The image is the one train/modal_sft.py trains with (Halo 1.3.0's image with the checkout's halo/ and scripts/ copied
over it), plus train/grpo_tool_mask.py applied to that Halo at build time. The build stops if the patch's anchors are
not found, so a Halo that differs from the one the patch was written for never trains.

`maskcheck` turns agent SFT rows into offline GRPO rows (prompt = the messages before the first model turn;
completion = the rest of the episode: model turns and the tool outputs between them), runs them through the patched
Halo exactly as `halo launch grpo/offline` would (render, tokenize, collate, the trainer's token count), and compares
the trained tokens with the ones Halo's SFT span rule trains on the same rendered text. It passes when the two agree
token for token, so GRPO trains what SFT trains and no tool output gets a gradient.

`launch` runs `halo launch grpo/offline configs/grpo-glimmer-agent-lora.yaml` on one B200 in the deployed app (so a
dropped laptop connection does not stop it), with GLIMMER_INIT_ADAPTER pointing at the candidate's adapter on the
adapters Volume: the LoRA starts from the policy that sampled the data. The final adapter is copied to the adapters
Volume under the run's name, ready for `GLIMMER_ADAPTER=<run> modal deploy serve/modal_vllm_glimmer.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import modal

APP_NAME = "glimmer-agent-grpo"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# As in train/modal_sft.py: repo paths exist only on the launching machine; in the container this file is /root/.
_LOCAL = Path(__file__).resolve().parent.parents if modal.is_local() else None
PROJECT = _LOCAL[0] if _LOCAL else None
HALO_ROOT = _LOCAL[2] if _LOCAL else None
CONFIG = (PROJECT / "configs/sft-glimmer-agent-lora.yaml") if _LOCAL else Path("/configs/sft.yaml")
TEMPLATE = (HALO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja") if _LOCAL else Path(
    "/templates/glimmer.jinja")
GRPO_CONFIG = (PROJECT / "configs/grpo-glimmer-agent-lora.yaml") if _LOCAL else Path("/configs/grpo.yaml")
MARKER = "<|start|>assistant"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "trainer_state.json")


def _skip(p: Path) -> bool:
    return any(part in ("__pycache__", ".pytest_cache") for part in p.parts) or p.suffix == ".pyc"


def _checkout_commit() -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(HALO_ROOT), *args], capture_output=True, text=True).stdout.strip()
    try:
        sha = git("rev-parse", "--short=12", "HEAD") or "unknown"
        return sha + ("+local-changes" if git("status", "--porcelain", "--", "halo", "scripts") else "")
    except Exception:  # noqa: BLE001
        return "unknown"


image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([])
         .env({"PYTHONPATH": "/workspace", "HF_HOME": "/hf-cache", "HALO_DATA_ROOT": "/mnt/halo",
               "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HALO_IN_CONTAINER": "1",
               "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}))
if modal.is_local():
    for f in (CONFIG, GRPO_CONFIG, TEMPLATE, PROJECT / "train/grpo_tool_mask.py",
              HALO_ROOT / "halo/trainers/grpo/offline/trainer.py"):
        if not f.is_file():
            raise SystemExit(f"{f} not found: run from projects/glimmer_auditor inside the Halo checkout")
    image = (image.add_local_dir(HALO_ROOT / "halo", "/workspace/halo", copy=True, ignore=_skip)
             .add_local_dir(HALO_ROOT / "scripts", "/workspace/scripts", copy=True, ignore=_skip)
             .add_local_file(str(PROJECT / "train/grpo_tool_mask.py"), "/patches/grpo_tool_mask.py", copy=True)
             .run_commands("python /patches/grpo_tool_mask.py /workspace")
             .env({"HALO_CHECKOUT_COMMIT": _checkout_commit()})
             .add_local_file(str(CONFIG), "/configs/sft.yaml")
             .add_local_file(str(GRPO_CONFIG), "/configs/grpo.yaml")
             .add_local_file(str(TEMPLATE), "/templates/glimmer.jinja"))

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("glimmer-runs", create_if_missing=True, version=2)
adapters = modal.Volume.from_name("glimmer-auditor-adapters", create_if_missing=True)
VOLUMES = {"/mnt/halo": runs, "/hf-cache": hf_cache, "/adapters": adapters}


# ------------------------------------------------------------------------------------------------------- helpers

def split_episode(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """(prompt, completion): everything before the first model turn, and the episode from there on."""
    first = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), None)
    if not first:
        raise ValueError("an episode needs a prompt and at least one model turn")
    return messages[:first], messages[first:]


def pick_rows(path: str, n: int) -> list[dict]:
    """Agent rows with a turn of several calls, the case where masking matters most, in file order."""
    out = []
    for ln in Path(path).open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if str((r.get("meta") or {}).get("family", "")).startswith("replay"):
            continue
        if any(len(m.get("tool_calls") or []) >= 2 for m in r.get("messages", []) if m.get("role") == "assistant"):
            out.append({"messages": r["messages"], "tools": r.get("tools")})
        if len(out) >= n:
            break
    return out


def kind_of(head: str, closer_is_eom: bool) -> str:
    return ("reasoning" if "to=self" in head else "answer" if "to=user" in head or "to=" not in head
            else "call_more" if closer_is_eom else "call_last")


KINDS = ("reasoning", "call_more", "call_last", "answer")


def segment_table(ids: list[int], trained: list[int], marker: list[int], msg: int, eom: int, eot: int, decode,
                  start: int) -> dict:
    """Per kind of model segment at or after `start`: count, how many train their content (90%+), their closer."""
    c = {f"{k}_{x}": 0 for k in KINDS for x in ("n", "content", "closer")}
    m = len(marker)
    starts = [i for i in range(start, len(ids) - m + 1) if ids[i:i + m] == marker]
    for k, s in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else len(ids)
        mpos = next((i for i in range(s + m, nxt) if ids[i] == msg), None)
        close = next((i for i in range(mpos + 1, nxt) if ids[i] in (eom, eot)), None) if mpos is not None else None
        if mpos is None or close is None:
            continue
        kind = kind_of(decode(ids[s + m:mpos]), ids[close] == eom)
        body = range(mpos + 1, close)
        c[f"{kind}_n"] += 1
        c[f"{kind}_content"] += sum(trained[i] for i in body) >= 0.9 * max(len(body), 1)
        c[f"{kind}_closer"] += trained[close]
    return c


def report_text(res: dict) -> str:
    L = ["| completion tokens (all rows) | count |", "|---|---|",
         f"| total | {res['completion_tokens']:,} |",
         f"| trained by unpatched offline GRPO (every completion token) | {res['completion_tokens']:,} |",
         f"| trained by patched offline GRPO (tool_mask) | {res['grpo_trained']:,} |",
         f"| trained by Halo's SFT span rule on the same text | {res['sft_trained']:,} |",
         f"| tokens where patched GRPO and SFT disagree | {res['mismatch']:,} |",
         f"| tool-output and marker tokens (no loss after the patch) | {res['completion_tokens'] - res['grpo_trained']:,} |",
         "", "| model segment in the completion | patched GRPO trains its content | and its closer |", "|---|---|---|"]
    for k in KINDS:
        if res["segments"][f"{k}_n"]:
            L.append(f"| {k} | {res['segments'][f'{k}_content']} of {res['segments'][f'{k}_n']} | "
                     f"{res['segments'][f'{k}_closer']} of {res['segments'][f'{k}_n']} |")
    L += ["", f"rows {res['rows']}; tool_mask total {res['grpo_all']:,} (with {res['appended']} appended stop tokens); "
              f"collator {res['collated_tool_mask']:,}; trainer token count {res['trainer_count']:,}; loss path uses "
              f"tool_mask: {res['loss_uses_tool_mask']}; token streams equal: {res['streams_equal']}; Halo {res['halo']}"]
    return "\n".join(L)


def verdict(res: dict) -> str:
    ok = (res["rows"] > 0 and res["mismatch"] == 0 and 0 < res["grpo_trained"] < res["completion_tokens"]
          and res["collated_tool_mask"] == res["grpo_all"] == res["trainer_count"] and res["loss_uses_tool_mask"]
          and res["streams_equal"])
    return ("PASS: offline GRPO now trains exactly the tokens SFT trains on these episodes; tool outputs get no loss."
            if ok else "FAIL: the patched GRPO does not match SFT's trained tokens (see the table); do not train.")


# ------------------------------------------------------------------------------------------------------- remote

@app.function(image=image, volumes={"/hf-cache": hf_cache}, cpu=4, memory=16384, timeout=20 * 60)
def tool_mask_check(rows: list[dict]) -> dict:
    import inspect
    import os
    from functools import partial
    from types import SimpleNamespace

    import yaml
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data import completion_spans as cs
    from halo.data.chat_render import render_chat_template
    from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

    cfg = yaml.safe_load(Path("/configs/sft.yaml").read_text())
    model, rev = cfg["model_name_or_path"], cfg.get("model_revision")
    tok = AutoTokenizer.from_pretrained(model, revision=rev)
    tok.chat_template = Path("/templates/glimmer.jinja").read_text()

    def maybe(f):
        try:
            return f()
        except Exception:  # noqa: BLE001
            return None
    eos = resolve_eos_token_ids(tok, maybe(lambda: AutoConfig.from_pretrained(model, revision=rev)),
                                maybe(lambda: GenerationConfig.from_pretrained(model, revision=rev)))
    marker = tokenize_response_template(MARKER, tok)
    bounds = cs.resolve_span_bounds(tok, marker, eos)
    msg, eom, eot = (tok.convert_tokens_to_ids(t) for t in ("<|message|>", "<|eom|>", "<|eot|>"))
    res = {"rows": 0, "completion_tokens": 0, "grpo_trained": 0, "sft_trained": 0, "mismatch": 0, "appended": 0,
           "streams_equal": True, "segments": {f"{k}_{x}": 0 for k in KINDS for x in ("n", "content", "closer")}}
    features = []
    for row in rows:
        prompt, completion = split_episode(row["messages"])
        kwargs = chat_template_kwargs({"tools": row.get("tools")}, interleaved_thinking=False, tools_field="tools",
                                      reasoning_effort_field=None)
        p_text, (c_text,) = render_prompt_completions(partial(render_chat_template, tok, **kwargs), prompt,
                                                      [("completions", completion)])
        cols = tokenize_offline_grpo_rows({"prompt": [p_text], "completions": [[c_text]], "rewards": [[1.0]]}, [0],
                                          processing_class=tok, max_prompt_length=None, max_completion_length=None,
                                          advantage_method="quantile_norm", best_completion_emphasis=0.0,
                                          eos_token_ids=eos)
        c_ids, mask = cols["completion_input_ids"][0], cols["tool_mask"][0]
        features.append({k: cols[k][0] for k in cols})
        full = tok(p_text + c_text, add_special_tokens=False)["input_ids"]
        raw_c = tok(c_text, add_special_tokens=False)["input_ids"]
        res["streams_equal"] &= full[len(full) - len(raw_c):] == raw_c
        res["appended"] += len(c_ids) - len(raw_c)
        starts, ends = cs.resolve_completion_spans(full, marker, eos, train_on_last_assistant_only=False,
                                                   span_bounds=bounds, **cs.PADDED_SPAN_POLICY)
        sft = [0] * len(full)
        for a, b in zip(starts, ends):
            if b != -1:
                for i in range(a, b + 1):
                    sft[i] = 1
        off = len(full) - len(raw_c)
        sft_c = sft[off:]
        res["rows"] += 1
        res["completion_tokens"] += len(raw_c)
        res["grpo_trained"] += sum(mask[:len(raw_c)])
        res["sft_trained"] += sum(sft_c)
        res["mismatch"] += sum(1 for x, y in zip(mask, sft_c) if x != y)
        seg = segment_table(full, [0] * off + list(mask[:len(raw_c)]), marker, msg, eom, eot, tok.decode, off)
        for k, v in seg.items():
            res["segments"][k] += v
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=tok.pad_token_id or 0)(features)
    res["collated_tool_mask"] = int(batch["tool_mask"].sum()) if "tool_mask" in batch else -1
    fake = SimpleNamespace(parallelism_config=SimpleNamespace(is_cp_mode=False))
    res["trainer_count"] = int(OfflineGRPOTrainer._row_loss_token_counts(fake, batch).sum())
    res["loss_uses_tool_mask"] = "tool_mask" in inspect.getsource(OfflineGRPOTrainer._compute_loss_inner)
    res["halo"] = os.environ.get("HALO_CHECKOUT_COMMIT", "unknown")
    # What the collator and the trainer count, including any stop token Halo appends to a completion that ends without
    # one (the text comparison with SFT covers the rendered tokens only).
    res["grpo_all"] = sum(sum(f["tool_mask"]) for f in features)
    return res


# ------------------------------------------------------------------------------------------------------- training

def fill_config(text: str, dataset: str) -> str:
    """The run's config: our dataset on the Volume and the served chat template."""
    assert "__DATASET__" in text and "chat_template: jinja-templates/" in text
    out = text.replace("__DATASET__", dataset)
    return "\n".join("chat_template: /templates/glimmer.jinja" if ln.startswith("chat_template:") else ln
                     for ln in out.splitlines()) + "\n"


def lora_shape(cfg_text: str) -> tuple[int, int]:
    r = re.search(r"^lora_r:\s*(\d+)", cfg_text, re.M)
    a = re.search(r"^lora_alpha:\s*(\d+)", cfg_text, re.M)
    return int(r.group(1)), int(a.group(1))


def init_problem(adapter_cfg: dict, cfg_text: str) -> str | None:
    """Why the candidate's adapter cannot seed this run's LoRA, or None."""
    r, alpha = lora_shape(cfg_text)
    if int(adapter_cfg.get("r", -1)) != r or int(adapter_cfg.get("lora_alpha", -1)) != alpha:
        return (f"the adapter has r {adapter_cfg.get('r')}, alpha {adapter_cfg.get('lora_alpha')}; this run's LoRA has "
                f"r {r}, alpha {alpha}")
    return None


def smoke_rows(path: str, n: int = 8) -> tuple[str, list[int]]:
    """A file with the n groups whose longest episode is longest (one row per step is the memory peak), and those
    lengths. 8 groups: one goes to the 5% test split, the other 7 hold more than the smoke's 3 x 16 rows."""
    import tempfile
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    def longest(r):
        return max(len(json.dumps(c, ensure_ascii=False)) for c in r["completions"])
    rows.sort(key=longest, reverse=True)
    out = Path(tempfile.mkdtemp()) / "smoke.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:n]), encoding="utf-8")
    return str(out), [longest(r) for r in rows[:n]]


def checkpoint_step(path) -> int:
    m = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(m.group(1)) if m else -1


def _train(run: str, init: str, lr: str, smoke: bool) -> int:
    print(f"Halo: checkout {os.environ.get('HALO_CHECKOUT_COMMIT', 'unknown')}", flush=True)
    if subprocess.run(["python", "/patches/grpo_tool_mask.py", "/workspace", "--check"]).returncode != 0:
        print("REFUSED: this image's Halo lacks the tool_mask patch, so tool outputs would train.", flush=True)
        return 3
    cfg_text = fill_config(Path("/configs/grpo.yaml").read_text(), f"/mnt/halo/data/{run}.jsonl")
    src = Path("/adapters") / init
    if not (src / "adapter_model.safetensors").exists():
        print(f"REFUSED: no adapter {init} on the adapters Volume", flush=True)
        return 3
    why = init_problem(json.loads((src / "adapter_config.json").read_text()), cfg_text)
    if why:
        print(f"REFUSED: {init} cannot seed this LoRA: {why}", flush=True)
        return 3
    out = Path(f"/mnt/halo/checkpoints/{run}")
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: {out} is not empty: pick a new --run", flush=True)
        return 3
    for sub in ("hf/datasets", "configs", "checkpoints"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    cfg = Path(f"/mnt/halo/configs/{run}.yaml")
    cfg.write_text(cfg_text)
    cmd = ["halo", "launch", "grpo/offline", str(cfg), f"--output_dir={out}", f"--learning_rate={lr}"]
    if smoke:
        cmd += ["--max_steps=3", "--eval_strategy=no", "--save_strategy=no"]
    env = {**os.environ, "GLIMMER_INIT_ADAPTER": str(src)}
    print("running:", " ".join(cmd), f"(GLIMMER_INIT_ADAPTER={src})", flush=True)
    rc = subprocess.run(cmd, cwd="/workspace", env=env).returncode
    found = [p.parent for p in out.rglob("adapter_config.json") if checkpoint_step(p.parent) >= 0]
    if rc == 0 and found and not smoke:
        best = max(found, key=checkpoint_step)
        dst = Path("/adapters") / run
        dst.mkdir(parents=True, exist_ok=True)
        for f in ADAPTER_FILES:
            if (best / f).exists():
                shutil.copy2(best / f, dst / f)
        print(f"adapter copied to the adapters Volume as {run} (from {best.name})", flush=True)
        adapters.commit()
    runs.commit()
    return rc


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=60 * 60)
def train_smoke(run: str, init: str, lr: str) -> int:
    return _train(run, init, lr, smoke=True)


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=6 * 60 * 60)
def train_full(run: str, init: str, lr: str) -> int:
    return _train(run, init, lr, smoke=False)


def _names(vol, path: str) -> list[str]:
    try:
        return sorted(e.path.rstrip("/").split("/")[-1] for e in vol.listdir(path))
    except Exception:  # noqa: BLE001
        return []


def _deployed(fn: str):
    try:
        f = modal.Function.from_name(APP_NAME, fn)
        f.hydrate()
        return f
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{APP_NAME} is not deployed with {fn} ({type(e).__name__}): run `modal deploy "
                         f"train/modal_grpo.py` first") from e


def log_summary(state: dict) -> str:
    """The last logged step's loss and the GRPO health signals Halo's docs say to watch."""
    hist = [h for h in state.get("log_history", []) if "loss" in h]
    if not hist:
        return "no training step logged yet"
    h = hist[-1]
    keys = [k for k in sorted(h) if "logps_mean" in k or "pg_objective" in k or k in ("loss", "learning_rate",
                                                                                       "grad_norm")]
    return f"step {h.get('step')}: " + ", ".join(f"{k} {h[k]:.4g}" for k in keys if isinstance(h[k], (int, float)))


# ------------------------------------------------------------------------------------------------------- CLI

def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("maskcheck", help="CPU: does patched offline GRPO train exactly what SFT trains?")
    m.add_argument("--data", required=True, help="an agent SFT file, e.g. data/sft/glimmer-sft-v3.jsonl")
    m.add_argument("--n", type=int, default=20)
    la = sub.add_parser("launch", help="offline GRPO on one B200 in the deployed app")
    la.add_argument("--run", required=True)
    la.add_argument("--data", required=True, help="groups from scripts/build_grpo_agent.py")
    la.add_argument("--init", required=True, help="the candidate adapter on the adapters Volume, e.g. sft-v3")
    la.add_argument("--lr", default="5e-6")
    la.add_argument("--smoke", action="store_true", help="3 steps on the 8 groups with the longest episodes, nothing saved: does it load, fit and train?")
    st_ = sub.add_parser("status")
    st_.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "launch":
        if not Path(a.data).exists():
            raise SystemExit(f"{a.data} not found")
        if _names(runs, f"/checkpoints/{a.run}"):
            raise SystemExit(f"checkpoints/{a.run} already exists on the Volume: pick a new --run")
        src = a.data
        if a.smoke:
            src, sizes = smoke_rows(a.data)
            print(f"smoke data: the {len(sizes)} groups holding the longest episodes (longest episode per group, "
                  f"characters: {', '.join(map(str, sizes))}), so the 3 steps meet the worst-case memory")
        with runs.batch_upload(force=True) as batch:
            batch.put_file(src, f"/data/{a.run}.jsonl")
        call = _deployed("train_smoke" if a.smoke else "train_full").spawn(a.run, a.init, a.lr)
        print(f"uploaded {a.data} to glimmer-runs:/data/{a.run}.jsonl\nstarted {a.run} (init {a.init}, lr {a.lr}"
              f"{', smoke' if a.smoke else ''}): call {call.object_id}\nfollow it with `modal app logs {APP_NAME}`; "
              f"check with `python train/modal_grpo.py status --run {a.run}`")
        return 0
    if a.cmd == "status":
        ck = sorted((n for n in _names(runs, f"/checkpoints/{a.run}") if checkpoint_step(n) >= 0), key=checkpoint_step)
        print(f"checkpoints of {a.run}: {', '.join(ck) or 'none'}")
        if ck:
            state = json.loads(b"".join(runs.read_file(f"/checkpoints/{a.run}/{ck[-1]}/trainer_state.json")))
            print(f"{ck[-1]}: step {state.get('global_step')} of {state.get('max_steps')}; {log_summary(state)}")
        has = "adapter_model.safetensors" in _names(adapters, f"/{a.run}")
        print(f"adapter {a.run} {'is' if has else 'is not yet'} on the glimmer-auditor-adapters Volume")
        return 0
    rows = pick_rows(a.data, a.n)
    if not rows:
        raise SystemExit(f"no agent rows with a multi-call turn in {a.data}")
    with modal.enable_output(), app.run():
        res = tool_mask_check.remote(rows)
    print("\n" + report_text(res) + "\n\n" + verdict(res))
    return 0 if verdict(res).startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(cli())
