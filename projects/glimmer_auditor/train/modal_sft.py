"""Stage A LoRA SFT on Modal: one B200, Halo 1.3.0's own training image, `halo launch sft`.

Run from projects/glimmer_auditor. Long runs go through a deployed app, so no local process has to stay connected:

    modal deploy train/modal_sft.py                                                  # once, and after editing this file
    python train/modal_sft.py launch --data data/sft/glimmer-sft-v1.jsonl --run sft-v1      # returns at once
    python train/modal_sft.py launch --run sft-v1 --resume       # continue from the newest checkpoint on the Volume
    modal app logs glimmer-agent-sft                             # follow it; Ctrl-C or a dropped connection is harmless
    python train/modal_sft.py status --run sft-v1                # checkpoints, eval losses, adapter copied or not
    python train/modal_sft.py adapter --run sft-v1 --step 200 --name sft-v1-s200       # serve another checkpoint

`modal run train/modal_sft.py --data ... --run ... [--smoke]` still works for short runs that you watch (the smoke run).

What it does:
  - uploads the dataset to the `glimmer-runs` Volume (/data/<run>.jsonl);
  - fills configs/sft-glimmer-agent-lora.yaml (dataset path; chat template = the same file serve/modal_vllm_glimmer.py
    serves with, so training and serving render alike) and runs `halo launch sft` inside the Halo image;
  - keeps checkpoints on the Volume (/checkpoints/<run>) and copies the newest checkpoint's adapter to the
    `glimmer-auditor-adapters` Volume, where `GLIMMER_ADAPTER=<run> modal deploy serve/modal_vllm_glimmer.py` finds it;
  - prints the first decoded training sample (log_decoded_samples) so the segments can be checked.

Weights come from the `hf-cache` Volume the vLLM server already filled (same revision), so nothing downloads twice.
Every function has a hard timeout. Costs: B200 is about $7.49/h on Modal.

Which Halo trains. The image holds the Halo 1.3.0 release (Dec 1) at /workspace, and a Modal job runs that copy, not
the checkout (human-docs/modal.md). 1.3.0 trains only the last segment of each model turn. Glimmer's template writes a
turn as segments: the reasoning (`to=self`) and every tool call but the last close with `<|eom|>`. So under 1.3.0 the
reasoning, every call but a turn's last, and the `<|eom|>` that lets a turn hold a second call never train. Halo fixed
this on Dec 2 ("a model turn that the chat template writes in segments trains whole"). sft-v1 trained on 1.3.0. From
update30 the training functions replace the image's halo/ and scripts/ with the checkout's, as `whitehalo launch`
mounts a checkout at /workspace, and refuse a Halo without the rule.

    python train/modal_sft.py maskcheck --data data/sft/glimmer-sft-v1.jsonl   # which segments each Halo trains (CPU)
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

APP_NAME = "glimmer-agent-sft"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Paths into the repo exist only on the machine that launches the run. Inside the container this file is
# /root/modal_sft.py, so nothing may index its parents there (that crash-looped the first smoke run).
_LOCAL = Path(__file__).resolve().parent.parents if modal.is_local() else None
CONFIG = (_LOCAL[0] / "configs/sft-glimmer-agent-lora.yaml") if _LOCAL else Path("/configs/sft.yaml")
TEMPLATE = (_LOCAL[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja") if _LOCAL else Path(
    "/templates/glimmer.jinja")

HALO_ROOT = _LOCAL[2] if _LOCAL else None   # the Halo checkout this project sits in


def _checkout_commit() -> str:
    """The checkout's commit, marked when its halo/ or scripts/ differ from it."""
    def git(*args):
        return subprocess.run(["git", "-C", str(HALO_ROOT), *args], capture_output=True, text=True).stdout.strip()
    try:
        sha = git("rev-parse", "--short=12", "HEAD") or "unknown"
        return sha + ("+local-changes" if git("status", "--porcelain", "--", "halo", "scripts") else "")
    except Exception:  # noqa: BLE001  (no git on the machine)
        return "unknown"


def _skip(p: Path) -> bool:
    return any(part in ("__pycache__", ".pytest_cache") for part in p.parts) or p.suffix == ".pyc"


base = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/hf-cache",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
)
# The checkout's Halo over the image's 1.3.0: only halo/ and scripts/ change between them (pyproject moves one optional
# pin) and the branch adds files without deleting any, so copying the checkout's over them gives the checkout's Halo
# and keeps anything the image built there.
checkout = base
if modal.is_local():  # as serve/modal_vllm_glimmer.py: the files exist only on the machine that launches the run
    for f in (CONFIG, TEMPLATE, HALO_ROOT / "halo/data/completion_spans.py"):
        if not f.is_file():
            raise SystemExit(f"{f} not found: run from projects/glimmer_auditor inside the Halo checkout")
    checkout = (checkout.add_local_dir(HALO_ROOT / "halo", "/workspace/halo", copy=True, ignore=_skip)
                .add_local_dir(HALO_ROOT / "scripts", "/workspace/scripts", copy=True, ignore=_skip)
                .env({"HALO_CHECKOUT_COMMIT": _checkout_commit()}))


def _with_run_files(img: modal.Image) -> modal.Image:
    if modal.is_local():
        img = img.add_local_file(str(CONFIG), "/configs/sft.yaml").add_local_file(str(TEMPLATE), "/templates/glimmer.jinja")
    return img


image = _with_run_files(checkout)          # training: the checkout's Halo
image_release = _with_run_files(base)      # the image's own Halo 1.3.0 (what sft-v1 trained with), for maskcheck only

app = modal.App(APP_NAME)
runs = modal.Volume.from_name("glimmer-runs", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("glimmer-auditor-adapters", create_if_missing=True)
VOLUMES = {"/mnt/halo": runs, "/hf-cache": hf_cache, "/adapters": adapters}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "trainer_state.json")


def fill_config(text: str, dataset: str) -> str:
    """The run's config: our dataset on the Volume and the served chat template."""
    assert "__DATASET__" in text and "chat_template: jinja-templates/" in text
    out = text.replace("__DATASET__", dataset)
    return "\n".join("chat_template: /templates/glimmer.jinja" if ln.startswith("chat_template:") else ln
                     for ln in out.splitlines()) + "\n"


def checkpoint_step(path: Path | str) -> int:
    m = re.search(r"checkpoint-(\d+)$", str(path).rstrip("/"))
    return int(m.group(1)) if m else -1


def newest_adapter(out: Path) -> Path | None:
    """The checkpoint folder with the highest step that holds an adapter (not the newest file time: a resumed run
    rewrites older folders' files too)."""
    found = [p.parent for p in out.rglob("adapter_config.json") if checkpoint_step(p.parent) >= 0]
    return max(found, key=checkpoint_step) if found else None


def copy_adapter(src: Path, name: str) -> Path:
    dst = Path("/adapters") / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ADAPTER_FILES:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    return dst


STRAY = "halo_commit.txt"   # update30 left it in a fresh run's output_dir


def only_stray(names: list[str]) -> bool:
    """An output_dir that holds nothing but update30's leftover counts as empty."""
    return bool(names) and set(names) <= {STRAY}


def has_segment_rule(root: str = "/workspace") -> bool:
    """Whether this Halo trains a model turn whole (Dec 2), not only its last segment (1.3.0)."""
    p = Path(root, "halo/data/completion_spans.py")
    return p.is_file() and "segment_closer" in p.read_text()


def _train(run: str, smoke: bool, resume: bool = False) -> int:
    commit = os.environ.get("HALO_CHECKOUT_COMMIT", "the image's own 1.3.0")
    print(f"Halo: checkout {commit}", flush=True)
    if not has_segment_rule():
        print("REFUSED: this Halo trains only the last segment of each model turn (Halo 1.3.0), so Glimmer's reasoning "
              "and every call but a turn's last would not train. Merge the competition branch's tip into the checkout "
              "and deploy again.", flush=True)
        return 3
    for sub in ("hf/datasets", "configs", "checkpoints"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    # Halo refuses a fresh run whose output_dir holds anything, so the commit is kept beside the run's config. update30
    # wrote it into the output_dir, which stopped sft-v2 before its first step: that one file is cleared here.
    Path(f"/mnt/halo/configs/{run}.halo_commit.txt").write_text(commit + "\n")
    stray = Path(f"/mnt/halo/checkpoints/{run}/halo_commit.txt")
    if not resume and stray.exists() and only_stray([q.name for q in stray.parent.iterdir()]):
        stray.unlink()
        print(f"removed {stray} left by update30", flush=True)
    cfg = Path(f"/mnt/halo/configs/{run}.yaml")
    cfg.write_text(fill_config(Path("/configs/sft.yaml").read_text(), f"/mnt/halo/data/{run}.jsonl"))
    out = Path(f"/mnt/halo/checkpoints/{run}")
    cmd = ["halo", "launch", "sft", str(cfg), f"--output_dir={out}"]
    if smoke:
        cmd += ["--max_steps=5", "--eval_strategy=no", "--save_strategy=no"]
    if resume:  # Halo picks the newest complete checkpoint in output_dir; the data order and the scheduler continue
        cmd += ["--resume_from_checkpoint=true"]
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/workspace", env=os.environ.copy()).returncode
    sample = out / "log/train_sample.txt"
    if sample.exists():
        print("\n===== first decoded training sample (first 4,000 characters) =====\n" + sample.read_text()[:4000])
    src = newest_adapter(out)
    if rc == 0 and src is not None:
        copy_adapter(src, run)
        print(f"adapter copied to the glimmer-auditor-adapters Volume as {run} (from {src.name})", flush=True)
        adapters.commit()
    runs.commit()
    return rc


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=60 * 60)
def train_smoke(run: str, resume: bool = False) -> int:
    return _train(run, smoke=True, resume=resume)


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=6 * 60 * 60)
def train_full(run: str, resume: bool = False) -> int:
    return _train(run, smoke=False, resume=resume)


@app.function(image=image, volumes=VOLUMES, timeout=20 * 60)
def adapter_from_checkpoint(run: str, step: int, name: str) -> str:
    src = Path(f"/mnt/halo/checkpoints/{run}/checkpoint-{step}")
    if not (src / "adapter_config.json").exists():
        raise FileNotFoundError(f"no adapter in {src}")
    copy_adapter(src, name)
    adapters.commit()
    return f"copied checkpoint-{step} of {run} to the glimmer-auditor-adapters Volume as {name}"


# ------------------------------------------------------------------ maskcheck: which segments each Halo trains

KINDS = ("reasoning", "call_more", "call_last", "answer")
KIND_LABEL = {"reasoning": "reasoning (`to=self`)",
              "call_more": "call with another call after it (ends `<|eom|>`)",
              "call_last": "a turn's last call (ends `<|eot|>`)",
              "answer": "final answer (`to=user`)"}


def wire_messages(messages: list[dict]) -> list[dict]:
    """Tool-call arguments as mappings: Glimmer's template refuses JSON text (Halo passes the mapping too)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        pass
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def segment_counts(ids: list[int], trained: list[bool], marker: list[int], msg_id: int, eom: int, eot: int,
                   decode) -> dict:
    """Per kind of model-turn segment: how many there are, how many train their content (90% of its tokens or more),
    how many train their closing token; plus the model tokens and the trained ones among them."""
    c = {f"{k}_{x}": 0 for k in KINDS for x in ("n", "content", "closer")}
    c["tokens"] = c["tokens_trained"] = 0
    m = len(marker)
    starts = [i for i in range(len(ids) - m + 1) if ids[i:i + m] == marker]
    for k, s in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else len(ids)
        mpos = next((i for i in range(s + m, nxt) if ids[i] == msg_id), None)
        close = next((i for i in range(mpos + 1, nxt) if ids[i] in (eom, eot)), None) if mpos is not None else None
        if mpos is None or close is None:
            continue
        head = decode(ids[s + m:mpos])
        kind = ("reasoning" if "to=self" in head else "answer" if "to=user" in head or "to=" not in head
                else "call_more" if ids[close] == eom else "call_last")
        body = range(mpos + 1, close)
        got = sum(trained[i] for i in body)
        c[f"{kind}_n"] += 1
        c[f"{kind}_content"] += got >= 0.9 * max(len(body), 1)
        c[f"{kind}_closer"] += trained[close]
        c["tokens"] += len(body) + 1
        c["tokens_trained"] += got + trained[close]
    return c


def _mask_report(rows: list[dict]) -> dict:
    """Render each row with the served template and mark the tokens this container's Halo trains, through the same
    calls its padded collator makes."""
    import yaml
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data import completion_spans as cs
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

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
    marker = tokenize_response_template(cfg.get("assistant_message_template") or "<|start|>assistant", tok)
    bounds = cs.resolve_span_bounds(tok, marker, eos)
    closer = getattr(bounds, "segment_closer", None)
    eom, eot, msg = (tok.convert_tokens_to_ids(t) for t in ("<|eom|>", "<|eot|>", "<|message|>"))
    total: dict = {}
    for row in rows:
        text = tok.apply_chat_template(wire_messages(row["messages"]), tools=row.get("tools"), tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        starts, ends = cs.resolve_completion_spans(ids, marker, eos, train_on_last_assistant_only=False,
                                                   span_bounds=bounds, **cs.PADDED_SPAN_POLICY)
        trained = [False] * len(ids)
        for a, b in zip(starts, ends):
            if b != -1:
                for i in range(a, b + 1):
                    trained[i] = True
        for key, v in segment_counts(ids, trained, marker, msg, eom, eot, tok.decode).items():
            total[key] = total.get(key, 0) + v
    return {**total, "rows": len(rows), "rule": has_segment_rule(),
            "segment_closer": tok.decode([closer]) if closer is not None else None,
            "eos": sorted(tok.decode([i]) for i in eos),
            "halo": os.environ.get("HALO_CHECKOUT_COMMIT", "the image's own 1.3.0")}


@app.function(image=image_release, volumes={"/hf-cache": hf_cache}, cpu=4, memory=16384, timeout=20 * 60)
def mask_check_release(rows: list[dict]) -> dict:
    return _mask_report(rows)


@app.function(image=image, volumes={"/hf-cache": hf_cache}, cpu=4, memory=16384, timeout=20 * 60)
def mask_check_checkout(rows: list[dict]) -> dict:
    return _mask_report(rows)


def pick_mask_rows(path: str, n: int) -> list[dict]:
    """Agent rows with a turn of several calls (the case 1.3.0 gets wrong), in file order."""
    out = []
    for ln in Path(path).open():
        if not ln.strip():
            continue
        r = json.loads(ln)
        multi = any(len(m.get("tool_calls") or []) >= 2 for m in r.get("messages", []) if m.get("role") == "assistant")
        if multi and not str((r.get("meta") or {}).get("family", "")).startswith("replay"):
            out.append({"messages": r["messages"], "tools": r.get("tools")})
        if len(out) >= n:
            break
    return out


def mask_table(rel: dict, chk: dict) -> str:
    def cell(d, k, x):
        return f"{d[f'{k}_{x}']} of {d[f'{k}_n']}"
    L = [f"| model-turn segment | trained by the image's Halo 1.3.0 (sft-v1) | trained by your checkout ({chk['halo']}) |",
         "|---|---|---|"]
    for k in KINDS:
        L.append(f"| {KIND_LABEL[k]} | {cell(rel, k, 'content')} | {cell(chk, k, 'content')} |")
    L.append(f"| the `<|eom|>` after a call with another call after it | {cell(rel, 'call_more', 'closer')} | "
             f"{cell(chk, 'call_more', 'closer')} |")
    def toks(d):
        return f"{d['tokens_trained']:,} of {d['tokens']:,} ({d['tokens_trained'] / max(d['tokens'], 1):.0%})"
    L.append(f"| model tokens | {toks(rel)} | {toks(chk)} |")
    return "\n".join(L)


def mask_verdict(rel: dict, chk: dict) -> str:
    if chk["call_more_n"] == 0:
        return "Verdict: no row had a call with another call after it; run again with a larger --n."
    whole = (chk["call_more_closer"] == chk["call_more_n"] and chk["call_more_content"] == chk["call_more_n"]
             and chk["reasoning_content"] == chk["reasoning_n"])
    if not whole:
        return ("Verdict: STOP. Your checkout does not train whole turns either. Do not launch sft-v2; send me this "
                "output.")
    if rel["call_more_closer"] == 0:
        return ("Verdict: CONFIRMED. Halo 1.3.0, which trained sft-v1, never trained the `<|eom|>` that lets a turn "
                f"hold a second call ({rel['call_more_closer']} of {rel['call_more_n']}), nor "
                f"{rel['reasoning_n'] - rel['reasoning_content']} of {rel['reasoning_n']} reasoning segments. Your "
                "checkout trains them all. Launch sft-v2.")
    return ("Verdict: Halo 1.3.0 already trained these segments, so masking does not explain the missing parallel calls. "
            "Your checkout trains them too; send me this output before launching.")


@app.local_entrypoint()
def main(data: str, run: str, smoke: bool = False) -> None:
    src = Path(data)
    if not src.exists():
        raise SystemExit(f"{data} not found (build it with scripts/build_agent_sft.py)")
    with runs.batch_upload(force=True) as batch:
        batch.put_file(str(src), f"/data/{run}.jsonl")
    print(f"uploaded {src} ({src.stat().st_size / 1e6:.1f} MB) to glimmer-runs:/data/{run}.jsonl")
    rc = (train_smoke if smoke else train_full).remote(run)
    if rc:
        raise SystemExit(f"training exited with {rc}")


# ------------------------------------------------------------------ plain-script commands (deployed app; no live link)

def _names(vol: modal.Volume, path: str) -> list[str]:
    try:
        return sorted(e.path.rstrip("/").split("/")[-1] for e in vol.listdir(path))
    except Exception:  # noqa: BLE001  (missing folder)
        return []


def _deployed(fn: str):
    try:
        f = modal.Function.from_name(APP_NAME, fn)
        f.hydrate()
        return f
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{APP_NAME} is not deployed with {fn} ({type(e).__name__}): run `modal deploy "
                         f"train/modal_sft.py` first") from e


def eval_losses(state: dict) -> list[tuple[int, float]]:
    return [(int(h["step"]), float(h["eval_loss"])) for h in state.get("log_history", []) if "eval_loss" in h]


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch and inspect training on the deployed app (see the docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--run", required=True)
    la.add_argument("--data", help="the dataset to upload (a fresh run); a resumed run reuses the one on the Volume")
    la.add_argument("--resume", action="store_true")
    la.add_argument("--smoke", action="store_true")
    st = sub.add_parser("status")
    st.add_argument("--run", required=True)
    ad = sub.add_parser("adapter")
    ad.add_argument("--run", required=True)
    ad.add_argument("--step", type=int, required=True)
    ad.add_argument("--name", required=True)
    mc = sub.add_parser("maskcheck", help="which segments of the training rows each Halo trains (CPU, a few minutes)")
    mc.add_argument("--data", default="data/sft/glimmer-sft-v1.jsonl")
    mc.add_argument("--n", type=int, default=20, help="rows with a turn of several calls")
    a = ap.parse_args(argv)

    if a.cmd == "maskcheck":
        rows = pick_mask_rows(a.data, a.n)
        if not rows:
            raise SystemExit(f"no row of {a.data} has a turn with several calls")
        print(f"mask check on {len(rows)} rows of {a.data} that hold a turn with several calls; both Halos run on "
              "Modal CPUs (the first start pulls the image, a few minutes) ...", flush=True)
        calls = [_deployed(f).spawn(rows) for f in ("mask_check_release", "mask_check_checkout")]
        rel, chk = (c.get() for c in calls)
        print(f"\nHalo 1.3.0: segment rule {'present' if rel['rule'] else 'absent'}; checkout {chk['halo']}: segment "
              f"rule {'present' if chk['rule'] else 'absent'} (closer {chk['segment_closer']}); turn ends {chk['eos']}\n")
        print(mask_table(rel, chk) + "\n\n" + mask_verdict(rel, chk))
        return 0

    if a.cmd == "launch":
        if a.resume:
            if f"{a.run}.jsonl" not in _names(runs, "/data"):
                raise SystemExit(f"glimmer-runs:/data/{a.run}.jsonl is missing: nothing to resume")
            have = [n for n in _names(runs, f"/checkpoints/{a.run}") if checkpoint_step(n) >= 0]
            print(f"checkpoints on the Volume: {', '.join(sorted(have, key=checkpoint_step)) or 'none'}")
        else:
            if not a.data or not Path(a.data).exists():
                raise SystemExit("--data <file> is required for a fresh run")
            have = _names(runs, f"/checkpoints/{a.run}")
            if have and not only_stray(have):
                raise SystemExit(f"checkpoints/{a.run} already exists on the Volume: add --resume, or pick a new --run")
            with runs.batch_upload(force=True) as batch:
                batch.put_file(a.data, f"/data/{a.run}.jsonl")
            print(f"uploaded {a.data} to glimmer-runs:/data/{a.run}.jsonl")
        call = _deployed("train_smoke" if a.smoke else "train_full").spawn(a.run, a.resume)
        print(f"started {a.run}{' (resume)' if a.resume else ''} on the deployed app: call {call.object_id}\n"
              f"follow it with `modal app logs {APP_NAME}` (Ctrl-C there only stops watching); "
              f"check with `python train/modal_sft.py status --run {a.run}`")
        return 0

    if a.cmd == "status":
        ckpts = sorted((n for n in _names(runs, f"/checkpoints/{a.run}") if checkpoint_step(n) >= 0), key=checkpoint_step)
        print(f"checkpoints of {a.run}: {', '.join(ckpts) or 'none'}")
        if ckpts:
            raw = b"".join(runs.read_file(f"/checkpoints/{a.run}/{ckpts[-1]}/trainer_state.json"))
            state = json.loads(raw)
            print(f"{ckpts[-1]}: step {state.get('global_step')} of {state.get('max_steps')}")
            losses = eval_losses(state)
            if losses:
                low = min(v for _, v in losses)
                print("eval loss: " + ", ".join(f"{s}: {v:.4f}" for s, v in losses) + f"  (lowest {low:.4f})")
        names = _names(adapters, f"/{a.run}")
        if "adapter_model.safetensors" in names or "adapter_model.bin" in names:
            raw = b"".join(adapters.read_file(f"/{a.run}/trainer_state.json")) if "trainer_state.json" in names else b"{}"
            print(f"adapter {a.run} is on the glimmer-auditor-adapters Volume (step {json.loads(raw).get('global_step')})")
        else:
            print(f"no adapter named {a.run} on the glimmer-auditor-adapters Volume yet")
        return 0

    print(_deployed("adapter_from_checkpoint").remote(a.run, a.step, a.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
