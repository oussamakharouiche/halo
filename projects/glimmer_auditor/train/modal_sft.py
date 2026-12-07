"""Stage A LoRA SFT on Modal: one B200, Halo 1.3.0's own training image, `halo launch sft`.

Run from projects/glimmer_auditor:

    modal run train/modal_sft.py --data data/sft/glimmer-sft-v1.jsonl --run sft-v1-smoke --smoke   # 5 steps, 1 h cap
    modal run train/modal_sft.py --data data/sft/glimmer-sft-v1.jsonl --run sft-v1                 # full run, 6 h cap

What it does:
  - uploads the dataset to the `glimmer-runs` Volume (/data/<run>.jsonl);
  - fills configs/sft-glimmer-agent-lora.yaml (dataset path; chat template = the same file serve/modal_vllm_glimmer.py
    serves with, so training and serving render alike) and runs `halo launch sft` inside the Halo image;
  - keeps checkpoints on the Volume (/checkpoints/<run>) and copies the final adapter to the
    `glimmer-auditor-adapters` Volume, where `GLIMMER_ADAPTER=<run> modal serve serve/modal_vllm_glimmer.py` finds it;
  - prints the first decoded training sample (log_decoded_samples) so the segments can be checked.

Weights come from the `hf-cache` Volume the vLLM server already filled (same revision), so nothing downloads twice.
Every function has a hard timeout. Costs: B200 is about $7.49/h on Modal.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Paths into the repo exist only on the machine that launches the run. Inside the container this file is
# /root/modal_sft.py, so nothing may index its parents there (that crash-looped the first smoke run).
_LOCAL = Path(__file__).resolve().parent.parents if modal.is_local() else None
CONFIG = (_LOCAL[0] / "configs/sft-glimmer-agent-lora.yaml") if _LOCAL else Path("/configs/sft.yaml")
TEMPLATE = (_LOCAL[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja") if _LOCAL else Path(
    "/templates/glimmer.jinja")

image = (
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
if modal.is_local():  # as serve/modal_vllm_glimmer.py: the files exist only on the machine that launches the run
    for f in (CONFIG, TEMPLATE):
        if not f.is_file():
            raise SystemExit(f"{f} not found: run from projects/glimmer_auditor inside the Halo checkout")
    image = image.add_local_file(str(CONFIG), "/configs/sft.yaml").add_local_file(str(TEMPLATE), "/templates/glimmer.jinja")

app = modal.App("glimmer-agent-sft")
runs = modal.Volume.from_name("glimmer-runs", create_if_missing=True, version=2)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("glimmer-auditor-adapters", create_if_missing=True)
VOLUMES = {"/mnt/halo": runs, "/hf-cache": hf_cache, "/adapters": adapters}


def fill_config(text: str, dataset: str) -> str:
    """The run's config: our dataset on the Volume and the served chat template."""
    assert "__DATASET__" in text and "chat_template: jinja-templates/" in text
    out = text.replace("__DATASET__", dataset)
    return "\n".join("chat_template: /templates/glimmer.jinja" if ln.startswith("chat_template:") else ln
                     for ln in out.splitlines()) + "\n"


def _train(run: str, smoke: bool) -> int:
    for sub in ("hf/datasets", "configs", "checkpoints"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    cfg = Path(f"/mnt/halo/configs/{run}.yaml")
    cfg.write_text(fill_config(Path("/configs/sft.yaml").read_text(), f"/mnt/halo/data/{run}.jsonl"))
    out = Path(f"/mnt/halo/checkpoints/{run}")
    cmd = ["halo", "launch", "sft", str(cfg), f"--output_dir={out}"]
    if smoke:
        cmd += ["--max_steps=5", "--eval_strategy=no", "--save_strategy=no"]
    print("running:", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd="/workspace", env=os.environ.copy()).returncode
    sample = out / "log/train_sample.txt"
    if sample.exists():
        print("\n===== first decoded training sample (first 4,000 characters) =====\n" + sample.read_text()[:4000])
    found = sorted(out.rglob("adapter_config.json"), key=lambda p: p.stat().st_mtime)
    if rc == 0 and found:
        dst = Path("/adapters") / run
        shutil.copytree(found[-1].parent, dst, dirs_exist_ok=True)
        print(f"adapter copied to the glimmer-auditor-adapters Volume as {run} (from {found[-1].parent})")
        adapters.commit()
    runs.commit()
    return rc


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=60 * 60)
def train_smoke(run: str) -> int:
    return _train(run, smoke=True)


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=6 * 60 * 60)
def train_full(run: str) -> int:
    return _train(run, smoke=False)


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
