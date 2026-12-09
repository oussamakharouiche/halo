"""Serve Muse Glimmer 30B (and, after SFT, our LoRA adapter) with vLLM on Modal, behind an OpenAI-compatible URL.

Follows Halo's human-docs/modal.md ("Serving with vLLM") and agent-docs/models/muse-glimmer.md: the Halo vLLM
image with the Modal client installed into it, the dev routes off, Glimmer's reasoning and tool parsers, and the
same chat template the training recipes pin. Not run yet: try `modal serve` on a few cards before relying on it.

One-time setup (on the machine that has the Modal CLI):
    pip install modal && modal token new                    # or: modal token set --token-id ... --token-secret ...
    modal secret create glimmer-vllm VLLM_API_KEY=$(python -c "import secrets;print(secrets.token_hex(16))")

Base model (kill test, baselines, probes):
    modal serve projects/glimmer_auditor/serve/modal_vllm_glimmer.py     # live while it runs; prints the URL
With the SFT adapter (upload it first: modal volume put glimmer-auditor-adapters <checkpoint dir> /sft-s42):
    GLIMMER_ADAPTER=sft-s42 modal serve projects/glimmer_auditor/serve/modal_vllm_glimmer.py   # model name "auditor"

Then, on any machine:
    export LOCAL_BASE_URL=https://<workspace>--glimmer-auditor-vllm-serve.modal.run/v1 LOCAL_API_KEY=<VLLM_API_KEY>
    python projects/glimmer_auditor/scripts/kill_test.py --preset local --model glimmer --dry-run 2

The first start downloads ~60 GB of weights into a Volume (minutes); later starts reuse it. The app scales to
zero after 10 idle minutes, so an idle server costs nothing. We use B200 on Modal (same GPU type as training and the measured submission); bf16 weights are 55.5 GiB.

Stack check and re-baseline (cheaper GPU is fine for serving checks):
    GLIMMER_GPU=H200 modal serve projects/glimmer_auditor/serve/modal_vllm_glimmer.py
    python projects/glimmer_auditor/scripts/stack_check.py --target local:glimmer
Stop with Ctrl-C when done and confirm the Modal dashboard shows nothing running.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPU = os.environ.get("GLIMMER_GPU", "B200")
ADAPTER = os.environ.get("GLIMMER_ADAPTER", "")  # a folder name on the adapters Volume, e.g. sft-s42
MAX_LEN = os.environ.get("GLIMMER_MAX_LEN", "32768")  # 24-turn agent runs keep reasoning and tool output
# GLIMMER_PEER=<key>: serve an untuned open peer model instead (own app, model name <key>), for the demo comparison
# only. Its parsers are vLLM's own for that family; nothing of Glimmer's (template, adapters) is used.
VLLM_EXAMPLES = "https://raw.githubusercontent.com/vllm-project/vllm/main/examples"
_QWEN = {"reasoning_parser": "qwen3", "tool_parser": "qwen3_coder", "mm": {"image": 0, "video": 0}}
_GEMMA = {"reasoning_parser": "gemma4", "tool_parser": "gemma4", "mm": {"image": 0, "audio": 0},
          "template_url": f"{VLLM_EXAMPLES}/tool_chat_template_gemma4.jinja"}
PEERS = {
    "qwen": {"model": "Qwen/Qwen3.8-27B", **_QWEN},
    "qwen36": {"model": "Qwen/Qwen3.6-27B", **_QWEN},
    "gemma4": {"model": "google/gemma-4-31B-it", **_GEMMA},
    "gemma4moe": {"model": "google/gemma-4-26B-A4B-it", **_GEMMA},
    "inkling": {"model": "thinkingmachines/Inkling-2-Mini", "reasoning_parser": "inkling", "tool_parser": "inkling",
                "mm": {"image": 0}, "image": "vllm/vllm-openai:inkling-2-mini"},
}
PEER = os.environ.get("GLIMMER_PEER", "")
if PEER and PEER not in PEERS:
    raise SystemExit(f"GLIMMER_PEER={PEER!r}: use one of {sorted(PEERS)}")
PEER_CFG = dict(PEERS.get(PEER, {}))
for _k, _env in (("revision", "PEER_REVISION"), ("reasoning_parser", "PEER_REASONING_PARSER"),
                 ("tool_parser", "PEER_TOOL_PARSER")):
    if os.environ.get(_env):
        PEER_CFG[_k] = os.environ[_env]
if os.environ.get("PEER_CHAT_TEMPLATE") == "none":
    PEER_CFG.pop("template_url", None)
# Halo's template: this file sits at <halo>/projects/glimmer_auditor/serve/, so the Halo root is three levels up.
_here = Path(__file__).resolve()
TEMPLATE = os.environ.get(
    "GLIMMER_TEMPLATE",
    str(_here.parents[3] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja") if len(_here.parents) > 3 else "",
)

image = (
    modal.Image.from_registry(PEER_CFG.get("image", HALO_IMAGE))
    .entrypoint([])
    # Modal reads the image's Python version through `python`; the Halo vLLM image ships only `python3`
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python',
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # The Halo image already has files under /root/.cache, and Modal cannot mount a Volume on a non-empty path:
    # the weights cache gets its own empty mount point, and vLLM keeps the compile cache the image ships with.
    .env({"VLLM_SERVER_DEV_MODE": "0", "GLIMMER_ADAPTER": ADAPTER, "GLIMMER_MAX_LEN": MAX_LEN, "HF_HOME": "/hf-cache",
          "GLIMMER_PEER": PEER, **{k: os.environ[k] for k in ("PEER_REVISION", "PEER_REASONING_PARSER",
                                                              "PEER_TOOL_PARSER", "PEER_CHAT_TEMPLATE")
                                       if k in os.environ}})
)
if PEER_CFG.get("template_url"):
    image = image.run_commands("mkdir -p /templates && python3 -c \"import urllib.request as u; "
                               f"u.urlretrieve('{PEER_CFG['template_url']}', '/templates/peer.jinja')\"")
if modal.is_local() and not PEER:
    if not TEMPLATE or not Path(TEMPLATE).is_file():
        raise SystemExit(f"chat template not found at {TEMPLATE!r}: run from the Halo checkout or set GLIMMER_TEMPLATE")
    image = image.add_local_file(TEMPLATE, "/templates/glimmer.jinja")

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("glimmer-auditor-adapters", create_if_missing=True)

app = modal.App(("glimmer-peer-vllm" if PEER == "qwen" else f"glimmer-peer-{PEER}") if PEER else "glimmer-auditor-vllm")


@app.function(
    image=image,
    gpu=GPU,
    timeout=6 * 60 * 60,
    scaledown_window=10 * 60,
    volumes={"/hf-cache": hf_cache, "/adapters": adapters},
    secrets=[modal.Secret.from_name("glimmer-vllm")],
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=40 * 60)
def serve() -> None:
    if PEER:
        import json
        p = PEER_CFG
        cmd = [
            "vllm", "serve", p["model"], "--revision", p.get("revision", "main"),
            "--served-model-name", PEER,
            "--host", "0.0.0.0", "--port", "8000",
            "--reasoning-parser", p["reasoning_parser"],
            "--tool-call-parser", p["tool_parser"], "--enable-auto-tool-choice",
            "--limit-mm-per-prompt", json.dumps(p["mm"]),   # text-only tasks: no vision or audio memory
            "--max-model-len", os.environ.get("GLIMMER_MAX_LEN", "32768"),
            "--api-key", os.environ["VLLM_API_KEY"],
        ]
        if p.get("template_url"):
            cmd += ["--chat-template", "/templates/peer.jinja"]
        subprocess.Popen(cmd)
        return
    cmd = [
        "vllm", "serve", MODEL,
        "--revision", REVISION,
        "--served-model-name", "glimmer",
        "--host", "0.0.0.0", "--port", "8000",
        "--chat-template", "/templates/glimmer.jinja",
        "--reasoning-parser", "muse_glimmer",
        "--tool-call-parser", "muse_glimmer",
        "--enable-auto-tool-choice",  # vLLM refuses tool_choice="auto" without it
        "--max-model-len", os.environ.get("GLIMMER_MAX_LEN", "32768"),
        "--api-key", os.environ["VLLM_API_KEY"],
    ]
    adapter = os.environ.get("GLIMMER_ADAPTER", "")
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"auditor=/adapters/{adapter}"]
    subprocess.Popen(cmd)
