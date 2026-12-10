#!/usr/bin/env bash
# One command that scores base Muse Glimmer 30B and our adapter (rft-r2) on the pre-registered evaluation.
# It needs no tokens and downloads only public files: the base model, the public adapter and, for the general-skills
# check, MATH-500 and IFEval. Run it from the repository root:
#
#   bash projects/glimmer_auditor/scripts/judge_eval.sh            # rerun: held-out seed 2, scale 1, all four families (about 1 hour)
#   bash projects/glimmer_auditor/scripts/judge_eval.sh full       # held-out seeds 2-9, scales 1 and 4 (the reported result; hours)
#
# What it does:
#   1. Downloads halo-tool-agents/glimmer-30b-agent-efficiency-lora into $OUT/adapters/rft-r2.
#   2. Starts vLLM on this node, serving base Glimmer as "glimmer" and the adapter as "auditor", with Halo's Glimmer
#      chat template and vLLM's muse_glimmer parsers (the same settings as serve/modal_vllm_glimmer.py).
#      If LOCAL_BASE_URL is already set, it uses that OpenAI-compatible server instead and starts nothing.
#   3. Runs scripts/final_eval.py check, run and report. Base and adapter rows are scored on the same items; the
#      report is written to $OUT/rerun/report-rft-r2.md (full: $OUT/final/report-rft-r2.md).
#      Everything is written to $OUT, outside the repository: JUDGE_OUT, default /tmp/glimmer_auditor_eval.
# The general-skills check (MATH-500, IFEval) needs the Python packages `datasets` and `lm-eval[ifeval]`; when they
# are not installed it is skipped with a WARNING and the agent tasks still run.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # keep the checkout clean: nothing is written inside the repository

MODE="${1:-rerun}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # projects/glimmer_auditor
HALO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
OUT="${JUDGE_OUT:-${TMPDIR:-/tmp}/glimmer_auditor_eval}"
mkdir -p "$OUT/adapters"

MODEL="meta-models/Muse-Glimmer-30B"
REVISION="1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER_REPO="halo-tool-agents/glimmer-30b-agent-efficiency-lora"
TEMPLATE="$HALO_ROOT/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
VLLM_PID=""

cleanup() { if [ -n "$VLLM_PID" ]; then kill "$VLLM_PID" 2>/dev/null || true; wait "$VLLM_PID" 2>/dev/null || true; fi; }
trap cleanup EXIT

if [ -z "${LOCAL_BASE_URL:-}" ]; then
  command -v vllm >/dev/null || { echo "vllm is not installed here: run on the Halo vLLM image, or set LOCAL_BASE_URL"; exit 1; }
  [ -f "$TEMPLATE" ] || { echo "missing $TEMPLATE: run from a Halo checkout"; exit 1; }
  echo "[1/3] downloading $ADAPTER_REPO"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$ADAPTER_REPO', local_dir='$OUT/adapters/rft-r2')"
  export LOCAL_API_KEY="${LOCAL_API_KEY:-judge-local-key}"
  echo "[2/3] starting vLLM (first start downloads about 60 GB of weights; log in $OUT/judge-vllm.log)"
  vllm serve "$MODEL" --revision "$REVISION" --served-model-name glimmer --host 127.0.0.1 --port 8000 \
    --chat-template "$TEMPLATE" --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer \
    --enable-auto-tool-choice --max-model-len 32768 --api-key "$LOCAL_API_KEY" \
    --enable-lora --max-lora-rank 64 --lora-modules "auditor=$OUT/adapters/rft-r2" > "$OUT/judge-vllm.log" 2>&1 &
  VLLM_PID=$!
  export LOCAL_BASE_URL="http://127.0.0.1:8000/v1"
  for _ in $(seq 1 240); do
    if curl -sf -H "Authorization: Bearer $LOCAL_API_KEY" "$LOCAL_BASE_URL/models" >/dev/null; then break; fi
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited; see $OUT/judge-vllm.log"; exit 1; }
    sleep 10
  done
else
  export LOCAL_API_KEY="${LOCAL_API_KEY:-judge-local-key}"
  echo "[1-2/3] using the server at LOCAL_BASE_URL"
fi

JOBS="easy_s1,hard_s1,easy_s4,hard_s4,tools"
if python -c "import datasets, lm_eval" 2>/dev/null; then JOBS="$JOBS,general"; else
  echo "WARNING: datasets / lm-eval not installed: the general-skills job (MATH-500, IFEval) is SKIPPED, so those points are NOT reproduced by this run"; fi

echo "[3/3] evaluating ($MODE)"
python scripts/final_eval.py check --tag rft-r2
if [ "$MODE" != "full" ]; then   # rerun (default) and quick: one held-out seed, sized for a 2-hour limit
  python scripts/final_eval.py run --tag rft-r2 --seeds 2 --only easy_s1,hard_s1 --out "$OUT/rerun"
  python scripts/final_eval.py report --tag rft-r2 --seeds 2 --only easy_s1,hard_s1 --out "$OUT/rerun"
else
  python scripts/final_eval.py run --tag rft-r2 --only "$JOBS" --out "$OUT/final"
  python scripts/final_eval.py report --tag rft-r2 --out "$OUT/final"
fi
