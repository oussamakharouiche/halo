#!/usr/bin/env bash
# Trains the final adapter (rft-r2) with Halo on one node, from public data, with no tokens: the same config
# (configs/sft-glimmer-agent-lora.yaml) and rows (halo-tool-agents/glimmer-agent-efficiency-sft) as the Modal run.
# Run it inside the Halo image from the repository root:  bash projects/glimmer_auditor/scripts/train_local.sh
# Everything is written to $TRAIN_OUT (default /tmp/glimmer_auditor_train), outside the repository; the adapter is
# the newest checkpoint under $TRAIN_OUT/ckpt.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # projects/glimmer_auditor
HALO_ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${TRAIN_OUT:-${TMPDIR:-/tmp}/glimmer_auditor_train}"
mkdir -p "$OUT"
# Halo 1.3.0 trains only the last segment of each model turn; this checkout's Halo trains whole turns.
grep -q segment_closer "$HALO_ROOT/halo/data/completion_spans.py" || { echo "REFUSED: this Halo trains only each turn's last segment"; exit 3; }
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('halo-tool-agents/glimmer-agent-efficiency-sft', 'glimmer-rft-r2.jsonl', repo_type='dataset', local_dir='$OUT')"
sed "s|__DATASET__|$OUT/glimmer-rft-r2.jsonl|" "$HERE/configs/sft-glimmer-agent-lora.yaml" > "$OUT/sft.yaml"
cd "$HALO_ROOT"
halo launch sft "$OUT/sft.yaml" --output_dir="$OUT/ckpt" --report_to=none
