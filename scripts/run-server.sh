#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BIN="${BIN:-${ROOT_DIR}/build/strata-nemochonk}"
MODEL="${MODEL:-${ROOT_DIR}/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

if [[ -z "${GPUS:-}" ]]; then
  GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
fi
if [[ -z "${GPU_IDS:-}" ]]; then
  GPU_IDS="$(seq -s, 0 $((GPUS - 1)))"
fi
if [[ -z "${CPU_THREADS:-}" ]]; then
  NPROC="$(nproc)"
  PHYS_CORES="$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ' || echo 0)"
  if [[ "$PHYS_CORES" -ge 16 && "$NPROC" -gt "$PHYS_CORES" ]]; then
    CPU_THREADS="$PHYS_CORES"
  else
    CPU_THREADS="$(( NPROC > 4 ? NPROC - 3 : NPROC ))"
  fi
fi

CTX="${CTX:-262144}"
CHUNK="${CHUNK:-2048}"
MAX_BATCH="${MAX_BATCH:-4}"
PREFILL_CHUNK="${PREFILL_CHUNK:-256}"
KV_TYPE="${KV_TYPE:-q4_0}"
IDX_KV="${IDX_KV:-q8_0}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-${ROOT_DIR}/kv-checkpoints}"
SSD_CACHE_GB="${SSD_CACHE_GB:-64}"

if [[ ! -x "$BIN" ]]; then
  echo "Error: binary not found or not executable: $BIN" >&2
  echo "Build it first via ./install.sh --skip-download" >&2
  exit 1
fi
if [[ ! -d "$MODEL" ]]; then
  echo "Error: model directory not found: $MODEL" >&2
  echo "Download it via: python3 ${ROOT_DIR}/scripts/download-model.py --out-dir \"$MODEL\"" >&2
  exit 1
fi

mkdir -p "$SSD_CACHE_DIR"

exec "$BIN" \
  --model "$MODEL" \
  --gpus "$GPUS" --gpu-ids "$GPU_IDS" \
  --kv "$KV_TYPE" --idx-kv "$IDX_KV" \
  --ctx "$CTX" --chunk "$CHUNK" \
  --max-batch "$MAX_BATCH" --prefill-chunk "$PREFILL_CHUNK" \
  --ssd-cache-dir "$SSD_CACHE_DIR" --ssd-cache-gb "$SSD_CACHE_GB" \
  --mtp 1 --mtp-depth 3 --mtp-adaptive 1 --mtp-sample 1 \
  --lookup 3 --lookup-max-t 5 \
  --cuda-graph 1 \
  --expert-profile auto \
  --cpu-threads "$CPU_THREADS" \
  --host "$HOST" --port "$PORT" \
  "$@"
