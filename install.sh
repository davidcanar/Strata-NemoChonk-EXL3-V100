#!/usr/bin/env bash
# One-command installer for Strata-NemoChonk-EXL3-V100
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash
# Or with options:
#   curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash -s -- \
#     --dir "$HOME/Strata-NemoChonk-EXL3-V100" \
#     --model-dir "$HOME/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw" \
#     --ctx 262144
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/davidcanar/Strata-NemoChonk-EXL3-V100.git}"
HF_MODEL_REPO="${HF_MODEL_REPO:-Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/Strata-NemoChonk-EXL3-V100}"
MODEL_DIR="${MODEL_DIR:-}"
CUDA_ARCH="${CUDA_ARCH:-auto}"
CTX="${CTX:-262144}"
MAX_BATCH="${MAX_BATCH:-4}"
PORT="${PORT:-8080}"
SSD_CACHE_GB="${SSD_CACHE_GB:-64}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
INSTALL_SYSTEMD="${INSTALL_SYSTEMD:-0}"
AUTO_APT="${AUTO_APT:-1}"
START_SERVER="${START_SERVER:-0}"

usage() {
  cat <<'EOF'
Strata-NemoChonk-EXL3-V100 one-command installer

Options:
  --dir PATH           Install directory (default: ~/Strata-NemoChonk-EXL3-V100)
  --model-dir PATH     Path to existing or destination model weights (~161 GiB)
  --arch ARCH          CUDA SM arch, e.g. 70 (GV100/V100), 80, 86, or "auto" (default: auto)
  --ctx N              Default max context: 262144 (recommended) or 1048576 (1M)
  --max-batch N        Max concurrent continuous-batching slots 1..4 (default: 4)
  --port N             HTTP server port (default: 8080)
  --ssd-cache-gb N     Max SSD KV checkpoint cache quota in GB (default: 64)
  --skip-download      Build engine & scripts only (do not download 161 GiB model)
  --skip-tests         Skip nc_unit_test after compilation
  --systemd            Install and enable a systemd --user service (strata-nemochonk)
  --start              Launch the server immediately after installation finishes
  --no-apt             Do not attempt apt-get installation of missing build tools
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)           INSTALL_DIR="$2"; shift 2 ;;
    --model-dir)     MODEL_DIR="$2"; shift 2 ;;
    --arch)          CUDA_ARCH="$2"; shift 2 ;;
    --ctx)           CTX="$2"; shift 2 ;;
    --max-batch)     MAX_BATCH="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --ssd-cache-gb)  SSD_CACHE_GB="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-tests)    SKIP_TESTS=1; shift ;;
    --systemd)       INSTALL_SYSTEMD=1; shift ;;
    --start)         START_SERVER=1; shift ;;
    --no-apt)        AUTO_APT=0; shift ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

log()  { printf '\033[1;36m[install]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }

if [[ "$(uname -s)" != "Linux" ]]; then
  err "This installer targets Linux (detected: $(uname -s))."
fi

# ---- 1. Detect GPUs & CUDA architecture ----
command -v nvidia-smi >/dev/null 2>&1 || err "nvidia-smi not found. Install the NVIDIA driver first."

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
[[ "$GPU_COUNT" -ge 1 ]] || err "No NVIDIA GPUs detected by nvidia-smi."

GPU_LIST=$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader)
log "Detected ${GPU_COUNT} NVIDIA GPU(s):"
echo "$GPU_LIST" | sed 's/^/  /'

if [[ "$CUDA_ARCH" == "auto" ]]; then
  CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
    | tr -d ' .' | sort -u | paste -sd ';' -)
  [[ -n "$CUDA_ARCH" ]] || CUDA_ARCH="70"
fi
log "Target CUDA architecture(s): sm_${CUDA_ARCH//;/,sm_}"

# Check RAM
RAM_GIB=$(awk '/MemTotal:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
VRAM_GIB=$(awk -v m="$VRAM_MIB" 'BEGIN {printf "%.1f", m/1024}')
NPROC=$(nproc)
log "Host resources: ${NPROC} CPU threads, ${RAM_GIB} GiB RAM, ${VRAM_GIB} GiB total VRAM"

if awk -v r="$RAM_GIB" -v v="$VRAM_GIB" 'BEGIN {exit !(r + v < 165)}'; then
  warn "Combined RAM (${RAM_GIB} GiB) + VRAM (${VRAM_GIB} GiB) is below ~170 GiB."
  warn "NemoChonk-Flash-422B EXL3-3.0bpw requires ~161 GiB for weights + KV cache (e.g. 64 GiB VRAM + 128 GiB RAM)."
fi

# ---- 2. Find CUDA Toolkit (nvcc) ----
NVCC_BIN=""
for cand in \
  "$(command -v nvcc 2>/dev/null || true)" \
  /usr/local/cuda/bin/nvcc \
  /usr/local/cuda-12.9/bin/nvcc \
  /usr/local/cuda-12.8/bin/nvcc \
  /usr/local/cuda-12/bin/nvcc \
  /usr/local/cuda-11.8/bin/nvcc; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    NVCC_BIN="$cand"
    break
  fi
done
if [[ -z "$NVCC_BIN" ]]; then
  err "CUDA Toolkit (nvcc) not found in PATH or /usr/local/cuda. Install CUDA 12.x (note: CUDA 12.x is the last major series supporting Volta sm_70)."
fi
CUDA_VER=$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -n 1)
log "Found nvcc ${CUDA_VER}: ${NVCC_BIN}"

if [[ "$CUDA_ARCH" == *"70"* ]] && awk -v v="$CUDA_VER" 'BEGIN {exit !(v >= 13.0)}'; then
  err "CUDA ${CUDA_VER} dropped Volta (sm_70) support. Install CUDA 12.x (e.g. CUDA 12.8 or 12.9) for GV100 / V100 GPUs."
fi

# ---- 3. Ensure build tools (git, cmake >= 3.24, ninja, python3, compatible g++) ----
MISSING_PKGS=()
command -v git     >/dev/null 2>&1 || MISSING_PKGS+=(git)
command -v cmake   >/dev/null 2>&1 || MISSING_PKGS+=(cmake)
command -v ninja   >/dev/null 2>&1 || MISSING_PKGS+=(ninja-build)
command -v python3 >/dev/null 2>&1 || MISSING_PKGS+=(python3)
command -v g++     >/dev/null 2>&1 || MISSING_PKGS+=(g++)

# Pick a CUDA-compatible g++ host compiler (Ubuntu 26.04 ships g++-15 which CUDA 12.9 rejects)
pick_cxx() {
  local max_gcc=99
  if awk -v v="$CUDA_VER" 'BEGIN {exit !(v < 12.0)}'; then max_gcc=11
  elif awk -v v="$CUDA_VER" 'BEGIN {exit !(v < 12.4)}'; then max_gcc=12
  elif awk -v v="$CUDA_VER" 'BEGIN {exit !(v < 12.8)}'; then max_gcc=13
  elif awk -v v="$CUDA_VER" 'BEGIN {exit !(v < 13.0)}'; then max_gcc=14
  fi
  for cand in g++ g++-14 g++-13 g++-12 g++-11; do
    if command -v "$cand" >/dev/null 2>&1; then
      local maj
      maj=$("$cand" -dumpversion | cut -d. -f1)
      if [[ "$maj" -le "$max_gcc" ]]; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  return 1
}

CXX_BIN="$(pick_cxx || true)"
if [[ -z "$CXX_BIN" ]]; then
  if awk -v v="$CUDA_VER" 'BEGIN {exit !(v < 13.0 && v >= 12.8)}'; then
    MISSING_PKGS+=(g++-14)
  else
    MISSING_PKGS+=(g++-13)
  fi
fi

if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
  if [[ "$AUTO_APT" == "1" ]] && command -v apt-get >/dev/null 2>&1; then
    log "Installing missing build tools via apt-get: ${MISSING_PKGS[*]}"
    if [[ "$(id -u)" -eq 0 ]]; then
      apt-get update -qq && apt-get install -y "${MISSING_PKGS[@]}"
    else
      sudo apt-get update -qq && sudo apt-get install -y "${MISSING_PKGS[@]}"
    fi
    CXX_BIN="$(pick_cxx || true)"
  else
    err "Missing required build tools: ${MISSING_PKGS[*]}. Install them and re-run."
  fi
fi
[[ -n "$CXX_BIN" ]] || err "No CUDA ${CUDA_VER}-compatible g++ compiler found (install g++-14 or g++-13)."
log "Using C++ host compiler: ${CXX_BIN} ($("$CXX_BIN" -dumpversion))"

# ---- 4. Clone or update repository ----
if [[ -d "$INSTALL_DIR/.git" ]]; then
  log "Updating existing repository in ${INSTALL_DIR}..."
  git -C "$INSTALL_DIR" pull --ff-only
elif [[ -f "$INSTALL_DIR/CMakeLists.txt" && -d "$INSTALL_DIR/engine/src/nemochonk" ]]; then
  log "Using existing source tree in ${INSTALL_DIR}..."
else
  log "Cloning ${REPO_URL} -> ${INSTALL_DIR}..."
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

# ---- 5. Configure & build strata-nemochonk + nc_unit_test ----
BUILD_DIR="${INSTALL_DIR}/build"
log "Configuring CMake + Ninja in ${BUILD_DIR}..."
export CUDAHOSTCXX="$CXX_BIN"
cmake -S "$INSTALL_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
  -DCMAKE_CUDA_HOST_COMPILER="$CXX_BIN" \
  -DCMAKE_CXX_COMPILER="$CXX_BIN"

log "Building strata-nemochonk and nc_unit_test (${NPROC} jobs)..."
cmake --build "$BUILD_DIR" -j "$NPROC"

if [[ "$SKIP_TESTS" != "1" ]]; then
  log "Running nc_unit_test to verify GPU + AVX2 EXL3 kernels..."
  "$BUILD_DIR/nc_unit_test"
fi

# ---- 6. Download NemoChonk-Flash-422B-A24B EXL3 3.0bpw model (optional) ----
if [[ -z "$MODEL_DIR" ]]; then
  MODEL_DIR="${INSTALL_DIR}/models/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"
fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  if [[ -f "$MODEL_DIR/model.safetensors.index.json" && -f "$MODEL_DIR/model-00036-of-00036.safetensors" ]]; then
    log "Model weights already present at ${MODEL_DIR} (verifying via resumable downloader)..."
  else
    mkdir -p "$(dirname "$MODEL_DIR")"
    FREE_GB=$(df -BG --output=avail "$(dirname "$MODEL_DIR")" | tail -n 1 | tr -dc '0-9')
    if [[ -n "$FREE_GB" && "$FREE_GB" -lt 170 ]]; then
      warn "Only ${FREE_GB} GiB free on $(dirname "$MODEL_DIR"); model requires ~161 GiB."
      err "Free disk space or re-run with --model-dir /path/with/space (or --skip-download)."
    fi
    log "Downloading ${HF_MODEL_REPO} (~161 GiB) to ${MODEL_DIR}..."
  fi
  python3 "${INSTALL_DIR}/scripts/download-model.py" \
    --repo "$HF_MODEL_REPO" \
    --out-dir "$MODEL_DIR"
else
  log "Skipping model download (--skip-download). Download later with:"
  log "  python3 ${INSTALL_DIR}/scripts/download-model.py --out-dir \"${MODEL_DIR}\""
fi

# ---- 7. Generate tailored launcher script & optional systemd user service ----
GPU_IDS=$(seq -s, 0 $((GPU_COUNT - 1)))
PHYS_CORES=$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' ' || echo 0)
if [[ "$PHYS_CORES" -ge 16 && "$NPROC" -gt "$PHYS_CORES" ]]; then
  CPU_THREADS="$PHYS_CORES"
else
  CPU_THREADS=$(( NPROC > 4 ? NPROC - 3 : NPROC ))
fi
SSD_CACHE_DIR="${INSTALL_DIR}/kv-checkpoints"
mkdir -p "$SSD_CACHE_DIR"

START_SCRIPT="${INSTALL_DIR}/start-server.sh"
cat > "$START_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export BIN="${BUILD_DIR}/strata-nemochonk"
export MODEL="\${MODEL:-${MODEL_DIR}}"
export GPUS="\${GPUS:-${GPU_COUNT}}"
export GPU_IDS="\${GPU_IDS:-${GPU_IDS}}"
export CTX="\${CTX:-${CTX}}"
export MAX_BATCH="\${MAX_BATCH:-${MAX_BATCH}}"
export PORT="\${PORT:-${PORT}}"
export CPU_THREADS="\${CPU_THREADS:-${CPU_THREADS}}"
export SSD_CACHE_DIR="\${SSD_CACHE_DIR:-${SSD_CACHE_DIR}}"
export SSD_CACHE_GB="\${SSD_CACHE_GB:-${SSD_CACHE_GB}}"
exec "${INSTALL_DIR}/scripts/run-server.sh" "\$@"
EOF
chmod +x "$START_SCRIPT" "${INSTALL_DIR}/scripts/run-server.sh" "${INSTALL_DIR}/scripts/download-model.py" "${INSTALL_DIR}/scripts/benchmark.py"

if [[ "$INSTALL_SYSTEMD" == "1" ]]; then
  UNIT_DIR="$HOME/.config/systemd/user"
  mkdir -p "$UNIT_DIR"
  cat > "${UNIT_DIR}/strata-nemochonk.service" <<EOF
[Unit]
Description=Strata NemoChonk-422B EXL3 V100 OpenAI-Compatible Server
After=network-online.target

[Service]
Type=simple
WorkingDirectory=${INSTALL_DIR}
ExecStart=${START_SCRIPT}
Restart=on-failure
RestartSec=10
StandardOutput=append:${INSTALL_DIR}/nemochonk-server.log
StandardError=append:${INSTALL_DIR}/nemochonk-server.log

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable strata-nemochonk.service
  log "Installed systemd user unit: strata-nemochonk.service (start with: systemctl --user start strata-nemochonk)"
fi

cat <<EOF

========================================================================
 Strata-NemoChonk-EXL3-V100 installed successfully!
========================================================================
 Binary:      ${BUILD_DIR}/strata-nemochonk
 Model dir:   ${MODEL_DIR}
 Launcher:    ${START_SCRIPT}
 Context:     ${CTX} tokens (override with CTX=1048576 for 1M)
 Concurrency: up to ${MAX_BATCH} simultaneous continuous-batching streams
 SSD Cache:   ${SSD_CACHE_DIR} (quota: ${SSD_CACHE_GB} GB)

 Start the server:
   ${START_SCRIPT}

 Run benchmarks once loaded:
   python3 ${INSTALL_DIR}/scripts/benchmark.py --url http://127.0.0.1:${PORT}

 Check live status / VRAM / KV pool / SSD checkpoints:
   curl -s http://127.0.0.1:${PORT}/v1/status
========================================================================
EOF

if [[ "$START_SERVER" == "1" ]]; then
  log "Starting server now..."
  exec "$START_SCRIPT"
fi
