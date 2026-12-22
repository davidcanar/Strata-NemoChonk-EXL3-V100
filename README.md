# Strata-NemoChonk-EXL3-V100

A standalone, Volta-tuned (`sm_70`) C++/CUDA inference engine and OpenAI-compatible HTTP/SSE server for running **[NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw)** (`422B` total / `24B` active MoE, `160.4 GiB` weights) at **24.6 tok/s solo decode (up to 30.3 tok/s warm)**, **28.0–29.5 tok/s 4-way concurrent**, and **334–350 tok/s prefill** on **2× NVIDIA Quadro GV100 / Tesla V100 (64 GiB VRAM) + 128 GiB DDR4 RAM**.

Built as a lean (`~2.2 MB`, 60 source files) standalone extraction of `strata-nemochonk` from [Niko1221/Strata](https://github.com/Niko1221/Strata) + EXL3 support from [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork), heavily engineered for Volta FP16 Tensor Cores, multi-die DDR4 NUMA offload, adaptive VRAM hot-set swapping, 4-way continuous batching, and sequential SSD KV checkpoints — with zero Python/PyTorch runtime overhead.

---

## Highlights

- **One-command Linux install:** Auto-detects GPUs, CUDA architecture (`sm_70` or newer), CUDA Toolkit, and a CUDA-compatible GCC host compiler (automatically selecting `g++-14`/`g++-13` on distros shipping GCC 15), builds with CMake + Ninja in `< 60 s`, runs `nc_unit_test`, optionally downloads the 160.4 GiB EXL3 weights, and generates a tuned `start-server.sh`.
- **Volta `sm_70` FP16 Tensor Core Kernels:** Custom EXL3 planar-3 / Hadamard (`mcg`/`mul1`) GEMM kernels and an `sm_70` FP16 WMMA `16×16×16` DSA top-k indexer.
- **Zero-Duplication Single-Copy VRAM + NUMA-Interleaved RAM Split:** Fits the full `160.4 GiB` 422B model inside `64 GiB VRAM + 123.5 GiB RAM` (`~12 GiB` host RAM free, zero swap thrashing) while keeping **30.7% (`5,807 / 18,944`)** of MoE experts resident in HBM2 across all 37 MoE layers (36 main + MTP).
- **Full 37-Layer Adaptive Hot-Set Swapping + 102.9 GiB Page-Locked Arenas:** Tracks and adaptively swaps **all 36 EXL3 main MoE layers plus the MXFP4 MTP draft MoE layer** (with priority VRAM slot boost and `copy_stream` anti-contention gating) while persisting learned placement to `nemochonk.eprof.hotset`.
- **Overlapped Early PCIe Cold-Expert DMA + Native GPU `planar3` Decode:** Pre-queues cold-expert H2D DMA directly from page-locked host RAM alongside GPU hot experts + CPU pool, and decodes `planar3` tiles natively on GPU during decode/verify without an intermediate unplanar pass.
- **2-Stage Dual-GPU Pipeline Micro-Batching (`B=2..4`):** Splits 2–4 concurrent decode streams into two micro-batches overlapped across GPU 0 and GPU 1 simultaneously (`GPU 0 || GPU 1`), automatically raising per-GPU PCIe cold-expert offload to `10/2` across both independent PCIe 3.0 x16 links for **+44.5% to +51.8% higher 4-way throughput** (`28.0–29.5 tok/s` aggregate, `8.0–9.9 tok/s` per stream) with zero extra VRAM.
- **256K Default / Up-to-1M Shared Paged KV (`q4_0` KV + `q8_0` Indexer):** Fixed 256-token pages shared across up to **4 concurrent SSE/JSON requests** with automatic SSD preemption spill and **23–29× faster multi-turn SSD prefix checkpoint reuse** streamed through a single 4 MiB pinned buffer.
- **Cost-Aware MTP-3 Speculative Decoding + Suffix Lookup + CUDA Graphs:** Dynamically picks MTP depth (`0..3`) by realized tok/s (accounting for cold-expert CPU verification cost) while running GDP decode/verify blocks inside CUDA Graphs.
- **Zero-Reload Runtime Tuner (`/tmp/nc_tune`):** Hot-reload K-splitting, decode PCIe offload, swap policy, MTP gating, opt-in INT4 draft `lm_head`, and dual-GPU pipelining live without waiting for a 6-minute model reload.

---

## Quick Start (One-Command Install)

```bash
curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash
```

This clones the ~2.2 MB repository into `~/Strata-NemoChonk-EXL3-V100`, builds `strata-nemochonk` + `nc_unit_test`, verifies the GPU/AVX2 kernels, downloads `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` (~161 GiB, resumable), and writes a ready-to-run `~/Strata-NemoChonk-EXL3-V100/start-server.sh`.

### Common Installer Options

```bash
# Already have the model downloaded? Point to it and skip download:
curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash -s -- \
  --model-dir /path/to/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  --skip-download

# Install with systemd --user service enabled and 1M context default:
curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash -s -- \
  --ctx 1048576 \
  --systemd

# Build only (download weights later via scripts/download-model.py):
curl -fsSL https://raw.githubusercontent.com/davidcanar/Strata-NemoChonk-EXL3-V100/main/install.sh | bash -s -- \
  --skip-download
```

Once installed, start the server:

```bash
~/Strata-NemoChonk-EXL3-V100/start-server.sh
```

Override any runtime setting via environment variables (no rebuild needed):

```bash
# Switch between 256K (fastest default) and full 1M context on the fly:
CTX=1048576 ~/Strata-NemoChonk-EXL3-V100/start-server.sh

# Custom port, thread count, or SSD cache quota:
PORT=8081 CPU_THREADS=44 SSD_CACHE_GB=128 ~/Strata-NemoChonk-EXL3-V100/start-server.sh
```

---

## Measured Benchmarks

All numbers below were measured live on **`NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw`** using [`scripts/benchmark.py`](scripts/benchmark.py) with default 256K context (`--ctx 262144 --kv q4_0 --idx-kv q8_0 --max-batch 4 --prefill-chunk 256 --mtp 1 --mtp-depth 3 --mtp-adaptive 1 --lookup 3 --lookup-max-t 5 --cuda-graph 1 --cpu-threads 24`, fresh nonce on every prompt so `cached=0` unless explicitly testing SSD prefix reuse, zero `/tmp/nc_tune` overrides).

### Reference Machine & Steady-State Footprint

| Component | Configuration / Measured Footprint |
| --- | --- |
| **GPUs** | 2× NVIDIA Quadro GV100 32 GiB HBM2 (`sm_70`, PCIe 3.0 x16, CUDA 12.9) |
| **CPU** | AMD Ryzen Threadripper 2970WX (24c / 48t, `znver1`, 4 NUMA nodes — 2 memory-bearing dies; 24 physical-core pool) |
| **RAM** | 128 GiB DDR4-2666 (`123.5 GiB` usable; `111 GiB` used, **`12 GiB` available**, 0 swap growth) |
| **Storage** | Crucial BX500 SATA SSD (160.4 GiB weights + SSD KV checkpoints) |
| **GPU 0 (`blocks 0..27`)** | `32,276 / 32,768 MiB` — dense `5.40 GiB`, KV+scratch `1.34 GiB`, experts `23.33 GiB` (`159/512` = `31.1%`) |
| **GPU 1 (`blocks 28..51`)** | `32,330 / 32,768 MiB` — dense `6.54 GiB`, KV+scratch `1.34 GiB`, experts `22.32 GiB` (`149/512` = `29.1%`, MTP boosted to ~245 slots) |
| **Expert Placement** | **`5,807 / 18,944` (`30.7%`)** in VRAM + **`102.85 GiB`** in NUMA-interleaved RAM (`102.9 GiB` page-locked across all 37 MoE layers) |
| **Cold Load Time** | `360.3 s` (from SATA SSD, including `5.1 s` to page-lock all 37 host arenas) |

### 1. Solo Decode (`B=1`, 200 tokens, `temperature=0`, `cached=0`)

| Workload | Prompt | Gen | TTFT | Decode Speed | VRAM Hit | MTP Accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coding — C++20 lock-free ring buffer | 58 tok | 200 tok | 0.89 s | **25.81 tok/s** | 83.4% | 42.5% |
| Coding — Python asyncio scheduler | 46 tok | 200 tok | 0.80 s | **26.42 tok/s** | 82.8% | 64.6% |
| Technical — Volta `sm_70` WMMA architecture | 56 tok | 200 tok | 1.03 s | **21.55 tok/s** | 76.7% | 63.4% |
| Reasoning & Prose — MoE NUMA systems design | 57 tok | 200 tok | 1.11 s | **24.66 tok/s** | 80.0% | 60.0% |
| **Average (`B=1` across 4 diverse prompts)** | — | **800 tok** | **0.96 s** | **24.61 tok/s** | **80.7%** | **57.6%** |

> **+22.3% faster** than our initial v1 release (`20.13 → 24.61 tok/s` avg across the exact same 4 prompts). On warm multi-turn sessions (`6K` ctx SSD hit), solo decode reaches **`30.31 tok/s`**.

### 2. 4-Way Concurrent Continuous Batching (`B=4` Simultaneous SSE Streams, 128 tokens each)

With 2-stage dual-GPU pipeline micro-batching (`GPU 0 || GPU 1`) and automatic dual-PCIe `10/2` cold-expert offloading, all 4 requests stream simultaneously (`peak active_slots = 4/4` verified via `/v1/status`) with clean `1024/1024` KV page reclamation:

| Concurrent Stream | Gen | TTFT | Per-Stream Decode | Wall Time | VRAM Hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slot 0 — C++ AVX2 dot product | 128 tok | 1.81 s | **7.96 tok/s** | 17.76 s | 71.9% |
| Slot 1 — Python thread-safe TTL LRU cache | 128 tok | 2.93 s | **8.49 tok/s** | 17.90 s | 71.9% |
| Slot 2 — Cauchy AM-GM induction proof | 128 tok | 3.84 s | **8.95 tok/s** | 18.03 s | 71.8% |
| Slot 3 — Multi-GPU server JSON schema | 128 tok | 3.94 s | **8.96 tok/s** | 18.13 s | 71.8% |
| **4-Way Aggregate Total** | **512 tok** | **1.81–3.94 s** | **28.04 tok/s aggregate** | **18.26 s** | **71.9%** |

> **+44.5% faster aggregate** (`19.41 → 28.04 tok/s`, peaking at **`29.46 tok/s`** / `8.57–9.92 tok/s` per stream on warm prompts) vs. sequential ragged batching.

### 3. Long-Context Fresh Prefill Scaling + Needle-in-a-Haystack Recall

Every prompt carried a unique nonce (`cached=0`) and a random 6-digit needle buried at the midpoint of the document:

| Prompt Length | TTFT | Prefill Throughput | Decode Speed at Depth | Needle Recall |
| ---: | ---: | ---: | ---: | :---: |
| `3,395 tok` | 9.89 s | **343.2 tok/s** | **22.77 tok/s** | Exact (`410000`) |
| `5,967 tok` | 17.08 s | **349.4 tok/s** | — | Exact (`739412`) |
| `13,680 tok` | 39.48 s | **346.5 tok/s** | **19.72 tok/s** | Exact (`423579`) |
| `27,461 tok` | 80.42 s | **341.5 tok/s** | **20.46 tok/s** | Exact (`437158`) |
| `55,007 tok` | 164.93 s | **333.5 tok/s** | **18.02 tok/s** | Exact (`450737`) |

> Notice prefill stays virtually flat at **`334–349 tok/s` all the way out to 55K tokens** while long-context decode jumps **+11% to +28%** (`18.0–22.8 tok/s` at 3.4K–55K depth) with 100% lossless needle recall using `q4_0` KV + `q8_0` Volta FP16-WMMA indexer.

### 4. Multi-Turn SSD Prefix Checkpoint Reuse (After Overwriting All 4 VRAM Slots)

| Turn | Prompt Tokens | TTFT | Speedup | Decode Speed | Needle Recall |
| --- | ---: | ---: | ---: | ---: | :---: |
| Turn 1 (cold prefill + checkpoint save) | `5,967` (`0` cached) | `17.08 s` (`349.4 tok/s`) | `1.0×` | — | Exact (`739412`) |
| *Eviction step* | *4 concurrent unrelated requests overwrite all 4 VRAM slots* | — | — | — | — |
| Turn 2 (multi-turn follow-up) | `5,993` (`5,965` cached) | **`0.73 s`** | **`23.5×` faster** | **`30.31 tok/s`** | Exact (`739412`) |

### Why 256K Is the Default (256K vs. 1M Context Trade-Off)

Full `1,048,576`-token (1M) paged KV works out of the box (`CTX=1048576 ./start-server.sh`), but reserving 4,096 KV pages instead of 1,024 uses ~`4.0 GiB` more VRAM across the two GPUs — which displaces ~`537` resident MoE experts from HBM2 to DDR4 RAM:

| Setting | Shared KV Pages | KV+Scratch / GPU | Resident VRAM Experts | Solo Decode (`B=1`) | 4-Way Aggregate (`B=4`) | Long Prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`--ctx 262144` (Default)** | `1,024` (`256K`) | `1.34 GiB` | **5,807 / 18,944 (`30.7%`)** | **24.6 tok/s** (peak `30.3`) | **28.0 tok/s** (`8.0–9.0`/user) | **334–349 tok/s** |
| **`--ctx 1048576` (Opt-in 1M)** | `4,096` (`1M`) | `~2.7 GiB` | 5,310 / 18,944 (`28.0%`) | 15.9 tok/s | 14.9 tok/s (`3.9–4.1`/user) | ~239 tok/s |

On 2× 32 GiB GPUs, **256K** is the sweet spot for daily coding, agentic, and multi-user traffic (+26% solo decode, +30% 4-way batching, +45% prefill), while **1M** remains one environment variable away whenever you need repository-scale single prompts.

---

## Architecture & Speed Optimizations Explained

### 1. Volta `sm_70` FP16 Tensor Core EXL3 & Indexer Kernels (`nc_exl3_kernels.cu`, `nc_kernels.cu`)
- **EXL3 (`trellis` / Hadamard / `mcg` / `mul1`) GPU Kernels:** Decodes 3-bit EXL3 tiles directly on Volta `sm_70` FP16 Tensor Cores without inflating weights to FP16 in global VRAM, with shared-memory tile staging for `BITS >= 5` (`lm_head`), fixed `split_k` SM-occupancy heuristics (`nb8 < 320` -> `+18–22%` on dense projections), and **native GPU `planar3` decode** on decode/verify (skipping the intermediate unplanar pass on cold PCIe-streamed experts).
- **Volta FP16 WMMA DSA Indexer (`k_dsa_indexer_scores_tc_fp16<IDX_KV>`):** Upstream Strata skipped Tensor Core indexing on `< sm_80`, falling back to scalar FP32. Our `sm_70` `16×16×16` FP16 WMMA indexer reads `Q8_0` indexer keys directly and pairs with an 80-SM parallel 11-bit radix top-k selector up to 1M tokens.

### 2. Zero-Spill `Q14_128` AVX2+FMA CPU EXL3 Kernels + Physical-Core Pool & K-Split (`nc_cpu_exl3_avx2.cpp`, `nc_cpu_mxfp4.cpp`)
- Cold experts residing in host RAM execute on a **1-thread-per-physical-core** worker pool (`--cpu-threads 24` on 24c/48t Threadripper) using a custom zero-spill `Q14_128` AVX2+FMA planar-3 decoder that streams strict `+96 B` sequential cache lines from DDR4 — eliminating Zen1 128-bit AVX2 SMT pipe contention and leaving 24 logical CPUs free for CUDA driver, HTTP, and background swaps.
- **Aggressive Decode K-Split (`exl3_split=4/6`) + Raised Barrier Threshold (`total_toks >= 32`):** Splits decode-shaped EXL3 calls (`1–6` cold groups) into 4 work units per core (`+11.6%` to `+30.2%` faster for `1–4` cold experts) while running small `prepare_in` steps inline to save 36 cross-die thread barriers per step.

### 3. NUMA-Interleaved Host Arena + 102.9 GiB Page-Locked Arenas (`nc_numa_arena.hpp`, `nc_engine.cu`)
- On multi-die CPUs like the Threadripper 2970WX (where only NUMA nodes 0 and 2 have local DDR4 controllers), `NcHostArena` automatically probes `/sys/devices/system/node/node*/meminfo` and calls `mbind(..., MPOL_INTERLEAVE, ...)` across all memory-bearing nodes at 4 KB granularity so every 72 KB expert block stripes evenly across all 4 DDR4 channels.
- At startup, **all 37 cold MoE arenas** (36 main EXL3 + 1 MXFP4 MTP layer, `~102.9 GiB`) are registered with `cudaHostRegister` (`~5.1 s`), enabling zero-bounce PCIe DMA straight from host RAM.

### 4. Full 37-Layer Single-Copy Adaptive VRAM ↔ RAM Hot-Set Exchange (`nc_engine.cu`)
- Duplicating all 150.7 GiB of experts in host RAM isn't possible on a 128 GiB machine. The engine automatically enables a **single-copy split** (every expert lives in *either* VRAM *or* host RAM, never both), reserving **1 spare VRAM slot + 1 spare RAM slot per MoE layer** across all **37 MoE layers (including the MXFP4 MTP draft layer**, which also receives a priority `+96` slot boost via `STRATA_NC_MTP_EXTRA_SLOTS` because it fires 3× per solo step).
- `service_swap` checks `cudaStreamQuery(g.copy_stream) == cudaSuccess` before queuing background swap uploads so hot-set exchanges never contend with foreground `decode_pcie` DMA, and all 37 layers persist to `<model_dir>/nemochonk.eprof.hotset`.

### 5. Early Overlapped PCIe + CPU Cold-Expert Offloading (Prefill, Solo & Dual-GPU Pipeline)
- **Prefill (`T >= 128`):** Streams busy cold experts over PCIe 3.0 x16 straight to GV100 Tensor Cores while the CPU pool simultaneously computes the remaining cold experts.
- **Solo Decode (`decode_pcie=5/3`):** Pre-queues batch-0 cold-expert H2D DMA directly inside `sync_and_dispatch_moe` (overlapping PCIe transfer with GPU hot experts + CPU pool) and decodes `planar3` natively on GPU with zero unplanar overhead.
- **Dual-GPU Pipeline (`auto 10/2`):** When both GPUs run concurrently during 2–4 stream batching, each GPU automatically increases its PCIe offload ratio to `1/2` (`min_cold=2`, `max_off=10`), saturating **both independent PCIe 3.0 x16 buses (`~24 GB/s`) + DDR4 CPU (`~32 GB/s`)** in parallel.

### 6. Cost-Aware MTP-3 Speculative Decoding, Suffix Lookup & CUDA Graphs
- Because verifying extra speculative tokens pulls additional cold MoE experts through DDR4, acceptance rate alone does not guarantee higher tok/s. `mtp_cost_aware=1` continuously measures realized tok/s at each candidate draft depth (`0..3`) and picks the fastest depth dynamically.
- **Suffix Lookup (`--lookup 3 --lookup-max-t 5`)** accelerates code edits, boilerplate, and repeated tool outputs without running the MTP head.
- **CUDA Graphs (`--cuda-graph 1`)** capture the 40 position-independent GDP blocks into single graph launches per decode/verify step.

### 7. Shared Paged KV, 2-Stage Dual-GPU Pipelined 4-Way Batching & Sequential SSD Checkpoints (`nc_ssd_cache.hpp`, `nc_http_batch.hpp`)
- A unified 256-token paged KV pool (`q4_0` K/V + `q8_0` indexer = `424 B/tok/layer` × 13 DSA caches) is shared dynamically across up to 4 active requests.
- **2-Stage Dual-GPU Pipeline Micro-Batching (`pipe_batch=1`):** When 2–4 active slots are decoding, the scheduler splits them into two disjoint micro-batches (`MB0`, `MB1`) and runs `MB0` on GPU 1 (`blocks 28..51` + `lm_head`) **simultaneously** with `MB1` on GPU 0 (`blocks 0..27`) using per-GPU routing buckets and thread-safe CPU pool / swap synchronization — lifting 4-way aggregate throughput from `19.4` to **`28.0–29.5 tok/s` (`+44.5%` to `+51.8%`)** with zero extra VRAM.
- A dedicated accept/control thread serves `/health`, `/v1/models`, and `/v1/status` instantaneously while the scheduler seamlessly drains the pipeline on arrivals, prefills, disconnects, or automatic pause-to-SSD victim preemption.

---

## Live Runtime Tuning (Zero Reload)

You can A/B test cold-expert, batching, and speculative decoding parameters on a running server via `/tmp/nc_tune` (polled at 2 Hz by `nc_tune.hpp`; override path with `STRATA_NC_TUNE_FILE`):

```bash
cat > /tmp/nc_tune <<'EOF'
exl3_split=4
exl3_split_max_groups=6
decode_pcie=5
decode_pcie_min_cold=3
swap=1
swap_thresh=8
swap_prior=50
swap_rate=12
mtp_cost_aware=1
pipe_batch=1
draft_lmhead=0
EOF
```

| Parameter | Default | Description |
| --- | ---: | --- |
| `exl3_split` | `4` | Target CPU work units per thread for decode-shaped EXL3 K-splitting (`0` = off) |
| `exl3_split_max_groups` | `6` | Max cold expert groups in a layer to trigger K-splitting |
| `decode_pcie` | `5` | Max cold experts per layer streamed over PCIe during solo decode/verify (`0` = off; auto `>=10` in dual-GPU pipeline) |
| `decode_pcie_min_cold` | `3` | Minimum cold experts missed per PCIe offload slot during solo decode (auto `2` in dual-GPU pipeline) |
| `swap` | `1` | Enable (`1`) or freeze (`0`) background single-copy VRAM ↔ RAM hot-set swaps (all 37 layers incl. MTP) |
| `swap_thresh` | `8` | Recent-hit threshold before a cold expert can displace a VRAM expert |
| `swap_prior` | `50` | Weight (%) of long-term `nemochonk.eprof` profile vs. recent hits (`0..100`) |
| `swap_rate` | `12` | Max background swaps per second across all layers |
| `mtp_cost_aware` | `1` | Pick MTP depth (`0..3`) by measured tok/s instead of acceptance rate alone |
| `pipe_batch` | `1` | Enable (`1`) or disable (`0`) 2-stage dual-GPU pipeline micro-batching for `B=2..4` concurrent decode |
| `draft_lmhead` | `0` | Opt-in (`STRATA_NC_DRAFT_LMHEAD=1` at startup) `726 MiB` `INT4_G128` draft-only shadow `lm_head` (disabled by default to preserve GPU 1 expert VRAM and higher MTP acceptance) |

---

## API Endpoints & Usage

The server exposes a standard OpenAI-compatible API on `http://<host>:8080/v1`:

- `POST /v1/chat/completions` — streaming SSE (`"stream": true`) and non-streaming chat completions (supports `reasoning_effort`, tool calls, `temperature`, `top_p`, `max_tokens`, `stop`)
- `GET /v1/models` — loaded model metadata
- `GET /v1/status` — live scheduler, paged KV pool, VRAM expert residency, and SSD cache metrics
- `GET /health` — liveness / readiness check

```bash
# Quick chat test
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Explain Volta sm_70 Tensor Cores in 3 bullet points."}],
    "max_tokens": 200,
    "temperature": 0
  }'

# Live engine & KV / SSD status
curl -s http://127.0.0.1:8080/v1/status | python3 -m json.tool

# Run the full reproducible benchmark suite
python3 ~/Strata-NemoChonk-EXL3-V100/scripts/benchmark.py --url http://127.0.0.1:8080
```

---

## Repository Layout

Why a standalone repo instead of a full fork of `Niko1221/Strata`? The upstream Strata monorepo is ~210 MB+ (Electron app, docs, Qwen/HIP/SYCL/Metal engines), whereas the native `strata-nemochonk` C++/CUDA engine and its 11 shared Strata utility files weigh just **~2.2 MB** while keeping identical internal paths (`engine/src/nemochonk/...`) for trivial diffing and upstream sync:

```text
Strata-NemoChonk-EXL3-V100/
├── CMakeLists.txt              # Clean standalone CMake build (strata-nemochonk + nc_unit_test)
├── install.sh                  # One-command Linux installer (GPU/CUDA/GCC auto-detect + build + model download)
├── LICENSE                     # MIT License
├── NOTICE.md                   # Upstream & third-party credits
├── scripts/
│   ├── run-server.sh           # Portable auto-tuning server launcher
│   ├── download-model.py       # Zero-dependency resumable HF downloader (POSIX_FADV_DONTNEED)
│   └── benchmark.py            # Reproducible solo / 4-way / prefill / SSD benchmark suite
└── engine/
    ├── include/strata/...      # Minimal upstream Strata shared headers
    ├── src/
    │   ├── image/vae/          # safetensors_lite.hpp
    │   ├── quant/              # sk_codecs AVX2/baseline runtime dispatch
    │   ├── spec/               # suffix_drafter.cpp
    │   └── nemochonk/          # Full EXL3 + V100 + 4-way + SSD engine sources & nc_unit_test.cpp
    └── third_party/stb/        # stb_image.h
```

---

## Requirements & Troubleshooting

- **OS:** Linux x86_64 (tested on Ubuntu 24.04 / 26.04 LTS) with AVX2 + FMA + F16C CPU.
- **Hardware:** Recommended **>= 64 GiB VRAM** (e.g., 2× GV100 32 GiB or 2× V100 32 GiB) + **>= 128 GiB RAM** + **~230 GB free SSD space** (161 GiB weights + up to 64 GB SSD KV cache). Also builds and runs on Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Hopper (`sm_90`) via `--arch auto`.
- **CUDA Version for V100 / GV100 (`sm_70`):** Use **CUDA 12.x** (e.g. CUDA 12.8 or 12.9). NVIDIA CUDA 13.0+ dropped Volta `sm_70` compilation support.
- **Ubuntu 25.x / 26.04 (GCC 15):** CUDA 12.9 rejects GCC 15 as host compiler. `install.sh` automatically detects and passes `g++-14` (or installs it via `apt-get`) to both `CMAKE_CXX_COMPILER` and `CMAKE_CUDA_HOST_COMPILER`.
- **Manual Build (without `install.sh`):**
  ```bash
  git clone https://github.com/davidcanar/Strata-NemoChonk-EXL3-V100.git
  cd Strata-NemoChonk-EXL3-V100
  cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-14
  cmake --build build -j "$(nproc)"
  ./build/nc_unit_test
  ```

---

## Credits & License

- **Upstream Engine:** [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.37` / `0.1.89`, MIT License)
- **EXL3 Strata Port:** [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork) (MIT License)
- **EXL3 Format:** [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT License)
- **Model Quant:** [Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw)

Licensed under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for full third-party attribution.
