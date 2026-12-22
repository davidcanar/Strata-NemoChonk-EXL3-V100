# Third-Party Notices & Attribution

`Strata-NemoChonk-EXL3-V100` is a standalone, Volta (`sm_70`) and multi-GPU-tuned derivative of the native `strata-nemochonk` engine.

## Upstream Strata (MIT)

Core NemoChonk engine, Tekken v15 tokenizer, DSA/GDP kernels, GGUF/Safetensors loaders, suffix drafter, and HTTP/SSE server originate from [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.37` / engine `0.1.89`, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors).

## EXL3 Support for Strata (MIT)

Initial EXL3 (`trellis` / Hadamard / `mcg` / `mul1`) integration into `strata-nemochonk` builds upon the community PR work from [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork), extended here with Volta `sm_70` FP16 WMMA kernels, zero-spill `Q14_128` AVX2+FMA CPU EXL3 kernels, NUMA-interleaved page-locked arenas, adaptive single-copy hot-set swapping, decode-time PCIe cold-expert offloading, cost-aware MTP-3 gating, 4-way continuous batching, and sequential SSD KV checkpoints.

## EXL3 Quantization Format & Model Weights

- **EXL3 Quantization Format:** [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT License).
- **Target Model Weights:** [Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) (weights are downloaded separately at install time and are governed by their own model license).

## Embedded Single-Header Libraries

- `engine/third_party/stb/stb_image.h` — public domain / MIT (`Sean Barrett`).
