// engine/src/nemochonk/nc_exl3_kernels.cuh - Volta sm_70+ EXL3 mul1 CUDA trunk & MoE expert kernels.
#pragma once

#include "nc_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

// Reorder raw safetensors trellis [ki, nj, bits*16] into 128-col HAD_BLOCK-major [nj/8, ki, 8, bits*16].
// When planar3=true (requires bits==3), each 24-dword tile is also mod-3 deinterleaved into 3x8 dwords for zero-blend AVX2.
void nc_exl3_reorder_tiles_b8(const uint16_t* src, uint16_t* dst,
                              int ki, int nj, int bits, bool planar3) noexcept;

// Convert a host planar3 EXL3_K3 expert blob [w1_packed | w1_suh_svh | w2_packed | w2_suh_svh] back to GPU TC-tile order.
void nc_exl3_unplanar3_expert(const uint8_t* src, uint8_t* dst,
                              size_t w1_packed_bytes, size_t w1_scale_bytes,
                              size_t w2_packed_bytes, size_t w2_scale_bytes) noexcept;

// Fast in-place HBM2 GPU unplanar3 conversion for a batch of `n_exp` staged EXL3_K3 experts (0B smem, warp-register swap).
void nc_exl3_unplanar3_batch_gpu(uint8_t* d_stage_base, int n_exp, size_t eb_total,
                                 size_t w1_packed_bytes, size_t w1_scale_bytes,
                                 size_t w2_packed_bytes, cudaStream_t stream);

// Dense/trunk EXL3 mul1 linear projection:
// - M <= 8: warp-coalesced register-unpacked mul1 GEMV (with fused or deterministic split-K H128 epilogue)
// - M >  8: single-kernel 34KB-smem FP16 reconstruct + Volta sm_70 / Turing+ cuBLAS FP16 Tensor Core GEMM
void nc_exl3_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const NcLinearWeight& W,
                    __nv_bfloat16* C, int M,
                    __nv_bfloat16* scratch, size_t scratch_elems,
                    cudaStream_t stream);

void nc_exl3_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const NcLinearWeight& W,
                        float* C, int M,
                        __nv_bfloat16* scratch, size_t scratch_elems,
                        cudaStream_t stream);

// Routed MoE EXL3 K=3 mul1 GPU execution (supports both grouped and ungrouped tasks):
// Fuses w1 -> H128 -> *w1_svh -> clamped_relu2 -> *w2_suh -> H128 in shared memory, followed by adaptive split-K w2.
void nc_exl3_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    float* f32_scratch, size_t f32_scratch_floats,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_wmma_tc = false, int max_group_cnt = 8,
    bool planar3 = false);

// Fast lossless INT4_G128 draft-only lm_head built on GPU from an EXL3 output head (used only for MTP drafting).
bool nc_exl3_build_draft_lmhead_int4(const NcLinearWeight& W,
                                     uint32_t* d_q4, uint16_t* d_sc_f16,
                                     __nv_bfloat16* scratch, size_t scratch_elems,
                                     cudaStream_t stream);

void nc_exl3_draft_lmhead_m1(const __nv_bfloat16* A,
                             const uint32_t* d_q4, const uint16_t* d_sc_f16,
                             float* d_logits, int K, int N,
                             __nv_bfloat16* scratch, cudaStream_t stream);

void nc_exl3_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    float* f32_scratch, size_t f32_scratch_floats,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

}  // namespace strata::nemochonk
