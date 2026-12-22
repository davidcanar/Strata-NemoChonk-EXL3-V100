// engine/src/nemochonk/nc_exl3_kernels.cu - Volta sm_70+ EXL3 mul1 CUDA trunk & MoE expert kernels.
// High-bandwidth sm_70 decode + WMMA Tensor Core prefill edition:
//  - Coalesced warp-register __shfl_sync tile loads (1-2 LDG/lane vs 16; 0 tile smem, 0 meta[8] regs)
//  - Parallel compile-time bit extraction + native Volta 0x6400 half2 bit-cast & __hfma2 decoding
//  - Specialized M=1..6 trunk/lm_head GEMV & CNT=1,2,4,6,8 grouped MoE kernels (50% occupancy, 0 spills)
//  - Native Volta sm_70 16x16x16 FP16 WMMA Tensor Core grouped MoE kernels for T >= 16 prefill
#include "nc_exl3_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

// ---- Host tile reordering helpers ----

static inline void pack_tile_planar3_u32(const uint32_t* src, uint32_t* dst) noexcept {
    for (int p = 0; p < 3; ++p) {
        for (int k = 0; k < 8; ++k) {
            dst[p * 8 + k] = src[k * 3 + p];
        }
    }
}

static inline void unpack_tile_planar3_u32(const uint32_t* src, uint32_t* dst) noexcept {
    for (int p = 0; p < 3; ++p) {
        for (int k = 0; k < 8; ++k) {
            dst[k * 3 + p] = src[p * 8 + k];
        }
    }
}

void nc_exl3_reorder_tiles_b8(const uint16_t* src, uint16_t* dst,
                              int ki, int nj, int bits, bool planar3) noexcept {
    const int words16 = bits * 16;
    const size_t tile_bytes = (size_t)words16 * sizeof(uint16_t);
    for (int i = 0; i < ki; ++i) {
        for (int j = 0; j < nj; ++j) {
            const int b = j >> 3;
            const int sub = j & 7;
            const uint16_t* s = src + ((size_t)i * nj + j) * (size_t)words16;
            uint16_t* d = dst + (((size_t)b * ki + i) * 8u + (size_t)sub) * (size_t)words16;
            if (planar3 && bits == 3) {
                uint32_t s32[24], d32[24];
                std::memcpy(s32, s, 96);
                pack_tile_planar3_u32(s32, d32);
                std::memcpy(d, d32, 96);
            } else {
                std::memcpy(d, s, tile_bytes);
            }
        }
    }
}

void nc_exl3_unplanar3_expert(const uint8_t* src, uint8_t* dst,
                              size_t w1_packed_bytes, size_t w1_scale_bytes,
                              size_t w2_packed_bytes, size_t w2_scale_bytes) noexcept {
    auto unplanar_region = [](const uint8_t* sp, uint8_t* dp, size_t nbytes) {
        const size_t ntiles = nbytes / 96u;
        for (size_t t = 0; t < ntiles; ++t) {
            uint32_t s32[24], d32[24];
            std::memcpy(s32, sp + t * 96u, 96u);
            unpack_tile_planar3_u32(s32, d32);
            std::memcpy(dp + t * 96u, d32, 96u);
        }
    };
    unplanar_region(src, dst, w1_packed_bytes);
    std::memcpy(dst + w1_packed_bytes, src + w1_packed_bytes, w1_scale_bytes);
    const size_t off2 = w1_packed_bytes + w1_scale_bytes;
    unplanar_region(src + off2, dst + off2, w2_packed_bytes);
    std::memcpy(dst + off2 + w2_packed_bytes, src + off2 + w2_packed_bytes, w2_scale_bytes);
}

// ---- Device helpers ----

namespace {

constexpr float kHad128Scale   = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kMul1Scale     = 0.00676727294921875f; // half(0x1EEE) = 887 / 131072
constexpr float kMul1BiasMagic = -56771.453125f;       // -(8388608.0 * kMul1Scale) + (-3.453125f), exact in fp32!

__device__ __forceinline__ float exl3_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 exl3_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) {
        uint16_t nan_bf16 = static_cast<uint16_t>((i >> 16) | 0x0040u);
        __nv_bfloat16 out;
        memcpy(&out, &nan_bf16, 2);
        return out;
    }
    uint32_t lsb = (i >> 16) & 1u;
    uint16_t raw = static_cast<uint16_t>((i + 0x7FFFu + lsb) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float exl3_f16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, 2);
    return __half2float(hv);
}

// Parallel dependency-free extraction of 16-bit window at compile-time offset `OFF = s * BITS` from (hi:lo)
template <int OFF>
__device__ __forceinline__ uint32_t exl3_ext16(uint32_t hi, uint32_t lo) {
    if constexpr (OFF == 0) {
        return hi >> 16;
    } else if constexpr (OFF + 16 <= 32) {
        return (hi >> (16 - OFF)) & 0xFFFFu;
    } else if constexpr (OFF < 32) {
        return __funnelshift_l(lo, hi, OFF) >> 16;
    } else if constexpr (OFF == 32) {
        return lo >> 16;
    } else {
        return (lo >> (48 - OFF)) & 0xFFFFu;
    }
}

// Coalesced warp-register tile loader (1-2 LDG/lane -> 3 shfl -> 64-bit aligned bitstream window (hi:lo))
template <int BITS>
__device__ __forceinline__ void exl3_shfl_load_tile(
    const uint32_t* __restrict__ p_tile, int lane,
    int w0_idx, int w1_idx, int w2_idx, int b_off,
    uint32_t& out_hi, uint32_t& out_lo)
{
    constexpr int NW = BITS * 8;
    uint32_t u0, u1, u2;
    if constexpr (NW <= 32) {
        uint32_t my_w = (lane < NW) ? __ldg(&p_tile[lane]) : 0u;
        u0 = __shfl_sync(0xFFFFFFFFu, my_w, w0_idx);
        u1 = __shfl_sync(0xFFFFFFFFu, my_w, w1_idx);
        u2 = __shfl_sync(0xFFFFFFFFu, my_w, w2_idx);
    } else {
        uint32_t my_lo = __ldg(&p_tile[lane]);
        uint32_t my_hi = (lane + 32 < NW) ? __ldg(&p_tile[lane + 32]) : 0u;
        uint32_t a0 = __shfl_sync(0xFFFFFFFFu, my_lo, w0_idx & 31);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_hi, w0_idx & 31);
        u0 = (w0_idx < 32) ? a0 : b0;
        uint32_t a1 = __shfl_sync(0xFFFFFFFFu, my_lo, w1_idx & 31);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_hi, w1_idx & 31);
        u1 = (w1_idx < 32) ? a1 : b1;
        uint32_t a2 = __shfl_sync(0xFFFFFFFFu, my_lo, w2_idx & 31);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_hi, w2_idx & 31);
        u2 = (w2_idx < 32) ? a2 : b2;
    }
    out_hi = __funnelshift_l(u1, u0, b_off);
    out_lo = __funnelshift_l(u2, u1, b_off);
}

// Decode two mul1 codewords directly into native __half2 using 0x6400 half-bitcast + __hfma2 (0 I2F ops!)
__device__ __forceinline__ __half2 exl3_decode_mul1_h2(uint32_t wa, uint32_t wb) {
    uint32_t xa = wa * 0x83DCD12Du;
    uint32_t xb = wb * 0x83DCD12Du;
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    uint32_t sa, sb;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sa) : "r"(xa));
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0x6400;" : "=r"(sb) : "r"(xb));
    uint32_t packed = __byte_perm(sa, sb, 0x5410);
    __half2 h = *reinterpret_cast<const __half2*>(&packed);
    const uint32_t sc_bits = 0x1EEE1EEEu;
    const uint32_t bi_bits = 0xC931C931u;
    return __hfma2(h, *reinterpret_cast<const __half2*>(&sc_bits), *reinterpret_cast<const __half2*>(&bi_bits));
#else
    uint32_t sa = (xa & 0xFFu) + ((xa >> 8) & 0xFFu) + ((xa >> 16) & 0xFFu) + (xa >> 24);
    uint32_t sb = (xb & 0xFFu) + ((xb >> 8) & 0xFFu) + ((xb >> 16) & 0xFFu) + (xb >> 24);
    float fa = __fmaf_rn(__uint_as_float(0x4B000000u | sa), kMul1Scale, kMul1BiasMagic);
    float fb = __fmaf_rn(__uint_as_float(0x4B000000u | sb), kMul1Scale, kMul1BiasMagic);
    return __floats2half2_rn(fa, fb);
#endif
}

__device__ __forceinline__ float exl3_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    float sq = (c > 0.0f) ? (c * c) : 0.0f;
    return exl3_bf16_to_f32(exl3_f32_to_bf16(sq));
}

// Warp-register 128-point natural Sylvester Hadamard (scaled by 1/sqrt(128)).
__device__ __forceinline__ void exl3_fwht128_warp(float (&v)[4], int lane) {
    {
        float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a1; v[1] = a0 - a1;
        v[2] = a2 + a3; v[3] = a2 - a3;
    }
    {
        float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
        v[0] = a0 + a2; v[2] = a0 - a2;
        v[1] = a1 + a3; v[3] = a1 - a3;
    }
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v[q], mask);
            v[q] = neg ? (o - v[q]) : (v[q] + o);
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[q] *= kHad128Scale;
    }
}

// ---- Prescale + Hadamard128 -> __half2 for M rows (2x smaller L2/HBM2 footprint!) ----
// Grid: (K / 128, M), Block: 32 threads (1 warp)
__global__ void k_exl3_prescale_had128_h2(const __nv_bfloat16* __restrict__ A,
                                          const uint16_t* __restrict__ suh,
                                          __half2* __restrict__ xh2,
                                          int K) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = b * 128 + lane * 4;
    const __nv_bfloat16* a_row = A + (size_t)m * K + base;
    const uint16_t* s_ptr = suh + base;

    float v[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        v[q] = exl3_bf16_to_f32(a_row[q]) * exl3_f16_to_f32(s_ptr[q]);
    }
    exl3_fwht128_warp(v, lane);
    __half2 out2[2] = {
        __floats2half2_rn(fminf(fmaxf(v[0], -65504.0f), 65504.0f),
                          fminf(fmaxf(v[1], -65504.0f), 65504.0f)),
        __floats2half2_rn(fminf(fmaxf(v[2], -65504.0f), 65504.0f),
                          fminf(fmaxf(v[3], -65504.0f), 65504.0f))
    };
    __half2* dst = xh2 + (size_t)m * (K >> 1) + (base >> 1);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out2);
}

// ---- Postscale + Hadamard128 for split_k > 1 ----
template <typename OutT>
__global__ void k_exl3_postscale_had128(const float* __restrict__ z_split,
                                        const uint16_t* __restrict__ svh,
                                        OutT* __restrict__ C,
                                        int M, int N, int split_k) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = b * 128 + lane * 4;
    const size_t mn_stride = (size_t)M * N;
    const float* zp = z_split + (size_t)m * N + base;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sk = 0; sk < split_k; ++sk) {
        float4 z4 = *reinterpret_cast<const float4*>(zp + (size_t)sk * mn_stride);
        v[0] += z4.x; v[1] += z4.y; v[2] += z4.z; v[3] += z4.w;
    }
    exl3_fwht128_warp(v, lane);
    const uint16_t* s_ptr = svh + base;
    OutT* out_p = C + (size_t)m * N + base;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float val = v[q] * exl3_f16_to_f32(s_ptr[q]);
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            out_p[q] = exl3_f32_to_bf16(val);
        } else {
            out_p[q] = val;
        }
    }
}

// ---- Coalesced __shfl_sync + native half2 HFMA2 GEMV for M = 1..8 rows (50% SM occupancy on sm_70!) ----
template <int BITS, int M_FIX, typename OutT, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS) k_exl3_gemv_b8_h2(
    const __half2* __restrict__ xh2,
    const uint32_t* __restrict__ trellis_b8,
    const uint16_t* __restrict__ svh,
    float* __restrict__ z_split,
    OutT* __restrict__ C,
    int M_rt, int K, int N)
{
    constexpr int NW = BITS * 8;
    constexpr int CAP = (M_FIX > 0) ? M_FIX : 8;
    const int M = (M_FIX > 0) ? M_FIX : M_rt;
    const int b = blockIdx.x;
    const int sk = blockIdx.y;
    const int split_k = gridDim.y;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ki = K >> 4;
    const int kh2 = K >> 1;

    const int ti0 = (ki * sk) / split_k;
    const int ti1 = (ki * (sk + 1)) / split_k;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_idx = (bit_start >> 5) % NW;
    const int w1_idx = (w0_idx + 1) % NW;
    const int w2_idx = (w0_idx + 2) % NW;
    const int b_off  = bit_start & 31;

    const int r0_h2 = lane & 3;
    const int c0 = lane >> 2;
    const uint32_t* p_tile = trellis_b8 + (((size_t)b * ki + ti0) * 8u + (size_t)w) * (size_t)NW;

    // For BITS >= 5 (NW = 40/48 > 32), staging the tile in smem eliminates 6-way warp shuffles (+31% M=4 lm_head).
    __shared__ uint32_t sm_tile[8][(BITS >= 5) ? (NW + 2) : 1];
    auto load_tile = [&](const uint32_t* pt, uint32_t& hi, uint32_t& lo) {
        if constexpr (BITS >= 5) {
            sm_tile[w][lane] = __ldg(&pt[lane]);
            if (lane + 32 < NW) sm_tile[w][lane + 32] = __ldg(&pt[lane + 32]);
            __syncwarp();
            const uint32_t u0 = sm_tile[w][w0_idx];
            const uint32_t u1 = sm_tile[w][w1_idx];
            const uint32_t u2 = sm_tile[w][w2_idx];
            hi = __funnelshift_l(u1, u0, b_off);
            lo = __funnelshift_l(u2, u1, b_off);
        } else {
            exl3_shfl_load_tile<BITS>(pt, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
        }
    };

    float acc0[CAP] = {};
    float acc1[CAP] = {};

    if constexpr (M_FIX == 1 || M_FIX == 2) {
        for (int ti = ti0; ti < ti1; ++ti, p_tile += 8 * NW) {
            uint32_t hi, lo;
            load_tile(p_tile, hi, lo);

            const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
            const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
            const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
            const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));

            const int k_base = ti * 8 + r0_h2;
            #pragma unroll
            for (int m = 0; m < M_FIX; ++m) {
                const __half2* xp = xh2 + (size_t)m * kh2 + k_base;
                const __half2 x01 = __ldg(&xp[0]);
                const __half2 x23 = __ldg(&xp[4]);
                const __half2 p0 = __hfma2(x23, w23, __hmul2(x01, w01));
                const __half2 p1 = __hfma2(x23, w67, __hmul2(x01, w45));
                const float2 f0 = __half22float2(p0);
                const float2 f1 = __half22float2(p1);
                acc0[m] += f0.x + f0.y;
                acc1[m] += f1.x + f1.y;
            }
        }
    } else {
        __half2 h0[CAP], h1[CAP];
        #pragma unroll
        for (int m = 0; m < CAP; ++m) {
            h0[m] = __float2half2_rn(0.0f);
            h1[m] = __float2half2_rn(0.0f);
        }
        for (int ti = ti0; ti < ti1; ++ti, p_tile += 8 * NW) {
            uint32_t hi, lo;
            load_tile(p_tile, hi, lo);

            const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
            const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
            const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
            const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));

            const int k_base = ti * 8 + r0_h2;
            #pragma unroll
            for (int m = 0; m < CAP; ++m) {
                if (M_FIX > 0 || m < M) {
                    const __half2* xp = xh2 + (size_t)m * kh2 + k_base;
                    const __half2 x01 = __ldg(&xp[0]);
                    const __half2 x23 = __ldg(&xp[4]);
                    h0[m] = __hfma2(x01, w01, h0[m]);
                    h0[m] = __hfma2(x23, w23, h0[m]);
                    h1[m] = __hfma2(x01, w45, h1[m]);
                    h1[m] = __hfma2(x23, w67, h1[m]);
                }
            }
            if ((ti & 3) == 3) {
                #pragma unroll
                for (int m = 0; m < CAP; ++m) {
                    if (M_FIX > 0 || m < M) {
                        const float2 f0 = __half22float2(h0[m]);
                        const float2 f1 = __half22float2(h1[m]);
                        acc0[m] += f0.x + f0.y;
                        acc1[m] += f1.x + f1.y;
                        h0[m] = __float2half2_rn(0.0f);
                        h1[m] = __float2half2_rn(0.0f);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CAP; ++m) {
            if (M_FIX > 0 || m < M) {
                const float2 f0 = __half22float2(h0[m]);
                const float2 f1 = __half22float2(h1[m]);
                acc0[m] += f0.x + f0.y;
                acc1[m] += f1.x + f1.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < CAP; ++m) {
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 1);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 1);
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 2);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 2);
    }

    if (split_k > 1) {
        if ((lane & 3) == 0) {
            const int col0 = b * 128 + w * 16 + c0;
            #pragma unroll
            for (int m = 0; m < CAP; ++m) {
                if (M_FIX > 0 || m < M) {
                    float* dst = z_split + ((size_t)sk * M + m) * N + col0;
                    dst[0] = acc0[m];
                    dst[8] = acc1[m];
                }
            }
        }
        return;
    }

    __shared__ float smem[CAP][128];
    if ((lane & 3) == 0) {
        #pragma unroll
        for (int m = 0; m < CAP; ++m) {
            if (M_FIX > 0 || m < M) {
                smem[m][w * 16 + c0]     = acc0[m];
                smem[m][w * 16 + c0 + 8] = acc1[m];
            }
        }
    }
    __syncthreads();

    if (w < M) {
        const int base_local = lane * 4;
        float v[4] = {
            smem[w][base_local + 0],
            smem[w][base_local + 1],
            smem[w][base_local + 2],
            smem[w][base_local + 3]
        };
        exl3_fwht128_warp(v, lane);
        const int col_base = b * 128 + base_local;
        const uint16_t* sp = svh + col_base;
        OutT* out_p = C + (size_t)w * N + col_base;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float val = v[q] * exl3_f16_to_f32(sp[q]);
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out_p[q] = exl3_f32_to_bf16(val);
            } else {
                out_p[q] = val;
            }
        }
    }
}

// ---- Single-kernel 34KB-smem FP16 [N_chunk, K] reconstruct for Volta FP16 Tensor Core prefill ----
// Uses coalesced __shfl_sync tile loads + parallel ext16 + native half2 decoding!
template <int BITS>
__global__ void __launch_bounds__(256, 2) k_exl3_reconstruct_f16_nk(
    const uint32_t* __restrict__ trellis_b8,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    __half* __restrict__ W_f16,
    int K, int n_off)
{
    constexpr int NW = BITS * 8;
    __shared__ __half smem[128][136];

    const int b_n_local = blockIdx.x;
    const int b_n = (n_off >> 7) + b_n_local;
    const int b_k = blockIdx.y;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ki = K >> 4;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_idx = (bit_start >> 5) % NW;
    const int w1_idx = (w0_idx + 1) % NW;
    const int w2_idx = (w0_idx + 2) % NW;
    const int b_off  = bit_start & 31;

    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;

    const uint32_t* p_tile = trellis_b8 + ((size_t)b_n * ki * 8u + (size_t)(b_k * 8) * 8u + (size_t)w) * (size_t)NW;
    for (int ii = 0; ii < 8; ++ii, p_tile += 8 * NW) {
        uint32_t hi, lo;
        exl3_shfl_load_tile<BITS>(p_tile, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
        const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
        const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
        const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
        const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));

        const int rb = ii * 16 + r0;
        const int cb = w * 16;
        smem[rb + 0][cb + c0] = __low2half(w01);
        smem[rb + 1][cb + c0] = __high2half(w01);
        smem[rb + 8][cb + c0] = __low2half(w23);
        smem[rb + 9][cb + c0] = __high2half(w23);
        smem[rb + 0][cb + c1] = __low2half(w45);
        smem[rb + 1][cb + c1] = __high2half(w45);
        smem[rb + 8][cb + c1] = __low2half(w67);
        smem[rb + 9][cb + c1] = __high2half(w67);
    }
    __syncthreads();

    const int col4 = lane * 4;
    for (int r_base = 0; r_base < 128; r_base += 8) {
        const int r = r_base + w;
        float v[4] = {
            __half2float(smem[r][col4 + 0]),
            __half2float(smem[r][col4 + 1]),
            __half2float(smem[r][col4 + 2]),
            __half2float(smem[r][col4 + 3])
        };
        exl3_fwht128_warp(v, lane);
        smem[r][col4 + 0] = __float2half_rn(v[0]);
        smem[r][col4 + 1] = __float2half_rn(v[1]);
        smem[r][col4 + 2] = __float2half_rn(v[2]);
        smem[r][col4 + 3] = __float2half_rn(v[3]);
    }
    __syncthreads();

    const int row4 = lane * 4;
    const int k_global = b_k * 128 + row4;
    float su[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        su[q] = exl3_f16_to_f32(suh[k_global + q]);
    }

    for (int c_base = 0; c_base < 128; c_base += 8) {
        const int c = c_base + w;
        const float sv = exl3_f16_to_f32(svh[b_n * 128 + c]);
        float v[4] = {
            __half2float(smem[row4 + 0][c]),
            __half2float(smem[row4 + 1][c]),
            __half2float(smem[row4 + 2][c]),
            __half2float(smem[row4 + 3][c])
        };
        exl3_fwht128_warp(v, lane);
        __half out_h[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            out_h[q] = __float2half_rn(v[q] * su[q] * sv);
        }
        __half* dst = W_f16 + (size_t)(b_n_local * 128 + c) * K + k_global;
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out_h);
    }
}

__global__ void k_exl3_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = fminf(fmaxf(exl3_bf16_to_f32(in[i]), -65504.0f), 65504.0f);
        out[i] = __float2half_rn(v);
    }
}

__global__ void k_exl3_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   int M, int N_chunk, int N_total, int n_off) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)M * N_chunk;
    if (idx < tot) {
        int m = (int)(idx / N_chunk);
        int c = (int)(idx - (int64_t)m * N_chunk);
        out[(size_t)m * N_total + n_off + c] = exl3_f32_to_bf16(__half2float(in[idx]));
    }
}

template <int BITS, typename OutT>
static void dispatch_exl3_gemv(const __half2* xh2, const uint32_t* tr, const uint16_t* svh,
                               float* z_split, OutT* C, int M, int K, int N, int split_k,
                               cudaStream_t stream) {
    const dim3 grid(N / 128, split_k);
    switch (M) {
        case 1: k_exl3_gemv_b8_h2<BITS, 1, OutT, 4><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 1, K, N); break;
        case 2: k_exl3_gemv_b8_h2<BITS, 2, OutT, 4><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 2, K, N); break;
        case 3: k_exl3_gemv_b8_h2<BITS, 3, OutT, 4><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 3, K, N); break;
        case 4: k_exl3_gemv_b8_h2<BITS, 4, OutT, 4><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 4, K, N); break;
        case 5: k_exl3_gemv_b8_h2<BITS, 5, OutT, 2><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 5, K, N); break;
        case 6: k_exl3_gemv_b8_h2<BITS, 6, OutT, 2><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, 6, K, N); break;
        default: k_exl3_gemv_b8_h2<BITS, 0, OutT, 2><<<grid, 256, 0, stream>>>(xh2, tr, svh, z_split, C, M, K, N); break;
    }
}

template <typename OutT>
static void nc_exl3_linear_impl(cublasHandle_t handle,
                                const __nv_bfloat16* A, const NcLinearWeight& W,
                                OutT* C, int M,
                                __nv_bfloat16* scratch, size_t scratch_elems,
                                cudaStream_t stream) {
    if (M <= 0) return;
    const int N = W.N;
    const int K = W.K;
    const int bits = W.exl3_bits;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(W.raw);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(W.e8m0);
    const uint16_t* svh = suh + K;

    const size_t scratch_bytes = scratch_elems * sizeof(__nv_bfloat16);

    if (M <= 8) {
        const int nb8 = N >> 7;
        const int ki = K >> 4;
        int split_k = 1;
        // Target >= 320-400 CTAs to saturate all 80 Volta GV100 SMs at 4-5 blocks/SM (fixes nb8=176 wave tail!)
        if (nb8 < 320) {
            const int max_sk = (nb8 <= 16) ? 16 : 8;
            while (nb8 * split_k < 320 && split_k < max_sk && (split_k * 2) <= ki) {
                split_k *= 2;
            }
        }
        const size_t xh_bytes = ((size_t)M * K * sizeof(__half) + 15u) & ~size_t(15);
        const size_t z_bytes  = (split_k > 1) ? ((size_t)split_k * M * N * sizeof(float)) : 0u;
        while (split_k > 1 && (xh_bytes + (size_t)split_k * M * N * sizeof(float)) > scratch_bytes) {
            split_k >>= 1;
        }
        __half2* xh2 = reinterpret_cast<__half2*>(scratch);
        float* z_split = (split_k > 1)
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + xh_bytes)
            : nullptr;

        k_exl3_prescale_had128_h2<<<dim3(K >> 7, M), 32, 0, stream>>>(A, suh, xh2, K);
        if (bits == 3) {
            dispatch_exl3_gemv<3, OutT>(xh2, tr, svh, z_split, C, M, K, N, split_k, stream);
        } else if (bits == 5) {
            dispatch_exl3_gemv<5, OutT>(xh2, tr, svh, z_split, C, M, K, N, split_k, stream);
        } else if (bits == 6) {
            dispatch_exl3_gemv<6, OutT>(xh2, tr, svh, z_split, C, M, K, N, split_k, stream);
        }
        if (split_k > 1) {
            k_exl3_postscale_had128<OutT><<<dim3(nb8, M), 32, 0, stream>>>(z_split, svh, C, M, N, split_k);
        }
        return;
    }

    const size_t a_f16_elems = (size_t)M * K;
    const size_t total_f16_cap = scratch_bytes / sizeof(__half);
    const size_t per_row_need = (size_t)K + (std::is_same_v<OutT, __nv_bfloat16> ? (size_t)M : 0u);
    const size_t avail_for_w = (total_f16_cap > a_f16_elems) ? (total_f16_cap - a_f16_elems) : 0u;
    const int max_n_chunk = (per_row_need > 0) ? (int)((avail_for_w / per_row_need) & ~size_t(127)) : 0;

    if (max_n_chunk < 128 || handle == nullptr) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = std::min(8, M - m0);
            nc_exl3_linear_impl<OutT>(handle, A + (size_t)m0 * K, W, C + (size_t)m0 * N,
                                      mc, scratch, scratch_elems, stream);
        }
        return;
    }

    __half* a_f16 = reinterpret_cast<__half*>(scratch);
    __half* w_f16 = a_f16 + a_f16_elems;
    const int64_t na = (int64_t)M * K;
    k_exl3_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);

    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;

    for (int n0 = 0; n0 < N; n0 += max_n_chunk) {
        const int nc = std::min(max_n_chunk, N - n0);
        const dim3 rgrid(nc >> 7, K >> 7);
        if (bits == 3) {
            k_exl3_reconstruct_f16_nk<3><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);
        } else if (bits == 5) {
            k_exl3_reconstruct_f16_nk<5><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);
        } else if (bits == 6) {
            k_exl3_reconstruct_f16_nk<6><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);
        }

        if constexpr (std::is_same_v<OutT, float>) {
            nc_check_cublas(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                nc, M, K, &alpha,
                w_f16, CUDA_R_16F, K,
                a_f16, CUDA_R_16F, K,
                &beta,
                C + n0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_exl3_linear_f32");
        } else {
            __half* c_f16 = w_f16 + (size_t)nc * K;
            nc_check_cublas(cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                nc, M, K, &alpha,
                w_f16, CUDA_R_16F, K,
                a_f16, CUDA_R_16F, K,
                &beta,
                c_f16, CUDA_R_16F, nc,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_exl3_linear");
            const int64_t tot_c = (int64_t)M * nc;
            k_exl3_f16_to_bf16<<<(int)((tot_c + 255) / 256), 256, 0, stream>>>(c_f16, C, M, nc, N, n0);
        }
    }
}

// ============================================================================
// Grouped & Batched Routed MoE EXL3 K=3 Kernels (Decode h2 + Prefill WMMA TC)
// ============================================================================

__global__ void k_exl3_moe_prescale_w1_grp_f32(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    float* __restrict__ xh1,
    int L)
{
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = b * 128 + lane * 4;
    const GpuExpertGroup grp = groups[g];
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(grp.w1_scale) + base;

    float su[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) su[q] = exl3_f16_to_f32(suh[q]);

    for (int m = 0; m < grp.count; ++m) {
        const int tok = group_tok_ids[grp.tok_offset + m];
        const __nv_bfloat16* xp = latent_in + (size_t)tok * L + base;
        float v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = exl3_bf16_to_f32(xp[q]) * su[q];
        exl3_fwht128_warp(v, lane);
        float* dst = xh1 + (size_t)(grp.tok_offset + m) * L + base;
        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void k_exl3_moe_prescale_w1_grp_h2(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __half2* __restrict__ xh1_h2,
    int L)
{
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = b * 128 + lane * 4;
    const GpuExpertGroup grp = groups[g];
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(grp.w1_scale) + base;

    float su[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) su[q] = exl3_f16_to_f32(suh[q]);

    for (int m = 0; m < grp.count; ++m) {
        const int tok = group_tok_ids[grp.tok_offset + m];
        const __nv_bfloat16* xp = latent_in + (size_t)tok * L + base;
        float v[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = exl3_bf16_to_f32(xp[q]) * su[q];
        exl3_fwht128_warp(v, lane);
        __half2 out2[2] = {
            __floats2half2_rn(fminf(fmaxf(v[0], -65504.0f), 65504.0f),
                              fminf(fmaxf(v[1], -65504.0f), 65504.0f)),
            __floats2half2_rn(fminf(fmaxf(v[2], -65504.0f), 65504.0f),
                              fminf(fmaxf(v[3], -65504.0f), 65504.0f))
        };
        __half2* dst = xh1_h2 + (size_t)(grp.tok_offset + m) * (L >> 1) + (base >> 1);
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out2);
    }
}


// Branchless exact-M tile accumulation helper for uniform-cnt MoE CTAs (0 branches inside ti loop!)
template <int M_EXACT, int FLUSH_MASK>
static __device__ __forceinline__ void exl3_moe_k3_loop_exact(
    const uint32_t* p_tile, const __half2* xh_grp,
    int ti0, int ti1, int kh2, int lane,
    int w0_idx, int w1_idx, int w2_idx, int b_off, int r0_h2,
    float* acc0, float* acc1)
{
    constexpr int BITS = 3;
    constexpr int NW = 24;
    if constexpr (M_EXACT <= 2) {
        for (int ti = ti0; ti < ti1; ++ti, p_tile += 8 * NW) {
            uint32_t hi, lo;
            exl3_shfl_load_tile<BITS>(p_tile, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
            const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
            const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
            const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
            const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));
            const int k_base = ti * 8 + r0_h2;
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                const __half2* xp = xh_grp + (size_t)m * kh2 + k_base;
                const __half2 x01 = __ldg(&xp[0]);
                const __half2 x23 = __ldg(&xp[4]);
                const __half2 p0 = __hfma2(x23, w23, __hmul2(x01, w01));
                const __half2 p1 = __hfma2(x23, w67, __hmul2(x01, w45));
                const float2 f0 = __half22float2(p0);
                const float2 f1 = __half22float2(p1);
                acc0[m] += f0.x + f0.y;
                acc1[m] += f1.x + f1.y;
            }
        }
    } else {
        __half2 h0[M_EXACT], h1[M_EXACT];
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            h0[m] = __float2half2_rn(0.0f);
            h1[m] = __float2half2_rn(0.0f);
        }
        for (int ti = ti0; ti < ti1; ++ti, p_tile += 8 * NW) {
            uint32_t hi, lo;
            exl3_shfl_load_tile<BITS>(p_tile, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
            const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
            const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
            const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
            const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));
            const int k_base = ti * 8 + r0_h2;
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                const __half2* xp = xh_grp + (size_t)m * kh2 + k_base;
                const __half2 x01 = __ldg(&xp[0]);
                const __half2 x23 = __ldg(&xp[4]);
                h0[m] = __hfma2(x01, w01, h0[m]);
                h0[m] = __hfma2(x23, w23, h0[m]);
                h1[m] = __hfma2(x01, w45, h1[m]);
                h1[m] = __hfma2(x23, w67, h1[m]);
            }
            if ((ti & FLUSH_MASK) == FLUSH_MASK) {
                #pragma unroll
                for (int m = 0; m < M_EXACT; ++m) {
                    const float2 f0 = __half22float2(h0[m]);
                    const float2 f1 = __half22float2(h1[m]);
                    acc0[m] += f0.x + f0.y;
                    acc1[m] += f1.x + f1.y;
                    h0[m] = __float2half2_rn(0.0f);
                    h1[m] = __float2half2_rn(0.0f);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            const float2 f0 = __half22float2(h0[m]);
            const float2 f1 = __half22float2(h1[m]);
            acc0[m] += f0.x + f0.y;
            acc1[m] += f1.x + f1.y;
        }
    }
}

// High-occupancy specialized CNT_FIX = 1, 2, 4, 6, 8 fused MoE w1 kernel (shfl + half2 HFMA2, optional native planar3)
template <int CNT_FIX, int MIN_BLKS, bool PLANAR3 = false>
__global__ void __launch_bounds__(256, MIN_BLKS) k_exl3_moe_w1_fused_grp_h2(
    const __half2* __restrict__ xh1_h2,
    const GpuExpertGroup* __restrict__ groups,
    __half2* __restrict__ xh2_h2,
    int L, int I, float clamp_scale, float inv_clamp)
{
    constexpr int BITS = 3;
    constexpr int NW = 24;
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const GpuExpertGroup grp = groups[g];
    const int cnt = (CNT_FIX == 1) ? 1 : grp.count;
    const int ki = L >> 4;
    const int lh2 = L >> 1;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_raw = (bit_start >> 5) % NW;
    const int w1_raw = (w0_raw + 1) % NW;
    const int w2_raw = (w0_raw + 2) % NW;
    const int w0_idx = PLANAR3 ? ((w0_raw % 3) * 8 + (w0_raw / 3)) : w0_raw;
    const int w1_idx = PLANAR3 ? ((w1_raw % 3) * 8 + (w1_raw / 3)) : w1_raw;
    const int w2_idx = PLANAR3 ? ((w2_raw % 3) * 8 + (w2_raw / 3)) : w2_raw;
    const int b_off  = bit_start & 31;

    const int r0_h2 = lane & 3;
    const int c0 = lane >> 2;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(grp.w1_packed);
    const uint32_t* p_tile = tr + ((size_t)b * ki * 8u + (size_t)w) * (size_t)NW;
    const __half2* xh1_grp = xh1_h2 + (size_t)grp.tok_offset * lh2;

    float acc0[CNT_FIX] = {};
    float acc1[CNT_FIX] = {};

    // Uniform CTA dispatch: cnt is identical for all 256 threads in this block!
    // Keeps cnt==1/2 groups inside a max_cnt=4..6 layer at full 312/226 GB/s with zero branches inside ti loop!
    if (cnt == 1) {
        exl3_moe_k3_loop_exact<1, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
    } else if constexpr (CNT_FIX >= 2) {
        if (cnt == 2) {
            exl3_moe_k3_loop_exact<2, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
        } else if constexpr (CNT_FIX >= 3) {
            if (cnt == 3) {
                exl3_moe_k3_loop_exact<3, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
            } else if constexpr (CNT_FIX >= 4) {
                if (cnt == 4) {
                    exl3_moe_k3_loop_exact<4, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                } else if constexpr (CNT_FIX >= 6) {
                    if (cnt == 5) {
                        exl3_moe_k3_loop_exact<5, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                    } else if (cnt == 6) {
                        exl3_moe_k3_loop_exact<6, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                    } else if constexpr (CNT_FIX >= 8) {
                        if (cnt == 7) {
                            exl3_moe_k3_loop_exact<7, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                        } else {
                            exl3_moe_k3_loop_exact<8, 7>(p_tile, xh1_grp, 0, ki, lh2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < CNT_FIX; ++m) {
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 1);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 1);
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 2);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 2);
    }

    __shared__ float smem[CNT_FIX][128];
    if ((lane & 3) == 0) {
        #pragma unroll
        for (int m = 0; m < CNT_FIX; ++m) {
            if (CNT_FIX == 1 || m < cnt) {
                smem[m][w * 16 + c0]     = acc0[m];
                smem[m][w * 16 + c0 + 8] = acc1[m];
            }
        }
    }
    __syncthreads();

    if (w < cnt) {
        const int base_local = lane * 4;
        const int col_base = b * 128 + base_local;
        const uint16_t* w1_svh = reinterpret_cast<const uint16_t*>(grp.w1_scale) + L + col_base;
        const uint16_t* w2_suh = reinterpret_cast<const uint16_t*>(grp.w2_scale) + col_base;

        float v[4] = {
            smem[w][base_local + 0],
            smem[w][base_local + 1],
            smem[w][base_local + 2],
            smem[w][base_local + 3]
        };
        exl3_fwht128_warp(v, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float y1 = v[q] * exl3_f16_to_f32(w1_svh[q]);
            float a  = exl3_clamped_relu2(y1, clamp_scale, inv_clamp);
            v[q]     = a * exl3_f16_to_f32(w2_suh[q]);
        }
        exl3_fwht128_warp(v, lane);
        __half2 out2[2] = {
            __floats2half2_rn(fminf(fmaxf(v[0], -65504.0f), 65504.0f),
                              fminf(fmaxf(v[1], -65504.0f), 65504.0f)),
            __floats2half2_rn(fminf(fmaxf(v[2], -65504.0f), 65504.0f),
                              fminf(fmaxf(v[3], -65504.0f), 65504.0f))
        };
        __half2* dst = xh2_h2 + (size_t)(grp.tok_offset + w) * (I >> 1) + (col_base >> 1);
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out2);
    }
}

// High-occupancy specialized CNT_FIX = 1, 2, 4, 6, 8 MoE w2 kernel (shfl + half2 HFMA2 + split_k, optional native planar3)
template <int CNT_FIX, int MIN_BLKS, bool PLANAR3 = false>
__global__ void __launch_bounds__(256, MIN_BLKS) k_exl3_moe_w2_grp_h2(
    const __half2* __restrict__ xh2_h2,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ w2_part,
    float* __restrict__ latent_accum,
    int L, int I, int split_k, int total_tasks)
{
    constexpr int BITS = 3;
    constexpr int NW = 24;
    const int b = blockIdx.x;
    const int g = blockIdx.y / split_k;
    const int sk = blockIdx.y - g * split_k;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const GpuExpertGroup grp = groups[g];
    const int cnt = (CNT_FIX == 1) ? 1 : grp.count;
    const int ki = I >> 4;
    const int ih2 = I >> 1;

    const int ti0 = (ki * sk) / split_k;
    const int ti1 = (ki * (sk + 1)) / split_k;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_raw = (bit_start >> 5) % NW;
    const int w1_raw = (w0_raw + 1) % NW;
    const int w2_raw = (w0_raw + 2) % NW;
    const int w0_idx = PLANAR3 ? ((w0_raw % 3) * 8 + (w0_raw / 3)) : w0_raw;
    const int w1_idx = PLANAR3 ? ((w1_raw % 3) * 8 + (w1_raw / 3)) : w1_raw;
    const int w2_idx = PLANAR3 ? ((w2_raw % 3) * 8 + (w2_raw / 3)) : w2_raw;
    const int b_off  = bit_start & 31;

    const int r0_h2 = lane & 3;
    const int c0 = lane >> 2;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(grp.w2_packed);
    const uint32_t* p_tile = tr + (((size_t)b * ki + ti0) * 8u + (size_t)w) * (size_t)NW;
    const __half2* xh2_grp = xh2_h2 + (size_t)grp.tok_offset * ih2;

    float acc0[CNT_FIX] = {};
    float acc1[CNT_FIX] = {};

    if (cnt == 1) {
        exl3_moe_k3_loop_exact<1, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
    } else if constexpr (CNT_FIX >= 2) {
        if (cnt == 2) {
            exl3_moe_k3_loop_exact<2, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
        } else if constexpr (CNT_FIX >= 3) {
            if (cnt == 3) {
                exl3_moe_k3_loop_exact<3, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
            } else if constexpr (CNT_FIX >= 4) {
                if (cnt == 4) {
                    exl3_moe_k3_loop_exact<4, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                } else if constexpr (CNT_FIX >= 6) {
                    if (cnt == 5) {
                        exl3_moe_k3_loop_exact<5, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                    } else if (cnt == 6) {
                        exl3_moe_k3_loop_exact<6, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                    } else if constexpr (CNT_FIX >= 8) {
                        if (cnt == 7) {
                            exl3_moe_k3_loop_exact<7, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                        } else {
                            exl3_moe_k3_loop_exact<8, 7>(p_tile, xh2_grp, ti0, ti1, ih2, lane, w0_idx, w1_idx, w2_idx, b_off, r0_h2, acc0, acc1);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < CNT_FIX; ++m) {
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 1);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 1);
        acc0[m] += __shfl_down_sync(0xFFFFFFFFu, acc0[m], 2);
        acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], 2);
    }

    if (split_k > 1) {
        if ((lane & 3) == 0) {
            const int col0 = b * 128 + w * 16 + c0;
            #pragma unroll
            for (int m = 0; m < CNT_FIX; ++m) {
                if (CNT_FIX == 1 || m < cnt) {
                    const int task_idx = grp.tok_offset + m;
                    float* dst = w2_part + ((size_t)sk * total_tasks + task_idx) * L + col0;
                    dst[0] = acc0[m];
                    dst[8] = acc1[m];
                }
            }
        }
        return;
    }

    __shared__ float smem[CNT_FIX][128];
    if ((lane & 3) == 0) {
        #pragma unroll
        for (int m = 0; m < CNT_FIX; ++m) {
            if (CNT_FIX == 1 || m < cnt) {
                smem[m][w * 16 + c0]     = acc0[m];
                smem[m][w * 16 + c0 + 8] = acc1[m];
            }
        }
    }
    __syncthreads();

    if (w < cnt) {
        const int base_local = lane * 4;
        const int col_base = b * 128 + base_local;
        const uint16_t* w2_svh = reinterpret_cast<const uint16_t*>(grp.w2_scale) + I + col_base;
        const int task_idx = grp.tok_offset + w;
        const int tok = group_tok_ids[task_idx];
        const float wt = group_weights[task_idx];

        float v[4] = {
            smem[w][base_local + 0],
            smem[w][base_local + 1],
            smem[w][base_local + 2],
            smem[w][base_local + 3]
        };
        exl3_fwht128_warp(v, lane);
        float* dst = latent_accum + (size_t)tok * L + col_base;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            atomicAdd(dst + q, v[q] * exl3_f16_to_f32(w2_svh[q]) * wt);
        }
    }
}

__global__ void k_exl3_moe_w2_reduce_grp(
    const float* __restrict__ w2_part,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int L, int I, int split_k, int total_tasks)
{
    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x;
    const int col_base = b * 128 + lane * 4;
    const GpuExpertGroup grp = groups[g];
    const uint16_t* w2_svh = reinterpret_cast<const uint16_t*>(grp.w2_scale) + I + col_base;

    float sv[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) sv[q] = exl3_f16_to_f32(w2_svh[q]);

    for (int m = 0; m < grp.count; ++m) {
        const int task_idx = grp.tok_offset + m;
        const int tok = group_tok_ids[task_idx];
        const float wt = group_weights[task_idx];
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sk = 0; sk < split_k; ++sk) {
            const float* sp = w2_part + ((size_t)sk * total_tasks + task_idx) * L + col_base;
            float4 p4 = *reinterpret_cast<const float4*>(sp);
            v[0] += p4.x; v[1] += p4.y; v[2] += p4.z; v[3] += p4.w;
        }
        exl3_fwht128_warp(v, lane);
        float* dst = latent_accum + (size_t)tok * L + col_base;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            atomicAdd(dst + q, v[q] * sv[q] * wt);
        }
    }
}

// ---- Volta sm_70+ FP16 WMMA Tensor Core Grouped MoE Kernels (cnt = 1..64, T >= 16 prefill) ----
union Exl3WmmaSmem {
    struct {
        __half sA[64][24];
        __half sW[8][16][24];
    } mma;
    float sOut[16][128];
};

__global__ void __launch_bounds__(256, 2) k_exl3_moe_w1_wmma_grp(
    const float* __restrict__ xh1,
    const GpuExpertGroup* __restrict__ groups,
    float* __restrict__ xh2,
    int L, int I, float clamp_scale, float inv_clamp)
{
    constexpr int BITS = 3;
    constexpr int NW = 24;
    __shared__ Exl3WmmaSmem sm;

    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const GpuExpertGroup grp = groups[g];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int n_mt = (cnt + 15) >> 4;
    const int m_pad_lim = n_mt << 4;
    const int ki = L >> 4;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_idx = (bit_start >> 5) % NW;
    const int w1_idx = (w0_idx + 1) % NW;
    const int w2_idx = (w0_idx + 2) % NW;
    const int b_off  = bit_start & 31;

    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(grp.w1_packed);
    const uint32_t* p_tile = tr + ((size_t)b * ki * 8u + (size_t)w) * (size_t)NW;
    const float* xh1_grp = xh1 + (size_t)grp.tok_offset * L;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < n_mt) nvcuda::wmma::fill_fragment(acc[mt], 0.0f);
    }

    const int a_row = tid >> 2;
    const int a_col = (tid & 3) << 2;

    for (int ti = 0; ti < ki; ++ti, p_tile += 8 * NW) {
        if (a_row < cnt) {
            const float4 x4 = *reinterpret_cast<const float4*>(xh1_grp + (size_t)a_row * L + ti * 16 + a_col);
            __half h4[4] = {
                __float2half_rn(fminf(fmaxf(x4.x, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.y, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.z, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.w, -65504.0f), 65504.0f))
            };
            *reinterpret_cast<uint2*>(&sm.mma.sA[a_row][a_col]) = *reinterpret_cast<const uint2*>(h4);
        } else if (a_row < m_pad_lim) {
            *reinterpret_cast<uint2*>(&sm.mma.sA[a_row][a_col]) = make_uint2(0, 0);
        }

        uint32_t hi, lo;
        exl3_shfl_load_tile<BITS>(p_tile, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
        const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
        const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
        const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
        const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));

        sm.mma.sW[w][r0 + 0][c0]     = __low2half(w01);
        sm.mma.sW[w][r0 + 1][c0]     = __high2half(w01);
        sm.mma.sW[w][r0 + 8][c0]     = __low2half(w23);
        sm.mma.sW[w][r0 + 9][c0]     = __high2half(w23);
        sm.mma.sW[w][r0 + 0][c0 + 8] = __low2half(w45);
        sm.mma.sW[w][r0 + 1][c0 + 8] = __high2half(w45);
        sm.mma.sW[w][r0 + 8][c0 + 8] = __low2half(w67);
        sm.mma.sW[w][r0 + 9][c0 + 8] = __high2half(w67);

        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb;
        nvcuda::wmma::load_matrix_sync(fb, &sm.mma.sW[w][0][0], 24);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mt) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::load_matrix_sync(fa, &sm.mma.sA[mt * 16][0], 24);
                nvcuda::wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
            }
        }
        __syncthreads();
    }

    const int base_local = lane * 4;
    const int col_base = b * 128 + base_local;
    const uint16_t* w1_svh = reinterpret_cast<const uint16_t*>(grp.w1_scale) + L + col_base;
    const uint16_t* w2_suh = reinterpret_cast<const uint16_t*>(grp.w2_scale) + col_base;
    float sv1[4], su2[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        sv1[q] = exl3_f16_to_f32(w1_svh[q]);
        su2[q] = exl3_f16_to_f32(w2_suh[q]);
    }

    for (int mt = 0; mt < n_mt; ++mt) {
        nvcuda::wmma::store_matrix_sync(&sm.sOut[0][w * 16], acc[mt], 128, nvcuda::wmma::mem_row_major);
        __syncthreads();

        const int rem = min(16, cnt - mt * 16);
        for (int r = w; r < rem; r += 8) {
            float v[4] = {
                sm.sOut[r][base_local + 0],
                sm.sOut[r][base_local + 1],
                sm.sOut[r][base_local + 2],
                sm.sOut[r][base_local + 3]
            };
            exl3_fwht128_warp(v, lane);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float y1 = v[q] * sv1[q];
                float a  = exl3_clamped_relu2(y1, clamp_scale, inv_clamp);
                v[q]     = a * su2[q];
            }
            exl3_fwht128_warp(v, lane);
            float* dst = xh2 + (size_t)(grp.tok_offset + mt * 16 + r) * I + col_base;
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (mt + 1 < n_mt) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) k_exl3_moe_w2_wmma_grp(
    const float* __restrict__ xh2,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int L, int I)
{
    constexpr int BITS = 3;
    constexpr int NW = 24;
    __shared__ Exl3WmmaSmem sm;

    const int b = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const GpuExpertGroup grp = groups[g];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int n_mt = (cnt + 15) >> 4;
    const int m_pad_lim = n_mt << 4;
    const int ki = I >> 4;

    const int bit_start = (lane * 8 + 1) * BITS + 256 * BITS - 16;
    const int w0_idx = (bit_start >> 5) % NW;
    const int w1_idx = (w0_idx + 1) % NW;
    const int w2_idx = (w0_idx + 2) % NW;
    const int b_off  = bit_start & 31;

    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(grp.w2_packed);
    const uint32_t* p_tile = tr + ((size_t)b * ki * 8u + (size_t)w) * (size_t)NW;
    const float* xh2_grp = xh2 + (size_t)grp.tok_offset * I;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt < n_mt) nvcuda::wmma::fill_fragment(acc[mt], 0.0f);
    }

    const int a_row = tid >> 2;
    const int a_col = (tid & 3) << 2;

    for (int ti = 0; ti < ki; ++ti, p_tile += 8 * NW) {
        if (a_row < cnt) {
            const float4 x4 = *reinterpret_cast<const float4*>(xh2_grp + (size_t)a_row * I + ti * 16 + a_col);
            __half h4[4] = {
                __float2half_rn(fminf(fmaxf(x4.x, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.y, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.z, -65504.0f), 65504.0f)),
                __float2half_rn(fminf(fmaxf(x4.w, -65504.0f), 65504.0f))
            };
            *reinterpret_cast<uint2*>(&sm.mma.sA[a_row][a_col]) = *reinterpret_cast<const uint2*>(h4);
        } else if (a_row < m_pad_lim) {
            *reinterpret_cast<uint2*>(&sm.mma.sA[a_row][a_col]) = make_uint2(0, 0);
        }

        uint32_t hi, lo;
        exl3_shfl_load_tile<BITS>(p_tile, lane, w0_idx, w1_idx, w2_idx, b_off, hi, lo);
        const __half2 w01 = exl3_decode_mul1_h2(exl3_ext16<0 * BITS>(hi, lo), exl3_ext16<1 * BITS>(hi, lo));
        const __half2 w23 = exl3_decode_mul1_h2(exl3_ext16<2 * BITS>(hi, lo), exl3_ext16<3 * BITS>(hi, lo));
        const __half2 w45 = exl3_decode_mul1_h2(exl3_ext16<4 * BITS>(hi, lo), exl3_ext16<5 * BITS>(hi, lo));
        const __half2 w67 = exl3_decode_mul1_h2(exl3_ext16<6 * BITS>(hi, lo), exl3_ext16<7 * BITS>(hi, lo));

        sm.mma.sW[w][r0 + 0][c0]     = __low2half(w01);
        sm.mma.sW[w][r0 + 1][c0]     = __high2half(w01);
        sm.mma.sW[w][r0 + 8][c0]     = __low2half(w23);
        sm.mma.sW[w][r0 + 9][c0]     = __high2half(w23);
        sm.mma.sW[w][r0 + 0][c0 + 8] = __low2half(w45);
        sm.mma.sW[w][r0 + 1][c0 + 8] = __high2half(w45);
        sm.mma.sW[w][r0 + 8][c0 + 8] = __low2half(w67);
        sm.mma.sW[w][r0 + 9][c0 + 8] = __high2half(w67);

        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb;
        nvcuda::wmma::load_matrix_sync(fb, &sm.mma.sW[w][0][0], 24);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mt) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::load_matrix_sync(fa, &sm.mma.sA[mt * 16][0], 24);
                nvcuda::wmma::mma_sync(acc[mt], fa, fb, acc[mt]);
            }
        }
        __syncthreads();
    }

    const int base_local = lane * 4;
    const int col_base = b * 128 + base_local;
    const uint16_t* w2_svh = reinterpret_cast<const uint16_t*>(grp.w2_scale) + I + col_base;
    float sv2[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) sv2[q] = exl3_f16_to_f32(w2_svh[q]);

    for (int mt = 0; mt < n_mt; ++mt) {
        nvcuda::wmma::store_matrix_sync(&sm.sOut[0][w * 16], acc[mt], 128, nvcuda::wmma::mem_row_major);
        __syncthreads();

        const int rem = min(16, cnt - mt * 16);
        for (int r = w; r < rem; r += 8) {
            const int task_idx = grp.tok_offset + mt * 16 + r;
            const int tok = group_tok_ids[task_idx];
            const float wt = group_weights[task_idx];
            float v[4] = {
                sm.sOut[r][base_local + 0],
                sm.sOut[r][base_local + 1],
                sm.sOut[r][base_local + 2],
                sm.sOut[r][base_local + 3]
            };
            exl3_fwht128_warp(v, lane);
            float* dst = latent_accum + (size_t)tok * L + col_base;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                atomicAdd(dst + q, v[q] * sv2[q] * wt);
            }
        }
        if (mt + 1 < n_mt) __syncthreads();
    }
}

__global__ void k_exl3_unplanar3_inplace(
    uint8_t* __restrict__ d_stage_base,
    size_t eb_total, size_t w1_tiles, size_t tiles_per_exp,
    size_t w2_byte_off, size_t total_tiles)
{
    const size_t tile_id = (size_t)blockIdx.x * 8u + (size_t)(threadIdx.x >> 5);
    if (tile_id >= total_tiles) return;
    const size_t ei = tile_id / tiles_per_exp;
    const size_t ti = tile_id % tiles_per_exp;
    uint8_t* base = d_stage_base + ei * eb_total;
    uint32_t* pl = (ti < w1_tiles)
        ? reinterpret_cast<uint32_t*>(base + ti * 96u)
        : reinterpret_cast<uint32_t*>(base + w2_byte_off + (ti - w1_tiles) * 96u);
    const int lane = threadIdx.x & 31;
    uint32_t val = (lane < 24) ? pl[lane] : 0u;
    __syncwarp();
    if (lane < 24) {
        const int p = lane >> 3;
        const int k = lane & 7;
        pl[k * 3 + p] = val;
    }
}

__global__ void k_exl3_make_unit_groups(
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    GpuExpertGroup* __restrict__ out_groups,
    int n_tasks)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_tasks) {
        GpuExpertGroup g;
        g.w1_packed  = w1_ptrs[i];
        g.w1_scale   = s1_ptrs[i];
        g.w2_packed  = w2_ptrs[i];
        g.w2_scale   = s2_ptrs[i];
        g.tok_offset = i;
        g.count      = 1;
        out_groups[i] = g;
    }
}

}  // namespace

void nc_exl3_unplanar3_batch_gpu(
    uint8_t* d_stage_base, int n_exp, size_t eb_total,
    size_t w1_packed_bytes, size_t w1_scale_bytes,
    size_t w2_packed_bytes, cudaStream_t stream)
{
    if (n_exp <= 0) return;
    const size_t w1_tiles = w1_packed_bytes / 96u;
    const size_t w2_tiles = w2_packed_bytes / 96u;
    const size_t tiles_per_exp = w1_tiles + w2_tiles;
    const size_t total_tiles = (size_t)n_exp * tiles_per_exp;
    if (total_tiles == 0) return;
    const unsigned blocks = static_cast<unsigned>((total_tiles + 7u) / 8u);
    k_exl3_unplanar3_inplace<<<blocks, 256, 0, stream>>>(
        d_stage_base, eb_total, w1_tiles, tiles_per_exp,
        w1_packed_bytes + w1_scale_bytes, total_tiles);
}

void nc_exl3_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const NcLinearWeight& W,
                    __nv_bfloat16* C, int M,
                    __nv_bfloat16* scratch, size_t scratch_elems,
                    cudaStream_t stream) {
    nc_exl3_linear_impl<__nv_bfloat16>(handle, A, W, C, M, scratch, scratch_elems, stream);
}

void nc_exl3_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const NcLinearWeight& W,
                        float* C, int M,
                        __nv_bfloat16* scratch, size_t scratch_elems,
                        cudaStream_t stream) {
    nc_exl3_linear_impl<float>(handle, A, W, C, M, scratch, scratch_elems, stream);
}

void nc_exl3_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    float* f32_scratch, size_t f32_scratch_floats,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_wmma_tc, int max_group_cnt,
    bool planar3)
{
    if (n_groups <= 0 || total_tasks <= 0) return;
    const int L = latent_dim;
    const int I = inter_dim;

    if (use_wmma_tc || max_group_cnt > 8) {
        const size_t xh1_floats = (size_t)total_tasks * L;
        const size_t xh2_floats = (size_t)total_tasks * I;
        if (xh1_floats + xh2_floats > f32_scratch_floats) {
            std::fprintf(stderr, "[nc-exl3] FATAL: insufficient WMMA MoE scratch (%zu < %zu floats)\n",
                         f32_scratch_floats, xh1_floats + xh2_floats);
            std::abort();
        }
        float* xh1 = f32_scratch;
        float* xh2 = xh1 + xh1_floats;
        k_exl3_moe_prescale_w1_grp_f32<<<dim3(L >> 7, n_groups), 32, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, xh1, L);
        k_exl3_moe_w1_wmma_grp<<<dim3(I >> 7, n_groups), 256, 0, stream>>>(
            xh1, d_groups, xh2, L, I, clamp_scale, 1.0f / clamp_scale);
        k_exl3_moe_w2_wmma_grp<<<dim3(L >> 7, n_groups), 256, 0, stream>>>(
            xh2, d_groups, d_group_tok_ids, d_group_weights, latent_accum, L, I);
        return;
    }

    // High-bandwidth Volta sm_70 half2 decode/verify path (xh1/xh2 stored as __half2 = 0.5x float size!)
    const size_t xh1_floats = ((size_t)total_tasks * L + 1u) >> 1;
    const size_t xh2_floats = ((size_t)total_tasks * I + 1u) >> 1;
    const int base_blks = (L >> 7) * n_groups;
    int split_k = (base_blks < 140) ? 8 : (base_blks < 340) ? 4 : (base_blks < 680) ? 2 : 1;

    if (xh1_floats + xh2_floats > f32_scratch_floats) {
        std::fprintf(stderr, "[nc-exl3] FATAL: insufficient MoE h2 scratch (%zu < %zu floats)\n",
                     f32_scratch_floats, xh1_floats + xh2_floats);
        std::abort();
    }
    while (split_k > 1) {
        const size_t pf = (size_t)split_k * total_tasks * L;
        if (pf <= xh1_floats || (xh1_floats + xh2_floats + pf) <= f32_scratch_floats) break;
        split_k >>= 1;
    }

    __half2* xh1_h2 = reinterpret_cast<__half2*>(f32_scratch);
    __half2* xh2_h2 = reinterpret_cast<__half2*>(f32_scratch + xh1_floats);
    const size_t part_floats = (split_k > 1) ? ((size_t)split_k * total_tasks * L) : 0u;
    float* w2_part = (split_k > 1)
        ? ((part_floats <= xh1_floats) ? f32_scratch : (f32_scratch + xh1_floats + xh2_floats))
        : nullptr;

    k_exl3_moe_prescale_w1_grp_h2<<<dim3(L >> 7, n_groups), 32, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, xh1_h2, L);

    // Tighten max_group_cnt when every group has count == 1
    int eff_cnt = max_group_cnt;
    if (total_tasks == n_groups) eff_cnt = 1;
    else if (eff_cnt <= 0) eff_cnt = 8;

    const float inv_clamp = 1.0f / clamp_scale;
    const dim3 w1_grid(I >> 7, n_groups);
    const dim3 w2_grid(L >> 7, n_groups * split_k);

    auto launch_moe = [&](auto p3_tag) {
        constexpr bool P3 = decltype(p3_tag)::value;
        if (eff_cnt <= 1) {
            k_exl3_moe_w1_fused_grp_h2<1, 4, P3><<<w1_grid, 256, 0, stream>>>(xh1_h2, d_groups, xh2_h2, L, I, clamp_scale, inv_clamp);
            k_exl3_moe_w2_grp_h2<1, 4, P3><<<w2_grid, 256, 0, stream>>>(xh2_h2, d_groups, d_group_tok_ids, d_group_weights, w2_part, latent_accum, L, I, split_k, total_tasks);
        } else if (eff_cnt <= 2) {
            k_exl3_moe_w1_fused_grp_h2<2, 4, P3><<<w1_grid, 256, 0, stream>>>(xh1_h2, d_groups, xh2_h2, L, I, clamp_scale, inv_clamp);
            k_exl3_moe_w2_grp_h2<2, 4, P3><<<w2_grid, 256, 0, stream>>>(xh2_h2, d_groups, d_group_tok_ids, d_group_weights, w2_part, latent_accum, L, I, split_k, total_tasks);
        } else if (eff_cnt <= 4) {
            k_exl3_moe_w1_fused_grp_h2<4, 4, P3><<<w1_grid, 256, 0, stream>>>(xh1_h2, d_groups, xh2_h2, L, I, clamp_scale, inv_clamp);
            k_exl3_moe_w2_grp_h2<4, 4, P3><<<w2_grid, 256, 0, stream>>>(xh2_h2, d_groups, d_group_tok_ids, d_group_weights, w2_part, latent_accum, L, I, split_k, total_tasks);
        } else if (eff_cnt <= 6) {
            k_exl3_moe_w1_fused_grp_h2<6, 2, P3><<<w1_grid, 256, 0, stream>>>(xh1_h2, d_groups, xh2_h2, L, I, clamp_scale, inv_clamp);
            k_exl3_moe_w2_grp_h2<6, 2, P3><<<w2_grid, 256, 0, stream>>>(xh2_h2, d_groups, d_group_tok_ids, d_group_weights, w2_part, latent_accum, L, I, split_k, total_tasks);
        } else {
            k_exl3_moe_w1_fused_grp_h2<8, 2, P3><<<w1_grid, 256, 0, stream>>>(xh1_h2, d_groups, xh2_h2, L, I, clamp_scale, inv_clamp);
            k_exl3_moe_w2_grp_h2<8, 2, P3><<<w2_grid, 256, 0, stream>>>(xh2_h2, d_groups, d_group_tok_ids, d_group_weights, w2_part, latent_accum, L, I, split_k, total_tasks);
        }
    };
    if (planar3) launch_moe(std::true_type{});
    else         launch_moe(std::false_type{});

    if (split_k > 1) {
        k_exl3_moe_w2_reduce_grp<<<dim3(L >> 7, n_groups), 32, 0, stream>>>(
            w2_part, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            L, I, split_k, total_tasks);
    }
}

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
    cudaStream_t stream)
{
    if (n_tasks <= 0) return;
    const size_t grp_bytes = (size_t)n_tasks * sizeof(GpuExpertGroup);
    const size_t grp_floats = ((grp_bytes + 15u) & ~size_t(15)) / sizeof(float);
    if (grp_floats >= f32_scratch_floats) {
        std::fprintf(stderr, "[nc-exl3] FATAL: insufficient scratch for batched groups\n");
        std::abort();
    }
    GpuExpertGroup* tmp_groups = reinterpret_cast<GpuExpertGroup*>(f32_scratch);
    k_exl3_make_unit_groups<<<(n_tasks + 63) / 64, 64, 0, stream>>>(
        d_w1_ptrs, d_s1_ptrs, d_w2_ptrs, d_s2_ptrs, tmp_groups, n_tasks);

    nc_exl3_experts_gpu_grouped(
        latent_in, tmp_groups, n_tasks, n_tasks, d_tok_idx, d_weights,
        f32_scratch + grp_floats, f32_scratch_floats - grp_floats,
        latent_accum, latent_dim, inter_dim, clamp_scale, stream, false, 1);
}

// ============================================================================
// Fast Lossless INT4_G128 Draft-Only lm_head (Volta sm_70+, M=1 MTP drafting)
// ============================================================================

namespace {

// Quantize reconstructed row-major FP16 weights W_f16[nc, K] into INT4_G128:
//  - d_q4[nc, K/8] uint32 (8 nibbles in [0..15] representing signed [-8..+7] biased by +8)
//  - d_sc[nc, K/128] __half (group scale = max_abs / 7.0f)
// Grid: (K / 128, nc), Block: 128 threads (1 thread per element in the 128-weight group).
__global__ void k_quantize_f16_to_int4_g128(
    const __half* __restrict__ W_f16,
    uint32_t* __restrict__ d_q4,
    __half* __restrict__ d_sc,
    int K)
{
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int t = threadIdx.x; // 0..127
    const int k = g * 128 + t;
    const float v = __half2float(W_f16[(size_t)r * K + k]);
    float amax = fabsf(v);

    // Block-wide max reduction over 4 warps
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float sm_max[4];
    if ((t & 31) == 0) sm_max[t >> 5] = amax;
    __syncthreads();
    if (t < 32) {
        float m = (t < 4) ? sm_max[t] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        if (t == 0) sm_max[0] = m;
    }
    __syncthreads();

    const float gmax = sm_max[0];
    const float sc = (gmax > 1e-8f) ? (gmax / 7.0f) : 0.0f;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (t == 0) d_sc[(size_t)r * (K >> 7) + g] = __float2half_rn(sc);

    int q = __float2int_rn(v * inv_sc);
    if (q < -8) q = -8;
    if (q >  7) q =  7;
    const uint32_t nib = (uint32_t)(q + 8) & 0xFu;

    // Pack 8 consecutive threads into 1 uint32 using shared memory (16 uint32s per 128-group)
    __shared__ uint32_t sm_nib[128];
    sm_nib[t] = nib;
    __syncthreads();
    if (t < 16) {
        const int b = t * 8;
        uint32_t pack =
            (sm_nib[b + 0] <<  0) | (sm_nib[b + 1] <<  4) |
            (sm_nib[b + 2] <<  8) | (sm_nib[b + 3] << 12) |
            (sm_nib[b + 4] << 16) | (sm_nib[b + 5] << 20) |
            (sm_nib[b + 6] << 24) | (sm_nib[b + 7] << 28);
        d_q4[(size_t)r * (K >> 3) + g * 16 + t] = pack;
    }
}

__global__ void __launch_bounds__(128, 8) k_int4_g128_lmhead_m1(
    const __half2* __restrict__ x_h2,
    const uint32_t* __restrict__ w_q4,
    const __half* __restrict__ w_sc,
    float* __restrict__ out,
    int K, int N)
{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int k8 = K >> 3;
    const int kg = K >> 7;
    const uint32_t* rw = w_q4 + (size_t)row * k8;
    const __half*   rs = w_sc + (size_t)row * kg;

    float acc = 0.0f;
    const uint32_t sub_bits = 0xE408E408u; // half2(-1032.0, -1032.0) cancels 0x6400 (+1024) + nibble bias (+8)
    const __half2 h_sub = *reinterpret_cast<const __half2*>(&sub_bits);
    const int g_off = lane >> 4; // lanes 0..15 -> group 2g, lanes 16..31 -> group 2g+1

    for (int i = lane, g = g_off; i < k8; i += 32, g += 2) {
        const uint32_t p = __ldg(rw + i);
        const __half2 sc2 = __half2half2(__ldg(rs + g));
        const __half2* xp = x_h2 + (i << 2);

        uint32_t a0 = ((p & 0x0000000Fu) | ((p & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t a1 = (((p >>  8) & 0x0000000Fu) | (((p >>  8) & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t a2 = (((p >> 16) & 0x0000000Fu) | (((p >> 16) & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t a3 = (((p >> 24) & 0x0000000Fu) | (((p >> 24) & 0x000000F0u) << 12)) | 0x64006400u;

        __half2 d = __hmul2(__ldg(xp + 0), __hadd2(*reinterpret_cast<const __half2*>(&a0), h_sub));
        d = __hfma2(__ldg(xp + 1), __hadd2(*reinterpret_cast<const __half2*>(&a1), h_sub), d);
        d = __hfma2(__ldg(xp + 2), __hadd2(*reinterpret_cast<const __half2*>(&a2), h_sub), d);
        d = __hfma2(__ldg(xp + 3), __hadd2(*reinterpret_cast<const __half2*>(&a3), h_sub), d);
        d = __hmul2(d, sc2);
        const float2 f = __half22float2(d);
        acc += f.x + f.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

}  // namespace

bool nc_exl3_build_draft_lmhead_int4(const NcLinearWeight& W,
                                     uint32_t* d_q4, uint16_t* d_sc_f16,
                                     __nv_bfloat16* scratch, size_t scratch_elems,
                                     cudaStream_t stream) {
    if (W.qtype != NcQuantType::EXL3_MUL1 || (W.K & 127) != 0 || (W.N & 127) != 0) return false;
    const int K = W.K, N = W.N, bits = W.exl3_bits;
    if (bits != 3 && bits != 5 && bits != 6) return false;
    const uint32_t* tr  = reinterpret_cast<const uint32_t*>(W.raw);
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(W.e8m0);
    const uint16_t* svh = suh + K;

    const int max_nc = (int)((scratch_elems / (size_t)K) & ~size_t(127));
    if (max_nc < 128) return false;
    __half* w_f16 = reinterpret_cast<__half*>(scratch);
    __half* d_sc  = reinterpret_cast<__half*>(d_sc_f16);

    for (int n0 = 0; n0 < N; n0 += max_nc) {
        const int nc = std::min(max_nc, N - n0);
        const dim3 rgrid(nc >> 7, K >> 7);
        if (bits == 3)      k_exl3_reconstruct_f16_nk<3><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);
        else if (bits == 5) k_exl3_reconstruct_f16_nk<5><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);
        else                k_exl3_reconstruct_f16_nk<6><<<rgrid, 256, 0, stream>>>(tr, suh, svh, w_f16, K, n0);

        k_quantize_f16_to_int4_g128<<<dim3(K >> 7, nc), 128, 0, stream>>>(
            w_f16, d_q4 + (size_t)n0 * (K >> 3), d_sc + (size_t)n0 * (K >> 7), K);
    }
    return cudaGetLastError() == cudaSuccess;
}

void nc_exl3_draft_lmhead_m1(const __nv_bfloat16* A,
                             const uint32_t* d_q4, const uint16_t* d_sc_f16,
                             float* d_logits, int K, int N,
                             __nv_bfloat16* scratch, cudaStream_t stream) {
    __half* x_f16 = reinterpret_cast<__half*>(scratch);
    k_exl3_bf16_to_f16<<<(K + 255) / 256, 256, 0, stream>>>(A, x_f16, (int64_t)K);
    k_int4_g128_lmhead_m1<<<(N + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __half2*>(x_f16),
        d_q4, reinterpret_cast<const __half*>(d_sc_f16),
        d_logits, K, N);
}

}  // namespace strata::nemochonk
