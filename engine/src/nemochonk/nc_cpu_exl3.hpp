// engine/src/nemochonk/nc_cpu_exl3.hpp - Planar-3 EXL3 K=3 mul1 CPU cold-expert interface & scalar fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::nemochonk {

// IEEE-754 binary16 -> binary32 portable helper (safe in baseline-ISA TUs)
inline float nc_exl3_f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint16_t nc_exl3_f32_to_bf16_scalar(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float nc_exl3_bf16_round_scalar(float x) noexcept {
    uint32_t u = static_cast<uint32_t>(nc_exl3_f32_to_bf16_scalar(x)) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline float nc_exl3_clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    float sq = (c > 0.0f) ? (c * c) : 0.0f;
    return nc_exl3_bf16_round_scalar(sq);
}

inline void nc_exl3_fwht128_scalar(float* v) noexcept {
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int i = 0; i < step; ++i) {
                float a = v[base + i];
                float b = v[base + step + i];
                v[base + i] = a + b;
                v[base + step + i] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;
}

// Quantize one 128-element Hadamard-rotated block (x * suh -> H128 -> Q8_16) into splat_dup[128], q_tile[8], block_sum.
inline void nc_exl3_prepare_block128_scalar(
    const float* x128, const uint16_t* suh128,
    int32_t* out_splat_dup128, float* out_q_tile8, float& out_block_sum) noexcept
{
    float v[128];
    for (int i = 0; i < 128; ++i) v[i] = x128[i] * nc_exl3_f16_to_f32_scalar(suh128[i]);
    nc_exl3_fwht128_scalar(v);

    float bsum = 0.0f;
    for (int t = 0; t < 8; ++t) {
        const float* vt = v + t * 16;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(vt[i]));
        const float q = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float rq = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        out_q_tile8[t] = q;
        int s_i = 0;
        for (int i = 0; i < 16; ++i) {
            int qi = (q > 0.0f) ? static_cast<int>(std::lround(vt[i] * rq)) : 0;
            qi = std::clamp(qi, -127, 127);
            s_i += qi;
            const uint32_t u16 = static_cast<uint16_t>(static_cast<int16_t>(qi));
            out_splat_dup128[t * 16 + i] = static_cast<int32_t>(u16 | (u16 << 16));
        }
        bsum += q * static_cast<float>(s_i);
    }
    out_block_sum = bsum;
}

// Portable scalar fallback for one 128-col HAD_BLOCK `b` of planar3 K=3 w1 (fuses w2 input preparation!)
inline void nc_exl3_w1_b8_k3_scalar(
    const uint16_t* w1_planar_b8,
    const uint16_t* w1_svh128,
    const uint16_t* w2_suh128,
    const int32_t* w1_splat_base, size_t w1_splat_stride,
    const float* w1_q_base,       size_t w1_q_stride,
    const float* w1_total_sum,
    int cnt, int L, float clamp_scale,
    int32_t* w2_splat_base, size_t w2_splat_stride,
    float* w2_q_base,       size_t w2_q_stride,
    float* w2_bsum_base,    size_t w2_bsum_stride,
    int b_idx) noexcept
{
    const int ki = L >> 4;
    float z[64][128] = {};
    const uint32_t* p_base = reinterpret_cast<const uint32_t*>(w1_planar_b8) + (size_t)b_idx * ki * 8u * 24u;

    for (int ti = 0; ti < ki; ++ti) {
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t* pl = p_base + ((size_t)ti * 8u + (size_t)sub) * 24u;
            uint32_t raw[24];
            for (int p = 0; p < 3; ++p)
                for (int k = 0; k < 8; ++k) raw[k * 3 + p] = pl[p * 8 + k];
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const int g = ((c & 7) << 2) | ((r >> 1) & 3);
                    const int s = ((c & 8) >> 1) | ((r & 8) >> 2) | (r & 1);
                    const int pos = (g << 3) | s;
                    const int b2 = (pos + 1) * 3 + 768;
                    const int b0 = b2 - 16;
                    const int sh = (32 - (b2 & 31)) & 31;
                    const uint64_t merged = (static_cast<uint64_t>(raw[(b0 >> 5) % 24]) << 32) | raw[((b2 - 1) >> 5) % 24];
                    const uint32_t w16 = static_cast<uint32_t>((merged >> sh) & 0xFFFFu);
                    const uint32_t x = w16 * 0x83DCD12Du;
                    const int bsum = (int)(x & 0xFFu) + (int)((x >> 8) & 0xFFu) + (int)((x >> 16) & 0xFFu) + (int)(x >> 24);
                    for (int m = 0; m < cnt; ++m) {
                        const int16_t xq = static_cast<int16_t>(w1_splat_base[(size_t)m * w1_splat_stride + ti * 16 + r] & 0xFFFF);
                        z[m][sub * 16 + c] += (0.00676727294921875f * w1_q_base[(size_t)m * w1_q_stride + ti]) * static_cast<float>((int)xq * bsum);
                    }
                }
            }
        }
    }

    for (int m = 0; m < cnt; ++m) {
        const float bias = -3.453125f * w1_total_sum[m];
        float a128[128];
        for (int c = 0; c < 128; ++c) z[m][c] += bias;
        nc_exl3_fwht128_scalar(z[m]);
        for (int c = 0; c < 128; ++c) {
            float y1 = z[m][c] * nc_exl3_f16_to_f32_scalar(w1_svh128[c]);
            a128[c] = nc_exl3_clamped_relu2_scalar(y1, clamp_scale);
        }
        nc_exl3_prepare_block128_scalar(
            a128, w2_suh128,
            w2_splat_base + (size_t)m * w2_splat_stride + (size_t)b_idx * 128u,
            w2_q_base + (size_t)m * w2_q_stride + (size_t)b_idx * 8u,
            w2_bsum_base[(size_t)m * w2_bsum_stride + (size_t)b_idx]);
    }
}

// Portable scalar fallback for one 128-col HAD_BLOCK `b` of planar3 K=3 w2
inline void nc_exl3_w2_b8_k3_scalar(
    const uint16_t* w2_planar_b8,
    const uint16_t* w2_svh128,
    const int32_t* w2_splat_base, size_t w2_splat_stride,
    const float* w2_q_base,       size_t w2_q_stride,
    const float* w2_bsum_base,    size_t w2_bsum_stride,
    const int* token_idx, const float* weights,
    int cnt, int L, int I, int b_idx,
    float* tls_out) noexcept
{
    const int ki = I >> 4;
    const int nb_in = I >> 7;
    float z[64][128] = {};
    const uint32_t* p_base = reinterpret_cast<const uint32_t*>(w2_planar_b8) + (size_t)b_idx * ki * 8u * 24u;

    for (int ti = 0; ti < ki; ++ti) {
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t* pl = p_base + ((size_t)ti * 8u + (size_t)sub) * 24u;
            uint32_t raw[24];
            for (int p = 0; p < 3; ++p)
                for (int k = 0; k < 8; ++k) raw[k * 3 + p] = pl[p * 8 + k];
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    const int g = ((c & 7) << 2) | ((r >> 1) & 3);
                    const int s = ((c & 8) >> 1) | ((r & 8) >> 2) | (r & 1);
                    const int pos = (g << 3) | s;
                    const int b2 = (pos + 1) * 3 + 768;
                    const int b0 = b2 - 16;
                    const int sh = (32 - (b2 & 31)) & 31;
                    const uint64_t merged = (static_cast<uint64_t>(raw[(b0 >> 5) % 24]) << 32) | raw[((b2 - 1) >> 5) % 24];
                    const uint32_t w16 = static_cast<uint32_t>((merged >> sh) & 0xFFFFu);
                    const uint32_t x = w16 * 0x83DCD12Du;
                    const int bsum = (int)(x & 0xFFu) + (int)((x >> 8) & 0xFFu) + (int)((x >> 16) & 0xFFu) + (int)(x >> 24);
                    for (int m = 0; m < cnt; ++m) {
                        const int16_t xq = static_cast<int16_t>(w2_splat_base[(size_t)m * w2_splat_stride + ti * 16 + r] & 0xFFFF);
                        z[m][sub * 16 + c] += (0.00676727294921875f * w2_q_base[(size_t)m * w2_q_stride + ti]) * static_cast<float>((int)xq * bsum);
                    }
                }
            }
        }
    }

    for (int m = 0; m < cnt; ++m) {
        float tot_sum = 0.0f;
        const float* bs = w2_bsum_base + (size_t)m * w2_bsum_stride;
        for (int bi = 0; bi < nb_in; ++bi) tot_sum += bs[bi];
        const float bias = -3.453125f * tot_sum;
        for (int c = 0; c < 128; ++c) z[m][c] += bias;
        nc_exl3_fwht128_scalar(z[m]);
        float* dst = tls_out + (size_t)token_idx[m] * L + (size_t)b_idx * 128u;
        const float wt = weights[m];
        for (int c = 0; c < 128; ++c) {
            dst[c] += z[m][c] * nc_exl3_f16_to_f32_scalar(w2_svh128[c]) * wt;
        }
    }
}

#if defined(NC_HAVE_AVX2_TU)
void nc_exl3_prepare_in_avx2(
    const float* x, const uint16_t* suh,
    int32_t* out_splat_dup, float* out_q_tile, float& out_total_sum,
    int K) noexcept;

void nc_exl3_w1_b8_k3_avx2(
    const uint16_t* w1_planar_b8,
    const uint16_t* w1_svh128,
    const uint16_t* w2_suh128,
    const int32_t* w1_splat_base, size_t w1_splat_stride,
    const float* w1_q_base,       size_t w1_q_stride,
    const float* w1_total_sum,
    int cnt, int L, float clamp_scale,
    int32_t* w2_splat_base, size_t w2_splat_stride,
    float* w2_q_base,       size_t w2_q_stride,
    float* w2_bsum_base,    size_t w2_bsum_stride,
    int b_idx) noexcept;

// Partial stream: input Hadamard blocks [bi0, bi0+nbi) of output block b_idx into z_part[cnt][128] (32-byte aligned).
void nc_exl3_stream_part_k3_avx2(
    const uint16_t* planar_b8, int nb_in_total, int b_idx, int bi0, int nbi,
    const int32_t* pair_base, size_t pair_stride,
    const float* q_base, size_t q_stride, int cnt, float* z_part) noexcept;

// Epilogues for split blocks: sum `n_parts` partials (fixed order) and finish exactly like the unsplit kernels.
void nc_exl3_w1_finish_k3_avx2(
    const float* parts, int n_parts, int cnt,
    const uint16_t* w1_svh128, const uint16_t* w2_suh128, const float* w1_total_sum, float clamp_scale,
    int32_t* w2_splat_base, size_t w2_splat_stride,
    float* w2_q_base, size_t w2_q_stride,
    float* w2_bsum_base, size_t w2_bsum_stride, int b_idx) noexcept;
void nc_exl3_w2_finish_rows_k3_avx2(
    const float* parts, int n_parts, int cnt,
    const uint16_t* w2_svh128,
    const float* w2_bsum_base, size_t w2_bsum_stride,
    const float* weights, int L, int I, int b_idx, float* rows_out) noexcept;

// w2 for one output block, STORING weight-scaled results into rows_out[m * L + b_idx * 128 ..] (one row per group token).
void nc_exl3_w2_rows_k3_avx2(
    const uint16_t* w2_planar_b8,
    const uint16_t* w2_svh128,
    const int32_t* w2_splat_base, size_t w2_splat_stride,
    const float* w2_q_base,       size_t w2_q_stride,
    const float* w2_bsum_base,    size_t w2_bsum_stride,
    const float* weights,
    int cnt, int L, int I, int b_idx,
    float* rows_out) noexcept;

void nc_exl3_w2_b8_k3_avx2(
    const uint16_t* w2_planar_b8,
    const uint16_t* w2_svh128,
    const int32_t* w2_splat_base, size_t w2_splat_stride,
    const float* w2_q_base,       size_t w2_q_stride,
    const float* w2_bsum_base,    size_t w2_bsum_stride,
    const int* token_idx, const float* weights,
    int cnt, int L, int I, int b_idx,
    float* tls_out) noexcept;
#endif

}  // namespace strata::nemochonk
