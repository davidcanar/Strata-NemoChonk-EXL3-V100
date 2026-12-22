// engine/src/nemochonk/nc_cpu_exl3_avx2.cpp - Zero-spill Q14_128 sequential-DDR4 planar-3 EXL3 K=3 mul1 AVX2 kernels.
#include "nc_cpu_exl3.hpp"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::nemochonk {
namespace {

constexpr float kExl3HadScale = 0.08838834764831845f;
constexpr float kExl3Mul1Inv  = 0.00676727294921875f;
constexpr float kExl3Mul1Bias = -3.453125f;

inline __m256 fast_tanh_avx2(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 ax = _mm256_andnot_ps(sign_mask, x);
    const __m256 sgn = _mm256_and_ps(sign_mask, x);
    const __m256 xc = _mm256_min_ps(ax, _mm256_set1_ps(9.03f));
    const __m256 two_x = _mm256_add_ps(xc, xc);
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(two_x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), two_x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    const __m256 e2x = _mm256_mul_ps(p, pow2n);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 th = _mm256_div_ps(_mm256_sub_ps(e2x, one), _mm256_add_ps(e2x, one));
    return _mm256_or_ps(th, sgn);
}

inline __m256 bf16_round_avx2(__m256 x) noexcept {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i rnd = _mm256_and_si256(_mm256_add_epi32(u, bias), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm256_castsi256_ps(rnd);
}

inline __m256 clamped_relu2_avx2(__m256 x, float clamp_scale) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 pos_mask = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
    const __m256 cs = _mm256_set1_ps(clamp_scale);
    const __m256 inv_cs = _mm256_set1_ps(1.0f / clamp_scale);
    const __m256 c = _mm256_mul_ps(cs, fast_tanh_avx2(_mm256_mul_ps(x, inv_cs)));
    const __m256 sq = bf16_round_avx2(_mm256_mul_ps(c, c));
    return _mm256_and_ps(pos_mask, sq);
}

inline void fwht128_avx2_scaled(float* v) noexcept {
    __m256 r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + i * 8);

    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute_ps(r[i], 0b10110001);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
    }
    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute_ps(r[i], 0b01001110);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
    }
    for (int i = 0; i < 16; ++i) {
        const __m256 t = _mm256_permute2f128_ps(r[i], r[i], 0x01);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }

    for (int width = 1; width < 16; width <<= 1) {
        for (int base = 0; base < 16; base += (width << 1)) {
            for (int i = 0; i < width; ++i) {
                const __m256 a = r[base + i];
                const __m256 b = r[base + width + i];
                r[base + i] = _mm256_add_ps(a, b);
                r[base + width + i] = _mm256_sub_ps(a, b);
            }
        }
    }

    const __m256 hs = _mm256_set1_ps(kExl3HadScale);
    for (int i = 0; i < 16; ++i) {
        _mm256_storeu_ps(v + i * 8, _mm256_mul_ps(r[i], hs));
    }
}

// Q14_128: Quantize one entire 128-element Hadamard block to [-8191, +8191]
inline void prepare_block128_q14_avx2(
    const float* x128, const uint16_t* suh128,
    int32_t* out_pair64, float* out_q_tile8, float& out_block_sum) noexcept
{
    alignas(32) float v[128];
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x128 + i);
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh128 + i)));
        _mm256_store_ps(v + i, _mm256_mul_ps(xv, sv));
    }
    fwht128_avx2_scaled(v);

    for (int i = 0; i < 128; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_load_ps(v + i)));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float amax = _mm_cvtss_f32(m128);

    if (amax <= 1e-30f) {
        out_q_tile8[0] = 0.0f;
        out_block_sum = 0.0f;
        const __m256i z = _mm256_setzero_si256();
        for (int t = 0; t < 8; ++t) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_pair64 + t * 8), z);
        }
        return;
    }

    const float q = amax * (1.0f / 8191.0f);
    const __m256 rq = _mm256_set1_ps(8191.0f / amax);
    out_q_tile8[0] = q;

    const __m256i lo_clamp = _mm256_set1_epi32(-8191);
    const __m256i hi_clamp = _mm256_set1_epi32(8191);
    __m256i s256 = _mm256_setzero_si256();

    for (int t = 0; t < 8; ++t) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v + t * 16), rq));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v + t * 16 + 8), rq));
        q0 = _mm256_min_epi32(hi_clamp, _mm256_max_epi32(lo_clamp, q0));
        q1 = _mm256_min_epi32(hi_clamp, _mm256_max_epi32(lo_clamp, q1));
        s256 = _mm256_add_epi32(s256, _mm256_add_epi32(q0, q1));

        const __m256i pk16  = _mm256_packs_epi32(q0, q1);
        const __m256i ord16 = _mm256_permute4x64_epi64(pk16, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_pair64 + t * 8), ord16);
    }

    __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
    s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
    out_block_sum = q * static_cast<float>(_mm_cvtsi128_si32(s128));
}

// ---- Compile-time planar3 K=3 tile row extraction & 16-bit zero-vpmulld decoder ----

constexpr int k3_pos0(int row, int half) {
    const int g0 = (row >> 1) & 3;
    const int s  = (half << 2) | ((row & 8) >> 2) | (row & 1);
    return (g0 << 3) | s;
}

constexpr int k3_b2_0(int row, int half) {
    return (k3_pos0(row, half) + 1) * 3 + 768;
}

constexpr int k3_shift(int row, int half) {
    return (32 - (k3_b2_0(row, half) & 31)) & 31;
}

template <int ROT>
__attribute__((always_inline)) inline __m256i rot8_epi32(const __m256i& v) noexcept {
    static_assert(ROT >= 0 && ROT < 8, "ROT out of range");
    if constexpr (ROT == 0) {
        return v;
    } else if constexpr (ROT == 2) {
        return _mm256_permute4x64_epi64(v, 0x39);
    } else if constexpr (ROT == 4) {
        return _mm256_permute4x64_epi64(v, 0x4E);
    } else if constexpr (ROT == 6) {
        return _mm256_permute4x64_epi64(v, 0x93);
    } else if constexpr (ROT == 1) {
        return _mm256_alignr_epi8(_mm256_permute4x64_epi64(v, 0x4E), v, 4);
    } else if constexpr (ROT == 3) {
        return _mm256_alignr_epi8(_mm256_permute4x64_epi64(v, 0x4E), v, 12);
    } else if constexpr (ROT == 5) {
        return _mm256_alignr_epi8(v, _mm256_permute4x64_epi64(v, 0x4E), 4);
    } else { // ROT == 7
        return _mm256_alignr_epi8(v, _mm256_permute4x64_epi64(v, 0x4E), 12);
    }
}

template <int ROW, int HALF, bool SECOND_WORD>
__attribute__((always_inline)) inline __m256i k3_planar_word(const __m256i (&preg)[3]) noexcept {
    constexpr int bit_idx = SECOND_WORD ? (k3_b2_0(ROW, HALF) - 1) : (k3_b2_0(ROW, HALF) - 16);
    constexpr int q = bit_idx >> 5;
    constexpr int plane = q % 3;
    constexpr int rot = (q / 3) % 8;
    return rot8_epi32<rot>(preg[plane]);
}

template <int ROW>
__attribute__((always_inline)) inline __m256i k3_decode_row16(
    const __m256i (&preg)[3],
    const __m256i& m_lo, const __m256i& m_hi, const __m256i& ones8) noexcept
{
    constexpr int sh0 = k3_shift(ROW, 0);
    __m256i u_lo;
    {
        const __m256i b0 = k3_planar_word<ROW, 0, true>(preg);
        if constexpr (sh0 == 0) {
            u_lo = b0;
        } else {
            const __m256i a0 = k3_planar_word<ROW, 0, false>(preg);
            u_lo = _mm256_or_si256(_mm256_srli_epi32(b0, sh0), _mm256_slli_epi32(a0, 32 - sh0));
        }
    }

    constexpr int sh1 = k3_shift(ROW, 1);
    __m256i u_hi;
    {
        const __m256i b1 = k3_planar_word<ROW, 1, true>(preg);
        if constexpr (sh1 == 16) {
            u_hi = b1;
        } else if constexpr (sh1 < 16) {
            u_hi = _mm256_slli_epi32(b1, 16 - sh1);
        } else {
            const __m256i a1 = k3_planar_word<ROW, 1, false>(preg);
            u_hi = _mm256_or_si256(_mm256_srli_epi32(b1, sh1 - 16), _mm256_slli_epi32(a1, 48 - sh1));
        }
    }

    const __m256i c16  = _mm256_blend_epi16(u_lo, u_hi, 0xAA);
    const __m256i lo16 = _mm256_mullo_epi16(c16, m_lo);
    const __m256i hi16 = _mm256_add_epi16(_mm256_mullo_epi16(c16, m_hi), _mm256_mulhi_epu16(c16, m_lo));
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo16, ones8), _mm256_maddubs_epi16(hi16, ones8));
}

template <int P>
__attribute__((always_inline)) inline void k3_decode_pair(
    const __m256i (&preg)[3],
    const __m256i& m_lo, const __m256i& m_hi, const __m256i& ones8,
    __m256i& out_A, __m256i& out_B) noexcept
{
    const __m256i s0 = k3_decode_row16<2 * P>(preg, m_lo, m_hi, ones8);
    const __m256i s1 = k3_decode_row16<2 * P + 1>(preg, m_lo, m_hi, ones8);
    out_A = _mm256_unpacklo_epi16(s0, s1);
    out_B = _mm256_unpackhi_epi16(s0, s1);
}

#if defined(__GNUC__) || defined(__clang__)
#define NC_YMM_SCHED_FENCE(a, b) __asm__ volatile("" : "+x"(a), "+x"(b))
#else
#define NC_YMM_SCHED_FENCE(a, b) ((void)0)
#endif

template <int P>
__attribute__((always_inline)) inline void k3_accum_pairs_1tok(
    const __m256i (&preg)[3], const __m256i (&xs8)[8],
    __m256i& accA, __m256i& accB,
    const __m256i& m_lo, const __m256i& m_hi, const __m256i& ones8) noexcept
{
    __m256i pA, pB;
    k3_decode_pair<P>(preg, m_lo, m_hi, ones8, pA, pB);
    accA = _mm256_add_epi32(accA, _mm256_madd_epi16(pA, xs8[P]));
    accB = _mm256_add_epi32(accB, _mm256_madd_epi16(pB, xs8[P]));
    if constexpr (P + 1 < 8) {
        k3_accum_pairs_1tok<P + 1>(preg, xs8, accA, accB, m_lo, m_hi, ones8);
    }
}

template <int P>
__attribute__((always_inline)) inline void k3_accum_pairs_2tok(
    const __m256i (&preg)[3], const int32_t* xp0, const int32_t* xp1,
    __m256i& acc0A, __m256i& acc0B, __m256i& acc1A, __m256i& acc1B,
    const __m256i& m_lo, const __m256i& m_hi, const __m256i& ones8) noexcept
{
    __m256i pA, pB;
    k3_decode_pair<P>(preg, m_lo, m_hi, ones8, pA, pB);
    const __m256i s0 = _mm256_set1_epi32(xp0[P]);
    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(pA, s0));
    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(pB, s0));
    const __m256i s1 = _mm256_set1_epi32(xp1[P]);
    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(pA, s1));
    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(pB, s1));
    if constexpr (P + 1 < 8) {
        k3_accum_pairs_2tok<P + 1>(preg, xp0, xp1, acc0A, acc0B, acc1A, acc1B, m_lo, m_hi, ones8);
    }
}

inline void store_unshuffled_cols16(float* dst16, __m256 A, __m256 B) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(A, B);
    const __m256 t1 = _mm256_unpackhi_ps(A, B);
    _mm256_store_ps(dst16 + 0, _mm256_unpacklo_ps(t0, t1));
    _mm256_store_ps(dst16 + 8, _mm256_unpackhi_ps(t0, t1));
}

// Strict +96B sequential DDR4 streaming + zero YMM spills + Q14_128 (8x fewer fp32 conversions)!
static void k3_stream_b8_1tok(
    const uint32_t* p_b8, int ki,
    const int32_t* pair_base,
    const float* q_base,
    float (*z_out)[128]) noexcept
{
    const __m256i m_lo  = _mm256_set1_epi16(static_cast<short>(0xD12Du));
    const __m256i m_hi  = _mm256_set1_epi16(static_cast<short>(0x83DCu));
    const __m256i ones8 = _mm256_set1_epi8(1);

    alignas(32) float facc[8][16] = {};
    const int nb_in = ki >> 3;

    for (int bi = 0; bi < nb_in; ++bi) {
        const float q_blk = kExl3Mul1Inv * q_base[bi * 8];
        if (q_blk == 0.0f) continue;
        const uint32_t* p_blk = p_b8 + (size_t)bi * (64u * 24u);

        alignas(32) __m256i blk_iacc[8][2];
        for (int sub = 0; sub < 8; ++sub) {
            blk_iacc[sub][0] = _mm256_setzero_si256();
            blk_iacc[sub][1] = _mm256_setzero_si256();
        }

        // Stream strictly sequentially (+24 dwords = +96B) so Zen 1's L1/L2 stream prefetcher runs at peak DDR4 speed!
        for (int t = 0; t < 8; ++t) {
            const uint32_t* p_ti = p_blk + (size_t)t * (8u * 24u);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u) + 384, _MM_HINT_T0);

            const int32_t* xp = pair_base + (size_t)bi * 64u + (size_t)t * 8u;
            alignas(32) __m256i xs8[8];
            for (int p = 0; p < 8; ++p) xs8[p] = _mm256_set1_epi32(xp[p]);

            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t* pt = p_ti + (size_t)sub * 24u;
                const __m256i preg[3] = {
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 8)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 16))
                };
                __m256i accA = blk_iacc[sub][0];
                __m256i accB = blk_iacc[sub][1];
                k3_accum_pairs_1tok<0>(preg, xs8, accA, accB, m_lo, m_hi, ones8);
                blk_iacc[sub][0] = accA;
                blk_iacc[sub][1] = accB;
            }
        }

        const __m256 vq = _mm256_set1_ps(q_blk);
        for (int sub = 0; sub < 8; ++sub) {
            float* fs = facc[sub];
            _mm256_store_ps(fs + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[sub][0]), vq, _mm256_load_ps(fs + 0)));
            _mm256_store_ps(fs + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[sub][1]), vq, _mm256_load_ps(fs + 8)));
        }
    }

    for (int sub = 0; sub < 8; ++sub) {
        store_unshuffled_cols16(z_out[0] + sub * 16, _mm256_load_ps(facc[sub] + 0), _mm256_load_ps(facc[sub] + 8));
    }
}

static void k3_stream_b8_2tok(
    const uint32_t* p_b8, int ki,
    const int32_t* pair_base, size_t pair_stride,
    const float* q_base, size_t q_stride,
    float (*z_out)[128]) noexcept
{
    const __m256i m_lo  = _mm256_set1_epi16(static_cast<short>(0xD12Du));
    const __m256i m_hi  = _mm256_set1_epi16(static_cast<short>(0x83DCu));
    const __m256i ones8 = _mm256_set1_epi8(1);

    alignas(32) float facc[2][8][16] = {};
    const int nb_in = ki >> 3;

    for (int bi = 0; bi < nb_in; ++bi) {
        const uint32_t* p_blk = p_b8 + (size_t)bi * (64u * 24u);
        alignas(32) __m256i blk_iacc[2][8][2] = {};

        for (int t = 0; t < 8; ++t) {
            const uint32_t* p_ti = p_blk + (size_t)t * (8u * 24u);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u) + 384, _MM_HINT_T0);
            const int32_t* xp0 = pair_base + 0 * pair_stride + (size_t)bi * 64u + (size_t)t * 8u;
            const int32_t* xp1 = pair_base + 1 * pair_stride + (size_t)bi * 64u + (size_t)t * 8u;

            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t* pt = p_ti + (size_t)sub * 24u;
                const __m256i preg[3] = {
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 8)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 16))
                };
                __m256i a0 = blk_iacc[0][sub][0], b0 = blk_iacc[0][sub][1];
                __m256i a1 = blk_iacc[1][sub][0], b1 = blk_iacc[1][sub][1];
                k3_accum_pairs_2tok<0>(preg, xp0, xp1, a0, b0, a1, b1, m_lo, m_hi, ones8);
                blk_iacc[0][sub][0] = a0; blk_iacc[0][sub][1] = b0;
                blk_iacc[1][sub][0] = a1; blk_iacc[1][sub][1] = b1;
            }
        }

        const __m256 vq0 = _mm256_set1_ps(kExl3Mul1Inv * q_base[0 * q_stride + bi * 8]);
        const __m256 vq1 = _mm256_set1_ps(kExl3Mul1Inv * q_base[1 * q_stride + bi * 8]);
        for (int sub = 0; sub < 8; ++sub) {
            float* fs0 = facc[0][sub];
            float* fs1 = facc[1][sub];
            _mm256_store_ps(fs0 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[0][sub][0]), vq0, _mm256_load_ps(fs0 + 0)));
            _mm256_store_ps(fs0 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[0][sub][1]), vq0, _mm256_load_ps(fs0 + 8)));
            _mm256_store_ps(fs1 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[1][sub][0]), vq1, _mm256_load_ps(fs1 + 0)));
            _mm256_store_ps(fs1 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(blk_iacc[1][sub][1]), vq1, _mm256_load_ps(fs1 + 8)));
        }
    }

    for (int m = 0; m < 2; ++m) {
        for (int sub = 0; sub < 8; ++sub) {
            store_unshuffled_cols16(z_out[m] + sub * 16,
                                    _mm256_load_ps(facc[m][sub] + 0),
                                    _mm256_load_ps(facc[m][sub] + 8));
        }
    }
}

template <int P>
__attribute__((always_inline)) inline void decode_tile_to_l1(
    const __m256i (&preg)[3],
    const __m256i& m_lo, const __m256i& m_hi, const __m256i& ones8,
    __m256i (*dst)[2]) noexcept
{
    __m256i pA, pB;
    k3_decode_pair<P>(preg, m_lo, m_hi, ones8, pA, pB);
    _mm256_store_si256(&dst[P][0], pA);
    _mm256_store_si256(&dst[P][1], pB);
    NC_YMM_SCHED_FENCE(pA, pB);
    if constexpr (P + 1 < 8) {
        decode_tile_to_l1<P + 1>(preg, m_lo, m_hi, ones8, dst);
    }
}

// Strict +96B sequential DDR4 decode into L2/L1 `pAB_sub[sub=0..7][idx=0..63][2]` (32 KiB) + 4-token unrolled dot products!
static void k3_stream_b8_multi(
    const uint32_t* p_b8, int ki,
    const int32_t* pair_base, size_t pair_stride,
    const float* q_base, size_t q_stride,
    int cnt, float (*z_out)[128]) noexcept
{
    const __m256i m_lo  = _mm256_set1_epi16(static_cast<short>(0xD12Du));
    const __m256i m_hi  = _mm256_set1_epi16(static_cast<short>(0x83DCu));
    const __m256i ones8 = _mm256_set1_epi8(1);

    alignas(32) float facc_mem[64][8][16];
    std::memset(facc_mem, 0, (size_t)cnt * 8u * 16u * sizeof(float));

    alignas(32) __m256i pAB_sub[8][64][2]; // 32 KiB: [sub][t*8 + p][A/B]
    const int nb_in = ki >> 3;

    for (int bi = 0; bi < nb_in; ++bi) {
        float q_scaled[64];
        for (int m = 0; m < cnt; ++m) {
            q_scaled[m] = kExl3Mul1Inv * q_base[(size_t)m * q_stride + bi * 8];
        }
        const uint32_t* p_blk = p_b8 + (size_t)bi * (64u * 24u);

        // 1) Stream strictly sequentially (+96B) through DDR4 for all 64 tiles of this Hadamard block!
        for (int t = 0; t < 8; ++t) {
            const uint32_t* p_ti = p_blk + (size_t)t * (8u * 24u);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(p_ti + 16u * 24u) + 384, _MM_HINT_T0);
            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t* pt = p_ti + (size_t)sub * 24u;
                const __m256i preg[3] = {
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 8)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pt + 16))
                };
                decode_tile_to_l1<0>(preg, m_lo, m_hi, ones8, &pAB_sub[sub][t * 8]);
            }
        }

        // 2) For each sub-column (4 KiB slice hot in L1D!), accumulate all 128 rows across 4 tokens at a time!
        for (int sub = 0; sub < 8; ++sub) {
            const __m256i (*w_sub)[2] = pAB_sub[sub];
            int m = 0;
            for (; m + 4 <= cnt; m += 4) {
                __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256(), b2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
                const int32_t* x0 = pair_base + (size_t)(m + 0) * pair_stride + (size_t)bi * 64u;
                const int32_t* x1 = pair_base + (size_t)(m + 1) * pair_stride + (size_t)bi * 64u;
                const int32_t* x2 = pair_base + (size_t)(m + 2) * pair_stride + (size_t)bi * 64u;
                const int32_t* x3 = pair_base + (size_t)(m + 3) * pair_stride + (size_t)bi * 64u;

                for (int idx = 0; idx < 64; ++idx) {
                    const __m256i wA = _mm256_load_si256(&w_sub[idx][0]);
                    const __m256i wB = _mm256_load_si256(&w_sub[idx][1]);
                    const __m256i s0 = _mm256_set1_epi32(x0[idx]);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(wA, s0));
                    b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(wB, s0));
                    const __m256i s1 = _mm256_set1_epi32(x1[idx]);
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(wA, s1));
                    b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(wB, s1));
                    const __m256i s2 = _mm256_set1_epi32(x2[idx]);
                    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(wA, s2));
                    b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(wB, s2));
                    const __m256i s3 = _mm256_set1_epi32(x3[idx]);
                    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(wA, s3));
                    b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(wB, s3));
                }

                float* f0 = facc_mem[m + 0][sub];
                float* f1 = facc_mem[m + 1][sub];
                float* f2 = facc_mem[m + 2][sub];
                float* f3 = facc_mem[m + 3][sub];
                const __m256 q0 = _mm256_set1_ps(q_scaled[m + 0]);
                const __m256 q1 = _mm256_set1_ps(q_scaled[m + 1]);
                const __m256 q2 = _mm256_set1_ps(q_scaled[m + 2]);
                const __m256 q3 = _mm256_set1_ps(q_scaled[m + 3]);
                _mm256_store_ps(f0 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), q0, _mm256_load_ps(f0 + 0)));
                _mm256_store_ps(f0 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), q0, _mm256_load_ps(f0 + 8)));
                _mm256_store_ps(f1 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1), q1, _mm256_load_ps(f1 + 0)));
                _mm256_store_ps(f1 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1), q1, _mm256_load_ps(f1 + 8)));
                _mm256_store_ps(f2 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2), q2, _mm256_load_ps(f2 + 0)));
                _mm256_store_ps(f2 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(b2), q2, _mm256_load_ps(f2 + 8)));
                _mm256_store_ps(f3 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3), q3, _mm256_load_ps(f3 + 0)));
                _mm256_store_ps(f3 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(b3), q3, _mm256_load_ps(f3 + 8)));
            }
            for (; m < cnt; ++m) {
                __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
                const int32_t* x0 = pair_base + (size_t)m * pair_stride + (size_t)bi * 64u;
                for (int idx = 0; idx < 64; ++idx) {
                    const __m256i s0 = _mm256_set1_epi32(x0[idx]);
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_load_si256(&w_sub[idx][0]), s0));
                    b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_load_si256(&w_sub[idx][1]), s0));
                }
                float* f0 = facc_mem[m][sub];
                const __m256 q0 = _mm256_set1_ps(q_scaled[m]);
                _mm256_store_ps(f0 + 0, _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), q0, _mm256_load_ps(f0 + 0)));
                _mm256_store_ps(f0 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), q0, _mm256_load_ps(f0 + 8)));
            }
        }
    }

    for (int m = 0; m < cnt; ++m) {
        for (int sub = 0; sub < 8; ++sub) {
            store_unshuffled_cols16(
                z_out[m] + sub * 16,
                _mm256_load_ps(facc_mem[m][sub] + 0),
                _mm256_load_ps(facc_mem[m][sub] + 8));
        }
    }
}

static void dispatch_k3_stream_b8(
    const uint32_t* p_b8, int ki,
    const int32_t* pair_base, size_t pair_stride,
    const float* q_base, size_t q_stride,
    int cnt, float (*z_out)[128]) noexcept
{
    if (cnt == 1) {
        k3_stream_b8_1tok(p_b8, ki, pair_base, q_base, z_out);
    } else if (cnt == 2) {
        k3_stream_b8_2tok(p_b8, ki, pair_base, pair_stride, q_base, q_stride, z_out);
    } else if (cnt > 0) {
        k3_stream_b8_multi(p_b8, ki, pair_base, pair_stride, q_base, q_stride, cnt, z_out);
    }
}

}  // namespace

void nc_exl3_prepare_in_avx2(
    const float* x, const uint16_t* suh,
    int32_t* out_splat_dup, float* out_q_tile, float& out_total_sum,
    int K) noexcept
{
    float tot = 0.0f;
    for (int b = 0; b < K; b += 128) {
        float bsum = 0.0f;
        prepare_block128_q14_avx2(x + b, suh + b, out_splat_dup + (b >> 1), out_q_tile + (b >> 4), bsum);
        tot += bsum;
    }
    out_total_sum = tot;
}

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
    int b_idx) noexcept
{
    const int ki = L >> 4;
    const uint32_t* p_b8 = reinterpret_cast<const uint32_t*>(w1_planar_b8) + (size_t)b_idx * ki * (8u * 24u);

    alignas(32) float z[64][128];
    dispatch_k3_stream_b8(p_b8, ki, w1_splat_base, w1_splat_stride, w1_q_base, w1_q_stride, cnt, z);

    for (int m = 0; m < cnt; ++m) {
        const __m256 vbias = _mm256_set1_ps(kExl3Mul1Bias * w1_total_sum[m]);
        for (int i = 0; i < 128; i += 8) {
            _mm256_store_ps(z[m] + i, _mm256_add_ps(_mm256_load_ps(z[m] + i), vbias));
        }
        fwht128_avx2_scaled(z[m]);

        alignas(32) float a128[128];
        for (int i = 0; i < 128; i += 8) {
            const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1_svh128 + i)));
            const __m256 y8 = _mm256_mul_ps(_mm256_load_ps(z[m] + i), sv);
            _mm256_store_ps(a128 + i, clamped_relu2_avx2(y8, clamp_scale));
        }
        prepare_block128_q14_avx2(
            a128, w2_suh128,
            w2_splat_base + (size_t)m * w2_splat_stride + (size_t)b_idx * 64u,
            w2_q_base + (size_t)m * w2_q_stride + (size_t)b_idx * 8u,
            w2_bsum_base[(size_t)m * w2_bsum_stride + (size_t)b_idx]);
    }
}

void nc_exl3_w2_b8_k3_avx2(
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
    const uint32_t* p_b8 = reinterpret_cast<const uint32_t*>(w2_planar_b8) + (size_t)b_idx * ki * (8u * 24u);

    alignas(32) float z[64][128];
    dispatch_k3_stream_b8(p_b8, ki, w2_splat_base, w2_splat_stride, w2_q_base, w2_q_stride, cnt, z);

    for (int m = 0; m < cnt; ++m) {
        float tot_sum = 0.0f;
        const float* bs = w2_bsum_base + (size_t)m * w2_bsum_stride;
        for (int bi = 0; bi < nb_in; ++bi) tot_sum += bs[bi];

        const __m256 vbias = _mm256_set1_ps(kExl3Mul1Bias * tot_sum);
        for (int i = 0; i < 128; i += 8) {
            _mm256_store_ps(z[m] + i, _mm256_add_ps(_mm256_load_ps(z[m] + i), vbias));
        }
        fwht128_avx2_scaled(z[m]);

        float* dst = tls_out + (size_t)token_idx[m] * L + (size_t)b_idx * 128u;
        const __m256 vwt = _mm256_set1_ps(weights[m]);
        for (int i = 0; i < 128; i += 8) {
            const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_svh128 + i)));
            const __m256 prod = _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(z[m] + i), sv), vwt);
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), prod));
        }
    }
}

namespace {

inline void sum_parts128(const float* parts, int n_parts, int cnt, int m, float* z128) noexcept {
    for (int i = 0; i < 128; i += 8) {
        __m256 acc = _mm256_load_ps(parts + (size_t)m * 128u + i);
        for (int c = 1; c < n_parts; ++c)
            acc = _mm256_add_ps(acc, _mm256_load_ps(parts + ((size_t)c * cnt + m) * 128u + i));
        _mm256_store_ps(z128 + i, acc);
    }
}

inline void w2_store_row128(float* z, float tot_sum, const uint16_t* w2_svh128, float wt, float* dst) noexcept {
    const __m256 vbias = _mm256_set1_ps(kExl3Mul1Bias * tot_sum);
    for (int i = 0; i < 128; i += 8) _mm256_store_ps(z + i, _mm256_add_ps(_mm256_load_ps(z + i), vbias));
    fwht128_avx2_scaled(z);
    const __m256 vwt = _mm256_set1_ps(wt);
    for (int i = 0; i < 128; i += 8) {
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_svh128 + i)));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(z + i), sv), vwt));
    }
}

inline float sum_bsum(const float* bs, int nb_in) noexcept {
    float tot = 0.0f;
    for (int bi = 0; bi < nb_in; ++bi) tot += bs[bi];
    return tot;
}

}  // namespace

void nc_exl3_stream_part_k3_avx2(
    const uint16_t* planar_b8, int nb_in_total, int b_idx, int bi0, int nbi,
    const int32_t* pair_base, size_t pair_stride,
    const float* q_base, size_t q_stride, int cnt, float* z_part) noexcept
{
    const uint32_t* p_b8 = reinterpret_cast<const uint32_t*>(planar_b8)
        + ((size_t)b_idx * (size_t)nb_in_total + (size_t)bi0) * (64u * 24u);
    dispatch_k3_stream_b8(p_b8, nbi * 8, pair_base + (size_t)bi0 * 64u, pair_stride,
                          q_base + (size_t)bi0 * 8u, q_stride, cnt, reinterpret_cast<float (*)[128]>(z_part));
}

void nc_exl3_w1_finish_k3_avx2(
    const float* parts, int n_parts, int cnt,
    const uint16_t* w1_svh128, const uint16_t* w2_suh128, const float* w1_total_sum, float clamp_scale,
    int32_t* w2_splat_base, size_t w2_splat_stride,
    float* w2_q_base, size_t w2_q_stride,
    float* w2_bsum_base, size_t w2_bsum_stride, int b_idx) noexcept
{
    for (int m = 0; m < cnt; ++m) {
        alignas(32) float z[128];
        sum_parts128(parts, n_parts, cnt, m, z);
        const __m256 vbias = _mm256_set1_ps(kExl3Mul1Bias * w1_total_sum[m]);
        for (int i = 0; i < 128; i += 8) _mm256_store_ps(z + i, _mm256_add_ps(_mm256_load_ps(z + i), vbias));
        fwht128_avx2_scaled(z);
        alignas(32) float a128[128];
        for (int i = 0; i < 128; i += 8) {
            const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1_svh128 + i)));
            _mm256_store_ps(a128 + i, clamped_relu2_avx2(_mm256_mul_ps(_mm256_load_ps(z + i), sv), clamp_scale));
        }
        prepare_block128_q14_avx2(
            a128, w2_suh128,
            w2_splat_base + (size_t)m * w2_splat_stride + (size_t)b_idx * 64u,
            w2_q_base + (size_t)m * w2_q_stride + (size_t)b_idx * 8u,
            w2_bsum_base[(size_t)m * w2_bsum_stride + (size_t)b_idx]);
    }
}

void nc_exl3_w2_finish_rows_k3_avx2(
    const float* parts, int n_parts, int cnt,
    const uint16_t* w2_svh128,
    const float* w2_bsum_base, size_t w2_bsum_stride,
    const float* weights, int L, int I, int b_idx, float* rows_out) noexcept
{
    const int nb_in = I >> 7;
    for (int m = 0; m < cnt; ++m) {
        alignas(32) float z[128];
        sum_parts128(parts, n_parts, cnt, m, z);
        w2_store_row128(z, sum_bsum(w2_bsum_base + (size_t)m * w2_bsum_stride, nb_in), w2_svh128, weights[m],
                        rows_out + (size_t)m * L + (size_t)b_idx * 128u);
    }
}

void nc_exl3_w2_rows_k3_avx2(
    const uint16_t* w2_planar_b8,
    const uint16_t* w2_svh128,
    const int32_t* w2_splat_base, size_t w2_splat_stride,
    const float* w2_q_base,       size_t w2_q_stride,
    const float* w2_bsum_base,    size_t w2_bsum_stride,
    const float* weights,
    int cnt, int L, int I, int b_idx,
    float* rows_out) noexcept
{
    const int ki = I >> 4;
    const int nb_in = I >> 7;
    const uint32_t* p_b8 = reinterpret_cast<const uint32_t*>(w2_planar_b8) + (size_t)b_idx * ki * (8u * 24u);
    alignas(32) float z[64][128];
    dispatch_k3_stream_b8(p_b8, ki, w2_splat_base, w2_splat_stride, w2_q_base, w2_q_stride, cnt, z);
    for (int m = 0; m < cnt; ++m) {
        w2_store_row128(z[m], sum_bsum(w2_bsum_base + (size_t)m * w2_bsum_stride, nb_in), w2_svh128, weights[m],
                        rows_out + (size_t)m * L + (size_t)b_idx * 128u);
    }
}

}  // namespace strata::nemochonk
#endif
