// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_ssd_cache.hpp"
#include "nc_elastic.hpp"
#include "nc_exl3_kernels.cuh"
#include "nc_numa_arena.hpp"
#include "nc_tune.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool is_exl3   = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous NUMA-interleaved host RAM arena holding cold experts
    NcHostArena host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    // Single-copy adaptive hot set (EXL3, --promote 0 split): one spare VRAM slot and one spare host slot per layer
    // let a cold expert that has become hot trade places with the coldest VRAM expert, without a second copy in RAM.
    bool   swap_enabled = false;
    int    swap_gpu_spare = -1;        // VRAM slot that currently holds no expert
    size_t swap_host_spare_off = 0;    // arena offset of the host slot that currently holds no expert
    int    swap_state = 0;             // 0 idle, 1 worker staging, 2 VRAM upload in flight
    int    swap_c = -1;                // cold expert moving into VRAM
    int    swap_o = -1;                // VRAM expert moving out to host RAM
    int    swap_job = -1;
    cudaEvent_t swap_ev = nullptr;
    std::vector<float> swap_prior;     // long-term profile, in expected hits per heat window (empty: no profile)
    // Host arena registered with CUDA (page-locked): cold experts go to the GPU straight from the arena.
    bool   arena_pinned = false;

    void set_host_slice(int e, size_t off, const ExpertBytes& b) {
        auto& sl = slices[(size_t)e];
        sl.w1_off = off;
        sl.s1_off = sl.w1_off + b.w1_packed;
        sl.w2_off = sl.s1_off + b.w1_scale;
        sl.s2_off = sl.w2_off + b.w2_packed;
    }

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return (slices[(size_t)e].fmt == ExpertFmt::MXFP4 || slices[(size_t)e].fmt == ExpertFmt::EXL3_K3) ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return (slices[(size_t)e].fmt == ExpertFmt::MXFP4 || slices[(size_t)e].fmt == ExpertFmt::EXL3_K3) ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    NcKvType idx_kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    uint32_t*      d_draft_lmhead_q4 = nullptr;  // optional INT4_G128 draft-only shadow head
    uint16_t*      d_draft_lmhead_sc = nullptr;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;
    int idx_tile_rows = IDX_TILE;

    // Unified 256-tok Paged KV + 4-Way Continuous Batching device buffers
    int32_t*       d_page_tables[NC_MAX_BATCH_SLOTS] = {};
    int32_t*       d_phys_pos = nullptr;
    int32_t*       h_phys_pos = nullptr;
    __nv_bfloat16* d_slot_saved_last_h[NC_MAX_BATCH_SLOTS] = {};
    __nv_bfloat16* d_batch_final_h = nullptr;
    int32_t*       d_logit_row_idx = nullptr;

    // Per-GPU reusable expert routing buckets (isolated per GPU for concurrent dual-GPU pipelining!)
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        free_host(h_phys_pos);
        d_draft_lmhead_q4 = nullptr;
        d_draft_lmhead_sc = nullptr;
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    size_t peer_inter_floats = 0;
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;

    // 1M Paged KV + 4-way Multi-Slot Runtime + Sequential SSD Checkpoint Store
    struct SlotRuntime {
        int pos = 0;
        int mtp_pos = 0;
        bool mtp_synced = false;
        std::vector<int> tokens;
        std::vector<GdpState> gdp_states;
    };
    int max_slots = 1;
    NcPagedKvPool kv_pool;
    NcSsdCheckpointIndex ssd_index;
    SlotRuntime slots[NC_MAX_BATCH_SLOTS];
    bool active_single_slot_paged = false;
    uint8_t* h_ssd_stage = nullptr;
    static constexpr size_t kSsdStageBytes = 4u * 1024u * 1024u;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller

    // ---- Adaptive hot set worker (single-copy EXL3 split) ----
    // The engine thread only picks (candidate, victim) pairs and commits finished exchanges; the disk read of the
    // victim (it has no host copy) and the un-planar of the candidate run on this background thread.
    struct SwapJob {
        std::atomic<int> state{0};       // 0 free, 1 queued / running, 2 staged, 3 failed
        MoeLayerWeights* m = nullptr;
        int o = -1;
        const uint8_t* c_src = nullptr;  // candidate's planar3 host copy
        uint8_t* host_dst = nullptr;     // the layer's spare host slot (receives the victim, planar3)
        uint8_t* pinned = nullptr;       // candidate in GPU layout, ready for H2D
    };
    static constexpr int SWAP_JOBS = 4;
    SwapJob swap_jobs[SWAP_JOBS];
    std::thread swap_thread;
    std::mutex swap_mu;
    std::condition_variable swap_cv;
    std::deque<int> swap_q;
    bool swap_stop = false;
    bool swap_running = false;
    int swap_L = 0, swap_I = 0;
    uint64_t swap_done = 0;
    uint64_t swap_verified = 0, swap_verify_bad = 0;

    // Persisted adapted hot set: which experts each MoE layer held in VRAM, written next to the expert profile on
    // shutdown (and every 1024 exchanges), so a restart resumes from the adapted set instead of the static profile.
    std::string hotset_path;
    std::vector<std::vector<int>> hotset_saved;   // [moe layer] -> expert ids, as read at load
    int hotset_layers = 0, hotset_E = 0, hotset_restored = 0;

    static bool read_hotset_file(const std::string& path, int max_layers, int E, std::vector<std::vector<int>>& out) {
        out.clear();
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        int32_t hdr[4] = {0, 0, 0, 0};
        bool ok = std::fread(hdr, sizeof(int32_t), 4, f) == 4 &&
                  hdr[0] == 0x5348434e && hdr[1] == 1 &&
                  hdr[2] >= 1 && hdr[2] <= max_layers && hdr[3] == E;   // "NCHS", v1 (36 or 37 w/ MTP)
        const int file_layers = ok ? hdr[2] : 0;
        std::vector<std::vector<int>> tmp((size_t)std::max(0, max_layers));
        for (int l = 0; ok && l < file_layers; ++l) {
            int32_t cnt = 0;
            ok = std::fread(&cnt, sizeof(int32_t), 1, f) == 1 && cnt >= 0 && cnt <= E;
            if (!ok) break;
            std::vector<int32_t> ids((size_t)cnt);
            ok = cnt == 0 || std::fread(ids.data(), sizeof(int32_t), (size_t)cnt, f) == (size_t)cnt;
            std::vector<bool> seen((size_t)E, false);
            for (int i = 0; ok && i < cnt; ++i) {
                const int e = ids[(size_t)i];
                if (e < 0 || e >= E || seen[(size_t)e]) { ok = false; break; }
                seen[(size_t)e] = true;
                tmp[(size_t)l].push_back(e);
            }
        }
        std::fclose(f);
        if (ok) out = std::move(tmp);
        return ok;
    }

    void save_hotset() {
        if (hotset_path.empty() || hotset_layers <= 0 || hotset_E <= 0) return;
        std::vector<int32_t> buf = {0x5348434e, 1, hotset_layers, hotset_E};
        int mi = 0;
        bool any = false;
        for (const auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (mi >= hotset_layers) break;
            const size_t cnt_at = buf.size();
            buf.push_back(0);
            if (bw.moe.swap_gpu_spare >= 0) {
                for (int e : bw.moe.slot_to_expert) {
                    if (e >= 0 && e < hotset_E) { buf.push_back(e); buf[cnt_at]++; any = true; }
                }
            }
            ++mi;
        }
        if (mtp.loaded && mi < hotset_layers) {
            const size_t cnt_at = buf.size();
            buf.push_back(0);
            if (mtp.moe.swap_gpu_spare >= 0) {
                for (int e : mtp.moe.slot_to_expert) {
                    if (e >= 0 && e < hotset_E) { buf.push_back(e); buf[cnt_at]++; any = true; }
                }
            }
            ++mi;
        }
        if (!any || mi != hotset_layers) return;
        const std::string tmp = hotset_path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        const bool ok = std::fwrite(buf.data(), sizeof(int32_t), buf.size(), f) == buf.size();
        if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), hotset_path.c_str()) != 0) std::remove(tmp.c_str());
    }
    double swap_tokens = 0.0;
    std::chrono::steady_clock::time_point swap_last_refill{};

    // Cost-aware MTP depth: measured wall ms and emitted tokens per draft depth (decayed sums).
    double mtp_ca_ms[6] = {0, 0, 0, 0, 0, 0};
    double mtp_ca_tok[6] = {0, 0, 0, 0, 0, 0};
    uint64_t mtp_ca_steps = 0;
    int mtp_ca_probe = -1;
    int mtp_ca_probe_left = 0;
    int mtp_ca_last = -1;   // depth of the previous step (-1: not a cost-aware MTP step)

    void mtp_ca_record(int d, double ms, int toks) {
        if (d < 0 || d > 5 || toks <= 0) return;
        mtp_ca_ms[d]  = 0.92 * mtp_ca_ms[d] + ms;
        mtp_ca_tok[d] = 0.92 * mtp_ca_tok[d] + (double)toks;
    }
    // Draft depth with the best measured tokens/s; every 40 steps a neighbouring depth is sampled for 5 steps.
    int mtp_ca_pick(int maxd) {
        maxd = std::clamp(maxd, 0, 5);
        if (mtp_ca_probe_left > 0) {
            --mtp_ca_probe_left;
            return std::min(mtp_ca_probe, maxd);
        }
        for (int d = maxd; d >= 0; --d) {
            if (mtp_ca_tok[d] < 2.5) { mtp_ca_probe = d; mtp_ca_probe_left = 4; return d; }
        }
        int best = 0;
        double best_r = 1e30;
        for (int d = 0; d <= maxd; ++d) {
            const double r = mtp_ca_ms[d] / mtp_ca_tok[d];
            if (r < best_r) { best_r = r; best = d; }
        }
        ++mtp_ca_steps;
        if (mtp_ca_steps % 40u == 0) {
            int cand = ((mtp_ca_steps / 40u) & 1u) ? best + 1 : best - 1;
            if (cand < 0) cand = best + 1;
            if (cand > maxd) cand = best - 1;
            if (cand >= 0 && cand <= maxd && cand != best) { mtp_ca_probe = cand; mtp_ca_probe_left = 6; }
        }
        if (mtp_ca_steps % 1024u == 0) {
            std::fprintf(stderr, "[nc] mtp cost-aware depth=%d  ms/token:", best);
            for (int d = 0; d <= maxd; ++d) std::fprintf(stderr, " d%d=%.1f", d, mtp_ca_ms[d] / mtp_ca_tok[d]);
            std::fprintf(stderr, "  hot-set swaps=%llu\n", (unsigned long long)swap_done);
        }
        return best;
    }

    bool read_exl3_expert_file(const MoeLayerWeights& m, int e, uint8_t* dst, bool planar3, int L, int I,
                               std::string& lerr) {
        const ExpertBytes& leb = m.eb;
        const std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
        std::vector<uint16_t> raw_tr(std::max(leb.w1_packed, leb.w2_packed) / sizeof(uint16_t));
        if (!st.read_named_raw(ep + ".w1.trellis", raw_tr.data(), leb.w1_packed, lerr)) return false;
        nc_exl3_reorder_tiles_b8(raw_tr.data(), reinterpret_cast<uint16_t*>(dst), L / 16, I / 16, 3, planar3);
        uint8_t* s1 = dst + leb.w1_packed;
        if (!st.read_named_raw(ep + ".w1.suh", s1, (size_t)L * 2u, lerr)) return false;
        if (!st.read_named_raw(ep + ".w1.svh", s1 + (size_t)L * 2u, (size_t)I * 2u, lerr)) return false;
        uint8_t* w2p = s1 + leb.w1_scale;
        if (!st.read_named_raw(ep + ".w2.trellis", raw_tr.data(), leb.w2_packed, lerr)) return false;
        nc_exl3_reorder_tiles_b8(raw_tr.data(), reinterpret_cast<uint16_t*>(w2p), I / 16, L / 16, 3, planar3);
        uint8_t* s2 = w2p + leb.w2_packed;
        if (!st.read_named_raw(ep + ".w2.suh", s2, (size_t)I * 2u, lerr)) return false;
        if (!st.read_named_raw(ep + ".w2.svh", s2 + (size_t)I * 2u, (size_t)L * 2u, lerr)) return false;
        return true;
    }

    void swap_worker_main() {
        for (;;) {
            int ji = -1;
            {
                std::unique_lock<std::mutex> lk(swap_mu);
                swap_cv.wait(lk, [&] { return swap_stop || !swap_q.empty(); });
                if (swap_stop) return;
                ji = swap_q.front();
                swap_q.pop_front();
            }
            SwapJob& j = swap_jobs[ji];
            std::string lerr;
            const ExpertBytes& b = j.m->eb;
            bool ok = false;
            if (j.m->is_exl3) {
                ok = read_exl3_expert_file(*j.m, j.o, j.host_dst, true, swap_L, swap_I, lerr);
                if (ok) {
                    nc_exl3_unplanar3_expert(j.c_src, j.pinned, b.w1_packed, b.w1_scale, b.w2_packed, b.w2_scale);
                }
            } else {
                const std::string ep = j.m->ckpt_prefix + ".experts." + std::to_string(j.o);
                ok = st.read_named_raw(ep + ".w1.weight",       j.host_dst,                                       b.w1_packed, lerr) &&
                     st.read_named_raw(ep + ".w1.weight_scale", j.host_dst + b.w1_packed,                         b.w1_scale,  lerr) &&
                     st.read_named_raw(ep + ".w2.weight",       j.host_dst + b.w1_packed + b.w1_scale,            b.w2_packed, lerr) &&
                     st.read_named_raw(ep + ".w2.weight_scale", j.host_dst + b.w1_packed + b.w1_scale + b.w2_packed, b.w2_scale, lerr);
                if (ok) {
                    std::memcpy(j.pinned, j.c_src, b.total());
                }
            }
            if (!ok) {
                std::fprintf(stderr, "[nc] hot-set swap: reading expert %d failed (%s)\n", j.o, lerr.c_str());
            }
            j.state.store(ok ? 2 : 3, std::memory_order_release);
        }
    }

    bool swap_start(int L, int I) {
        swap_L = L;
        swap_I = I;
        for (auto& j : swap_jobs) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, max_eb_total, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            j.pinned = static_cast<uint8_t*>(p);
            j.state.store(0);
        }
        swap_stop = false;
        swap_thread = std::thread([this] { swap_worker_main(); });
        swap_running = true;
        return true;
    }

    void swap_shutdown() {
        if (swap_running) {
            {
                std::lock_guard<std::mutex> lk(swap_mu);
                swap_stop = true;
            }
            swap_cv.notify_all();
            if (swap_thread.joinable()) swap_thread.join();
            swap_running = false;
        }
        swap_q.clear();
        for (auto& j : swap_jobs) {
            if (j.pinned) { cudaFreeHost(j.pinned); j.pinned = nullptr; }
            j.state.store(0);
        }
    }

    // Engine thread (or pipeline stage thread), never inside a graph capture, current device == g.
    void service_swap(GpuCtx& g, MoeLayerWeights& m) {
        if (m.swap_state == 0) return;
        std::lock_guard<std::mutex> swap_lk(swap_ctrl_mu);
        if (m.swap_state == 1) {
            SwapJob& j = swap_jobs[m.swap_job];
            const int st_j = j.state.load(std::memory_order_acquire);
            if (st_j == 2) {
                // Only enqueue the 8-11 MiB background swap upload when copy_stream is idle so we never delay decode_pcie.
                if (cudaStreamQuery(g.copy_stream) != cudaSuccess) return;
                cudaMemcpyAsync(m.gpu_slot_base(m.swap_gpu_spare, m.eb), j.pinned, m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(m.swap_ev, g.copy_stream);
                m.swap_state = 2;
            } else if (st_j == 3) {
                j.state.store(0, std::memory_order_release);
                m.swap_state = 0;
                m.swap_enabled = false;   // the host spare may be half-written; it is unreferenced, so just stop
            }
            return;
        }
        if (cudaEventQuery(m.swap_ev) != cudaSuccess) return;
        const int c = m.swap_c, o = m.swap_o;
        const int sp = m.swap_gpu_spare;
        const int so = m.expert_to_slot[(size_t)o];
        if (NcTune::get().swap_verify.load(std::memory_order_relaxed) != 0) {
            // The victim read back from disk must equal its VRAM copy, and the uploaded candidate must equal
            // the un-planar of its host copy.
            const size_t tot = m.eb.total();
            std::vector<uint8_t> dv(tot), hv(tot);
            bool ok = cudaMemcpy(dv.data(), m.gpu_slot_base(so, m.eb), tot, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (m.is_exl3) {
                nc_exl3_unplanar3_expert(m.host_arena.get() + m.swap_host_spare_off, hv.data(),
                                         m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed, m.eb.w2_scale);
            } else {
                std::memcpy(hv.data(), m.host_arena.get() + m.swap_host_spare_off, tot);
            }
            const bool ok_victim = ok && std::memcmp(dv.data(), hv.data(), tot) == 0;
            ok = cudaMemcpy(dv.data(), m.gpu_slot_base(sp, m.eb), tot, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (m.is_exl3) {
                nc_exl3_unplanar3_expert(m.host_w1_p(c), hv.data(),
                                         m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed, m.eb.w2_scale);
            } else {
                std::memcpy(hv.data(), m.host_w1_p(c), tot);
            }
            const bool ok_cand = ok && std::memcmp(dv.data(), hv.data(), tot) == 0;
            ++swap_verified;
            if (!ok_victim || !ok_cand) ++swap_verify_bad;
            if (!ok_victim || !ok_cand || (swap_verified % 32u) == 1u) {
                std::fprintf(stderr, "[nc] hot-set verify: %llu exchanges checked, %llu mismatches%s%s\n",
                             (unsigned long long)swap_verified, (unsigned long long)swap_verify_bad,
                             ok_victim ? "" : " [victim disk copy != VRAM copy]",
                             ok_cand ? "" : " [uploaded candidate != host copy]");
            }
        }
        const size_t c_host = m.slices[(size_t)c].w1_off;
        m.expert_to_slot[(size_t)c] = sp;
        m.slot_to_expert[(size_t)sp] = c;
        m.slot_last_use[(size_t)sp] = ++m.lru_clock;
        m.expert_to_slot[(size_t)o] = -1;
        m.slot_to_expert[(size_t)so] = -1;
        m.slot_last_use[(size_t)so] = 0;
        m.swap_gpu_spare = so;                       // work already queued may still read it; next upload is steps away
        m.set_host_slice(o, m.swap_host_spare_off, m.eb);
        m.swap_host_spare_off = c_host;
        auto& cs = m.slices[(size_t)c];
        cs.w1_off = cs.s1_off = cs.w2_off = cs.s2_off = 0;
        swap_jobs[m.swap_job].state.store(0, std::memory_order_release);
        m.swap_job = -1;
        m.swap_state = 0;
        ++swap_done;
        if ((swap_done % 256u) == 0) {
            std::fprintf(stderr, "[nc] hot-set: %llu expert exchanges so far\n", (unsigned long long)swap_done);
        }
        if ((swap_done % 1024u) == 0) save_hotset();
    }

    // Engine thread, after routing: cold expert `c` was routed this step; exchange it with the coldest VRAM
    // expert that was not used this step when it has clearly more recent hits.
    void maybe_start_swap(MoeLayerWeights& m, int c, uint64_t pre_lru, NcStats& stats) {
        if (!m.swap_enabled || m.swap_state != 0 || !swap_running || c < 0) return;
        std::lock_guard<std::mutex> swap_lk(swap_ctrl_mu);
        const NcTune& tn = NcTune::get();
        if (tn.swap.load(std::memory_order_relaxed) == 0) return;
        const uint32_t thr = (uint32_t)std::max(1, tn.swap_thresh.load(std::memory_order_relaxed));
        const uint32_t hc = m.expert_hits[(size_t)c];
        const auto cfmt = m.slices[(size_t)c].fmt;
        if (hc < thr || m.expert_to_slot[(size_t)c] >= 0 ||
            (cfmt != ExpertFmt::EXL3_K3 && cfmt != ExpertFmt::MXFP4)) return;
        // Score = recent hits + weighted long-term profile, so the profile's core stays in VRAM across topic
        // changes and only its margin is traded for what the current workload actually routes to.
        const float lam = m.swap_prior.empty() ? 0.0f
                        : 0.01f * (float)std::max(0, tn.swap_prior.load(std::memory_order_relaxed));
        auto score = [&](int e) {
            return (float)m.expert_hits[(size_t)e] + (lam > 0.0f ? lam * m.swap_prior[(size_t)e] : 0.0f);
        };
        int vs = -1;
        float vh = 1e30f;
        uint64_t vts = UINT64_MAX;
        for (int s = 0; s < m.vram_slots; ++s) {
            const int e = m.slot_to_expert[(size_t)s];
            if (e < 0 || m.slot_last_use[(size_t)s] > pre_lru) continue;
            const float h = score(e);
            if (h < vh || (h == vh && m.slot_last_use[(size_t)s] < vts)) {
                vh = h;
                vts = m.slot_last_use[(size_t)s];
                vs = s;
            }
        }
        if (vs < 0 || score(c) < 2.0f * vh + (float)thr) return;
        {
            const double rate = (double)std::max(1, tn.swap_rate.load(std::memory_order_relaxed));
            const auto now = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double>(now - swap_last_refill).count();
            swap_last_refill = now;
            swap_tokens = std::min(std::max(1.0, rate * 0.5), swap_tokens + dt * rate);
            if (swap_tokens < 1.0) return;
            swap_tokens -= 1.0;
        }
        int ji = -1;
        for (int i = 0; i < SWAP_JOBS; ++i) {
            int expect = 0;
            if (swap_jobs[i].state.compare_exchange_strong(expect, 1)) { ji = i; break; }
        }
        if (ji < 0) return;
        SwapJob& j = swap_jobs[ji];
        j.m = &m;
        j.o = m.slot_to_expert[(size_t)vs];
        j.c_src = m.host_w1_p(c);
        j.host_dst = m.host_arena.get() + m.swap_host_spare_off;
        m.swap_c = c;
        m.swap_o = j.o;
        m.swap_job = ji;
        m.swap_state = 1;
        stats.lru_promotions++;
        {
            std::lock_guard<std::mutex> lk(swap_mu);
            swap_q.push_back(ji);
        }
        swap_cv.notify_one();
    }

    // Decode / verify (T below the prefill threshold): hand the busiest cold experts of this layer to the idle GPU
    // over PCIe, straight from the page-locked arena, so the CPU pool has fewer experts to chew through.
    // (offload_cold_to_pcie is defined next to MoeDispatchPlan.)

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)ne != n_exp ||
            ((int)nl != n_layers && (int)nl != n_layers - 1)) return false;
        out.assign((size_t)n_layers * n_exp, 0);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)((size_t)nl * n_exp * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, nc_kv_row_bytes(cfg.dsa_head_dim, dc.idx_kv_type), gran);
        auto take_fn = [&]() -> uint64_t {
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        dc.idx_kv_type = opts.idx_kv_type;
        const size_t kv_row_b  = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const size_t idx_row_b = nc_kv_row_bytes(cfg.dsa_head_dim, dc.idx_kv_type);
        // Pad allocated KV slots to whole 256-token pages so paged KV addressing never overruns.
        const size_t padded_ctx = ((size_t)opts.max_ctx + (size_t)NC_KV_PAGE_TOKENS - 1u) & ~(size_t)(NC_KV_PAGE_TOKENS - 1u);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>(padded_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>(padded_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<uint8_t>(padded_ctx * idx_row_b, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)padded_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)padded_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)padded_ctx * idx_row_b)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<void*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, nc_kv_row_bytes(cfg.dsa_head_dim, dc->idx_kv_type));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    PeerCtx peer;
    bool peer_direct_signal = false;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;
    std::mutex cpu_pool_mu;
    std::mutex swap_ctrl_mu;
    std::atomic<bool> pipe_concurrent_active{false};

    ~Impl() {
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) {
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* tloc = st.find(base + ".trellis");
            const TensorLoc* uloc = st.find(base + ".suh");
            const TensorLoc* vloc = st.find(base + ".svh");
            if (tloc && uloc && vloc) {
                if (tloc->shape.size() != 3 || tloc->dtype != "I16") {
                    err = base + ".trellis: unexpected shape/dtype";
                    return false;
                }
                const int ki = (int)tloc->shape[0];
                const int nj = (int)tloc->shape[1];
                const int words16 = (int)tloc->shape[2];
                const int bits = words16 / 16;
                if (ki * 16 != K || nj * 16 != N || words16 != bits * 16 ||
                    (bits != 3 && bits != 5 && bits != 6) || (K & 127) != 0 || (N & 127) != 0) {
                    err = base + ".trellis: unsupported EXL3 geometry";
                    return false;
                }
                std::vector<uint16_t> tr_raw((size_t)ki * nj * words16);
                std::vector<uint16_t> tr_b8((size_t)ki * nj * words16);
                if (!st.read_into(*tloc, tr_raw.data(), tr_raw.size() * sizeof(uint16_t), err)) return false;
                nc_exl3_reorder_tiles_b8(tr_raw.data(), tr_b8.data(), ki, nj, bits, false);

                std::vector<uint16_t> suh_svh((size_t)K + (size_t)N);
                if (uloc->dtype != "F16" || vloc->dtype != "F16") {
                    err = base + ": EXL3 suh/svh must be F16";
                    return false;
                }
                if (!st.read_into(*uloc, suh_svh.data(), (size_t)K * sizeof(uint16_t), err)) return false;
                if (!st.read_into(*vloc, suh_svh.data() + K, (size_t)N * sizeof(uint16_t), err)) return false;

                out.qtype = NcQuantType::EXL3_MUL1;
                out.exl3_bits = bits;
                out.is_fp8 = false;
                out.raw = g.dev_alloc<uint8_t>(tr_b8.size() * sizeof(uint16_t), err);
                out.e8m0 = g.dev_alloc<uint8_t>(suh_svh.size() * sizeof(uint16_t), err);
                if (!out.raw || !out.e8m0) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.raw, tr_b8.data(), tr_b8.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(out.e8m0, suh_svh.data(), suh_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                if (track_prefill_deq) {
                    g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
                }
                return true;
            }
            err = "missing linear weight: " + weight_name;
            return false;
        }

        if (loc->dtype == "BF16" || loc->dtype == "F16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) {
            std::string b0 = items[0].first;
            if (b0.size() >= 7 && b0.compare(b0.size() - 7, 7, ".weight") == 0) b0.resize(b0.size() - 7);
            if (st.find(b0 + ".trellis")) return true; // EXL3 linear: load individually via upload_linear
            err = "missing linear weight: " + items[0].first;
            return false;
        }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.is_exl3   = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;
        if (const TensorLoc* tr0 = st.find(prefix + ".experts.0.w1.trellis")) {
            if (tr0->shape.size() != 3 || tr0->shape[2] != 48 || (L & 127) != 0 || (I & 127) != 0) {
                err = prefix + ": unsupported EXL3 routed expert shape (requires K=3, 128-aligned L/I)";
                return false;
            }
            m.is_exl3 = true;
            m.w1_qtype = NcQuantType::EXL3_MUL1;
            m.w2_qtype = NcQuantType::EXL3_MUL1;
            m.eb.w1_packed = (size_t)(L / 16) * (size_t)(I / 16) * 96u;
            m.eb.w1_scale  = (size_t)(L + I) * sizeof(uint16_t);
            m.eb.w2_packed = m.eb.w1_packed;
            m.eb.w2_scale  = m.eb.w1_scale;
            m.eb.raw_w1    = m.eb.w1_packed;
            m.eb.raw_w2    = m.eb.w2_packed;
        }

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (m.is_exl3 && st.find(ep + ".w1.trellis")) {
                sl.fmt = ExpertFmt::EXL3_K3;
                sl.nbytes = m.eb.total();
            } else if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = m.eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr, bool want_swap = false) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const ExpertBytes& leb = m.eb;
        auto read_exl3_expert = [&](const std::string& ep, uint8_t* dst, bool planar3, std::string& lerr) -> bool {
            std::vector<uint16_t> raw_tr(leb.w1_packed / sizeof(uint16_t));
            if (!st.read_named_raw(ep + ".w1.trellis", raw_tr.data(), leb.w1_packed, lerr)) return false;
            nc_exl3_reorder_tiles_b8(raw_tr.data(), reinterpret_cast<uint16_t*>(dst), L / 16, I / 16, 3, planar3);
            uint8_t* s1 = dst + leb.w1_packed;
            if (!st.read_named_raw(ep + ".w1.suh", s1, (size_t)L * 2u, lerr)) return false;
            if (!st.read_named_raw(ep + ".w1.svh", s1 + (size_t)L * 2u, (size_t)I * 2u, lerr)) return false;

            uint8_t* w2p = s1 + leb.w1_scale;
            if (!st.read_named_raw(ep + ".w2.trellis", raw_tr.data(), leb.w2_packed, lerr)) return false;
            nc_exl3_reorder_tiles_b8(raw_tr.data(), reinterpret_cast<uint16_t*>(w2p), I / 16, L / 16, 3, planar3);
            uint8_t* s2 = w2p + leb.w2_packed;
            if (!st.read_named_raw(ep + ".w2.suh", s2, (size_t)I * 2u, lerr)) return false;
            if (!st.read_named_raw(ep + ".w2.svh", s2 + (size_t)I * 2u, (size_t)L * 2u, lerr)) return false;
            return true;
        };

        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::EXL3_K3) {
                mxfp4_ids.push_back(e);
            }
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        // Adaptive hot set: keep the last (coldest) VRAM slot empty; its expert lives in host RAM instead.
        m.swap_enabled = false;
        m.swap_gpu_spare = -1;
        if (want_swap && skip_host_for_vram && m.peer_vram_slots == 0 &&
            (int)mxfp4_ids.size() == E && m.vram_slots >= 8 && m.vram_slots < E) {
            const int sp = m.vram_slots - 1;
            const int e = m.slot_to_expert[(size_t)sp];
            const auto efmt = (e >= 0) ? m.slices[(size_t)e].fmt : ExpertFmt::S4_K;
            if (e >= 0 && (efmt == ExpertFmt::EXL3_K3 || efmt == ExpertFmt::MXFP4)) {
                in_vram[(size_t)e] = false;
                m.expert_to_slot[(size_t)e] = -1;
                m.slot_to_expert[(size_t)sp] = -1;
                m.slot_last_use[(size_t)sp] = 0;
                m.swap_gpu_spare = sp;
                m.swap_enabled = true;
            }
        }

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * leb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * leb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4 || sl.fmt == ExpertFmt::EXL3_K3) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + leb.w1_packed;
                sl.w2_off = sl.s1_off + leb.w1_scale;
                sl.s2_off = sl.w2_off + leb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        if (m.swap_enabled) {
            m.swap_host_spare_off = cur_off;
            cur_off = (cur_off + leb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0 && !m.host_arena.allocate(cur_off)) {
            err = m.ckpt_prefix + ": failed to allocate host expert arena (" + std::to_string(cur_off >> 20) + " MiB)";
            return false;
        }

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::EXL3_K3) {
                        if (!read_exl3_expert(ep, m.host_arena.get() + sl.w1_off, true, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, leb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, leb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, leb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, leb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                std::vector<uint8_t> unp;
                if (m.is_exl3) unp.resize(leb.total());
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    if (m.is_exl3) {
                        nc_exl3_unplanar3_expert(m.host_w1_p(e), unp.data(),
                                                 leb.w1_packed, leb.w1_scale, leb.w2_packed, leb.w2_scale);
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, leb), unp.data(), leb.total(), cudaMemcpyHostToDevice));
                    } else {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, leb), m.host_w1_p(e), leb.total(), cudaMemcpyHostToDevice));
                    }
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * leb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            if (e < 0) return;   // spare slot of the adaptive hot set
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * leb.total();
                            std::string lerr;
                            if (m.is_exl3) {
                                if (!read_exl3_expert(ep, dst, false, lerr)) berrs[(size_t)j] = lerr;
                            } else {
                                if (!st.read_named_raw(ep + ".w1.weight",       dst,                                              leb.w1_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w1.weight_scale", dst + leb.w1_packed,                               leb.w1_scale,  lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight",       dst + leb.w1_packed + leb.w1_scale,                 leb.w2_packed, lerr) ||
                                    !st.read_named_raw(ep + ".w2.weight_scale", dst + leb.w1_packed + leb.w1_scale + leb.w2_packed, leb.w2_scale,  lerr)) {
                                    berrs[(size_t)j] = lerr;
                                }
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, leb), stage.data(),
                                             (size_t)cnt * leb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * leb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * leb.total();
                        std::string lerr;
                        if (m.is_exl3) {
                            if (!read_exl3_expert(ep, dst, false, lerr)) berrs[(size_t)j] = lerr;
                        } else {
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                              leb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + leb.w1_packed,                               leb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + leb.w1_packed + leb.w1_scale,                 leb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + leb.w1_packed + leb.w1_scale + leb.w2_packed, leb.w2_scale,  lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, leb), stage.data(),
                                         (size_t)cnt * leb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0 && !m.host_arena.allocate(cur_off)) { err = "host_arena alloc failed"; return false; }

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void sync_slot_page_table_all_gpus(int slot_id) {
        if (!kv_pool.is_dirty(slot_id)) return;
        const auto& sp = kv_pool.slot_pages(slot_id);
        if (!sp.empty()) {
            for (auto& g : gpus) {
                cudaSetDevice(g.dev_id);
                cudaMemcpyAsync(g.d_page_tables[slot_id], sp.data(),
                                sp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
            }
        }
        kv_pool.clear_dirty(slot_id);
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr,
                       const int32_t* d_page_table = nullptr,
                       const int32_t* d_phys_pos = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type, d_phys_pos);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append_ex(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, c.idx_kv_type, d_phys_pos);
        if (x_out == nullptr) return;   // KV-write-only (MTP head catch-up): no index search, no attention read

        const int32_t* sparse_ptr = nullptr;
        int eff_topk = cfg.dsa_topk;
        const bool use_fp16_tc_sm70 = (g.sm_version >= 70 && g.sm_version < 80);
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            const int tile_r = std::max(1, g.idx_tile_rows);
            for (int t0 = 0; t0 < T; t0 += tile_r) {
                const int tc = std::min(tile_r, T - t0);
                nc_dsa_indexer_topk_ex(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                       p_iw + (size_t)t0 * idx_w_dim,
                                       c.idx_k_cache,
                                       g.d_idx_scores,
                                       g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                       pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                       g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version), false,
                                       c.idx_kv_type, d_page_table, cfg.dsa_topk, use_fp16_tc_sm70);
            }
            sparse_ptr = g.d_idx_topk;
        } else if (d_page_table != nullptr) {
            eff_topk = pos_start + T;
            nc_fill_paged_dense_indices(d_page_table, pos_start, T, eff_topk, g.d_idx_topk, g.stream);
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? eff_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, eff_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct RaggedSegInfo {
        int slot_id = 0;
        int tok_off = 0;
        int tok_len = 0;
        int pos_start = 0;
    };

    void run_dsa_mixer_ragged(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                              const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                              const RaggedSegInfo* segs, int n_segs, const int32_t* d_phys_pos) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q + q_dim;
                p_v  = p_k + kv_dim;
                p_ik = p_v + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q + q_dim;
                p_ik = p_k + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused, g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        }

        // Single scattered KV + idx_K append across ALL tokens of ALL active slots!
        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, 0, T, cfg.head_dim, g.stream, c.kv_type, d_phys_pos);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append_ex(g.d_idx_kn, c.idx_k_cache, 0, T, idx_k_dim, g.stream, c.idx_kv_type, d_phys_pos);

        int max_end = 1;
        bool any_sparse = false;
        for (int i = 0; i < n_segs; ++i) {
            int end_p = segs[i].pos_start + segs[i].tok_len;
            if (end_p > max_end) max_end = end_p;
            if (end_p > cfg.dsa_topk) any_sparse = true;
        }
        const int eff_topk = std::min(cfg.dsa_topk, max_end);

        if (any_sparse) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            }
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        }

        const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int tile_r = std::max(1, g.idx_tile_rows);
        const bool use_fp16_tc_sm70 = (g.sm_version >= 70 && g.sm_version < 80);

        for (int i = 0; i < n_segs; ++i) {
            const auto& sg = segs[i];
            const int32_t* pt = g.d_page_tables[sg.slot_id];
            int32_t* out_seg = g.d_idx_topk + (size_t)sg.tok_off * eff_topk;
            if (sg.pos_start + sg.tok_len <= cfg.dsa_topk) {
                nc_fill_paged_dense_indices(pt, sg.pos_start, sg.tok_len, eff_topk, out_seg, g.stream);
            } else {
                for (int t0 = 0; t0 < sg.tok_len; t0 += tile_r) {
                    const int tc = std::min(tile_r, sg.tok_len - t0);
                    nc_dsa_indexer_topk_ex(
                        g.d_idx_q + (size_t)(sg.tok_off + t0) * idx_q_stride,
                        p_iw + (size_t)(sg.tok_off + t0) * idx_w_dim,
                        c.idx_k_cache,
                        g.d_idx_scores,
                        out_seg + (size_t)t0 * eff_topk,
                        sg.pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                        g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version), false,
                        c.idx_kv_type, pt, eff_topk, use_fp16_tc_sm70);
                }
            }
        }

        // Single batched MQA attention + output projection across ALL T tokens!
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, g.d_idx_topk, eff_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         0, T, cfg.n_heads, cfg.head_dim, g.stream, nullptr, c.kv_type,
                         nc_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer_ragged(GpuCtx& g, const GdpWeights& w, int gdp_idx, const NcConfig& cfg,
                              const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                              const RaggedSegInfo* segs, int n_segs) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused; p_k = p_q + dq; p_v = p_k + dk; p_g = p_v + dv; p_d = p_g + dg; p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused, g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused; p_k = p_q + dq; p_g = p_k + dk; p_d = p_g + dg; p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused, g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        }

        const int wy_min_t = (g.sm_version >= 90 ? 512 : 2048);
        for (int i = 0; i < n_segs; ++i) {
            const auto& sg = segs[i];
            auto& st = slots[sg.slot_id].gdp_states[(size_t)gdp_idx];
            const size_t o = (size_t)sg.tok_off;
            const int len = sg.tok_len;
            nc_gdp_conv1d_silu_qkv(p_q + o * dq, g.d_gdp_q_c + o * dq, st.q_conv, w.q_conv1d, dq,
                                   p_k + o * dk, g.d_gdp_k_c + o * dk, st.k_conv, w.k_conv1d, dk,
                                   p_v + o * dv, g.d_gdp_v_c + o * dv, st.v_conv, w.v_conv1d, dv,
                                   len, g.stream);
            const bool use_wy = (len >= wy_min_t && g.d_gdp_wy != nullptr &&
                                 cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                                 cfg.gdp_num_householder == 3);
            if (!use_wy ||
                !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                                   g.d_gdp_q_c + o * dq, g.d_gdp_k_c + o * dk, g.d_gdp_v_c + o * dv,
                                   p_d + o * dd, p_b + o * db, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + o * dg,
                                   len, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                                   cfg.is_gguf, cfg.gdp_hh_outer)) {
                nc_gdp_recurrence(g.d_gdp_q_c + o * dq, g.d_gdp_k_c + o * dk, g.d_gdp_v_c + o * dv,
                                  p_d + o * dd, p_b + o * db,
                                  w.A_log, w.dt_bias, st.ssm, g.d_gdp_o + o * dg,
                                  len, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                  cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                  nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
            }
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream);
        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  max_gpu_cnt = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  max_peer_cnt = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        bool cpu_lock_held = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
        bool cold_pcie_prequeued = false;
        int  cold_pre_buf = 0;
        int  cold_pre_nexp = 0;
        int  cold_pre_cgrps = 0;
        int  cold_pre_ctoks = 0;
        int  cold_pre_maxcnt = 0;
    };

    void queue_cold_pcie_batch(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg, int T,
                               const MoeDispatchPlan& plan, int base,
                               int& out_buf, int& out_nexp, int& out_cgrps, int& out_ctoks, int& out_maxcnt) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const bool mxfp4_tc_shape = (!m.is_kquant && !m.is_exl3 && (L & 31) == 0 && (I & 31) == 0);
        const size_t max_cg = m.is_exl3 ? ((T >= 16) ? 64u : 8u)
                                        : (m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u));
        const int n_total = (int)plan.cold_pcie.size();
        const int buf = g.cold_stage_cur;
        g.cold_stage_cur ^= 1;
        const int n_exp = std::min(g.cold_stage_slots, n_total - base);
        cudaEventSynchronize(g.ev_cold_compute[buf]);

        int c_grps = 0, c_toks = 0, max_c_cnt = 0;
        uint8_t* h_stage_base = g.h_cold_stage[buf];
        uint8_t* d_stage_base = g.d_cold_stage[buf];
        for (int si = 0; si < n_exp; ++si) {
            const int e = plan.cold_pcie[(size_t)(base + si)].first;
            const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
            const size_t off = (size_t)si * m.eb.total();
            if (m.arena_pinned) {
                cudaMemcpyAsync(d_stage_base + off, m.host_w1_p(e), m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
            } else {
                std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
            }
            const uint8_t* dw1_p = d_stage_base + off;
            const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
            const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
            const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
            for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                GpuExpertGroup grp;
                grp.w1_packed  = dw1_p;
                grp.w1_scale   = dw1_s;
                grp.w2_packed  = dw2_p;
                grp.w2_scale   = dw2_s;
                grp.tok_offset = c_toks;
                grp.count      = c;
                if (c > max_c_cnt) max_c_cnt = c;
                g.h_cold_groups[buf][c_grps++] = grp;
                for (int j = 0; j < c; ++j) {
                    g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                    g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                }
                c_toks += c;
            }
        }
        if (!m.arena_pinned) {
            cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                            cudaMemcpyHostToDevice, g.copy_stream);
        }
        cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                        cudaMemcpyHostToDevice, g.copy_stream);
        cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                        cudaMemcpyHostToDevice, g.copy_stream);
        cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                        cudaMemcpyHostToDevice, g.copy_stream);
        cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);
        out_buf = buf; out_nexp = n_exp; out_cgrps = c_grps; out_ctoks = c_toks; out_maxcnt = max_c_cnt;
    }

    void offload_cold_to_pcie(GpuCtx& g, MoeLayerWeights& m, int T, int E, MoeDispatchPlan& plan) {
        if (!m.arena_pinned || !m.is_exl3 || g.cold_stage_slots <= 0 || T >= g.cold_stage_min_t) return;
        const NcTune& tn = NcTune::get();
        const int cfg_off = tn.decode_pcie.load(std::memory_order_relaxed);
        if (cfg_off <= 0 || !plan.cold_pcie.empty()) return;
        // During concurrent dual-GPU pipelining (GPU 0 || GPU 1), both GPUs share one CPU pool while each owns
        // an independent PCIe 3.0 x16 link -> offload half of each GPU's cold experts (min_cold=2, max_off>=10).
        const bool pipe_on = pipe_concurrent_active.load(std::memory_order_relaxed);
        const int max_off  = pipe_on ? std::max(10, cfg_off) : cfg_off;
        const int min_cold = pipe_on ? 2 : std::max(2, tn.decode_pcie_min_cold.load(std::memory_order_relaxed));
        int n_exp = 0;
        {
            const uint8_t* last = nullptr;
            for (const auto& cg : plan.cpu_groups) {
                if (cg.w1_packed != last) { ++n_exp; last = cg.w1_packed; }
            }
        }
        const int n_off = std::min({max_off, n_exp / min_cold, g.cold_stage_slots});
        const uint8_t* base = m.host_arena.get();
        for (int r = 0; r < n_off; ++r) {
            int best = -1, best_cnt = 0;
            for (int i = 0; i < (int)plan.cpu_groups.size(); ++i) {
                const auto& cg = plan.cpu_groups[(size_t)i];
                if (cg.fmt == ExpertFmt::EXL3_K3 && cg.count > best_cnt) { best = i; best_cnt = cg.count; }
            }
            if (best < 0) break;
            const uint8_t* w1 = plan.cpu_groups[(size_t)best].w1_packed;
            const size_t off = (size_t)(w1 - base);
            int e = -1;
            for (int ee = 0; ee < E; ++ee) {
                if (m.expert_to_slot[(size_t)ee] < 0 && m.slices[(size_t)ee].w1_off == off &&
                    m.slices[(size_t)ee].fmt == ExpertFmt::EXL3_K3) { e = ee; break; }
            }
            if (e < 0) break;
            std::vector<std::pair<int32_t, float>> toks;
            for (size_t i = 0; i < plan.cpu_groups.size();) {
                const auto& cg = plan.cpu_groups[i];
                if (cg.w1_packed == w1) {
                    for (int j = 0; j < cg.count; ++j) toks.push_back({(int32_t)cg.token_idx[j], cg.weight[j]});
                    plan.cpu_groups.erase(plan.cpu_groups.begin() + (std::ptrdiff_t)i);
                } else {
                    ++i;
                }
            }
            plan.cold_pcie.push_back({e, std::move(toks)});
        }
    }

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) { commit_moe_promotions(m); service_swap(g, m); }

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        cudaEventSynchronize(g.ev_router);

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.max_gpu_cnt = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.max_peer_cnt = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        const bool swap_track = m.swap_enabled && T <= GpuCtx::SINGLE_D2H_MAX_T;
        int swap_cand = -1;
        uint32_t swap_cand_h = 0;
        if (T <= GpuCtx::SINGLE_D2H_MAX_T && (promote_thresh > 0 || m.swap_enabled) && !m.expert_hits.empty()) {
            const uint64_t period = m.swap_enabled ? 512u : 128u;
            if ((m.heat_rows / period) != ((m.heat_rows + (uint64_t)T) / period)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (swap_track && m.expert_hits[(size_t)e] > swap_cand_h) {
                        swap_cand_h = m.expert_hits[(size_t)e];
                        swap_cand = e;
                    }
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                g.gpu_buckets[(size_t)e].clear();
                if (peer.active()) g.peer_buckets[(size_t)e].clear();
                g.cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    if (swap_track) m.expert_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        g.gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        g.peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        g.cpu_buckets[(size_t)e].push_back({t, wt});
                        if (swap_track && m.expert_hits[(size_t)e] > swap_cand_h) {
                            swap_cand_h = m.expert_hits[(size_t)e];
                            swap_cand = e;
                        }
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!g.cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = m.is_exl3 ? 8 : ((cfg.expert_latent_dim > 1024) ? 4 : 8);
            const size_t max_gpu_g  = (T >= 16 && (m.is_exl3 || (nc_tc_ok(g.sm_version) && mxfp4_tc_shape))) ? 64 : base_gpu_g;
            const size_t max_peer_g = (T >= 16 && peer.active() && (m.is_exl3 || (nc_tc_ok(peer.sm_version) && mxfp4_tc_shape))) ? 64 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0, max_g_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0, max_p_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            const bool use_exl3_coop_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 &&
                m.is_exl3 && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::EXL3_K3);
            std::vector<int> exl3_cold_cands;
            if (use_exl3_coop_cold) exl3_cold_cands.reserve((size_t)E);
            for (int e = 0; e < E; ++e) {
                const auto& gb = g.gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        if (c > max_g_cnt) max_g_cnt = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = g.peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            if (c > max_p_cnt) max_p_cnt = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = g.cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    if (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else if (use_exl3_coop_cold && m.slices[(size_t)e].fmt == ExpertFmt::EXL3_K3 && m.host_w1_p(e) != nullptr) {
                        exl3_cold_cands.push_back(e);
                    } else {
                        const size_t max_cg_cpu = (m.slices[(size_t)e].fmt == ExpertFmt::EXL3_K3)
                            ? (size_t)CpuExpertGroup::kMaxGroupToks : 8u;
                        for (size_t i = 0; i < cb.size(); i += max_cg_cpu) {
                            int c = (int)std::min<size_t>(max_cg_cpu, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            if (!exl3_cold_cands.empty()) {
                auto push_cpu_exl3 = [&](int e, const auto& cb) {
                    const size_t max_cg_cpu = (size_t)CpuExpertGroup::kMaxGroupToks;
                    for (size_t i = 0; i < cb.size(); i += max_cg_cpu) {
                        int c = (int)std::min<size_t>(max_cg_cpu, cb.size() - i);
                        CpuExpertGroup cg;
                        cg.fmt       = ExpertFmt::EXL3_K3;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = c;
                        for (int j = 0; j < c; ++j) {
                            cg.token_idx[j] = cb[i + j].first;
                            cg.weight[j]    = cb[i + j].second;
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                };
                // Sort descending by routed token count so PCIe+GV100 gets high-reuse experts and CPU AVX2 gets light experts
                std::sort(exl3_cold_cands.begin(), exl3_cold_cands.end(), [&](int a, int b) {
                    return g.cpu_buckets[(size_t)a].size() > g.cpu_buckets[(size_t)b].size();
                });
                double t_pcie_ms = 0.0, t_cpu_ms = 0.0;
                for (int e : exl3_cold_cands) {
                    if (g.cpu_buckets[(size_t)e].size() <= 4u) {
                        t_cpu_ms += 0.21 + 0.048 * (double)g.cpu_buckets[(size_t)e].size();
                        push_cpu_exl3(e, g.cpu_buckets[(size_t)e]);
                    }
                }
                for (int e : exl3_cold_cands) {
                    auto& cb = g.cpu_buckets[(size_t)e];
                    if (cb.size() <= 4u) continue;
                    const double c_pcie = 0.68; // 7.91 MiB @ ~12.2 GB/s PCIe 3.0 x16
                    const double c_cpu  = 0.21 + 0.048 * (double)cb.size(); // calibrated Q14_128 45-thread Zen 1
                    if (t_pcie_ms + c_pcie <= t_cpu_ms + c_cpu) {
                        t_pcie_ms += c_pcie;
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        t_cpu_ms += c_cpu;
                        push_cpu_exl3(e, cb);
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.max_gpu_cnt = max_g_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            plan.max_peer_cnt = max_p_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_exl3) {
                    const size_t p_cap = peer.peer_inter_floats;
                    nc_exl3_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        reinterpret_cast<float*>(peer.d_moe_inter), p_cap, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_exl3) {
                    const size_t p_cap = peer.peer_inter_floats;
                    nc_exl3_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, reinterpret_cast<float*>(peer.d_moe_inter), p_cap, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream, (T >= 16), plan.max_peer_cnt);
                } else if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        if (swap_cand >= 0) maybe_start_swap(m, swap_cand, plan.pre_chunk_lru, stats);
        if (T < g.cold_stage_min_t && !plan.cpu_groups.empty()) offload_cold_to_pcie(g, m, T, E, plan);

        plan.cpu_async_started = false;
        plan.cpu_lock_held = false;
        plan.cold_pcie_prequeued = false;
        // Start first cold_pcie H2D batch immediately on g.copy_stream BEFORE acquiring cpu_pool_mu so
        // this GPU's PCIe DMA overlaps both GPU hot experts and any concurrent peer GPU CPU-pool turn!
        if (!plan.cold_pcie.empty()) {
            queue_cold_pcie_batch(g, m, cfg, T, plan, 0,
                                  plan.cold_pre_buf, plan.cold_pre_nexp,
                                  plan.cold_pre_cgrps, plan.cold_pre_ctoks, plan.cold_pre_maxcnt);
            plan.cold_pcie_prequeued = true;
        }
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool_mu.lock();
                plan.cpu_lock_held = true;
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_exl3) {
                float* exl3_scr = reinterpret_cast<float*>(g.d_fp8_deq);
                size_t exl3_cap = g.fp8_deq_elems / 2u;
                if (!plan.use_grouped_gpu) {
                    nc_exl3_experts_gpu_batched(
                        g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                        dp_tk, dp_wt, exl3_scr, exl3_cap, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_exl3_experts_gpu_grouped(
                        g.d_latent_in, dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, exl3_scr, exl3_cap, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, (T >= 16), plan.max_gpu_cnt);
                }
            } else if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging (batch 0 already DMA-ing from sync_and_dispatch_moe!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && !m.is_exl3 && (L & 31) == 0 && (I & 31) == 0);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                int buf = 0, n_exp = 0, c_grps = 0, c_toks = 0, max_c_cnt = 0;
                if (base == 0 && plan.cold_pcie_prequeued) {
                    buf = plan.cold_pre_buf;
                    n_exp = plan.cold_pre_nexp;
                    c_grps = plan.cold_pre_cgrps;
                    c_toks = plan.cold_pre_ctoks;
                    max_c_cnt = plan.cold_pre_maxcnt;
                } else {
                    queue_cold_pcie_batch(g, m, cfg, T, plan, base, buf, n_exp, c_grps, c_toks, max_c_cnt);
                }
                uint8_t* d_stage_base = g.d_cold_stage[buf];

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_exl3) {
                    const bool use_tc = (T >= 16) || (max_c_cnt > 8);
                    // On decode/verify (use_tc==false), decode planar3 natively on GPU (zero unplanar3 kernel & HBM2 traffic!).
                    if (use_tc) {
                        nc_exl3_unplanar3_batch_gpu(
                            d_stage_base, n_exp, m.eb.total(),
                            m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed, g.stream);
                    }
                    float* exl3_scr = reinterpret_cast<float*>(g.d_fp8_deq);
                    size_t exl3_cap = g.fp8_deq_elems / 2u;
                    nc_exl3_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], exl3_scr, exl3_cap, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, use_tc, max_c_cnt, !use_tc);
                } else if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
                if (plan.cpu_lock_held) {
                    cpu_pool_mu.unlock();
                    plan.cpu_lock_held = false;
                }
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                std::lock_guard<std::mutex> cpu_lk(cpu_pool_mu);
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                if (m.is_exl3) {
                    nc_exl3_unplanar3_expert(m.host_w1_p(cand), g.h_promo_ring[ri],
                                             m.eb.w1_packed, m.eb.w1_scale, m.eb.w2_packed, m.eb.w2_scale);
                } else {
                    std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                }
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        // Catch-up (out_h == nullptr: prefill, depth-0 decode, accepted drafts) only has to write this head's
        // K / V / index rows. Its attention read and its whole MoE FFN feed nothing but out_h, so skip them.
        const bool kv_only = (out_h == nullptr);
        MoeDispatchPlan plan;
        if (!kv_only) {
            commit_moe_promotions(m.moe);
            service_swap(gl, m.moe);
        }
        const bool has_sc = !kv_only && (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        const int32_t* mtp_pt = nullptr;
        const int32_t* mtp_pp = nullptr;
        if (active_single_slot_paged && gl.d_page_tables[0] != nullptr) {
            mtp_pt = gl.d_page_tables[0];
            for (int i = 0; i < T; ++i) gl.h_phys_pos[i] = kv_pool.phys_pos(0, m.pos + i);
            cudaMemcpyAsync(gl.d_phys_pos, gl.h_phys_pos, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, gl.stream);
            mtp_pp = gl.d_phys_pos;
        }
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, kv_only ? nullptr : gl.d_mixer_out, m.pos, T, nullptr, mtp_pt, mtp_pp);
        m.pos += T;
        if (kv_only) return;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::set_mtp_depth(int d) {
    d = std::clamp(d, 0, 5);
    opts_.mtp_depth = d;
    if (impl_) {
        impl_->mtp_eff_depth = d;
        impl_->mtp_accept_ema = 0.70;
        impl_->mtp_cooldown = 0;
    }
}

void NcEngine::unload() {
    if (!impl_) return;
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        const int eprof_layers = cfg_.num_moe_layers + (impl_->mtp.loaded ? 1 : 0);
        std::vector<uint64_t> merged((size_t)eprof_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, eprof_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (impl_->mtp.loaded && impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = impl_->mtp.moe.profile_hits[(size_t)e];
                if (h > 0) any_new = true;
                uint64_t& dst = merged[(size_t)cfg_.num_moe_layers * cfg_.num_experts + e];
                dst = (dst * 7u) / 8u + h;
            }
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, eprof_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    if (impl_->swap_running) impl_->save_hotset();
    impl_->hotset_path.clear();
    impl_->hotset_saved.clear();
    impl_->swap_shutdown();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.swap_ev || bw.moe.arena_pinned) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            if (bw.moe.swap_ev) { cudaEventDestroy(bw.moe.swap_ev); bw.moe.swap_ev = nullptr; }
            if (bw.moe.arena_pinned) { cudaHostUnregister(bw.moe.host_arena.get()); bw.moe.arena_pinned = false; }
        }
        bw.moe.swap_enabled = false;
        bw.moe.swap_state = 0;
    }
    if (impl_->mtp.loaded) {
        auto& mm = impl_->mtp.moe;
        if (mm.swap_ev || mm.arena_pinned) {
            cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
            if (mm.swap_ev) { cudaEventDestroy(mm.swap_ev); mm.swap_ev = nullptr; }
            if (mm.arena_pinned) { cudaHostUnregister(mm.host_arena.get()); mm.arena_pinned = false; }
        }
        mm.swap_enabled = false;
        mm.swap_state = 0;
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    if (impl_->h_ssd_stage) { cudaFreeHost(impl_->h_ssd_stage); impl_->h_ssd_stage = nullptr; }
    for (int s = 0; s < NC_MAX_BATCH_SLOTS; ++s) { impl_->slots[s].gdp_states.clear(); impl_->slots[s].tokens.clear(); }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    // Per-GPU buckets are sized inside the GPU init loop below.
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        g.gpu_buckets.resize((size_t)cfg_.num_experts);
        g.peer_buckets.resize((size_t)cfg_.num_experts);
        g.cpu_buckets.resize((size_t)cfg_.num_experts);
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_est = (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        if (!opts_.idx_kv_explicit && opts_.max_ctx >= 131072) {
            opts_.idx_kv_type = NcKvType::Q8_0;
        }
        // Cap d_idx_scores to <= 64 MiB per GPU so 1M context stays compact (16 rows x 1M x 4B = 64 MiB)!
        const size_t max_rows_for_64m = std::max<size_t>(1u, (16u * 1024u * 1024u) / std::max<size_t>(1u, (size_t)opts.max_ctx));
        const size_t idx_tile_rows = std::min<size_t>((size_t)std::min(Tmax, GpuCtx::IDX_TILE), max_rows_for_64m);
        g.idx_tile_rows = (int)idx_tile_rows;
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        const int n_pages_alloc = NcPagedKvPool::pages_for_tokens(opts.max_ctx);
        for (int s = 0; s < NC_MAX_BATCH_SLOTS; ++s) {
            if (!(g.d_page_tables[s] = g.dev_alloc<int32_t>((size_t)std::max(1, n_pages_alloc), err))) return false;
        }
        if (!(g.d_phys_pos = g.dev_alloc<int32_t>((size_t)Tmax, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_phys_pos, (size_t)Tmax * sizeof(int32_t)));
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 64u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts_, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts_, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        gl.d_slot_saved_last_h[0] = gl.d_saved_last_h;
        impl_->max_slots = std::clamp(opts_.max_batch, 1, NC_MAX_BATCH_SLOTS);
        for (int s = 1; s < impl_->max_slots; ++s) {
            if (!(gl.d_slot_saved_last_h[s] = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        }
        if (!(gl.d_batch_final_h = gl.dev_alloc<__nv_bfloat16>((size_t)NC_MAX_BATCH_SLOTS * H, err))) return false;
        if (!(gl.d_logit_row_idx = gl.dev_alloc<int32_t>(NC_MAX_BATCH_SLOTS, err))) return false;

        // Initialize multi-slot GDP states: slot 0 aliases impl_->gdp_states; slots 1..max_slots-1 get dedicated states (~53 MiB/slot)
        impl_->slots[0].gdp_states = impl_->gdp_states;
        for (int s = 1; s < impl_->max_slots; ++s) {
            impl_->slots[s].gdp_states.resize((size_t)cfg_.num_gdp_layers);
            for (int b = 0; b < n_blocks; ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP) continue;
                auto& gs_gpu = impl_->gpus[(size_t)bw.gpu_slot];
                NC_CUDA_CHECK(cudaSetDevice(gs_gpu.dev_id));
                auto& gs = impl_->slots[s].gdp_states[(size_t)bw.spec.gdp_idx];
                if (!(gs.q_conv = gs_gpu.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = gs_gpu.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = gs_gpu.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = gs_gpu.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
            }
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts_, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;

            // Build optional fast INT4_G128 draft-only shadow lm_head (726 MiB) for lossless MTP drafting
            if (NcTune::get().draft_lmhead.load() != 0 &&
                gl.output_w.qtype == NcQuantType::EXL3_MUL1 && gl.output_w.exl3_bits >= 5 &&
                (gl.output_w.K & 127) == 0 && (gl.output_w.N & 127) == 0) {
                size_t fb_dl = 0, tb_dl = 0;
                cudaMemGetInfo(&fb_dl, &tb_dl);
                const size_t q4_elems = (size_t)gl.output_w.N * (size_t)(gl.output_w.K >> 3);
                const size_t sc_elems = (size_t)gl.output_w.N * (size_t)(gl.output_w.K >> 7);
                const size_t need_b   = q4_elems * 4u + sc_elems * 2u;
                // Only allocate when GPU has plenty of expert headroom (>= 12 GiB free after draft head)
                if (fb_dl > need_b + (12ULL << 30)) {
                    std::string dl_err;
                    gl.d_draft_lmhead_q4 = gl.dev_alloc<uint32_t>(q4_elems, dl_err);
                    gl.d_draft_lmhead_sc = gl.d_draft_lmhead_q4 ? gl.dev_alloc<uint16_t>(sc_elems, dl_err) : nullptr;
                    if (gl.d_draft_lmhead_q4 && gl.d_draft_lmhead_sc) {
                        const auto t_dl0 = std::chrono::steady_clock::now();
                        if (nc_exl3_build_draft_lmhead_int4(gl.output_w, gl.d_draft_lmhead_q4, gl.d_draft_lmhead_sc,
                                                            gl.d_fp8_deq, gl.fp8_deq_elems, gl.stream) &&
                            cudaStreamSynchronize(gl.stream) == cudaSuccess) {
                            const double dl_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dl0).count();
                            if (!opts.quiet) {
                                std::fprintf(stderr, "[nc] Built lossless INT4_G128 draft lm_head (%.1f MiB) on GPU %d in %.0f ms\n",
                                             (double)need_b / (1024.0 * 1024.0), gl.dev_id, dl_ms);
                            }
                        } else {
                            gl.d_draft_lmhead_q4 = nullptr;
                            gl.d_draft_lmhead_sc = nullptr;
                        }
                    }
                }
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        bool any_exl3_moe_on_gpu = false;
        for (const auto& bw : impl_->blocks) {
            if (bw.gpu_slot == gi && bw.spec.ffn == FfnKind::MOE && bw.moe.is_exl3) any_exl3_moe_on_gpu = true;
        }
        if (any_exl3_moe_on_gpu) {
            const size_t exl3_moe_f32 = (size_t)Tmax * (size_t)K * (size_t)(L + I) + (size_t)4 * 128 * (size_t)L + 4096u;
            need = std::max(need, exl3_moe_f32 * 2u);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)g.idx_tile_rows * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (!enable_cold_stage && any_exl3_moe_on_gpu && Tmax >= 128 && impl_->max_eb_total > 0 && pcie_cold_mode != 0) {
            const char* coop_env = std::getenv("STRATA_NC_COOP_PREFILL");
            if (!coop_env || coop_env[0] != '0') {
                enable_cold_stage = true;
                cold_min_t = 128;
                if (!opts.quiet) {
                    std::fprintf(stderr, "[nc]   GPU %d: cooperative PCIe+CPU EXL3 cold-expert prefill ON (T >= %d)\n",
                                 g.dev_id, cold_min_t);
                }
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        const size_t p_inter_elems = std::max<size_t>((size_t)Tmax * K * I,
                                                      ((size_t)Tmax * K * (L + I) + 4u * 128u * L + 4096u) * 2u);
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>(p_inter_elems, err))) return false;
        p.peer_inter_floats = p_inter_elems / 2u;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    const int eprof_layers = cfg_.num_moe_layers + (impl_->mtp.loaded ? 1 : 0);
    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, eprof_layers, cfg_.num_experts, impl_->eprof_counts);
    impl_->hotset_path.clear();
    impl_->hotset_saved.clear();
    impl_->hotset_restored = 0;
    impl_->hotset_layers = eprof_layers;
    impl_->hotset_E = cfg_.num_experts;
    {
        const char* hs_env = std::getenv("STRATA_NC_HOTSET");   // 0 = neither restore nor save the adapted hot set
        if (!impl_->eprof_path.empty() && !(hs_env && hs_env[0] == '0')) {
            impl_->hotset_path = impl_->eprof_path + ".hotset";
            Impl::read_hotset_file(impl_->hotset_path, eprof_layers, cfg_.num_experts, impl_->hotset_saved);
        }
    }

    int eff_promote_thresh = opts.promote_thresh;
    bool single_copy_forced = false;
#if defined(__linux__)
    if (eff_promote_thresh > 0) {
        long pages = ::sysconf(_SC_PHYS_PAGES);
        long psize = ::sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && psize > 0) {
            const size_t phys_ram = (size_t)pages * (size_t)psize;
            size_t full_exp_ram = 0;
            for (const auto& bw : impl_->blocks) {
                if (bw.spec.ffn == FfnKind::MOE) full_exp_ram += (size_t)cfg_.num_experts * bw.moe.eb.total();
            }
            if (impl_->mtp.loaded) full_exp_ram += (size_t)cfg_.num_experts * impl_->mtp.moe.eb.total();
            const size_t emb_b = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
            if (full_exp_ram + emb_b + (8ULL << 30) > phys_ram) {
                eff_promote_thresh = 0;
                opts_.promote_thresh = 0;
                single_copy_forced = true;
                if (!opts.quiet) {
                    std::fprintf(stderr,
                        "[nc] Auto-enabling single-copy VRAM+NUMA-RAM split (--promote 0): full expert duplication would need %.1f GiB > %.1f GiB host RAM\n",
                        (double)(full_exp_ram + emb_b) / (1024.0 * 1024.0 * 1024.0),
                        (double)phys_ram / (1024.0 * 1024.0 * 1024.0));
                }
            }
        }
    }
#endif
    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        const bool has_mtp_here = (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi);
        if (has_mtp_here) gpu_moes.push_back({&impl_->mtp.moe, cfg_.num_moe_layers});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        int mtp_slots_target = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
            mtp_slots_target = slots_per_layer;
            // MTP executes up to 3x sequentially per verify step; prioritize extra VRAM slots for it so drafting stays ~90% VRAM-hot.
            if (has_mtp_here && !opts.elastic && slots_per_layer >= 32 && slots_per_layer < cfg_.num_experts && gpu_moes.size() > 1) {
                const char* mtp_ex_env = std::getenv("STRATA_NC_MTP_EXTRA_SLOTS");
                const int mtp_extra = mtp_ex_env ? std::max(0, std::atoi(mtp_ex_env)) : 96;
                if (mtp_extra > 0) {
                    const size_t mtp_eb = impl_->mtp.moe.eb.total();
                    const size_t main_eb = sum_eb - mtp_eb;
                    const int cand_mtp = std::min(cfg_.num_experts, slots_per_layer + mtp_extra);
                    const size_t mtp_bytes = (size_t)cand_mtp * mtp_eb;
                    if (main_eb > 0 && avail_b > mtp_bytes) {
                        const int new_main = std::min(cfg_.num_experts, (int)((avail_b - mtp_bytes) / main_eb));
                        if (new_main >= 16) {
                            slots_per_layer = new_main;
                            mtp_slots_target = cand_mtp;
                        }
                    }
                }
            }
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const bool is_mtp_layer = (mi == cfg_.num_moe_layers);
            const int layer_slots = is_mtp_layer ? mtp_slots_target : slots_per_layer;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < eprof_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            // Treat an all-zero newly-upgraded MTP profile row as nullptr until MTP hits accumulate.
            if (hot_ptr) {
                uint64_t s_hp = 0;
                for (int e = 0; e < cfg_.num_experts; ++e) s_hp += hot_ptr[e];
                if (s_hp == 0) hot_ptr = nullptr;
            }
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            const bool want_swap = !use_gguf_exp && single_copy_forced && mi >= 0 && !opts.elastic &&
                                   NcTune::get().swap.load() != 0;
            // A saved hot set outranks the static profile for placement (the profile still orders the rest and
            // still feeds the exchange score below).
            std::vector<uint64_t> placed_counts;
            const uint64_t* place_ptr = hot_ptr;
            if (want_swap && mi < (int)impl_->hotset_saved.size() && !impl_->hotset_saved[(size_t)mi].empty()) {
                placed_counts.assign((size_t)cfg_.num_experts, 0);
                if (hot_ptr) std::copy(hot_ptr, hot_ptr + cfg_.num_experts, placed_counts.begin());
                for (int e : impl_->hotset_saved[(size_t)mi]) placed_counts[(size_t)e] += (1ULL << 62);
                place_ptr = placed_counts.data();
                impl_->hotset_restored++;
            }
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, layer_slots, eff_promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, layer_slots, eff_promote_thresh, err, peer_arg, peer_sl_arg, place_ptr,
                                                 want_swap);
            if (!ok) return false;
            if (mp->swap_enabled) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->swap_ev, cudaEventDisableTiming));
                double hot_sum = 0.0;
                if (hot_ptr) for (int e = 0; e < cfg_.num_experts; ++e) hot_sum += (double)hot_ptr[e];
                if (hot_sum > 0.0) {
                    // Expected hits per 512-row heat window (x1.5: the decayed counter averages 1.5 windows).
                    const double scale = 1.5 * 512.0 * (double)cfg_.num_experts_per_tok / hot_sum;
                    mp->swap_prior.resize((size_t)cfg_.num_experts);
                    for (int e = 0; e < cfg_.num_experts; ++e) mp->swap_prior[(size_t)e] = (float)(scale * (double)hot_ptr[e]);
                } else {
                    for (int s = 0; s < mp->vram_slots; ++s) {   // no profile: VRAM experts just start warm
                        const int e = mp->slot_to_expert[(size_t)s];
                        if (e >= 0) mp->expert_hits[(size_t)e] = 8;
                    }
                }
            }
            if (eff_promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    {
        // Adaptive hot set worker + page-locked host arenas (direct arena -> GPU cold-expert transfers).
        int n_swap = 0;
        for (auto& bw : impl_->blocks) if (bw.spec.ffn == FfnKind::MOE && bw.moe.swap_enabled) ++n_swap;
        if (impl_->mtp.loaded && impl_->mtp.moe.swap_enabled) ++n_swap;
        if (n_swap > 0) {
            if (!impl_->swap_start(cfg_.expert_latent_dim, cfg_.expert_hidden_dim)) {
                impl_->swap_shutdown();
                for (auto& bw : impl_->blocks) bw.moe.swap_enabled = false;
                n_swap = 0;
            }
        }
        const char* pin_env = std::getenv("STRATA_NC_PIN_ARENA");
        int n_pin = 0;
        size_t pin_bytes = 0;
        const auto t_pin0 = std::chrono::steady_clock::now();
        if (!pin_env || pin_env[0] != '0') {
            for (auto& bw : impl_->blocks) {
                if (bw.spec.ffn != FfnKind::MOE || !bw.moe.is_exl3 || bw.moe.host_arena_bytes == 0) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                if (g.cold_stage_slots <= 0) continue;
                cudaSetDevice(g.dev_id);
                if (cudaHostRegister(bw.moe.host_arena.get(), bw.moe.host_arena_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                    std::fprintf(stderr, "[nc]   host arena page-lock failed (%s) after %d layers; remaining layers use the staging copy\n",
                                 cudaGetErrorString(cudaGetLastError()), n_pin);
                    break;
                }
                bw.moe.arena_pinned = true;
                ++n_pin;
                pin_bytes += bw.moe.host_arena_bytes;
            }
            if (impl_->mtp.loaded && impl_->mtp.moe.host_arena_bytes > 0) {
                auto& g = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
                if (g.cold_stage_slots > 0) {
                    cudaSetDevice(g.dev_id);
                    if (cudaHostRegister(impl_->mtp.moe.host_arena.get(), impl_->mtp.moe.host_arena_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                        impl_->mtp.moe.arena_pinned = true;
                        ++n_pin;
                        pin_bytes += impl_->mtp.moe.host_arena_bytes;
                    } else {
                        cudaGetLastError();
                    }
                }
            }
        }
        if (!opts.quiet) {
            const double pin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pin0).count();
            std::fprintf(stderr, "[nc] adaptive hot set: %d MoE layers (1 spare VRAM + 1 spare RAM slot each), "
                                 "saved set restored for %d; page-locked expert arenas: %d layers, %.1f GiB in %.1f s\n",
                         n_swap, impl_->hotset_restored, n_pin, (double)pin_bytes / (1024.0 * 1024.0 * 1024.0), pin_s);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    impl_->kv_pool.init(NcPagedKvPool::pages_for_tokens(opts_.max_ctx), impl_->max_slots);
    if (!opts_.ssd_cache_dir.empty()) {
        NC_CUDA_CHECK(cudaMallocHost(&impl_->h_ssd_stage, Impl::kSsdStageBytes));
        NcSsdCkptHeader exp{};
        exp.dim = (uint32_t)cfg_.dim;
        exp.num_gdp_layers = (uint32_t)cfg_.num_gdp_layers;
        exp.num_dsa_layers = (uint32_t)cfg_.num_dsa_layers;
        exp.has_mtp = impl_->mtp.loaded ? 1u : 0u;
        exp.head_dim = (uint32_t)cfg_.head_dim;
        exp.dsa_head_dim = (uint32_t)cfg_.dsa_head_dim;
        exp.kv_type = (uint32_t)opts_.kv_type;
        exp.idx_kv_type = (uint32_t)opts_.idx_kv_type;
        exp.gdp_q_bytes = (uint64_t)cfg_.gdp_q_dim() * 3u * 2u;
        exp.gdp_k_bytes = (uint64_t)cfg_.gdp_k_dim() * 3u * 2u;
        exp.gdp_v_bytes = (uint64_t)cfg_.gdp_v_dim() * 3u * 2u;
        exp.gdp_s_bytes = (uint64_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        exp.kv_row_bytes = (uint64_t)nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
        exp.idx_row_bytes = (uint64_t)nc_kv_row_bytes(cfg_.dsa_head_dim, opts_.idx_kv_type);
        const uint64_t max_b = (opts_.ssd_cache_gb > 0.0) ? (uint64_t)(opts_.ssd_cache_gb * 1024.0 * 1024.0 * 1024.0) : 0ull;
        impl_->ssd_index.init(opts_.ssd_cache_dir, max_b, exp);
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s idx=%s | batch=%d | ctx=%d (%d pages) | ssd=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts_.kv_type), nc_kv_type_name(opts_.idx_kv_type),
                     impl_->max_slots, opts_.max_ctx, impl_->kv_pool.total_pages(),
                     impl_->ssd_index.enabled() ? impl_->ssd_index.dir().c_str() : "off", opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    NcTune::get().refresh();
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                    } else {
                        const int32_t* pt = nullptr;
                        const int32_t* pp = nullptr;
                        if (impl_->active_single_slot_paged && g.d_page_tables[0] != nullptr) {
                            pt = g.d_page_tables[0];
                            for (int ci = 0; ci < chunk; ++ci) g.h_phys_pos[ci] = impl_->kv_pool.phys_pos(0, cur_pos_ + ci);
                            cudaMemcpyAsync(g.d_phys_pos, g.h_phys_pos, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                            pp = g.d_phys_pos;
                        }
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8, pt, pp);
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) { impl_->commit_moe_promotions(bw.moe); impl_->service_swap(g, bw.moe); }
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                if (spec.ffn == FfnKind::MOE) {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - cur_pos_ - 1))); // history holds up to 1 + 5 = 6 positions
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 &&
                              nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    const bool cost_aware = opts_.mtp_adaptive && impl_->mtp.loaded && depth >= 1 &&
                            NcTune::get().mtp_cost_aware.load(std::memory_order_relaxed) != 0;
    if (cost_aware) {
        // Acceptance alone says nothing about what a draft costs here (every verified position pulls its own
        // cold experts through the CPU pool), so pick the depth by measured tokens per second instead.
        req_depth = impl_->mtp_ca_pick(depth);
    } else if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    struct MtpCaGuard {
        Impl* im;
        std::vector<int>* out;
        int d;
        std::chrono::steady_clock::time_point t0;
        ~MtpCaGuard() {
            if (d < 0 || out->empty()) return;
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            im->mtp_ca_record(d, ms, (int)out->size());
        }
    } ca_guard{impl_.get(), &out_tokens, -1, std::chrono::steady_clock::now()};
    // The first step after a depth change is not representative: it pays the MTP head's KV catch-up for every
    // token the previous depth skipped (or skips it), so only steps that repeat the previous depth are counted.
    if (cost_aware && req_depth == impl_->mtp_ca_last) ca_guard.d = req_depth;
    impl_->mtp_ca_last = cost_aware ? req_depth : -1;
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
            ca_guard.d = -1;   // lookup drafts are a different regime: not part of the depth statistics
            impl_->mtp_ca_last = -1;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            if (gl.d_draft_lmhead_q4 && NcTune::get().draft_lmhead.load(std::memory_order_relaxed) != 0) {
                nc_exl3_draft_lmhead_m1(gl.d_final_h, gl.d_draft_lmhead_q4, gl.d_draft_lmhead_sc,
                                        gl.d_logits, cfg_.dim, cfg_.vocab_size, gl.d_fp8_deq, gl.stream);
            } else {
                nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Defensively ensure paged KV has enough physical pages for all Vlen verify positions (e.g. suffix lookup > depth).
    if (impl_->active_single_slot_paged) {
        const int need_v = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + Vlen);
        if (!slot_ensure_pages(0, need_v, err)) {
            impl_->record_gdp_hist = false;
            m.loaded = old_mtp_flag;
            return false;
        }
    }

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    nullptr, false, 0, stats_);
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}


// ============================================================================
// 1M Paged KV + 4-Way Continuous Batching + Sequential SSD Checkpoint / Spill
// ============================================================================
int NcEngine::max_batch_slots() const { return impl_ ? impl_->max_slots : 1; }
int NcEngine::kv_free_pages() const { return impl_ ? impl_->kv_pool.free_pages() : 0; }
int NcEngine::kv_total_pages() const { return impl_ ? impl_->kv_pool.total_pages() : 0; }
int NcEngine::slot_pos(int slot_id) const {
    return (impl_ && slot_id >= 0 && slot_id < impl_->max_slots) ? impl_->slots[slot_id].pos : 0;
}
int NcEngine::slot_page_count(int slot_id) const {
    return (impl_ && slot_id >= 0 && slot_id < impl_->max_slots) ? impl_->kv_pool.slot_page_count(slot_id) : 0;
}
bool NcEngine::slot_can_grow(int slot_id, int target_tokens) const {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->max_slots) return false;
    if (target_tokens > opts_.max_ctx) return false;
    return impl_->kv_pool.can_grow(slot_id, target_tokens);
}
bool NcEngine::slot_ensure_pages(int slot_id, int target_tokens, std::string& err) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->max_slots) {
        err = "invalid slot_id";
        return false;
    }
    if (target_tokens > opts_.max_ctx) {
        err = "slot context exceeds max_ctx (" + std::to_string(target_tokens) + " > " + std::to_string(opts_.max_ctx) + ")";
        return false;
    }
    if (!impl_->kv_pool.ensure_tokens(slot_id, target_tokens)) {
        err = "insufficient free KV pages in shared pool";
        return false;
    }
    impl_->sync_slot_page_table_all_gpus(slot_id);
    return true;
}
bool NcEngine::slot_mtp_ready(int slot_id) const {
    if (!impl_ || slot_id != 0 || !impl_->mtp.loaded) return false;
    return impl_->slots[0].mtp_synced && impl_->slots[0].pos > 0;
}

void NcEngine::slot_reset(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->max_slots) return;
    auto& sr = impl_->slots[slot_id];
    sr.pos = 0;
    sr.mtp_pos = 0;
    sr.mtp_synced = impl_->mtp.loaded && (slot_id == 0);
    sr.tokens.clear();
    impl_->kv_pool.release_slot(slot_id);
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        auto& gs = sr.gdp_states[(size_t)bw.spec.gdp_idx];
        cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
        cudaMemsetAsync(gs.ssm,    0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
    }
    if (slot_id == 0) {
        cur_pos_ = 0;
        active_tokens_.clear();
        impl_->mtp.pos = 0;
        impl_->mtp_accept_ema = 0.70;
        impl_->mtp_eff_depth = opts_.mtp_depth;
        impl_->mtp_cooldown = 0;
        if (impl_->suffix_drafter) { impl_->suffix_drafter->reset(); impl_->suffix_synced_len = 0; }
    }
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::forward_batch_ragged(std::vector<NcBatchSegment>& segs, std::string& err) {
    if (segs.empty()) return true;
    const int n_segs = (int)segs.size();
    if (n_segs > impl_->max_slots) {
        err = "forward_batch_ragged: too many segments";
        return false;
    }
    NcTune::get().refresh();

    int total_T = 0;
    Impl::RaggedSegInfo rinfo[NC_MAX_BATCH_SLOTS];
    std::vector<int> flat_tokens;
    std::vector<int32_t> flat_phys;
    std::vector<int32_t> logit_rows;
    std::vector<int> logit_seg_idx;

    for (int i = 0; i < n_segs; ++i) {
        auto& sg = segs[(size_t)i];
        if (sg.slot_id < 0 || sg.slot_id >= impl_->max_slots || sg.n_tokens <= 0 || !sg.token_ids) {
            err = "forward_batch_ragged: invalid segment";
            return false;
        }
        auto& sr = impl_->slots[sg.slot_id];
        if (!slot_ensure_pages(sg.slot_id, sr.pos + sg.n_tokens, err)) return false;
        rinfo[i].slot_id = sg.slot_id;
        rinfo[i].tok_off = total_T;
        rinfo[i].tok_len = sg.n_tokens;
        rinfo[i].pos_start = sr.pos;
        for (int k = 0; k < sg.n_tokens; ++k) {
            flat_tokens.push_back(sg.token_ids[k]);
            flat_phys.push_back(impl_->kv_pool.phys_pos(sg.slot_id, sr.pos + k));
        }
        if (sg.want_logits) {
            logit_rows.push_back(total_T + sg.n_tokens - 1);
            logit_seg_idx.push_back(i);
        }
        total_T += sg.n_tokens;
    }
    if (total_T > opts_.max_chunk) {
        err = "forward_batch_ragged: total_T (" + std::to_string(total_T) + ") > max_chunk (" + std::to_string(opts_.max_chunk) + ")";
        return false;
    }

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();

    // Stage embeddings & physical KV positions
    impl_->stage_token_embeddings(flat_tokens.data(), total_T, H, cfg_.vocab_size, impl_->h_emb_stage);
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        std::memcpy(g.h_phys_pos, flat_phys.data(), (size_t)total_T * sizeof(int32_t));
        NC_CUDA_CHECK(cudaMemcpyAsync(g.d_phys_pos, g.h_phys_pos, (size_t)total_T * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
    }

    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage, (size_t)total_T * H * 2, cudaMemcpyHostToDevice, g0.stream));
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, total_T, H, R, g0.stream);

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

        if (gi > 0) {
            auto& gprev = impl_->gpus[(size_t)(gi - 1)];
            size_t sbytes = (size_t)total_T * R * H * sizeof(float);
            if (impl_->p2p_pair[(size_t)gi]) {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            } else {
                cudaSetDevice(gprev.dev_id);
                cudaStreamSynchronize(gprev.stream);
                NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                cudaSetDevice(g.dev_id);
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            }
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int b = b0; b < b1; ++b) {
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;
            const bool pb = cfg_.is_gguf;

            if (spec.ffn == FfnKind::MOE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                     bw.moe.shortcut_pre_norm, g.d_shortcut,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, total_T);
            }

            nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                 bw.attn_norm, g.d_normed,
                                 total_T, H, R, cfg_.norm_eps, g.stream, pb);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_ragged(g, bw.gdp, spec.gdp_idx, cfg_, g.d_normed, g.d_mixer_out,
                                            total_T, rinfo, n_segs);
            } else {
                impl_->run_dsa_mixer_ragged(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx], cfg_,
                                            g.d_normed, g.d_mixer_out, total_T, rinfo, n_segs, g.d_phys_pos);
            }

            nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                          cfg_.wide_max_forget, total_T, H, R, g.stream, pb);

            if (spec.ffn == FfnKind::DENSE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                     bw.ffn_norm, g.d_ffn_in,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, total_T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)total_T * cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, total_T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, total_T, H, R, g.stream, pb);
            } else if (spec.ffn == FfnKind::MOE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                     bw.ffn_norm, g.d_ffn_in,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, total_T);
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, total_T,
                                             opts_.shortcut_overlap, opts_.promote_thresh,
                                             stats_, moe_plan);
                impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, total_T, stats_, moe_plan);
                nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, total_T, H, R, g.stream, pb);
            }
        }
    }

    auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                         gl.d_final_norm_w, gl.d_final_h,
                         total_T, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf);

    // Keep MTP KV synced for slot 0 ONLY while running solo on slot 0 (zero overhead during multi-slot batches!)
    for (int i = 0; i < n_segs; ++i) {
        auto& sg = segs[(size_t)i];
        auto& sr = impl_->slots[sg.slot_id];
        const int off = rinfo[i].tok_off;
        const int len = rinfo[i].tok_len;
        const bool had_prev = (sr.pos > 0);

        if (sg.slot_id == 0 && impl_->mtp.loaded) {
            if (n_segs == 1 && sr.mtp_synced) {
                impl_->active_single_slot_paged = true;
                impl_->mtp.pos = sr.mtp_pos;
                if (had_prev && impl_->mtp.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, sg.token_ids[0], gl.d_slot_saved_last_h[0],
                                        nullptr, opts_.shortcut_overlap, 0, stats_);
                }
                if (len > 1) {
                    int mtp_batch = std::min(len - 1, opts_.max_ctx - impl_->mtp.pos);
                    if (mtp_batch > 0) {
                        impl_->run_mtp_batch(gl, cfg_, sg.token_ids + 1, gl.d_final_h + (size_t)off * H,
                                             mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                    }
                }
                sr.mtp_pos = impl_->mtp.pos;
                impl_->active_single_slot_paged = false;
            } else {
                sr.mtp_synced = false;
            }
        }

        // Save last hidden state for each slot
        const __nv_bfloat16* seg_last_h = gl.d_final_h + (size_t)(off + len - 1) * H;
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_slot_saved_last_h[sg.slot_id], seg_last_h,
                                      (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream));
        sr.pos += len;
        for (int k = 0; k < len; ++k) sr.tokens.push_back(sg.token_ids[k]);
        if (sg.slot_id == 0) {
            cur_pos_ = sr.pos;
            active_tokens_ = sr.tokens;
        }
    }

    // Batched lm_head ONCE across all W <= 4 slots that requested logits!
    const int W = (int)logit_rows.size();
    if (W > 0) {
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_logit_row_idx, logit_rows.data(),
                                      (size_t)W * sizeof(int32_t), cudaMemcpyHostToDevice, gl.stream));
        nc_gather_rows_bf16(gl.d_final_h, gl.d_logit_row_idx, gl.d_batch_final_h, W, H, gl.stream);
        nc_linear_f32(gl.cublas, gl.d_batch_final_h, gl.output_w, gl.d_logits, W,
                      gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        const int V = cfg_.vocab_size;
        bool need_host_sync = false;
        std::vector<int> gpu_fast_idx;
        for (int wi = 0; wi < W; ++wi) {
            auto& sg = segs[(size_t)logit_seg_idx[(size_t)wi]];
            float* lptr = gl.d_logits + (size_t)wi * V;
            if (sg.temp <= 0.0f) {
                nc_argmax_f32(lptr, V, gl.d_argmax_id + wi, gl.d_argmax_val + wi, gl.stream);
                gpu_fast_idx.push_back(wi);
                need_host_sync = true;
            } else if (sg.top_p >= 1.0f && sg.top_k <= 0) {
                nc_sample_gumbel_f32(lptr, V, sg.temp, sg.min_p, sg.rng_seed,
                                     gl.d_argmax_id + wi, gl.d_argmax_val + wi, gl.stream);
                gpu_fast_idx.push_back(wi);
                need_host_sync = true;
            }
        }
        if (need_host_sync) {
            int32_t fast_ids[NC_MAX_BATCH_SLOTS] = {};
            NC_CUDA_CHECK(cudaMemcpyAsync(fast_ids, gl.d_argmax_id, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            for (int wi : gpu_fast_idx) {
                segs[(size_t)logit_seg_idx[(size_t)wi]].out_next_token = fast_ids[wi];
            }
        }
        // Top-p / top-k filtered sampling on any remaining slots
        for (int wi = 0; wi < W; ++wi) {
            auto& sg = segs[(size_t)logit_seg_idx[(size_t)wi]];
            if (sg.temp <= 0.0f || (sg.top_p >= 1.0f && sg.top_k <= 0)) continue;
            float* lptr = gl.d_logits + (size_t)wi * V;
            constexpr int MAX_CAND = 1024;
            nc_filter_logits_f32(lptr, V, sg.temp, sg.min_p, gl.d_argmax_val,
                                 gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
            int32_t cnt = 0;
            NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            std::vector<std::pair<float, int>> cands;
            if (cnt > 0 && cnt <= MAX_CAND) {
                std::vector<float> vals((size_t)cnt);
                std::vector<int32_t> ids((size_t)cnt);
                NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(),  gl.d_cand_id,  (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                cands.reserve((size_t)cnt);
                for (int c = 0; c < cnt; ++c) cands.push_back({vals[(size_t)c], ids[(size_t)c]});
            } else {
                std::vector<float> logits((size_t)V);
                NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), lptr, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                float max_l = logits[0];
                for (int c = 1; c < V; ++c) if (logits[(size_t)c] > max_l) max_l = logits[(size_t)c];
                const float inv_t = 1.0f / sg.temp;
                const float cut = (sg.min_p > 0.0f && sg.min_p < 1.0f) ? (max_l + std::log(sg.min_p) * sg.temp) : -1e30f;
                for (int c = 0; c < V; ++c) {
                    if (logits[(size_t)c] >= cut) cands.push_back({std::exp((logits[(size_t)c] - max_l) * inv_t), c});
                }
            }
            if (cands.empty()) { sg.out_next_token = 0; continue; }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (sg.top_k > 0 && (int)cands.size() > sg.top_k) cands.resize((size_t)sg.top_k);
            double sum = 0.0;
            for (const auto& c : cands) sum += c.first;
            if (sg.top_p < 1.0f && sum > 0.0) {
                double cum = 0.0; size_t keep = cands.size();
                for (size_t c = 0; c < cands.size(); ++c) {
                    cum += cands[c].first / sum;
                    if (cum >= sg.top_p) { keep = c + 1; break; }
                }
                cands.resize(std::max<size_t>(1, keep));
                sum = 0.0;
                for (const auto& c : cands) sum += c.first;
            }
            std::mt19937_64 l_rng(sg.rng_seed);
            std::uniform_real_distribution<double> uni(0.0, sum);
            double r = uni(l_rng), acc = 0.0;
            sg.out_next_token = cands.back().second;
            for (const auto& c : cands) { acc += c.first; if (acc >= r) { sg.out_next_token = c.second; break; } }
        }
    } else {
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }

    return true;
}

bool NcEngine::can_pipe_batch() const {
    return impl_ && impl_->gpus.size() == 2 &&
           NcTune::get().pipe_batch.load(std::memory_order_relaxed) != 0;
}

bool NcEngine::forward_batch_pipe_step(const std::vector<NcBatchSegment>* stage0_in,
                                       NcPipeState& in_flight,
                                       std::vector<NcBatchSegment>* stage1_out,
                                       std::string& err) {
    if (stage1_out) stage1_out->clear();
    if (!impl_ || impl_->gpus.size() != 2) {
        err = "forward_batch_pipe_step requires exactly 2 GPUs";
        return false;
    }
    NcTune::get().refresh();

    const bool has_s0 = (stage0_in != nullptr && !stage0_in->empty());
    const bool has_s1 = in_flight.valid;
    if (!has_s0 && !has_s1) return true;

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    auto& g0 = impl_->gpus[0];
    auto& g1 = impl_->gpus[1];

    // 1. Validate & stage Stage-0 (GPU 0) micro-batch on main thread BEFORE launching Stage-1 thread.
    //    All slot_ensure_pages calls happen here while both GPU streams are idle -> zero CUDA stream races.
    NcPipeState next_st;
    Impl::RaggedSegInfo rinfo0[NC_MAX_BATCH_SLOTS];
    int n_segs0 = 0;
    if (has_s0) {
        n_segs0 = (int)stage0_in->size();
        if (n_segs0 > impl_->max_slots) {
            err = "forward_batch_pipe_step: too many stage0 segments";
            return false;
        }
        next_st.segs = *stage0_in;
        next_st.seg_tok_off.resize((size_t)n_segs0);
        next_st.seg_pos_start.resize((size_t)n_segs0);
        int total_T0 = 0;
        for (int i = 0; i < n_segs0; ++i) {
            const auto& sg = next_st.segs[(size_t)i];
            if (sg.slot_id < 0 || sg.slot_id >= impl_->max_slots || sg.n_tokens <= 0 || !sg.token_ids) {
                err = "forward_batch_pipe_step: invalid stage0 segment";
                return false;
            }
            if (has_s1 && in_flight.contains_slot(sg.slot_id)) {
                err = "forward_batch_pipe_step: slot collision between stage0 and in_flight stage1";
                return false;
            }
            auto& sr = impl_->slots[sg.slot_id];
            if (!slot_ensure_pages(sg.slot_id, sr.pos + sg.n_tokens, err)) return false;
            rinfo0[i].slot_id = sg.slot_id;
            rinfo0[i].tok_off = total_T0;
            rinfo0[i].tok_len = sg.n_tokens;
            rinfo0[i].pos_start = sr.pos;
            next_st.seg_tok_off[(size_t)i] = total_T0;
            next_st.seg_pos_start[(size_t)i] = sr.pos;
            for (int k = 0; k < sg.n_tokens; ++k) {
                next_st.flat_tokens.push_back(sg.token_ids[k]);
                next_st.flat_phys.push_back(impl_->kv_pool.phys_pos(sg.slot_id, sr.pos + k));
            }
            if (sg.want_logits) {
                next_st.logit_rows.push_back(total_T0 + sg.n_tokens - 1);
                next_st.logit_seg_idx.push_back(i);
            }
            total_T0 += sg.n_tokens;
        }
        if (total_T0 > opts_.max_chunk) {
            err = "forward_batch_pipe_step: stage0 total_T > max_chunk";
            return false;
        }
        next_st.total_T = total_T0;
        // Stage token embeddings + physical KV positions for GPU 0
        impl_->stage_token_embeddings(next_st.flat_tokens.data(), total_T0, H, cfg_.vocab_size, impl_->h_emb_stage);
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        std::memcpy(g0.h_phys_pos, next_st.flat_phys.data(), (size_t)total_T0 * sizeof(int32_t));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_phys_pos, g0.h_phys_pos, (size_t)total_T0 * sizeof(int32_t), cudaMemcpyHostToDevice, g0.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage, (size_t)total_T0 * H * 2, cudaMemcpyHostToDevice, g0.stream));
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, total_T0, H, R, g0.stream);
    }

    auto run_gpu_blocks = [&](int gi, int total_T, const Impl::RaggedSegInfo* rinfo, int n_segs, NcStats& st_local) {
        auto& g = impl_->gpus[(size_t)gi];
        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        const bool pb = cfg_.is_gguf;
        for (int b = b0; b < b1; ++b) {
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            if (spec.ffn == FfnKind::MOE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                     bw.moe.shortcut_pre_norm, g.d_shortcut,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, total_T);
            }

            nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                 bw.attn_norm, g.d_normed,
                                 total_T, H, R, cfg_.norm_eps, g.stream, pb);
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_ragged(g, bw.gdp, spec.gdp_idx, cfg_, g.d_normed, g.d_mixer_out,
                                            total_T, rinfo, n_segs);
            } else {
                impl_->run_dsa_mixer_ragged(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx], cfg_,
                                            g.d_normed, g.d_mixer_out, total_T, rinfo, n_segs, g.d_phys_pos);
            }

            nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                          bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                          cfg_.wide_max_forget, total_T, H, R, g.stream, pb);

            if (spec.ffn == FfnKind::DENSE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                     bw.ffn_norm, g.d_ffn_in,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, total_T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)total_T * cfg_.hidden_dim, cfg_.clamp_scale, g.stream);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, total_T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, total_T, H, R, g.stream, pb);
            } else if (spec.ffn == FfnKind::MOE) {
                nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                     bw.ffn_norm, g.d_ffn_in,
                                     total_T, H, R, cfg_.norm_eps, g.stream, pb);
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, total_T);
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, total_T,
                                             opts_.shortcut_overlap, opts_.promote_thresh,
                                             st_local, moe_plan);
                impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, total_T, st_local, moe_plan);
                nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                              bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                              cfg_.wide_max_forget, total_T, H, R, g.stream, pb);
            }
        }
    };

    auto run_stage1_full = [&](NcPipeState& st1_pipe, NcStats& st_local, std::string& lerr) -> bool {
        cudaError_t ce = cudaSetDevice(g1.dev_id);
        if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }

        const int n_segs1 = (int)st1_pipe.segs.size();
        Impl::RaggedSegInfo rinfo1[NC_MAX_BATCH_SLOTS];
        for (int i = 0; i < n_segs1; ++i) {
            rinfo1[i].slot_id   = st1_pipe.segs[(size_t)i].slot_id;
            rinfo1[i].tok_off   = st1_pipe.seg_tok_off[(size_t)i];
            rinfo1[i].tok_len   = st1_pipe.segs[(size_t)i].n_tokens;
            rinfo1[i].pos_start = st1_pipe.seg_pos_start[(size_t)i];
        }
        const int total_T1 = st1_pipe.total_T;
        run_gpu_blocks(1, total_T1, rinfo1, n_segs1, st_local);

        nc_wide_read_rmsnorm(g1.d_streams, g1.d_readout_logit,
                             g1.d_final_norm_w, g1.d_final_h,
                             total_T1, H, R, cfg_.norm_eps, g1.stream, cfg_.is_gguf);

        for (int i = 0; i < n_segs1; ++i) {
            auto& sg = st1_pipe.segs[(size_t)i];
            auto& sr = impl_->slots[sg.slot_id];
            const int off = rinfo1[i].tok_off;
            const int len = rinfo1[i].tok_len;
            if (sg.slot_id == 0 && impl_->mtp.loaded) sr.mtp_synced = false;
            const __nv_bfloat16* seg_last_h = g1.d_final_h + (size_t)(off + len - 1) * H;
            ce = cudaMemcpyAsync(g1.d_slot_saved_last_h[sg.slot_id], seg_last_h,
                                 (size_t)H * 2, cudaMemcpyDeviceToDevice, g1.stream);
            if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
            sr.pos += len;
            for (int k = 0; k < len; ++k) sr.tokens.push_back(st1_pipe.flat_tokens[(size_t)(off + k)]);
            if (sg.slot_id == 0) {
                cur_pos_ = sr.pos;
                active_tokens_ = sr.tokens;
            }
        }

        const int W = (int)st1_pipe.logit_rows.size();
        if (W > 0) {
            ce = cudaMemcpyAsync(g1.d_logit_row_idx, st1_pipe.logit_rows.data(),
                                 (size_t)W * sizeof(int32_t), cudaMemcpyHostToDevice, g1.stream);
            if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
            nc_gather_rows_bf16(g1.d_final_h, g1.d_logit_row_idx, g1.d_batch_final_h, W, H, g1.stream);
            nc_linear_f32(g1.cublas, g1.d_batch_final_h, g1.output_w, g1.d_logits, W,
                          g1.d_fp8_deq, g1.stream, nullptr, g1.d_act_q8, g1.fp8_deq_elems);

            const int V = cfg_.vocab_size;
            bool need_host_sync = false;
            std::vector<int> gpu_fast_idx;
            for (int wi = 0; wi < W; ++wi) {
                auto& sg = st1_pipe.segs[(size_t)st1_pipe.logit_seg_idx[(size_t)wi]];
                float* lptr = g1.d_logits + (size_t)wi * V;
                if (sg.temp <= 0.0f) {
                    nc_argmax_f32(lptr, V, g1.d_argmax_id + wi, g1.d_argmax_val + wi, g1.stream);
                    gpu_fast_idx.push_back(wi);
                    need_host_sync = true;
                } else if (sg.top_p >= 1.0f && sg.top_k <= 0) {
                    nc_sample_gumbel_f32(lptr, V, sg.temp, sg.min_p, sg.rng_seed,
                                         g1.d_argmax_id + wi, g1.d_argmax_val + wi, g1.stream);
                    gpu_fast_idx.push_back(wi);
                    need_host_sync = true;
                }
            }
            if (need_host_sync) {
                int32_t fast_ids[NC_MAX_BATCH_SLOTS] = {};
                ce = cudaMemcpyAsync(fast_ids, g1.d_argmax_id, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToHost, g1.stream);
                if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
                ce = cudaStreamSynchronize(g1.stream);
                if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
                for (int wi : gpu_fast_idx) {
                    st1_pipe.segs[(size_t)st1_pipe.logit_seg_idx[(size_t)wi]].out_next_token = fast_ids[wi];
                }
            }
            for (int wi = 0; wi < W; ++wi) {
                auto& sg = st1_pipe.segs[(size_t)st1_pipe.logit_seg_idx[(size_t)wi]];
                if (sg.temp <= 0.0f || (sg.top_p >= 1.0f && sg.top_k <= 0)) continue;
                float* lptr = g1.d_logits + (size_t)wi * V;
                constexpr int MAX_CAND = 1024;
                nc_filter_logits_f32(lptr, V, sg.temp, sg.min_p, g1.d_argmax_val,
                                     g1.d_cand_cnt, g1.d_cand_val, g1.d_cand_id, MAX_CAND, g1.stream);
                int32_t cnt = 0;
                ce = cudaMemcpyAsync(&cnt, g1.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, g1.stream);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(g1.stream);
                if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
                std::vector<std::pair<float, int>> cands;
                if (cnt > 0 && cnt <= MAX_CAND) {
                    std::vector<float> vals((size_t)cnt);
                    std::vector<int32_t> ids((size_t)cnt);
                    cudaMemcpyAsync(vals.data(), g1.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, g1.stream);
                    cudaMemcpyAsync(ids.data(),  g1.d_cand_id,  (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, g1.stream);
                    cudaStreamSynchronize(g1.stream);
                    cands.reserve((size_t)cnt);
                    for (int c = 0; c < cnt; ++c) cands.push_back({vals[(size_t)c], ids[(size_t)c]});
                } else {
                    std::vector<float> logits((size_t)V);
                    cudaMemcpyAsync(logits.data(), lptr, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, g1.stream);
                    cudaStreamSynchronize(g1.stream);
                    float max_l = logits[0];
                    for (int c = 1; c < V; ++c) if (logits[(size_t)c] > max_l) max_l = logits[(size_t)c];
                    const float inv_t = 1.0f / sg.temp;
                    const float cut = (sg.min_p > 0.0f && sg.min_p < 1.0f) ? (max_l + std::log(sg.min_p) * sg.temp) : -1e30f;
                    for (int c = 0; c < V; ++c) {
                        if (logits[(size_t)c] >= cut) cands.push_back({std::exp((logits[(size_t)c] - max_l) * inv_t), c});
                    }
                }
                if (cands.empty()) { sg.out_next_token = 0; continue; }
                std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (sg.top_k > 0 && (int)cands.size() > sg.top_k) cands.resize((size_t)sg.top_k);
                double sum = 0.0;
                for (const auto& c : cands) sum += c.first;
                if (sg.top_p < 1.0f && sum > 0.0) {
                    double cum = 0.0; size_t keep = cands.size();
                    for (size_t c = 0; c < cands.size(); ++c) {
                        cum += cands[c].first / sum;
                        if (cum >= sg.top_p) { keep = c + 1; break; }
                    }
                    cands.resize(std::max<size_t>(1, keep));
                    sum = 0.0;
                    for (const auto& c : cands) sum += c.first;
                }
                std::mt19937_64 l_rng(sg.rng_seed);
                std::uniform_real_distribution<double> uni(0.0, sum);
                double r = uni(l_rng), acc = 0.0;
                sg.out_next_token = cands.back().second;
                for (const auto& c : cands) { acc += c.first; if (acc >= r) { sg.out_next_token = c.second; break; } }
            }
        } else {
            ce = cudaStreamSynchronize(g1.stream);
            if (ce != cudaSuccess) { lerr = cudaGetErrorString(ce); return false; }
        }
        return true;
    };

    // 2. Run GPU 0 (stage0_in) and GPU 1 (in_flight) CONCURRENTLY!
    NcStats st0{}, st1{};
    bool ok0 = true, ok1 = true;
    std::string err0, err1;
    std::thread th1;

    if (has_s1 && has_s0) {
        impl_->pipe_concurrent_active.store(true, std::memory_order_relaxed);
        th1 = std::thread([&]() { ok1 = run_stage1_full(in_flight, st1, err1); });
    }
    if (has_s0) {
        cudaError_t ce = cudaSetDevice(g0.dev_id);
        if (ce != cudaSuccess) { ok0 = false; err0 = cudaGetErrorString(ce); }
        else {
            run_gpu_blocks(0, next_st.total_T, rinfo0, n_segs0, st0);
            ce = cudaStreamSynchronize(g0.stream);
            if (ce != cudaSuccess) { ok0 = false; err0 = cudaGetErrorString(ce); }
        }
    } else if (has_s1) {
        ok1 = run_stage1_full(in_flight, st1, err1);
    }
    if (th1.joinable()) th1.join();
    impl_->pipe_concurrent_active.store(false, std::memory_order_relaxed);

    // Merge local stats cleanly on main thread
    auto add_stats = [&](const NcStats& s) {
        stats_.total_expert_lookups += s.total_expert_lookups;
        stats_.vram_expert_hits     += s.vram_expert_hits;
        stats_.peer_expert_hits     += s.peer_expert_hits;
        stats_.cpu_expert_misses    += s.cpu_expert_misses;
        stats_.lru_promotions       += s.lru_promotions;
    };
    add_stats(st0);
    add_stats(st1);

    if (!ok0 || !ok1) {
        in_flight.clear();
        err = !ok0 ? ("pipe stage0: " + err0) : ("pipe stage1: " + err1);
        return false;
    }

    // 3. Emit completed Stage-1 outputs
    if (has_s1) {
        if (stage1_out) *stage1_out = std::move(in_flight.segs);
        in_flight.clear();
    }

    // 4. Handoff completed Stage-0 hidden streams & physical positions GPU 0 -> GPU 1 (~20 us)
    if (has_s0) {
        const size_t sbytes = (size_t)next_st.total_T * R * H * sizeof(float);
        if (impl_->p2p_pair[1]) {
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyPeerAsync(g1.d_streams, g1.dev_id, g0.d_streams, g0.dev_id, sbytes, g1.stream));
        } else {
            NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
            NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, g0.d_streams, sbytes, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaSetDevice(g1.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(g1.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g1.stream));
        }
        std::memcpy(g1.h_phys_pos, next_st.flat_phys.data(), (size_t)next_st.total_T * sizeof(int32_t));
        NC_CUDA_CHECK(cudaMemcpyAsync(g1.d_phys_pos, g1.h_phys_pos, (size_t)next_st.total_T * sizeof(int32_t), cudaMemcpyHostToDevice, g1.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(g1.stream));
        next_st.valid = true;
        in_flight = std::move(next_st);
    }

    return true;
}

bool NcEngine::slot_step_mtp(int slot_id, int last_token, int depth,
                             const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    if (!impl_ || slot_id != 0 || !impl_->slots[0].mtp_synced) {
        err = "slot_step_mtp requires synced slot 0";
        return false;
    }
    auto& sr = impl_->slots[0];
    const int max_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0)
                           ? std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5)
                           : 0;
    const int max_step_drafts = std::max(depth, max_lookup);
    const int need_toks = std::min(opts_.max_ctx, std::max(sr.pos, sr.mtp_pos) + max_step_drafts + 1);
    if (!slot_ensure_pages(0, need_toks, err)) return false;

    cur_pos_ = sr.pos;
    impl_->mtp.pos = sr.mtp_pos;
    active_tokens_ = sr.tokens;
    impl_->active_single_slot_paged = true;
    const bool ok = step_mtp_impl(last_token, depth, sp, rng, out_tokens, err);
    impl_->active_single_slot_paged = false;
    if (ok) {
        sr.pos = cur_pos_;
        sr.mtp_pos = impl_->mtp.pos;
        sr.tokens = active_tokens_;
        impl_->kv_pool.trim_to_tokens(0, std::max(sr.pos, sr.mtp_pos));
    }
    return ok;
}

bool NcEngine::ssd_cache_enabled() const { return impl_ && impl_->ssd_index.enabled(); }
std::string NcEngine::make_ssd_spill_path(int slot_id, uint64_t seq) const {
    return (impl_ && impl_->ssd_index.enabled()) ? impl_->ssd_index.make_spill_path(slot_id, seq) : std::string();
}
size_t NcEngine::ssd_checkpoint_count() const { return impl_ ? impl_->ssd_index.count() : 0; }
uint64_t NcEngine::ssd_checkpoint_bytes() const { return impl_ ? impl_->ssd_index.total_bytes() : 0; }

template <typename Fn>
static bool nc_write_slot_to_file(NcEngine* eng,
                                  const NcConfig& cfg,
                                  const NcEngineOpts& opts,
                                  int slot_id,
                                  const std::string& path,
                                  const std::vector<int>& tokens,
                                  int pos, int mtp_pos, bool mtp_loaded,
                                  const NcPagedKvPool& kv_pool,
                                  uint8_t* h_stage, size_t stage_bytes,
                                  Fn&& write_gpu_state,
                                  uint64_t& out_file_bytes,
                                  std::string& err) {
    (void)eng; (void)kv_pool; (void)h_stage; (void)stage_bytes;
    const std::string tmp_path = path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) { err = "cannot open SSD checkpoint for write: " + tmp_path; return false; }

    NcSsdCkptHeader hdr{};
    hdr.dim = (uint32_t)cfg.dim;
    hdr.num_gdp_layers = (uint32_t)cfg.num_gdp_layers;
    hdr.num_dsa_layers = (uint32_t)cfg.num_dsa_layers;
    hdr.has_mtp = mtp_loaded ? 1u : 0u;
    hdr.head_dim = (uint32_t)cfg.head_dim;
    hdr.dsa_head_dim = (uint32_t)cfg.dsa_head_dim;
    hdr.kv_type = (uint32_t)opts.kv_type;
    hdr.idx_kv_type = (uint32_t)opts.idx_kv_type;
    hdr.pos = (uint32_t)pos;
    hdr.mtp_pos = (uint32_t)mtp_pos;
    hdr.token_hash = nc_hash_tokens_fnv1a(tokens.data(), pos);
    hdr.gdp_q_bytes = (uint64_t)cfg.gdp_q_dim() * 3u * 2u;
    hdr.gdp_k_bytes = (uint64_t)cfg.gdp_k_dim() * 3u * 2u;
    hdr.gdp_v_bytes = (uint64_t)cfg.gdp_v_dim() * 3u * 2u;
    hdr.gdp_s_bytes = (uint64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
    hdr.kv_row_bytes = (uint64_t)nc_kv_row_bytes(cfg.head_dim, opts.kv_type);
    hdr.idx_row_bytes = (uint64_t)nc_kv_row_bytes(cfg.dsa_head_dim, opts.idx_kv_type);

    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (std::fwrite(tokens.data(), sizeof(int), (size_t)pos, f) == (size_t)pos) &&
              write_gpu_state(f, err);
    if (ok) {
        std::fflush(f);
        long sz = std::ftell(f);
        out_file_bytes = (sz > 0) ? (uint64_t)sz : 0ull;
    }
    std::fclose(f);
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        if (err.empty()) err = "SSD checkpoint write failed for slot " + std::to_string(slot_id);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        err = "SSD checkpoint rename failed: " + ec.message();
        return false;
    }
    return true;
}

bool NcEngine::spill_slot_to_ssd(int slot_id, const std::string& spill_path, std::string& err) {
    if (!impl_ || !impl_->h_ssd_stage || spill_path.empty()) {
        err = "SSD cache/spill not enabled";
        return false;
    }
    if (slot_id < 0 || slot_id >= impl_->max_slots) { err = "invalid slot_id"; return false; }
    auto& sr = impl_->slots[slot_id];
    if (sr.pos <= 0 || (int)sr.tokens.size() != sr.pos) { err = "empty slot"; return false; }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b  = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = nc_kv_row_bytes(cfg_.dsa_head_dim, opts_.idx_kv_type);
    const auto& pages = impl_->kv_pool.slot_pages(slot_id);
    uint8_t* stage = impl_->h_ssd_stage;
    const size_t stage_cap = Impl::kSsdStageBytes;

    auto stream_cache_out = [&](int dev_id, cudaStream_t strm, const void* d_base,
                                int n_toks, size_t row_b, FILE* f) -> bool {
        if (n_toks <= 0) return true;
        cudaSetDevice(dev_id);
        const uint8_t* base = static_cast<const uint8_t*>(d_base);
        const size_t page_b = (size_t)NC_KV_PAGE_TOKENS * row_b;
        size_t staged = 0;
        const int n_pages = NcPagedKvPool::pages_for_tokens(n_toks);
        for (int p = 0; p < n_pages; ++p) {
            const int toks_in_p = std::min(NC_KV_PAGE_TOKENS, n_toks - p * NC_KV_PAGE_TOKENS);
            const size_t copy_b = (size_t)toks_in_p * row_b;
            if (staged + copy_b > stage_cap) {
                cudaStreamSynchronize(strm);
                if (std::fwrite(stage, 1, staged, f) != staged) return false;
                staged = 0;
            }
            const size_t phys_off = (size_t)pages[(size_t)p] * page_b;
            if (cudaMemcpyAsync(stage + staged, base + phys_off, copy_b, cudaMemcpyDeviceToHost, strm) != cudaSuccess) return false;
            staged += copy_b;
        }
        if (staged > 0) {
            cudaStreamSynchronize(strm);
            if (std::fwrite(stage, 1, staged, f) != staged) return false;
        }
        return true;
    };

    uint64_t fbytes = 0;
    const int save_mtp_pos = (impl_->mtp.loaded && sr.mtp_synced) ? sr.mtp_pos : 0;
    bool ok = nc_write_slot_to_file(
        this, cfg_, opts_, slot_id, spill_path, sr.tokens, sr.pos, save_mtp_pos, impl_->mtp.loaded,
        impl_->kv_pool, stage, stage_cap,
        [&](FILE* f, std::string& werr) -> bool {
            // 1. saved_last_h
            auto& gl = impl_->gpus.back();
            cudaSetDevice(gl.dev_id);
            const size_t lh_b = (size_t)cfg_.dim * 2u;
            if (cudaMemcpyAsync(stage, gl.d_slot_saved_last_h[slot_id], lh_b, cudaMemcpyDeviceToHost, gl.stream) != cudaSuccess) {
                werr = "D2H saved_last_h failed"; return false;
            }
            cudaStreamSynchronize(gl.stream);
            if (std::fwrite(stage, 1, lh_b, f) != lh_b) { werr = "fwrite saved_last_h failed"; return false; }

            // 2. 40 GDP layer states
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                cudaSetDevice(g.dev_id);
                const auto& gs = sr.gdp_states[(size_t)bw.spec.gdp_idx];
                const size_t tot_g = q_bytes + k_bytes + v_bytes + s_bytes;
                if (tot_g > stage_cap) { werr = "GDP layer exceeds staging buffer"; return false; }
                size_t off = 0;
                cudaMemcpyAsync(stage + off, gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream); off += q_bytes;
                cudaMemcpyAsync(stage + off, gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream); off += k_bytes;
                cudaMemcpyAsync(stage + off, gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream); off += v_bytes;
                cudaMemcpyAsync(stage + off, gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream); off += s_bytes;
                cudaStreamSynchronize(g.stream);
                if (std::fwrite(stage, 1, tot_g, f) != tot_g) { werr = "fwrite GDP failed"; return false; }
            }

            // 3. 12 main DSA paged K/V/idx_K caches
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer == MixerKind::GDP || bw.spec.dsa_idx < 0) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                const auto& dc = impl_->dsa_caches[(size_t)bw.spec.dsa_idx];
                if (!stream_cache_out(g.dev_id, g.stream, dc.k_cache,     sr.pos, kv_row_b,  f) ||
                    !stream_cache_out(g.dev_id, g.stream, dc.v_cache,     sr.pos, kv_row_b,  f) ||
                    !stream_cache_out(g.dev_id, g.stream, dc.idx_k_cache, sr.pos, idx_row_b, f)) {
                    werr = "fwrite DSA KV failed"; return false;
                }
            }

            // 4. Optional MTP DSA cache
            if (impl_->mtp.loaded && save_mtp_pos > 0) {
                auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
                const auto& mc = impl_->mtp.cache;
                if (!stream_cache_out(gm.dev_id, gm.stream, mc.k_cache,     save_mtp_pos, kv_row_b,  f) ||
                    !stream_cache_out(gm.dev_id, gm.stream, mc.v_cache,     save_mtp_pos, kv_row_b,  f) ||
                    !stream_cache_out(gm.dev_id, gm.stream, mc.idx_k_cache, save_mtp_pos, idx_row_b, f)) {
                    werr = "fwrite MTP KV failed"; return false;
                }
            }
            return true;
        }, fbytes, err);
    if (!ok) return false;
    // Release VRAM pages immediately so other active slots can use them!
    slot_reset(slot_id);
    return true;
}

bool NcEngine::save_slot_ssd_checkpoint(int slot_id, std::string& err) {
    if (!impl_ || !impl_->ssd_index.enabled() || !impl_->h_ssd_stage) return false;
    if (slot_id < 0 || slot_id >= impl_->max_slots) return false;
    auto& sr = impl_->slots[slot_id];
    if (sr.pos < 32 || (int)sr.tokens.size() != sr.pos) return false;

    const uint64_t th = nc_hash_tokens_fnv1a(sr.tokens.data(), sr.pos);
    const std::string path = impl_->ssd_index.make_ckpt_path(th, sr.pos);
    std::vector<int> saved_toks = sr.tokens;
    const int saved_pos = sr.pos;

    // Reuse spill_slot_to_ssd's writer logic WITHOUT resetting the slot!
    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b  = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t idx_row_b = nc_kv_row_bytes(cfg_.dsa_head_dim, opts_.idx_kv_type);
    const auto& pages = impl_->kv_pool.slot_pages(slot_id);
    uint8_t* stage = impl_->h_ssd_stage;
    const size_t stage_cap = Impl::kSsdStageBytes;

    auto stream_cache_out = [&](int dev_id, cudaStream_t strm, const void* d_base,
                                int n_toks, size_t row_b, FILE* f) -> bool {
        if (n_toks <= 0) return true;
        cudaSetDevice(dev_id);
        const uint8_t* base = static_cast<const uint8_t*>(d_base);
        const size_t page_b = (size_t)NC_KV_PAGE_TOKENS * row_b;
        size_t staged = 0;
        const int n_pages = NcPagedKvPool::pages_for_tokens(n_toks);
        for (int p = 0; p < n_pages; ++p) {
            const int toks_in_p = std::min(NC_KV_PAGE_TOKENS, n_toks - p * NC_KV_PAGE_TOKENS);
            const size_t copy_b = (size_t)toks_in_p * row_b;
            if (staged + copy_b > stage_cap) {
                cudaStreamSynchronize(strm);
                if (std::fwrite(stage, 1, staged, f) != staged) return false;
                staged = 0;
            }
            const size_t phys_off = (size_t)pages[(size_t)p] * page_b;
            if (cudaMemcpyAsync(stage + staged, base + phys_off, copy_b, cudaMemcpyDeviceToHost, strm) != cudaSuccess) return false;
            staged += copy_b;
        }
        if (staged > 0) {
            cudaStreamSynchronize(strm);
            if (std::fwrite(stage, 1, staged, f) != staged) return false;
        }
        return true;
    };

    uint64_t fbytes = 0;
    const int save_mtp_pos = (impl_->mtp.loaded && sr.mtp_synced) ? sr.mtp_pos : 0;
    bool ok = nc_write_slot_to_file(
        this, cfg_, opts_, slot_id, path, sr.tokens, sr.pos, save_mtp_pos, impl_->mtp.loaded,
        impl_->kv_pool, stage, stage_cap,
        [&](FILE* f, std::string& werr) -> bool {
            auto& gl = impl_->gpus.back();
            cudaSetDevice(gl.dev_id);
            const size_t lh_b = (size_t)cfg_.dim * 2u;
            cudaMemcpyAsync(stage, gl.d_slot_saved_last_h[slot_id], lh_b, cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            if (std::fwrite(stage, 1, lh_b, f) != lh_b) { werr = "fwrite saved_last_h failed"; return false; }

            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::GDP) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                cudaSetDevice(g.dev_id);
                const auto& gs = sr.gdp_states[(size_t)bw.spec.gdp_idx];
                const size_t tot_g = q_bytes + k_bytes + v_bytes + s_bytes;
                size_t off = 0;
                cudaMemcpyAsync(stage + off, gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream); off += q_bytes;
                cudaMemcpyAsync(stage + off, gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream); off += k_bytes;
                cudaMemcpyAsync(stage + off, gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream); off += v_bytes;
                cudaMemcpyAsync(stage + off, gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream); off += s_bytes;
                cudaStreamSynchronize(g.stream);
                if (std::fwrite(stage, 1, tot_g, f) != tot_g) { werr = "fwrite GDP failed"; return false; }
            }
            for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                const auto& bw = impl_->blocks[(size_t)b];
                if (bw.spec.mixer == MixerKind::GDP || bw.spec.dsa_idx < 0) continue;
                auto& g = impl_->gpus[(size_t)bw.gpu_slot];
                const auto& dc = impl_->dsa_caches[(size_t)bw.spec.dsa_idx];
                if (!stream_cache_out(g.dev_id, g.stream, dc.k_cache,     sr.pos, kv_row_b,  f) ||
                    !stream_cache_out(g.dev_id, g.stream, dc.v_cache,     sr.pos, kv_row_b,  f) ||
                    !stream_cache_out(g.dev_id, g.stream, dc.idx_k_cache, sr.pos, idx_row_b, f)) {
                    werr = "fwrite DSA KV failed"; return false;
                }
            }
            if (impl_->mtp.loaded && save_mtp_pos > 0) {
                auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
                const auto& mc = impl_->mtp.cache;
                if (!stream_cache_out(gm.dev_id, gm.stream, mc.k_cache,     save_mtp_pos, kv_row_b,  f) ||
                    !stream_cache_out(gm.dev_id, gm.stream, mc.v_cache,     save_mtp_pos, kv_row_b,  f) ||
                    !stream_cache_out(gm.dev_id, gm.stream, mc.idx_k_cache, save_mtp_pos, idx_row_b, f)) {
                    werr = "fwrite MTP KV failed"; return false;
                }
            }
            return true;
        }, fbytes, err);
    if (!ok) return false;
    impl_->ssd_index.register_entry(path, saved_pos, th, fbytes, std::move(saved_toks));
    return true;
}

bool NcEngine::restore_slot_file_impl(int slot_id,
                                      const std::string& path,
                                      bool remove_after,
                                      std::string& err) {
    NcEngine* eng = this;
    Impl* impl = impl_.get();
    const NcConfig& cfg = cfg_;
    const NcEngineOpts& opts = opts_;
    if (!impl || !impl->h_ssd_stage) { err = "SSD staging buffer unavailable"; return false; }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open SSD file: " + path; return false; }

    NcSsdCkptHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) {
        std::fclose(f); err = "short SSD header read"; return false;
    }
    NcSsdCkptHeader exp{};
    exp.dim = (uint32_t)cfg.dim;
    exp.num_gdp_layers = (uint32_t)cfg.num_gdp_layers;
    exp.num_dsa_layers = (uint32_t)cfg.num_dsa_layers;
    exp.has_mtp = impl->mtp.loaded ? 1u : 0u;
    exp.head_dim = (uint32_t)cfg.head_dim;
    exp.dsa_head_dim = (uint32_t)cfg.dsa_head_dim;
    exp.kv_type = (uint32_t)opts.kv_type;
    exp.idx_kv_type = (uint32_t)opts.idx_kv_type;
    exp.gdp_q_bytes = (uint64_t)cfg.gdp_q_dim() * 3u * 2u;
    exp.gdp_k_bytes = (uint64_t)cfg.gdp_k_dim() * 3u * 2u;
    exp.gdp_v_bytes = (uint64_t)cfg.gdp_v_dim() * 3u * 2u;
    exp.gdp_s_bytes = (uint64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
    exp.kv_row_bytes = (uint64_t)nc_kv_row_bytes(cfg.head_dim, opts.kv_type);
    exp.idx_row_bytes = (uint64_t)nc_kv_row_bytes(cfg.dsa_head_dim, opts.idx_kv_type);
    if (!NcSsdCheckpointIndex::shape_matches(hdr, exp) || hdr.pos == 0 || (int)hdr.pos > opts.max_ctx) {
        std::fclose(f); err = "SSD checkpoint shape mismatch"; return false;
    }

    std::vector<int> toks((size_t)hdr.pos);
    if (std::fread(toks.data(), sizeof(int), (size_t)hdr.pos, f) != (size_t)hdr.pos) {
        std::fclose(f); err = "short SSD tokens read"; return false;
    }

    eng->slot_reset(slot_id);
    if (!eng->slot_ensure_pages(slot_id, (int)hdr.pos, err)) {
        std::fclose(f); return false;
    }

    auto& sr = impl->slots[slot_id];
    const auto& pages = impl->kv_pool.slot_pages(slot_id);
    uint8_t* stage = impl->h_ssd_stage;
    const size_t stage_cap = 4u * 1024u * 1024u;

    auto stream_cache_in = [&](int dev_id, cudaStream_t strm, void* d_base,
                               int n_toks, size_t row_b) -> bool {
        if (n_toks <= 0) return true;
        cudaSetDevice(dev_id);
        uint8_t* base = static_cast<uint8_t*>(d_base);
        const size_t page_b = (size_t)NC_KV_PAGE_TOKENS * row_b;
        const int n_pages = NcPagedKvPool::pages_for_tokens(n_toks);
        int p = 0;
        while (p < n_pages) {
            size_t batch_b = 0;
            int p_end = p;
            while (p_end < n_pages) {
                const int toks_in_p = std::min(NC_KV_PAGE_TOKENS, n_toks - p_end * NC_KV_PAGE_TOKENS);
                const size_t cb = (size_t)toks_in_p * row_b;
                if (batch_b + cb > stage_cap && p_end > p) break;
                batch_b += cb;
                p_end++;
            }
            if (std::fread(stage, 1, batch_b, f) != batch_b) return false;
            size_t off = 0;
            for (int pi = p; pi < p_end; ++pi) {
                const int toks_in_p = std::min(NC_KV_PAGE_TOKENS, n_toks - pi * NC_KV_PAGE_TOKENS);
                const size_t cb = (size_t)toks_in_p * row_b;
                const size_t phys_off = (size_t)pages[(size_t)pi] * page_b;
                if (cudaMemcpyAsync(base + phys_off, stage + off, cb, cudaMemcpyHostToDevice, strm) != cudaSuccess) return false;
                off += cb;
            }
            cudaStreamSynchronize(strm);
            p = p_end;
        }
        return true;
    };

    // 1. saved_last_h
    auto& gl = impl->gpus.back();
    cudaSetDevice(gl.dev_id);
    const size_t lh_b = (size_t)cfg.dim * 2u;
    if (std::fread(stage, 1, lh_b, f) != lh_b) { std::fclose(f); eng->slot_reset(slot_id); err = "short saved_last_h"; return false; }
    cudaMemcpyAsync(gl.d_slot_saved_last_h[slot_id], stage, lh_b, cudaMemcpyHostToDevice, gl.stream);
    cudaStreamSynchronize(gl.stream);

    // 2. GDP states
    const size_t q_bytes = (size_t)hdr.gdp_q_bytes, k_bytes = (size_t)hdr.gdp_k_bytes;
    const size_t v_bytes = (size_t)hdr.gdp_v_bytes, s_bytes = (size_t)hdr.gdp_s_bytes;
    const size_t tot_g = q_bytes + k_bytes + v_bytes + s_bytes;
    for (int b = 0; b < (int)impl->blocks.size(); ++b) {
        const auto& bw = impl->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (std::fread(stage, 1, tot_g, f) != tot_g) { std::fclose(f); eng->slot_reset(slot_id); err = "short GDP read"; return false; }
        auto& gs = sr.gdp_states[(size_t)bw.spec.gdp_idx];
        size_t off = 0;
        cudaMemcpyAsync(gs.q_conv, stage + off, q_bytes, cudaMemcpyHostToDevice, g.stream); off += q_bytes;
        cudaMemcpyAsync(gs.k_conv, stage + off, k_bytes, cudaMemcpyHostToDevice, g.stream); off += k_bytes;
        cudaMemcpyAsync(gs.v_conv, stage + off, v_bytes, cudaMemcpyHostToDevice, g.stream); off += v_bytes;
        cudaMemcpyAsync(gs.ssm,    stage + off, s_bytes, cudaMemcpyHostToDevice, g.stream); off += s_bytes;
        cudaStreamSynchronize(g.stream);
    }

    // 3. DSA caches
    for (int b = 0; b < (int)impl->blocks.size(); ++b) {
        const auto& bw = impl->blocks[(size_t)b];
        if (bw.spec.mixer == MixerKind::GDP || bw.spec.dsa_idx < 0) continue;
        auto& g = impl->gpus[(size_t)bw.gpu_slot];
        auto& dc = impl->dsa_caches[(size_t)bw.spec.dsa_idx];
        if (!stream_cache_in(g.dev_id, g.stream, dc.k_cache,     (int)hdr.pos, (size_t)hdr.kv_row_bytes) ||
            !stream_cache_in(g.dev_id, g.stream, dc.v_cache,     (int)hdr.pos, (size_t)hdr.kv_row_bytes) ||
            !stream_cache_in(g.dev_id, g.stream, dc.idx_k_cache, (int)hdr.pos, (size_t)hdr.idx_row_bytes)) {
            std::fclose(f); eng->slot_reset(slot_id); err = "short DSA KV read"; return false;
        }
    }

    // 4. Optional MTP DSA cache
    bool restored_mtp = false;
    if (impl->mtp.loaded && hdr.mtp_pos > 0) {
        auto& gm = impl->gpus[(size_t)impl->mtp.gpu_slot];
        auto& mc = impl->mtp.cache;
        if (slot_id == 0) {
            if (!stream_cache_in(gm.dev_id, gm.stream, mc.k_cache,     (int)hdr.mtp_pos, (size_t)hdr.kv_row_bytes) ||
                !stream_cache_in(gm.dev_id, gm.stream, mc.v_cache,     (int)hdr.mtp_pos, (size_t)hdr.kv_row_bytes) ||
                !stream_cache_in(gm.dev_id, gm.stream, mc.idx_k_cache, (int)hdr.mtp_pos, (size_t)hdr.idx_row_bytes)) {
                std::fclose(f); eng->slot_reset(slot_id); err = "short MTP KV read"; return false;
            }
            restored_mtp = true;
        }
    }
    std::fclose(f);
    if (remove_after) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    sr.pos = (int)hdr.pos;
    sr.mtp_pos = restored_mtp ? (int)hdr.mtp_pos : 0;
    sr.mtp_synced = restored_mtp && (slot_id == 0);
    sr.tokens = std::move(toks);
    return true;
}

bool NcEngine::restore_slot_from_ssd(int slot_id, const std::string& spill_path, std::string& err) {
    bool ok = restore_slot_file_impl(slot_id, spill_path, true, err);
    if (ok && slot_id == 0) {
        cur_pos_ = impl_->slots[0].pos;
        active_tokens_ = impl_->slots[0].tokens;
        impl_->mtp.pos = impl_->slots[0].mtp_pos;
    }
    return ok;
}

int NcEngine::restore_slot_prefix_from_ssd(int slot_id, const int* token_ids, int prompt_len,
                                           int min_match, std::string& err) {
    if (!impl_ || !impl_->ssd_index.enabled()) return 0;
    const int idx = impl_->ssd_index.find_longest_prefix(token_ids, prompt_len, min_match);
    if (idx < 0) return 0;
    const auto& ent = impl_->ssd_index.entry(idx);
    if (!slot_can_grow(slot_id, ent.pos)) return 0; // caller may spill/evict first or prefill fresh
    if (!restore_slot_file_impl(slot_id, ent.path, false, err)) {
        err.clear();
        return 0; // non-fatal: fall back cleanly to fresh prefill
    }
    if (slot_id == 0) {
        cur_pos_ = impl_->slots[0].pos;
        active_tokens_ = impl_->slots[0].tokens;
        impl_->mtp.pos = impl_->slots[0].mtp_pos;
    }
    return ent.pos;
}

}  // namespace strata::nemochonk
