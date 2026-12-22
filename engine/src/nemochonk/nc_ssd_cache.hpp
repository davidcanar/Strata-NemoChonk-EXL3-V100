// engine/src/nemochonk/nc_ssd_cache.hpp - Unified Paged KV Block Pool + Sequential SSD Checkpoint & Preemption Spill Store.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace strata::nemochonk {

static constexpr int NC_MAX_BATCH_SLOTS = 4;
static constexpr uint32_t NC_SSD_CKPT_MAGIC = 0x544B434Eu; // "NCKT"
static constexpr uint32_t NC_SSD_CKPT_VER   = 1u;

// Unified fixed-size 256-token Paged KV allocator shared across up to NC_MAX_BATCH_SLOTS concurrent requests.
// A physical page ID p in [0, total_pages_) indexes the SAME 256-token slice in every DSA layer (+ MTP DSA layer).
class NcPagedKvPool {
public:
    static constexpr int kPageTokens = 256;
    static constexpr int kPageShift  = 8;
    static constexpr int kPageMask   = 255;

    void init(int total_pages, int max_slots) {
        total_pages_ = std::max(1, total_pages);
        max_slots_   = std::clamp(max_slots, 1, NC_MAX_BATCH_SLOTS);
        free_pages_.resize((size_t)total_pages_);
        // Stack order: pop_back() yields 0, 1, 2, ... linearly when Slot 0 runs solo.
        for (int i = 0; i < total_pages_; ++i) {
            free_pages_[(size_t)i] = total_pages_ - 1 - i;
        }
        for (int s = 0; s < NC_MAX_BATCH_SLOTS; ++s) {
            slot_pages_[s].clear();
            dirty_[s] = true;
        }
    }

    int total_pages() const { return total_pages_; }
    int free_pages()  const { return (int)free_pages_.size(); }
    int used_pages()  const { return total_pages_ - (int)free_pages_.size(); }
    int max_slots()   const { return max_slots_; }

    static int pages_for_tokens(int n_tokens) {
        if (n_tokens <= 0) return 0;
        return (n_tokens + kPageTokens - 1) >> kPageShift;
    }

    int slot_page_count(int slot) const {
        if (slot < 0 || slot >= max_slots_) return 0;
        return (int)slot_pages_[slot].size();
    }

    const std::vector<int32_t>& slot_pages(int slot) const {
        return slot_pages_[slot];
    }

    int pages_needed_for(int slot, int target_tokens) const {
        const int want = pages_for_tokens(target_tokens);
        const int have = slot_page_count(slot);
        return (want > have) ? (want - have) : 0;
    }

    bool can_grow(int slot, int target_tokens) const {
        return pages_needed_for(slot, target_tokens) <= free_pages();
    }

    // Ensure slot owns enough physical pages for `target_tokens`. Returns false if insufficient free pages.
    bool ensure_tokens(int slot, int target_tokens) {
        if (slot < 0 || slot >= max_slots_) return false;
        const int need = pages_needed_for(slot, target_tokens);
        if (need <= 0) return true;
        if (need > (int)free_pages_.size()) return false;
        auto& sp = slot_pages_[slot];
        sp.reserve(sp.size() + (size_t)need);
        for (int i = 0; i < need; ++i) {
            sp.push_back(free_pages_.back());
            free_pages_.pop_back();
        }
        dirty_[slot] = true;
        return true;
    }

    // Shrink trailing pages beyond `target_tokens` (used after MTP rollback).
    void trim_to_tokens(int slot, int target_tokens) {
        if (slot < 0 || slot >= max_slots_) return;
        const int keep = pages_for_tokens(target_tokens);
        auto& sp = slot_pages_[slot];
        while ((int)sp.size() > keep) {
            free_pages_.push_back(sp.back());
            sp.pop_back();
            dirty_[slot] = true;
        }
    }

    // Release all physical pages owned by `slot` back to the shared pool.
    void release_slot(int slot) {
        if (slot < 0 || slot >= max_slots_) return;
        auto& sp = slot_pages_[slot];
        while (!sp.empty()) {
            free_pages_.push_back(sp.back());
            sp.pop_back();
        }
        dirty_[slot] = true;
    }

    int32_t phys_pos(int slot, int logical_pos) const {
        const int p = logical_pos >> kPageShift;
        if (slot < 0 || slot >= max_slots_ || p < 0 || p >= (int)slot_pages_[slot].size()) {
            std::fprintf(stderr, "[nc-kv] FATAL: phys_pos out of bounds (slot=%d, logical_pos=%d, page=%d, allocated=%zu)\n",
                         slot, logical_pos, p, (slot >= 0 && slot < max_slots_) ? slot_pages_[slot].size() : 0u);
            std::fflush(stderr);
            return 0;
        }
        return (slot_pages_[slot][(size_t)p] << kPageShift) | (logical_pos & kPageMask);
    }

    bool is_dirty(int slot) const { return (slot >= 0 && slot < max_slots_) ? dirty_[slot] : false; }
    void clear_dirty(int slot) { if (slot >= 0 && slot < max_slots_) dirty_[slot] = false; }

private:
    int total_pages_ = 0;
    int max_slots_   = 1;
    std::vector<int32_t> free_pages_;
    std::vector<int32_t> slot_pages_[NC_MAX_BATCH_SLOTS];
    bool dirty_[NC_MAX_BATCH_SLOTS] = {};
};

struct NcSsdCkptHeader {
    uint32_t magic = NC_SSD_CKPT_MAGIC;
    uint32_t version = NC_SSD_CKPT_VER;
    uint32_t dim = 0;
    uint32_t num_gdp_layers = 0;
    uint32_t num_dsa_layers = 0;
    uint32_t has_mtp = 0;
    uint32_t head_dim = 0;
    uint32_t dsa_head_dim = 0;
    uint32_t kv_type = 0;
    uint32_t idx_kv_type = 0;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    uint64_t token_hash = 0;
    uint64_t gdp_q_bytes = 0;
    uint64_t gdp_k_bytes = 0;
    uint64_t gdp_v_bytes = 0;
    uint64_t gdp_s_bytes = 0;
    uint64_t kv_row_bytes = 0;
    uint64_t idx_row_bytes = 0;
};

inline uint64_t nc_hash_tokens_fnv1a(const int* toks, int n) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < n; ++i) {
        uint32_t v = static_cast<uint32_t>(toks[i]);
        h ^= (v & 0xFFu); h *= 1099511628211ull;
        h ^= ((v >> 8) & 0xFFu); h *= 1099511628211ull;
        h ^= ((v >> 16) & 0xFFu); h *= 1099511628211ull;
        h ^= ((v >> 24) & 0xFFu); h *= 1099511628211ull;
    }
    return h;
}

// LRU-bounded directory index for reusable multi-turn prefix checkpoints on SSD.
class NcSsdCheckpointIndex {
public:
    struct Entry {
        std::string path;
        int pos = 0;
        uint64_t token_hash = 0;
        uint64_t file_bytes = 0;
        uint64_t lru_seq = 0;
        // Exact prefix token IDs (stored compactly; 1M tokens = 4 MiB, typical turn = 4-32 KiB)
        std::vector<int> tokens;
    };

    void init(const std::string& dir, uint64_t max_bytes, const NcSsdCkptHeader& expected_shape) {
        dir_ = dir;
        max_bytes_ = max_bytes;
        expected_ = expected_shape;
        entries_.clear();
        total_bytes_ = 0;
        lru_clock_ = 0;
        if (dir_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) {
            std::fprintf(stderr, "[nc-ssd] WARNING: cannot create checkpoint dir '%s': %s\n",
                         dir_.c_str(), ec.message().c_str());
            dir_.clear();
            return;
        }
        scan_existing();
    }

    bool enabled() const { return !dir_.empty(); }
    const std::string& dir() const { return dir_; }
    size_t count() const { return entries_.size(); }
    uint64_t total_bytes() const { return total_bytes_; }

    static bool shape_matches(const NcSsdCkptHeader& a, const NcSsdCkptHeader& b) {
        return a.magic == NC_SSD_CKPT_MAGIC && a.version == NC_SSD_CKPT_VER &&
               a.dim == b.dim && a.num_gdp_layers == b.num_gdp_layers &&
               a.num_dsa_layers == b.num_dsa_layers && a.has_mtp == b.has_mtp &&
               a.head_dim == b.head_dim && a.dsa_head_dim == b.dsa_head_dim &&
               a.kv_type == b.kv_type && a.idx_kv_type == b.idx_kv_type &&
               a.gdp_q_bytes == b.gdp_q_bytes && a.gdp_k_bytes == b.gdp_k_bytes &&
               a.gdp_v_bytes == b.gdp_v_bytes && a.gdp_s_bytes == b.gdp_s_bytes &&
               a.kv_row_bytes == b.kv_row_bytes && a.idx_row_bytes == b.idx_row_bytes;
    }

    std::string make_ckpt_path(uint64_t token_hash, int pos) const {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "ckpt_%016llx_%d.ncckpt",
                      (unsigned long long)token_hash, pos);
        return (std::filesystem::path(dir_) / buf).string();
    }

    std::string make_spill_path(int slot_id, uint64_t seq) const {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "spill_s%d_%llu.ncspill",
                      slot_id, (unsigned long long)seq);
        return (std::filesystem::path(dir_) / buf).string();
    }

    // Find the checkpoint whose full token sequence is an exact prefix of `prompt[0..max_match-1]`
    // with the largest `pos >= min_match`. Returns entry index or -1.
    int find_longest_prefix(const int* prompt, int prompt_len, int min_match) {
        if (!enabled() || !prompt || prompt_len <= 1) return -1;
        const int max_match = prompt_len - 1;
        int best_idx = -1;
        int best_pos = min_match - 1;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            const auto& e = entries_[(size_t)i];
            if (e.pos <= best_pos || e.pos > max_match) continue;
            if ((int)e.tokens.size() != e.pos) continue;
            if (std::memcmp(e.tokens.data(), prompt, (size_t)e.pos * sizeof(int)) == 0) {
                best_pos = e.pos;
                best_idx = i;
            }
        }
        if (best_idx >= 0) {
            entries_[(size_t)best_idx].lru_seq = ++lru_clock_;
        }
        return best_idx;
    }

    const Entry& entry(int idx) const { return entries_[(size_t)idx]; }

    void register_entry(const std::string& path, int pos, uint64_t token_hash,
                        uint64_t file_bytes, std::vector<int> tokens) {
        // Deduplicate same path or identical (pos, token_hash)
        for (auto& e : entries_) {
            if (e.path == path || (e.pos == pos && e.token_hash == token_hash)) {
                total_bytes_ = (total_bytes_ >= e.file_bytes) ? (total_bytes_ - e.file_bytes) : 0;
                e.path = path;
                e.file_bytes = file_bytes;
                e.lru_seq = ++lru_clock_;
                e.tokens = std::move(tokens);
                total_bytes_ += file_bytes;
                evict_if_needed();
                return;
            }
        }
        Entry ne;
        ne.path = path;
        ne.pos = pos;
        ne.token_hash = token_hash;
        ne.file_bytes = file_bytes;
        ne.lru_seq = ++lru_clock_;
        ne.tokens = std::move(tokens);
        total_bytes_ += file_bytes;
        entries_.push_back(std::move(ne));
        evict_if_needed();
    }

private:
    void evict_if_needed() {
        while (max_bytes_ > 0 && total_bytes_ > max_bytes_ && entries_.size() > 1) {
            auto it = std::min_element(entries_.begin(), entries_.end(),
                                       [](const Entry& a, const Entry& b) { return a.lru_seq < b.lru_seq; });
            if (it == entries_.end()) break;
            std::error_code ec;
            std::filesystem::remove(it->path, ec);
            total_bytes_ = (total_bytes_ >= it->file_bytes) ? (total_bytes_ - it->file_bytes) : 0;
            entries_.erase(it);
        }
    }

    static bool str_ends_with(const std::string& s, const char* suf) {
        size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    }
    void scan_existing() {
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(dir_, ec)) {
            if (!de.is_regular_file()) continue;
            const std::string fname = de.path().filename().string();
            // Remove any stale ephemeral spill or .tmp files left from a prior hard kill
            if (str_ends_with(fname, ".tmp") || str_ends_with(fname, ".ncspill")) {
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            if (!str_ends_with(fname, ".ncckpt")) continue;
            FILE* f = std::fopen(de.path().string().c_str(), "rb");
            if (!f) continue;
            NcSsdCkptHeader hdr{};
            bool ok = (std::fread(&hdr, sizeof(hdr), 1, f) == 1) && shape_matches(hdr, expected_) && hdr.pos > 0;
            std::vector<int> toks;
            if (ok) {
                toks.resize((size_t)hdr.pos);
                ok = (std::fread(toks.data(), sizeof(int), (size_t)hdr.pos, f) == (size_t)hdr.pos);
            }
            std::fclose(f);
            if (!ok) {
                std::filesystem::remove(de.path(), ec);
                continue;
            }
            const uint64_t fsz = de.file_size(ec);
            register_entry(de.path().string(), (int)hdr.pos, hdr.token_hash, fsz, std::move(toks));
        }
        if (!entries_.empty()) {
            std::fprintf(stderr, "[nc-ssd] Restored %zu persistent prefix checkpoint(s) (%.2f GiB) from %s\n",
                         entries_.size(), (double)total_bytes_ / (1024.0 * 1024.0 * 1024.0), dir_.c_str());
        }
    }

    std::string dir_;
    uint64_t max_bytes_ = 0;
    uint64_t total_bytes_ = 0;
    uint64_t lru_clock_ = 0;
    NcSsdCkptHeader expected_{};
    std::vector<Entry> entries_;
};

} // namespace strata::nemochonk
