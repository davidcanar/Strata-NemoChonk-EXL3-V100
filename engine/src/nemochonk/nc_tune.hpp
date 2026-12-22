// engine/src/nemochonk/nc_tune.hpp - Small set of runtime tunables for the EXL3 cold-expert paths.
// Defaults come from the environment at first use; a "key=value" file (STRATA_NC_TUNE_FILE, default /tmp/nc_tune)
// is re-read at most twice per second so a running server can be A/B tested without a 6-minute reload.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sys/stat.h>
#endif

namespace strata::nemochonk {

struct NcTune {
    // CPU pool: split decode-shaped EXL3 calls into finer work units (0 = off, N = aim for N units per thread).
    std::atomic<int> exl3_split{4};
    // Only split when a call has at most this many expert groups (more groups already balance the pool).
    std::atomic<int> exl3_split_max_groups{6};
    // Decode / verify (T below the prefill threshold): max cold experts per layer streamed over PCIe (0 = off).
    std::atomic<int> decode_pcie{5};
    // Minimum number of cold experts in a layer before one is sent over PCIe.
    std::atomic<int> decode_pcie_min_cold{3};
    // Adaptive hot set (single-copy VRAM <-> RAM expert exchange) on/off.
    std::atomic<int> swap{1};
    // Recent-hit count a cold expert needs before it may replace a VRAM expert.
    std::atomic<int> swap_thresh{8};
    // Weight (percent) of the long-term expert profile in the exchange score: 0 = recent hits only (adapts fast,
    // forgets the profile), 100 = a profile-hot expert is only displaced by a clearly hotter newcomer.
    std::atomic<int> swap_prior{50};
    // Upper bound on exchanges per second across all layers (each one is an 8 MB disk read + 8 MB upload).
    std::atomic<int> swap_rate{12};
    // Debug: byte-compare both sides of every exchange against the VRAM copies before committing it.
    std::atomic<int> swap_verify{0};
    // Cost-aware MTP depth (drop drafts whose expected cold-expert cost exceeds their expected gain).
    std::atomic<int> mtp_cost_aware{1};
    // Fast lossless INT4_G128 shadow lm_head for MTP drafting only (verify always uses full 6-bit lm_head).
    std::atomic<int> draft_lmhead{0};
    // Dual-GPU 2-stage pipeline micro-batching for B=2..4 concurrent decode (GPU 0 || GPU 1 overlap).
    std::atomic<int> pipe_batch{1};

    static NcTune& get() {
        static NcTune t;
        static std::atomic<bool> inited{false};
        if (!inited.exchange(true)) t.load_env();
        return t;
    }

    void refresh() {
#if defined(__linux__)
        const auto now = std::chrono::steady_clock::now();
        if (now - last_check_ < std::chrono::milliseconds(500)) return;
        last_check_ = now;
        const char* path = std::getenv("STRATA_NC_TUNE_FILE");
        if (!path) path = "/tmp/nc_tune";
        struct stat sb {};
        if (::stat(path, &sb) != 0) return;
        const long long stamp = (long long)sb.st_mtime * 1000000000LL + (long long)sb.st_mtim.tv_nsec;
        if (stamp == last_stamp_) return;
        last_stamp_ = stamp;
        std::FILE* f = std::fopen(path, "r");
        if (!f) return;
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            char* eq = std::strchr(line, '=');
            if (!eq) continue;
            *eq = 0;
            set(line, std::atoi(eq + 1));
        }
        std::fclose(f);
        std::fprintf(stderr, "[nc-tune] split=%d/%d decode_pcie=%d/%d swap=%d/%d prior=%d rate=%d verify=%d mtp_cost_aware=%d draft_lmhead=%d pipe_batch=%d\n",
                     exl3_split.load(), exl3_split_max_groups.load(), decode_pcie.load(), decode_pcie_min_cold.load(),
                     swap.load(), swap_thresh.load(), swap_prior.load(), swap_rate.load(), swap_verify.load(),
                     mtp_cost_aware.load(), draft_lmhead.load(), pipe_batch.load());
        std::fflush(stderr);
#endif
    }

private:
    void set(const char* k, int v) {
        while (*k == ' ' || *k == '\t') ++k;
        if (!std::strncmp(k, "exl3_split_max_groups", 21)) exl3_split_max_groups.store(v);
        else if (!std::strncmp(k, "exl3_split", 10)) exl3_split.store(v);
        else if (!std::strncmp(k, "decode_pcie_min_cold", 20)) decode_pcie_min_cold.store(v);
        else if (!std::strncmp(k, "decode_pcie", 11)) decode_pcie.store(v);
        else if (!std::strncmp(k, "swap_thresh", 11)) swap_thresh.store(v);
        else if (!std::strncmp(k, "swap_prior", 10)) swap_prior.store(v);
        else if (!std::strncmp(k, "swap_rate", 9)) swap_rate.store(v);
        else if (!std::strncmp(k, "swap_verify", 11)) swap_verify.store(v);
        else if (!std::strncmp(k, "swap", 4)) swap.store(v);
        else if (!std::strncmp(k, "mtp_cost_aware", 14)) mtp_cost_aware.store(v);
        else if (!std::strncmp(k, "draft_lmhead", 12)) draft_lmhead.store(v);
        else if (!std::strncmp(k, "pipe_batch", 10)) pipe_batch.store(v);
    }
    void load_env() {
        auto env = [&](const char* name, const char* key) {
            if (const char* e = std::getenv(name)) set(key, std::atoi(e));
        };
        env("STRATA_NC_EXL3_SPLIT", "exl3_split");
        env("STRATA_NC_DECODE_PCIE", "decode_pcie");
        env("STRATA_NC_SWAP", "swap");
        env("STRATA_NC_SWAP_THRESH", "swap_thresh");
        env("STRATA_NC_SWAP_PRIOR", "swap_prior");
        env("STRATA_NC_SWAP_RATE", "swap_rate");
        env("STRATA_NC_MTP_COST_AWARE", "mtp_cost_aware");
        env("STRATA_NC_DRAFT_LMHEAD", "draft_lmhead");
        env("STRATA_NC_PIPE_BATCH", "pipe_batch");
    }
    std::chrono::steady_clock::time_point last_check_{};
    long long last_stamp_ = -1;
};

}  // namespace strata::nemochonk
