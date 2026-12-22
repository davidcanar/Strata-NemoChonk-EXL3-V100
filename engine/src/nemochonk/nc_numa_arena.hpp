// engine/src/nemochonk/nc_numa_arena.hpp - NUMA-interleaved + THP host arena for multi-die DDR4 MoE cold experts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <dirent.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

class NcHostArena {
public:
    NcHostArena() = default;
    ~NcHostArena() { reset(); }

    NcHostArena(const NcHostArena&) = delete;
    NcHostArena& operator=(const NcHostArena&) = delete;

    NcHostArena(NcHostArena&& o) noexcept : ptr_(o.ptr_), size_(o.size_), mmaped_(o.mmaped_) {
        o.ptr_ = nullptr;
        o.size_ = 0;
        o.mmaped_ = false;
    }
    NcHostArena& operator=(NcHostArena&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            size_ = o.size_;
            mmaped_ = o.mmaped_;
            o.ptr_ = nullptr;
            o.size_ = 0;
            o.mmaped_ = false;
        }
        return *this;
    }

    void reset() noexcept {
        if (!ptr_) return;
#if defined(__linux__)
        if (mmaped_) {
            ::munmap(ptr_, size_);
        } else {
            delete[] ptr_;
        }
#else
        delete[] ptr_;
#endif
        ptr_ = nullptr;
        size_ = 0;
        mmaped_ = false;
    }

    bool allocate(size_t nbytes) noexcept {
        reset();
        if (nbytes == 0) return true;
#if defined(__linux__) && defined(__x86_64__)
        const size_t page_sz = 4096u;
        const size_t map_sz = (nbytes + page_sz - 1u) & ~(page_sz - 1u);
        void* p = ::mmap(nullptr, map_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED && p != nullptr) {
            ptr_ = static_cast<uint8_t*>(p);
            size_ = map_sz;
            mmaped_ = true;

            // Interleave pages across all online memory-bearing NUMA nodes (e.g. nodes 0 & 2 on Threadripper 2970WX)
            // so every single MoE layer drives all 4 DDR4 channels simultaneously and balances RAM 50/50.
            const char* env_interleave = std::getenv("STRATA_NC_NUMA_INTERLEAVE");
            const bool want_interleave = (!env_interleave || env_interleave[0] != '0');
            if (want_interleave) {
                unsigned long nodemask = detect_memory_numa_mask();
                if (nodemask != 0 && (nodemask & (nodemask - 1UL)) != 0) {
                    constexpr int kMpolInterleave = 3;
                    (void)::syscall(SYS_mbind, p, map_sz, kMpolInterleave, &nodemask, 64UL, 0U);
                }
            }
#ifdef MADV_HUGEPAGE
            // Note: only enable THP when NOT interleaving 4KB pages, or let 4KB interleave stripe fine-grained 72KB work units across all channels!
            // At 4KB page interleaving, every 72KB expert block spans 18 pages = 9 pages on NUMA 0 + 9 pages on NUMA 2 (perfect 50/50 channel striping!).
            const char* env_thp = std::getenv("STRATA_NC_ARENA_THP");
            if (env_thp && env_thp[0] == '1') {
                (void)::madvise(p, map_sz, MADV_HUGEPAGE);
            }
#endif
            return true;
        }
#endif
        ptr_ = new (std::nothrow) uint8_t[nbytes];
        if (!ptr_) return false;
        size_ = nbytes;
        mmaped_ = false;
        return true;
    }

    uint8_t* get() noexcept { return ptr_; }
    const uint8_t* get() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

#if defined(__linux__)
    static unsigned long detect_memory_numa_mask() noexcept {
        static unsigned long cached = 0;
        static bool inited = false;
        if (inited) return cached;
        unsigned long mask = 0;
        for (int n = 0; n < 64; ++n) {
            std::string p = "/sys/devices/system/node/node" + std::to_string(n) + "/meminfo";
            std::ifstream ifs(p);
            if (!ifs) continue;
            std::string line;
            while (std::getline(ifs, line)) {
                auto pos = line.find("MemTotal:");
                if (pos != std::string::npos) {
                    const char* s = line.c_str() + pos + 9;
                    while (*s == ' ' || *s == '\t') ++s;
                    long long kb = std::atoll(s);
                    if (kb > (64LL * 1024LL)) { // > 64 MiB actual local RAM
                        mask |= (1UL << n);
                    }
                    break;
                }
            }
        }
        cached = mask;
        inited = true;
        return mask;
    }
#endif

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
    bool mmaped_ = false;
};

}  // namespace strata::nemochonk
