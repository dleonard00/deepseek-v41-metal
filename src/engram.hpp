#pragma once
// Native C++ MMap + Multi-threaded pread Engram Table Engine for DeepSeek-V4.1-Flash-1214.
// Exact bit-parity with omlx/patches/deepseek_v41/engram.py & storage.py.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ds41 {

struct EngramMMapTable {
    int fd = -1;
    uint8_t* map_ptr = nullptr;
    size_t file_size = 0;
    size_t weight_off = 0;  // byte offset of F8_E4M3 [N_rows, 256]
    size_t scale_off = 0;   // byte offset of F8_E8M0 [N_rows, 8]
    int64_t n_rows = 0;

    static bool parse_offset(const std::string& hdr, const std::string& key, size_t& out_start, size_t& out_end, int64_t& out_rows) {
        std::string needle = "\"" + key + "\"";
        size_t pos = hdr.find(needle);
        if (pos == std::string::npos) return false;
        size_t sp = hdr.find("\"shape\"", pos);
        if (sp == std::string::npos) return false;
        size_t lb = hdr.find('[', sp);
        out_rows = std::stoll(hdr.substr(lb + 1));
        size_t dp = hdr.find("\"data_offsets\"", pos);
        if (dp == std::string::npos) return false;
        size_t db = hdr.find('[', dp);
        size_t cm = hdr.find(',', db);
        out_start = std::stoull(hdr.substr(db + 1, cm - db - 1));
        out_end   = std::stoull(hdr.substr(cm + 1));
        return true;
    }

    bool open(const std::string& path, const std::string& wkey, const std::string& skey) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[engram] failed to open %s\n", path.c_str());
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        file_size = (size_t)st.st_size;
        uint64_t hlen = 0;
        if (::pread(fd, &hlen, 8, 0) != 8) { ::close(fd); fd = -1; return false; }
        std::string hdr(hlen, '\0');
        if (::pread(fd, hdr.data(), hlen, 8) != (ssize_t)hlen) { ::close(fd); fd = -1; return false; }
        size_t base = 8 + hlen;
        size_t ws = 0, we = 0, ss = 0, se = 0;
        int64_t wr = 0, sr = 0;
        if (!parse_offset(hdr, wkey, ws, we, wr) || !parse_offset(hdr, skey, ss, se, sr)) {
            fprintf(stderr, "[engram] missing keys %s / %s in %s\n", wkey.c_str(), skey.c_str(), path.c_str());
            ::close(fd); fd = -1; return false;
        }
        weight_off = base + ws;
        scale_off  = base + ss;
        n_rows     = wr;
        void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        map_ptr = (uint8_t*)p;
        ::madvise(map_ptr, file_size, MADV_RANDOM);
        return true;
    }

    void close() {
        if (map_ptr) { ::munmap(map_ptr, file_size); map_ptr = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    ~EngramMMapTable() { close(); }

    // Gather `count` rows (each row_id in [0, n_rows)) into contiguous:
    //   out_w: [count, 256] uint8 (F8_E4M3)
    //   out_s: [count, 8]   uint8 (F8_E8M0)
    void gather_rows(const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) const {
        if (count <= 0) return;
        const size_t page_sz = 16384;
        if (count <= 256) {
            // Fast path for decode / verify blocks (24..192 rows):
            // Issue MADV_WILLNEED for all pages first so kernel prefetches in parallel, then memcpy!
            for (int i = 0; i < count; ++i) {
                int64_t r = row_ids[i];
                size_t wo = weight_off + (size_t)r * 256;
                size_t so = scale_off  + (size_t)r * 8;
                size_t wp = wo & ~(page_sz - 1);
                size_t sp = so & ~(page_sz - 1);
                ::madvise(map_ptr + wp, (wo + 256 - wp + page_sz - 1) & ~(page_sz - 1), MADV_WILLNEED);
                ::madvise(map_ptr + sp, (so + 8 - sp + page_sz - 1) & ~(page_sz - 1), MADV_WILLNEED);
            }
            for (int i = 0; i < count; ++i) {
                int64_t r = row_ids[i];
                std::memcpy(out_w + (size_t)i * 256, map_ptr + weight_off + (size_t)r * 256, 256);
                std::memcpy(out_s + (size_t)i * 8,   map_ptr + scale_off  + (size_t)r * 8,   8);
            }
            return;
        }
        // Wide prefill path: deduplicate row IDs and read in parallel across 32 threads via mmap+MADV_WILLNEED!
        std::vector<int64_t> sorted(row_ids, row_ids + count);
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        int n_uniq = (int)sorted.size();
        std::vector<uint8_t> uw((size_t)n_uniq * 256);
        std::vector<uint8_t> us((size_t)n_uniq * 8);

        int n_threads = std::min(32, std::max(1, n_uniq / 64));
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&, t]() {
                int lo = (n_uniq * t) / n_threads;
                int hi = (n_uniq * (t + 1)) / n_threads;
                // Issue batched MADV_WILLNEED ahead of memcpy (32-row prefetch window!)
                for (int idx = lo; idx < hi; ++idx) {
                    int pf = idx + 32;
                    if (pf < hi) {
                        int64_t rp = sorted[pf];
                        size_t wo = weight_off + (size_t)rp * 256;
                        size_t wp = wo & ~(page_sz - 1);
                        ::madvise(map_ptr + wp, page_sz, MADV_WILLNEED);
                    }
                    int64_t r = sorted[idx];
                    std::memcpy(uw.data() + (size_t)idx * 256, map_ptr + weight_off + (size_t)r * 256, 256);
                    std::memcpy(us.data() + (size_t)idx * 8,   map_ptr + scale_off  + (size_t)r * 8,   8);
                }
            });
        }
        for (auto& w : workers) w.join();

        // Parallel scatter back in original order
        workers.clear();
        int s_threads = std::min(8, std::max(1, count / 4096));
        for (int t = 0; t < s_threads; ++t) {
            workers.emplace_back([&, t]() {
                int lo = (count * t) / s_threads;
                int hi = (count * (t + 1)) / s_threads;
                for (int i = lo; i < hi; ++i) {
                    auto it = std::lower_bound(sorted.begin(), sorted.end(), row_ids[i]);
                    size_t u = (size_t)(it - sorted.begin());
                    std::memcpy(out_w + (size_t)i * 256, uw.data() + u * 256, 256);
                    std::memcpy(out_s + (size_t)i * 8,   us.data() + u * 8,   8);
                }
            });
        }
        for (auto& w : workers) w.join();
    }
};

struct EngramEngine {
    static constexpr int N_TABLES = 2;       // layers 1 and 14
    static constexpr int N_NGRAM  = 3;       // 2-gram, 3-gram, 4-gram (max_ngram_size - 1)
    static constexpr int N_HEADS  = 8;       // engram_n_heads
    static constexpr int TOTAL_H  = 24;      // 3 * 8
    static constexpr int DEPTH    = 3;       // max_ngram_size - 1

    std::vector<int32_t> token_map;
    int64_t pad_id = 0;
    int64_t primes[N_TABLES][N_NGRAM][N_HEADS] = {};
    int64_t multipliers[N_TABLES][DEPTH + 1] = {};
    int64_t offsets[N_TABLES][TOTAL_H] = {};
    EngramMMapTable tables[N_TABLES];
    bool initialized = false;

    // Async prefetch worker (1 background thread overlapping Layer 0 / Layers 2..13 GPU work!)
    std::thread bg_thread;
    std::mutex bg_mtx;
    std::condition_variable bg_cv;
    bool bg_stop = false;
    bool bg_busy = false;
    int bg_table = -1;
    std::vector<int64_t> bg_rows;
    uint8_t* bg_out_w = nullptr;
    uint8_t* bg_out_s = nullptr;

    void start_worker() {
        bg_thread = std::thread([this]() {
            while (true) {
                int tbl;
                std::vector<int64_t> rows;
                uint8_t* ow;
                uint8_t* os;
                {
                    std::unique_lock<std::mutex> lk(bg_mtx);
                    bg_cv.wait(lk, [&]() { return bg_stop || bg_busy; });
                    if (bg_stop) return;
                    tbl = bg_table;
                    rows = bg_rows;
                    ow = bg_out_w;
                    os = bg_out_s;
                }
                if (tbl >= 0 && tbl < N_TABLES) {
                    tables[tbl].gather_rows(rows.data(), (int)rows.size(), ow, os);
                }
                {
                    std::lock_guard<std::mutex> lk(bg_mtx);
                    bg_busy = false;
                }
                bg_cv.notify_all();
            }
        });
    }

    void stop_worker() {
        if (bg_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(bg_mtx);
                bg_stop = true;
            }
            bg_cv.notify_all();
            bg_thread.join();
        }
    }

    ~EngramEngine() { stop_worker(); }

    void prefetch_async(int table_idx, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        wait_prefetch();
        {
            std::lock_guard<std::mutex> lk(bg_mtx);
            bg_table = table_idx;
            bg_rows.assign(row_ids, row_ids + count);
            bg_out_w = out_w;
            bg_out_s = out_s;
            bg_busy = true;
        }
        bg_cv.notify_one();
    }

    void wait_prefetch() {
        std::unique_lock<std::mutex> lk(bg_mtx);
        bg_cv.wait(lk, [&]() { return !bg_busy; });
    }

    bool open_tables(const std::string& model_dir) {
        std::string p0 = model_dir + "/engram/model-00047-of-00048.safetensors";
        std::string p1 = model_dir + "/engram/model-00048-of-00048.safetensors";
        if (!tables[0].open(p0, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale")) return false;
        if (!tables[1].open(p1, "layers.14.engram.embed.weight", "layers.14.engram.embed.scale")) return false;
        if (!bg_thread.joinable()) start_worker();
        return true;
    }

    void configure(const int32_t* tmap, int vocab_len, int64_t pad_compressed_id,
                   const int64_t* primes_flat, const int64_t* mults_flat, const int64_t* offsets_flat) {
        token_map.assign(tmap, tmap + vocab_len);
        pad_id = pad_compressed_id;
        std::memcpy(primes, primes_flat, sizeof(primes));
        std::memcpy(multipliers, mults_flat, sizeof(multipliers));
        std::memcpy(offsets, offsets_flat, sizeof(offsets));
        initialized = true;
    }

    // Compute hashes for a single sequence of `L` token IDs given 3-token lookback history `hist_in[3]`.
    // Writes:
    //   out_hashes_t0: [L * 24] int64
    //   out_hashes_t1: [L * 24] int64
    //   hist_out[3]:   updated last-3 compressed tokens
    // Matches engram.py NgramHash.__call__ bit-for-bit!
    void compute_hashes(const int32_t* ids, int L, const int64_t hist_in[3],
                        int64_t* out_hashes_t0, int64_t* out_hashes_t1, int64_t hist_out[3]) const {
        std::vector<int64_t> joined(DEPTH + L);
        for (int i = 0; i < DEPTH; ++i) joined[i] = hist_in[i];
        int vlen = (int)token_map.size();
        for (int i = 0; i < L; ++i) {
            int tid = ids[i];
            joined[DEPTH + i] = (tid >= 0 && tid < vlen) ? (int64_t)token_map[tid] : pad_id;
        }
        for (int i = 0; i < DEPTH; ++i) hist_out[i] = joined[L + i];

        for (int pos = 0; pos < L; ++pos) {
            int64_t lb[DEPTH + 1];
            bool blocked = false;
            for (int shift = 0; shift <= DEPTH; ++shift) {
                int64_t src = joined[pos + DEPTH - shift];
                if (src == -1) blocked = true;
                lb[shift] = blocked ? pad_id : src;
            }
            for (int t = 0; t < N_TABLES; ++t) {
                int64_t* dst = (t == 0 ? out_hashes_t0 : out_hashes_t1) + (size_t)pos * TOTAL_H;
                int64_t rolling = lb[0] * multipliers[t][0];
                int hidx = 0;
                for (int shift = 1; shift <= DEPTH; ++shift) {
                    rolling ^= (lb[shift] * multipliers[t][shift]);
                    for (int h = 0; h < N_HEADS; ++h) {
                        int64_t p = primes[t][shift - 1][h];
                        // Python/NumPy modulo for signed int64 (always in [0, p-1]):
                        int64_t r = rolling % p;
                        if (r < 0) r += p;
                        dst[hidx] = r + offsets[t][hidx];
                        ++hidx;
                    }
                }
            }
        }
    }
};

} // namespace ds41
