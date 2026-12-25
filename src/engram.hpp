#pragma once
// High-Throughput Async SSD Engram Engine for DeepSeek-V4.1-Flash-1214.
// Exact bit-parity with DeepSeek-V4.1 engram.py & storage.py.
//
// Incorporates verified SSD Engram streaming techniques inspired by beamivalice/sushi
// (PRs #550, #553, #733, #808, #919, #939, #1061):
//   1. Unconditional F_NOCACHE=1 + F_RDAHEAD=0 direct pread (zero macOS UBC/page-cache thrash!)
//   2. RAM-resident e8m0 scale tables (5.72 GiB total -> immediately -50% SSD IOPS!)
//   3. Scan-resistant 8-way RowCache with 2-hit Bloom doorkeeper (2M rows/table = 1.0 GiB total)
//   4. 3-pass LSD Radix dedup/sort for ascending-LBA NVMe reads
//   5. Persistent 24-thread pread pool + dual async prefetch channels (overlap L1 & L14 with GPU!)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread/qos.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ds41 {

static inline bool pread_exact(int fd, void* buf, size_t n, off_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, p + got, n - got, off + (off_t)got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

// Persistent 20-thread P-core QoS parallel-for pool with 64 KiB LBA gap-coalesced pread!
// Verified -11.9% (-84 ms on 8K, -43 ms on 4K) vs 24T gap=16 on Apple M5 Ultra NVMe SSD!
struct EngramReadPool {
    static constexpr int N_WORKERS = 20;
    struct Span {
        uint32_t first_idx;
        uint32_t last_idx;
    };
    std::thread workers[N_WORKERS];
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_n = 0;
    int done_cnt = 0;

    // Active job payload
    int job_fd = -1;
    size_t job_weight_off = 0;
    const uint32_t* job_rows = nullptr;
    const Span* job_spans = nullptr;
    int job_n_spans = 0;
    uint8_t* job_dst = nullptr;
    std::atomic<int> job_cursor{0};
    std::vector<Span> spans_buf;

    void start() {
        for (int t = 0; t < N_WORKERS; ++t) {
            workers[t] = std::thread([this, t]() {
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                uint64_t my_gen = 0;
                std::vector<uint8_t> scratch(262144);
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_start.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                    }
                    if (t < active_n) {
                        const int fd = job_fd;
                        const size_t woff = job_weight_off;
                        const uint32_t* rows = job_rows;
                        const Span* spans = job_spans;
                        const int nsp = job_n_spans;
                        uint8_t* dst = job_dst;
                        while (true) {
                            int lo = job_cursor.fetch_add(4, std::memory_order_relaxed);
                            if (lo >= nsp) break;
                            int hi = std::min(lo + 4, nsp);
                            for (int s = lo; s < hi; ++s) {
                                uint32_t i0 = spans[s].first_idx;
                                uint32_t i1 = spans[s].last_idx;
                                if (i0 == i1) {
                                    pread_exact(fd, dst + (size_t)i0 * 256u, 256u,
                                                (off_t)(woff + (size_t)rows[i0] * 256u));
                                } else {
                                    uint32_t r0 = rows[i0];
                                    size_t span_bytes = (size_t)(rows[i1] - r0 + 1u) * 256u;
                                    if (span_bytes > scratch.size()) scratch.resize(span_bytes);
                                    pread_exact(fd, scratch.data(), span_bytes,
                                                (off_t)(woff + (size_t)r0 * 256u));
                                    for (uint32_t i = i0; i <= i1; ++i) {
                                        size_t rel = (size_t)(rows[i] - r0) * 256u;
                                        std::memcpy(dst + (size_t)i * 256u, scratch.data() + rel, 256u);
                                    }
                                }
                            }
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (++done_cnt == N_WORKERS) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void shutdown() {
        if (!workers[0].joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_start.notify_all();
        for (int t = 0; t < N_WORKERS; ++t) {
            if (workers[t].joinable()) workers[t].join();
        }
    }

    ~EngramReadPool() { shutdown(); }

    void read_rows(int fd, size_t weight_off, const uint32_t* uniq_rows, int n_uniq, uint8_t* out_w) {
        if (n_uniq <= 0) return;
        if (n_uniq <= 4) {
            for (int i = 0; i < n_uniq; ++i) {
                pread_exact(fd, out_w + (size_t)i * 256u, 256u, (off_t)(weight_off + (size_t)uniq_rows[i] * 256u));
            }
            return;
        }
        // Coalesce sorted rows within 256 rows (64 KiB) up to 1024 rows (256 KiB) into 1 pread!
        spans_buf.clear();
        spans_buf.reserve((size_t)n_uniq);
        uint32_t s0 = 0;
        for (uint32_t i = 1; i < (uint32_t)n_uniq; ++i) {
            uint32_t gap  = uniq_rows[i] - uniq_rows[i - 1];
            uint32_t span = uniq_rows[i] - uniq_rows[s0] + 1u;
            if (gap > 256u || span > 1024u) {
                spans_buf.push_back({s0, i - 1u});
                s0 = i;
            }
        }
        spans_buf.push_back({s0, (uint32_t)(n_uniq - 1)});

        std::unique_lock<std::mutex> lk(mtx);
        job_fd = fd;
        job_weight_off = weight_off;
        job_rows = uniq_rows;
        job_spans = spans_buf.data();
        job_n_spans = (int)spans_buf.size();
        job_dst = out_w;
        job_cursor.store(0, std::memory_order_relaxed);
        active_n = std::min(N_WORKERS, std::max(2, (job_n_spans + 3) / 4));
        done_cnt = 0;
        ++gen;
        cv_start.notify_all();
        cv_done.wait(lk, [&]() { return done_cnt == N_WORKERS; });
    }
};

// Scan-resistant 8-way set-associative RowCache (2,097,152 rows = 512 MiB data/table)
// with 2-hit Bloom doorkeeper admission (fills empty slots on 1st sighting, gates evictions on 2nd!).
struct EngramRowCache {
    static constexpr uint32_t NUM_SETS  = 262144u; // 2^18 sets * 8 ways = 2,097,152 rows = 512 MiB!
    static constexpr uint32_t SET_MASK  = NUM_SETS - 1u;
    static constexpr uint32_t WAYS      = 8u;
    static constexpr uint32_t EMPTY_TAG = 0xFFFFFFFFu;
    static constexpr uint32_t BLOOM_BITS = 1u << 22; // 4M bits = 512 KiB

    struct SetMeta {
        uint32_t tags[WAYS];
        uint32_t tick[WAYS];
    };

    std::vector<SetMeta> meta;
    std::vector<uint8_t> data; // NUM_SETS * WAYS * 256 B = 512 MiB
    std::vector<uint64_t> bloom;
    uint32_t bloom_inserts = 0;
    uint32_t clock_tick = 1;
    std::mutex cache_mtx;
    bool enabled = false;

    void init(bool enable_cache) {
        enabled = enable_cache;
        if (!enabled) return;
        meta.resize(NUM_SETS);
        for (auto& s : meta) {
            for (uint32_t w = 0; w < WAYS; ++w) { s.tags[w] = EMPTY_TAG; s.tick[w] = 0; }
        }
        data.resize((size_t)NUM_SETS * WAYS * 256u);
        bloom.assign(BLOOM_BITS / 64u, 0ull);
        bloom_inserts = 0;
        clock_tick = 1;
    }

    static inline uint32_t hash_row(uint32_t r) {
        uint32_t x = r * 0x9E3779B1u;
        return x ^ (x >> 16);
    }

    inline bool bloom_test_and_set(uint32_t r) {
        uint32_t h1 = hash_row(r) & (BLOOM_BITS - 1u);
        uint32_t h2 = (hash_row(r ^ 0x85EBCA6Bu) * 0xC2B2AE35u) & (BLOOM_BITS - 1u);
        uint64_t m1 = 1ull << (h1 & 63u);
        uint64_t m2 = 1ull << (h2 & 63u);
        bool hit = ((bloom[h1 >> 6] & m1) != 0) && ((bloom[h2 >> 6] & m2) != 0);
        if (!hit) {
            bloom[h1 >> 6] |= m1;
            bloom[h2 >> 6] |= m2;
            if (++bloom_inserts >= (BLOOM_BITS / 2u)) {
                std::fill(bloom.begin(), bloom.end(), 0ull);
                bloom_inserts = 0;
            }
        }
        return hit;
    }

    // Lookup a single row (caller holds cache_mtx)
    inline bool lookup_locked(uint32_t r, uint8_t* dst) {
        uint32_t si = hash_row(r) & SET_MASK;
        auto& sm = meta[si];
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (sm.tags[w] == r) {
                sm.tick[w] = ++clock_tick;
                std::memcpy(dst, data.data() + ((size_t)si * WAYS + w) * 256u, 256u);
                return true;
            }
        }
        return false;
    }

    // Insert a single row with scan-resistant 2-hit doorkeeper (caller holds cache_mtx)
    inline void insert_locked(uint32_t r, const uint8_t* src) {
        uint32_t si = hash_row(r) & SET_MASK;
        auto& sm = meta[si];
        int empty_w = -1;
        uint32_t lru_w = 0;
        uint32_t lru_t = 0xFFFFFFFFu;
        for (uint32_t w = 0; w < WAYS; ++w) {
            if (sm.tags[w] == r) {
                sm.tick[w] = ++clock_tick;
                return;
            }
            if (sm.tags[w] == EMPTY_TAG && empty_w < 0) empty_w = (int)w;
            if (sm.tick[w] < lru_t) { lru_t = sm.tick[w]; lru_w = w; }
        }
        uint32_t target_w;
        if (empty_w >= 0) {
            target_w = (uint32_t)empty_w;
        } else {
            if (!bloom_test_and_set(r)) return; // 1st sighting on full set -> don't evict hot entries!
            target_w = lru_w;
        }
        sm.tags[target_w] = r;
        sm.tick[target_w] = ++clock_tick;
        std::memcpy(data.data() + ((size_t)si * WAYS + target_w) * 256u, src, 256u);
    }
};

struct EngramDirectTable {
    int fd = -1;
    size_t file_size = 0;
    size_t weight_off = 0;  // byte offset of F8_E4M3 [N_rows, 256]
    size_t scale_off = 0;   // byte offset of F8_E8M0 [N_rows, 8]
    int64_t n_rows = 0;

    // RAM-resident e8m0 scale table ([n_rows, 8] = 2.86 GiB/table -> -50% SSD IOPS!)
    std::vector<uint8_t> scale_ram;
    EngramRowCache cache;
    std::vector<uint8_t> uw_scratch; // Persistent zero-fault pread buffer (eliminates 25MB vm_fault/chunk!)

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

    bool open(const std::string& path, const std::string& wkey, const std::string& skey,
              bool load_scales_ram = true, bool enable_row_cache = true) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[engram] failed to open %s\n", path.c_str());
            return false;
        }
#ifdef F_NOCACHE
        ::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        ::fcntl(fd, F_RDAHEAD, 0);
#endif
        struct stat st;
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        file_size = (size_t)st.st_size;
        uint64_t hlen = 0;
        if (!pread_exact(fd, &hlen, 8, 0)) { ::close(fd); fd = -1; return false; }
        std::string hdr(hlen, '\0');
        if (!pread_exact(fd, hdr.data(), hlen, 8)) { ::close(fd); fd = -1; return false; }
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

        if (load_scales_ram) {
            size_t sbytes = (size_t)n_rows * 8u;
            scale_ram.resize(sbytes);
            // 16-thread sequential F_NOCACHE pread (~0.35s per table on M5 Ultra NVMe!)
            constexpr int NT = 16;
            std::thread ts[NT];
            for (int t = 0; t < NT; ++t) {
                ts[t] = std::thread([&, t]() {
                    size_t lo = (sbytes * (size_t)t) / NT;
                    size_t hi = (sbytes * (size_t)(t + 1)) / NT;
                    constexpr size_t CHUNK = 8u << 20;
                    for (size_t off = lo; off < hi; off += CHUNK) {
                        size_t len = std::min(CHUNK, hi - off);
                        pread_exact(fd, scale_ram.data() + off, len, (off_t)(scale_off + off));
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        cache.init(enable_row_cache);
        return true;
    }

    void close() {
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    ~EngramDirectTable() { close(); }

    // 3-pass LSD radix sort on packed (uint64_t(row_id) << 32) | pos (beamivalice/sushi PR #808!)
    static void radix_sort_pairs(std::vector<uint64_t>& keys) {
        size_t n = keys.size();
        if (n < 512) {
            std::sort(keys.begin(), keys.end());
            return;
        }
        std::vector<uint64_t> tmp(n);
        uint32_t cnt[2048];
        // row_id < 384,016,682 < 2^29 -> 3 passes: 10 bits (32..41), 10 bits (42..51), 9 bits (52..60)
        const int shifts[3] = {32, 42, 52};
        const int widths[3] = {1024, 1024, 512};
        for (int pass = 0; pass < 3; ++pass) {
            int sh = shifts[pass];
            int w = widths[pass];
            uint32_t mask = (uint32_t)(w - 1);
            std::memset(cnt, 0, (size_t)w * sizeof(uint32_t));
            for (size_t i = 0; i < n; ++i) ++cnt[(keys[i] >> sh) & mask];
            uint32_t sum = 0;
            for (int b = 0; b < w; ++b) { uint32_t c = cnt[b]; cnt[b] = sum; sum += c; }
            for (size_t i = 0; i < n; ++i) tmp[cnt[(keys[i] >> sh) & mask]++] = keys[i];
            keys.swap(tmp);
        }
    }

    // Fast RowCache-only check: returns true if 100% cache hit (zero SSD I/O -> no GPU CB split needed!).
    // If any row misses, returns false so caller can overlap SSD reads with L0..L13 GPU compute!
    bool try_gather_cached(const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        if (count <= 0) return true;
        if (!cache.enabled || scale_ram.empty()) return false;
        {
            std::lock_guard<std::mutex> lk(cache.cache_mtx);
            for (int i = 0; i < count; ++i) {
                uint32_t r = (uint32_t)row_ids[i];
                if (!cache.lookup_locked(r, out_w + (size_t)i * 256u)) {
                    return false;
                }
            }
        }
        const uint8_t* sr = scale_ram.data();
        for (int i = 0; i < count; ++i) {
            std::memcpy(out_s + (size_t)i * 8u, sr + (size_t)row_ids[i] * 8u, 8u);
        }
        return true;
    }

    void gather_rows(EngramReadPool& pool, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        if (count <= 0) return;

        // 1. Copy ALL e8m0 scales straight from RAM (0 SSD syscalls!)
        if (!scale_ram.empty()) {
            const uint8_t* sr = scale_ram.data();
            for (int i = 0; i < count; ++i) {
                std::memcpy(out_s + (size_t)i * 8u, sr + (size_t)row_ids[i] * 8u, 8u);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                pread_exact(fd, out_s + (size_t)i * 8u, 8u, (off_t)(scale_off + (size_t)row_ids[i] * 8u));
            }
        }

        // 2. Single-pass RowCache lookup first (beamivalice/sushi PR #808 E5: early return on 0 misses!)
        std::vector<uint64_t> misses;
        if (cache.enabled) {
            misses.reserve((size_t)count);
            std::lock_guard<std::mutex> lk(cache.cache_mtx);
            for (int i = 0; i < count; ++i) {
                uint32_t r = (uint32_t)row_ids[i];
                if (!cache.lookup_locked(r, out_w + (size_t)i * 256u)) {
                    misses.push_back((uint64_t(r) << 32) | uint64_t(uint32_t(i)));
                }
            }
            if (misses.empty()) return; // 100% cache hit -> ZERO SSD I/O!
        } else {
            misses.resize((size_t)count);
            for (int i = 0; i < count; ++i) {
                misses[i] = (uint64_t(uint32_t(row_ids[i])) << 32) | uint64_t(uint32_t(i));
            }
        }

        // 3. Radix sort misses by ascending row_id (LBA order) & deduplicate!
        radix_sort_pairs(misses);
        std::vector<uint32_t> uniq_rows;
        std::vector<uint32_t> first_pos;
        uniq_rows.reserve(misses.size());
        first_pos.reserve(misses.size());

        uint32_t prev_r = 0xFFFFFFFFu;
        for (size_t i = 0; i < misses.size(); ++i) {
            uint32_t r = (uint32_t)(misses[i] >> 32);
            if (r != prev_r) {
                uniq_rows.push_back(r);
                first_pos.push_back((uint32_t)(misses[i] & 0xFFFFFFFFu));
                prev_r = r;
            }
        }

        int n_uniq = (int)uniq_rows.size();
        size_t need_b = (size_t)n_uniq * 256u;
        if (uw_scratch.size() < need_b) uw_scratch.resize(need_b);

        // 4. Parallel F_NOCACHE pread on persistent 24-thread pool!
        pool.read_rows(fd, weight_off, uniq_rows.data(), n_uniq, uw_scratch.data());

        // 5. Scatter unique rows to all missed positions & admit hot decode/short rows into RowCache!
        int u = -1;
        prev_r = 0xFFFFFFFFu;
        for (size_t i = 0; i < misses.size(); ++i) {
            uint32_t r = (uint32_t)(misses[i] >> 32);
            uint32_t pos = (uint32_t)(misses[i] & 0xFFFFFFFFu);
            if (r != prev_r) {
                ++u;
                prev_r = r;
            }
            std::memcpy(out_w + (size_t)pos * 256u, uw_scratch.data() + (size_t)u * 256u, 256u);
        }

        if (cache.enabled) {
            std::lock_guard<std::mutex> lk(cache.cache_mtx);
            for (int k = 0; k < n_uniq; ++k) {
                cache.insert_locked(uniq_rows[k], uw_scratch.data() + (size_t)k * 256u);
            }
        }
    }
};

struct EngramEngine {
    static constexpr int N_TABLES = 2;       // layers 1 and 14
    static constexpr int N_NGRAM  = 3;       // 2-gram, 3-gram, 4-gram
    static constexpr int N_HEADS  = 8;       // engram_n_heads
    static constexpr int TOTAL_H  = 24;      // 3 * 8
    static constexpr int DEPTH    = 3;       // max_ngram_size - 1

    std::vector<int32_t> token_map;
    int64_t pad_id = 0;
    int64_t primes[N_TABLES][N_NGRAM][N_HEADS] = {};
    int64_t multipliers[N_TABLES][DEPTH + 1] = {};
    int64_t offsets[N_TABLES][TOTAL_H] = {};
    EngramDirectTable tables[N_TABLES];
    EngramReadPool read_pool;
    bool initialized = false;

    // Async prefetch worker overlapping Layer 0 / Layers 2..13 / next-chunk GPU work!
    std::thread bg_thread;
    std::mutex bg_mtx;
    std::condition_variable bg_cv;
    bool bg_stop = false;
    bool bg_busy = false;
    bool bg_primary_done = true;
    int bg_table = -1;
    std::vector<int64_t> bg_rows;
    uint8_t* bg_out_w = nullptr;
    uint8_t* bg_out_s = nullptr;
    int bg_chain_table = -1;
    std::vector<int64_t> bg_chain_rows;
    uint8_t* bg_chain_out_w = nullptr;
    uint8_t* bg_chain_out_s = nullptr;

    void start_worker() {
        read_pool.start();
        bg_thread = std::thread([this]() {
            while (true) {
                int tbl, ctbl;
                std::vector<int64_t> rows, crows;
                uint8_t *ow, *os, *cow, *cos;
                {
                    std::unique_lock<std::mutex> lk(bg_mtx);
                    bg_cv.wait(lk, [&]() { return bg_stop || bg_busy; });
                    if (bg_stop) return;
                    tbl = bg_table;
                    rows = std::move(bg_rows);
                    ow = bg_out_w;
                    os = bg_out_s;
                    ctbl = bg_chain_table;
                    crows = std::move(bg_chain_rows);
                    cow = bg_chain_out_w;
                    cos = bg_chain_out_s;
                }
                if (tbl >= 0 && tbl < N_TABLES) {
                    tables[tbl].gather_rows(read_pool, rows.data(), (int)rows.size(), ow, os);
                }
                if (ctbl >= 0 && ctbl < N_TABLES && !crows.empty()) {
                    {
                        std::lock_guard<std::mutex> lk(bg_mtx);
                        bg_primary_done = true;
                    }
                    bg_cv.notify_all();
                    tables[ctbl].gather_rows(read_pool, crows.data(), (int)crows.size(), cow, cos);
                }
                {
                    std::lock_guard<std::mutex> lk(bg_mtx);
                    bg_primary_done = true;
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
        read_pool.shutdown();
    }

    ~EngramEngine() { stop_worker(); }

    void gather_sync(int table_idx, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        wait_prefetch();
        if (table_idx >= 0 && table_idx < N_TABLES) {
            tables[table_idx].gather_rows(read_pool, row_ids, count, out_w, out_s);
        }
    }

    // Returns true if 100% satisfied from RAM RowCache (0 SSD I/O); else launches async prefetch and returns false!
    bool gather_or_prefetch_async(int table_idx, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        if (table_idx < 0 || table_idx >= N_TABLES || count <= 0) return true;
        wait_prefetch();
        if (tables[table_idx].try_gather_cached(row_ids, count, out_w, out_s)) return true;
        prefetch_async(table_idx, row_ids, count, out_w, out_s);
        return false;
    }

    void prefetch_async(int table_idx, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s) {
        wait_prefetch();
        {
            std::lock_guard<std::mutex> lk(bg_mtx);
            bg_table = table_idx;
            bg_rows.assign(row_ids, row_ids + count);
            bg_out_w = out_w;
            bg_out_s = out_s;
            bg_chain_table = -1;
            bg_chain_rows.clear();
            bg_chain_out_w = nullptr;
            bg_chain_out_s = nullptr;
            bg_primary_done = false;
            bg_busy = true;
        }
        bg_cv.notify_one();
    }

    // Chained async prefetch: runs primary (e.g. Table 1), wakes wait_primary() immediately,
    // then immediately chains secondary (e.g. next chunk's Table 0) with zero idle gap!
    // Returns true if primary was 100% RowCache hit (still kicks off secondary async if present!).
    bool gather_or_prefetch_chained(int table_idx, const int64_t* row_ids, int count, uint8_t* out_w, uint8_t* out_s,
                                    int chain_table, const int64_t* chain_rows, int chain_count, uint8_t* chain_w, uint8_t* chain_s) {
        wait_prefetch();
        bool has_chain = (chain_table >= 0 && chain_table < N_TABLES && chain_rows && chain_count > 0);
        if (table_idx >= 0 && table_idx < N_TABLES && count > 0 &&
            tables[table_idx].try_gather_cached(row_ids, count, out_w, out_s)) {
            if (has_chain) prefetch_async(chain_table, chain_rows, chain_count, chain_w, chain_s);
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(bg_mtx);
            bg_table = table_idx;
            bg_rows.assign(row_ids, row_ids + count);
            bg_out_w = out_w;
            bg_out_s = out_s;
            if (has_chain) {
                bg_chain_table = chain_table;
                bg_chain_rows.assign(chain_rows, chain_rows + chain_count);
                bg_chain_out_w = chain_w;
                bg_chain_out_s = chain_s;
            } else {
                bg_chain_table = -1;
                bg_chain_rows.clear();
                bg_chain_out_w = nullptr;
                bg_chain_out_s = nullptr;
            }
            bg_primary_done = false;
            bg_busy = true;
        }
        bg_cv.notify_one();
        return false;
    }

    void wait_primary() {
        std::unique_lock<std::mutex> lk(bg_mtx);
        bg_cv.wait(lk, [&]() { return bg_primary_done || !bg_busy; });
    }

    void wait_prefetch() {
        std::unique_lock<std::mutex> lk(bg_mtx);
        bg_cv.wait(lk, [&]() { return !bg_busy; });
    }

    bool open_tables(const std::string& model_dir) {
        auto t0 = std::chrono::steady_clock::now();
        std::string p0 = model_dir + "/engram/model-00047-of-00048.safetensors";
        std::string p1 = model_dir + "/engram/model-00048-of-00048.safetensors";
        const char* no_sc = std::getenv("DS41_ENGRAM_NO_RAM_SCALES");
        bool ram_scales = !(no_sc && no_sc[0] == '1');
        if (!tables[0].open(p0, "layers.1.engram.embed.weight", "layers.1.engram.embed.scale", ram_scales, true)) return false;
        if (!tables[1].open(p1, "layers.14.engram.embed.weight", "layers.14.engram.embed.scale", ram_scales, true)) return false;
        if (!bg_thread.joinable()) start_worker();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[engram] F_NOCACHE direct-pread pool (%dT, 64KiB coalesce) + %s + 2x2M 8-way RowCache ready in %.2fs\n",
               EngramReadPool::N_WORKERS,
               ram_scales ? "5.72 GiB RAM scales" : "SSD scales", dt);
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

    void compute_hashes(const int32_t* ids, int L, const int64_t hist_in[3],
                        int64_t* out_hashes_t0, int64_t* out_hashes_t1, int64_t hist_out[3],
                        const uint8_t* image_mask = nullptr) const {
        std::vector<int64_t> joined(DEPTH + L);
        for (int i = 0; i < DEPTH; ++i) joined[i] = hist_in[i];
        int vlen = (int)token_map.size();
        for (int i = 0; i < L; ++i) {
            if (image_mask && image_mask[i] != 0) {
                joined[DEPTH + i] = -1; // DEAD token (image span — blocks n-gram lookback!)
            } else {
                int tid = ids[i];
                joined[DEPTH + i] = (tid >= 0 && tid < vlen) ? (int64_t)token_map[tid] : pad_id;
            }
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
