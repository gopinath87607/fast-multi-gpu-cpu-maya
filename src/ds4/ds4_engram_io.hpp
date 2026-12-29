// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) rows read off the decode's critical path.
//
// A token's Engram rows depend only on the token ids, so they are asked for as soon as the window's tokens are known
// and collected only right before the layer that adds them (layer 1's hide behind the embedding and layer 0, layer
// 14's behind layers 0-13).  The reads run on the reader's own threads, each with its own handles to the model's files
// (on Windows the ReadFile calls on one synchronous handle run one at a time), FIFO: the first Engram layer's rows
// first.  A bounded row cache (clock eviction) keeps rows already fetched: a row that recurs (the same n-gram again,
// in the prompt or later) is a copy, not a read.  The rows are the file's bytes either way, so the output is the same.
#pragma once
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/resource.h>
#endif
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#include "ds4_os.hpp"
#include "../core/lmx_cpu_opt.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Rows already fetched: key -> `bytes` of payload, at most `cap` rows (grown on demand in blocks), clock eviction.
/// Not thread-safe (the caller locks).
class EgRowCache {
public:
    void init(size_t cap, size_t bytes) {
        cap_ = cap;
        bytes_ = bytes;
        map_.reserve(std::min<size_t>(cap, 1u << 20));
    }
    size_t capacity() const { return cap_; }
    size_t size() const { return keys_.size(); }
    size_t row_bytes() const { return bytes_; }
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        ref_[it->second] = 1;
        return at(it->second);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it != map_.end()) return at(it->second);
        uint32_t s;
        if (keys_.size() < cap_) {
            s = (uint32_t) keys_.size();
            if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            map_.erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        map_.emplace(key, s);
        return at(s);
    }

private:
    static constexpr uint32_t kBlock = 4096;
    uint8_t* at(uint32_t s) { return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_; }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

/// One row to fetch: its codes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n code bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a
/// GGUF's Q6_K row, its scales inside its n bytes).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // 0 pending/failed, 1 read, 2 sorted duplicate
    std::atomic<int> left{0};                                           // reads not yet done
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    int64_t lookups = 0;                                                // logical lookups before sorted dedup
    int io_reads = 0;                                                   // canonical read attempts submitted (after dedup)
    void clear() {
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
        lookups = 0;
        io_reads = 0;
    }
};

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
/// A batch submitted `low` (read ahead of need: a prompt's next part) waits behind every other one - its reads only
/// where no other is queued.
class EgReader {
public:
    ~EgReader() {
        stop();
#if !defined(_WIN32)
        for (auto& r : ram_) { ::munlock(r.base, r.mapped); os::unmap(r.base, r.mapped); }
        for (auto& m : maps_) os::unmap((void*) m.base, m.len);
#endif
    }
    // A successful preload is fully resident and locked. In RAM mode a missing range is an error.
    bool pin_range(const std::string& path, int file, uint64_t off, uint64_t n, std::string& err) {
#if defined(_WIN32)
        err = "Engram RAM mode requires Linux"; return false;
#else
        const long page_size = ::sysconf(_SC_PAGESIZE);
        if (file < 0 || n == 0 || page_size <= 0) { err = "Engram RAM: invalid file or range"; return false; }
        const uint64_t page = (uint64_t) page_size, begin = off - off % page;
        if (n > std::numeric_limits<size_t>::max() - (off - begin) ||
            begin > (uint64_t) std::numeric_limits<off_t>::max()) {
            err = "Engram RAM: range is too large"; return false;
        }
        const size_t length = (size_t) (off - begin + n);
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) { err = "Engram RAM: cannot open " + path; return false; }
        const uint64_t bytes = os::file_size(fd);
        if (off > bytes || n > bytes - off) {
            os::close_fd(fd); err = "Engram RAM: range exceeds the file"; return false;
        }
        void* raw = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, (int) fd, (off_t) begin);
        os::close_fd(fd);
        if (raw == MAP_FAILED) { err = "Engram RAM: mmap failed"; return false; }
        uint8_t* base = (uint8_t*) raw;
        const size_t chunk = 256ull << 20;
        for (size_t pos = 0; pos < length; pos += chunk) {
            if (::mlock(base + pos, std::min(chunk, length - pos)) != 0) {
                // (#836: the distro default of 8 MB fails at the first chunk; say what the limit is and the durable fix)
                std::string lim = "unknown";
                struct rlimit rl{};
                if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0)
                    lim = rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string((unsigned long long) rl.rlim_cur >> 10) + " KiB";
                err = "Engram RAM: mlock failed: " + std::string(std::strerror(errno)) +
                      "; check available RAM and RLIMIT_MEMLOCK (ulimit -l is " + lim + "; to raise it for good add "
                      "'<user> soft memlock unlimited' and '<user> hard memlock unlimited' to a file in "
                      "/etc/security/limits.d/ and log in again)";
                ::munlock(base, length); ::munmap(base, length); return false;
            }
            if ((pos / chunk) % 32 == 0 || pos + chunk >= length)
                std::fprintf(stderr, "ds4: Engram RAM file %d locked %.2f / %.2f GB\n", file,
                             (double) std::min(pos + chunk, length) / 1e9, (double) length / 1e9);
        }
        ram_.push_back({file, off, n, base, length, (size_t) (off - begin)});
        return true;
#endif
    }
    void require_ram() { ram_only_ = true; }
    // Map a read-only range of a model file into the reader's address space (the resident Engram scale tables):
    // scale bytes then come from the locked page cache with a memcpy instead of a pread syscall per row.
    bool map_range(const std::string& path, int file, uint64_t off, uint64_t n) {
#if defined(_WIN32)
        (void) path; (void) file; (void) off; (void) n;
        return false;
#else
        if (file < 0 || n == 0) return false;
        for (const auto& m : maps_)
            if (m.file == file && off >= m.off && n <= m.n && off - m.off <= m.n - n) return true;
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) return false;
        const uint64_t begin = off - off % (uint64_t) page;
        if (off - begin + n > std::numeric_limits<size_t>::max() ||
            begin > (uint64_t) std::numeric_limits<off_t>::max()) return false;
        const size_t length = (size_t) (off - begin + n);
        const os::fd_t fd = os::open_ro(path);
        if (fd == os::kBadFd) return false;
        const uint64_t bytes = os::file_size(fd);
        if (off > bytes || n > bytes - off) { os::close_fd(fd); return false; }
        void* raw = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, (int) fd, (off_t) begin);
        os::close_fd(fd);
        if (raw == MAP_FAILED) return false;
        maps_.push_back({file, off, n, (const uint8_t*) raw, length});
        return true;
#endif
    }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        paths_ = paths;
        direct_ = std::move(direct);
        for (int i = 0; i < threads; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        if (check_n_.load() > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) check_n_.load(), (long long) check_bad_.load());
    }
    int threads() const { return (int) th_.size(); }
    bool ram_only() const { return ram_only_; }
    void submit(EgBatch& b, bool low = false) {
        b.io_reads = (int) b.reads.size();
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
        // a token's rows one job each; a prompt chunk's in runs (fewer trips through the queue's lock).
        // With DS4_EG_IOURING=1, size runs up to the worker ring's QD so each worker submits concurrent NVMe reads.
        const int max_step = iouring_on() ? iouring_qd() : 32;
        const int div = iouring_on() ? std::max(1, (int) th_.size() * 2) : std::max(1, (int) th_.size() * 4);
        const int step = std::max(1, std::min(max_step, n / div));
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::deque<Job>& q = low ? qlo_ : q_;
            for (int i = 0; i < n; i += step, ++jobs) {
                Job j;
                j.b = &b;
                j.i0 = i;
                j.i1 = std::min(n, i + step);
                q.push_back(std::move(j));
            }
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    void submit_zones(EgBatch& b, size_t zone) {
        constexpr uint64_t align = 512, max_zone = 64ull << 20;
        zone = std::min<size_t>(zone, (size_t) max_zone);
        if (ram_only_ || zone == 0 || b.reads.size() < 4096) {
            submit(b);
            return;
        }
        for (const EgRead& r : b.reads) {
            if (r.mx8 || r.n2 != 0 || r.off > UINT64_MAX - r.n || r.off + r.n > UINT64_MAX - (align - 1)) {
                submit(b);
                return;
            }
        }
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int64_t plan0 = now_ns();
        const size_t n = b.reads.size();
        std::vector<int> ids(n);
        for (size_t i = 0; i < n; ++i) ids[i] = (int) i;
        static const bool force_std = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "std") == 0;
        }();
        static const bool force64 = [] {
            const char* s = std::getenv("DS4_EG_SORT_MODE");
            return s && std::strcmp(s, "radix64") == 0;
        }();
        static const bool profile = std::getenv("DS4_EG_PROFILE") != nullptr;
        static const bool dedup = [] {
            const char* s = std::getenv("DS4_EG_DEDUP");
            return !s || std::strcmp(s, "0") != 0;
        }();
        const char* sorted_by = "std";
        bool one_file = true;
        for (const EgRead& r : b.reads) one_file = one_file && r.file == b.reads.front().file;
        auto radix = [](auto& a, auto& tmp, int passes, auto key) {
            std::vector<uint32_t> count(65536);
            for (int pass = 0; pass < passes; ++pass) {
                std::fill(count.begin(), count.end(), 0);
                const int shift = pass * 16;
                for (const auto& x : a) ++count[(key(x) >> shift) & 65535];
                uint32_t sum = 0;
                for (uint32_t& c : count) {
                    const uint32_t v = c;
                    c = sum;
                    sum += v;
                }
                for (const auto& x : a) tmp[count[(key(x) >> shift) & 65535]++] = x;
                a.swap(tmp);
            }
        };
        if (one_file && !force_std) {
            const EgRead& first = b.reads.front();
            const uint64_t id0 = first.key >> 3, row_bytes = first.n;
            bool id32 = !force64 && row_bytes != 0 && id0 <= UINT32_MAX && first.off >= id0 * row_bytes;
            const uint64_t origin = id32 ? first.off - id0 * row_bytes : 0;
            if (id32) {
                for (const EgRead& r : b.reads) {
                    const uint64_t id = r.key >> 3;
                    if (id > UINT32_MAX || r.n != row_bytes || id > (UINT64_MAX - origin) / row_bytes ||
                        r.off != origin + id * row_bytes) {
                        id32 = false;
                        break;
                    }
                }
            }
            if (id32) {
                struct Item { uint32_t key, id; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {(uint32_t) (b.reads[i].key >> 3), (uint32_t) i};
                radix(a, tmp, 2, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix32";
            } else {
                struct Item { uint64_t key; uint32_t id, pad; };
                std::vector<Item> a(n), tmp(n);
                for (size_t i = 0; i < n; ++i) a[i] = {b.reads[i].off, (uint32_t) i, 0};
                int passes = 3;   // the model files are below 2^48 bytes; use the fourth pass if that ever changes
                for (const EgRead& r : b.reads)
                    if ((r.off >> 48) != 0) {
                        passes = 4;
                        break;
                    }
                radix(a, tmp, passes, [](const Item& x) { return x.key; });
                for (size_t i = 0; i < n; ++i) ids[i] = (int) a[i].id;
                sorted_by = "radix64";
            }
        } else {
            std::sort(ids.begin(), ids.end(), [&](int a, int c) {
                const EgRead& x = b.reads[(size_t) a];
                const EgRead& y = b.reads[(size_t) c];
                return x.file != y.file ? x.file < y.file : x.off < y.off;
            });
        }
        const int64_t plan1 = now_ns();
        if (dedup) {
            // Equal rows are adjacent after the offset/row-id sort. Keep the first original read as the canonical
            // destination, turn later destinations into the ordinary post-read copies, and submit only canonical rows.
            // State 2 keeps duplicates out of the cache-insertion loop; their destinations are filled from the canonical.
            std::vector<int> unique;
            unique.reserve(ids.size());
            for (int ri : ids) {
                const EgRead& r = b.reads[(size_t) ri];
                if (!unique.empty()) {
                    const int first = unique.back();
                    const EgRead& canonical = b.reads[(size_t) first];
                    if (canonical.key == r.key && canonical.file == r.file && canonical.off == r.off &&
                        canonical.n == r.n) {
                        b.dups.push_back({first, {r.dst, r.scales}});
                        b.ok[(size_t) ri] = 2;
                        continue;
                    }
                }
                unique.push_back(ri);
            }
            ids.swap(unique);
        }
        b.io_reads = (int) ids.size();
        b.left.store((int) ids.size(), std::memory_order_release);
        const int64_t plan2 = now_ns();
        int jobs = 0;
        uint64_t planned_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < ids.size();) {
                const EgRead& first = b.reads[(size_t) ids[i]];
                const uint64_t base = first.off - first.off % align;
                uint64_t end = (first.off + first.n + align - 1) / align * align;
                uint64_t payload_end = first.off + first.n;
                size_t j = i + 1;
                while (j < ids.size()) {
                    const EgRead& next = b.reads[(size_t) ids[j]];
                    if (next.file != first.file) break;
                    const uint64_t next_end = (next.off + next.n + align - 1) / align * align;
                    if (std::max(end, next_end) - base > zone) break;
                    end = std::max(end, next_end);
                    payload_end = std::max(payload_end, next.off + next.n);
                    ++j;
                }
                Job job;
                job.b = &b;
                job.zone = true;
                job.off = base;
                job.n = (uint32_t) (end - base);
                job.need = (uint32_t) (payload_end - base);
                job.rows.assign(ids.begin() + i, ids.begin() + j);
                planned_bytes += job.n;
                q_.push_back(std::move(job));
                ++jobs;
                i = j;
            }
        }
        if (profile)
            std::fprintf(stderr,
                         "ds4: Engram plan: %zu lookups, %zu rows, %s %.1f ms, dedup %.1f ms, zones %.1f ms: "
                         "%d reads, %.3f GB\n",
                         n, ids.size(), sorted_by, (plan1 - plan0) / 1e6, (plan2 - plan1) / 1e6,
                         (now_ns() - plan2) / 1e6, jobs, planned_bytes / 1e9);
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }

private:
    static bool iouring_on() {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        static const bool on = [] {
            const char* v = std::getenv("MAYA_DS4_EG_IOURING");
            if (v == nullptr) v = std::getenv("DS4_EG_IOURING");
            return v != nullptr && std::atoi(v) != 0;
        }();
        return on;
#else
        return false;
#endif
    }
    static int iouring_qd() {
        static const int qd = [] {
            const char* v = std::getenv("DS4_EG_IOURING_QD");
            const int n = v != nullptr ? std::atoi(v) : 32;
            return std::max(8, std::min(128, n));
        }();
        return qd;
    }
    static bool iouring_sqpoll() {
        static const bool on = [] {
            const char* v = std::getenv("DS4_EG_IOURING_SQPOLL");
            return v != nullptr && std::atoi(v) != 0;
        }();
        return on;
    }

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    // Per-worker zero-dependency Linux io_uring reader (DS4_EG_IOURING=1):
    // submits up to QD concurrent Engram row reads per syscall using registered buffers (IORING_OP_READ_FIXED)
    // to eliminate per-read get_user_pages overhead, with seamless fallback to read() on any partial/error row.
    struct Ds4IoRing {
        static constexpr uint32_t kMaxRow = 16384;
        int ring_fd = -1;
        int qd = 0;
        uint32_t sq_entries = 0, cq_entries = 0;
        size_t sq_ring_sz = 0, cq_ring_sz = 0, sqes_sz = 0;
        bool single_mmap = false, buf_reg = false, sqpoll = false;
        void* sq_ptr = nullptr;
        void* cq_ptr = nullptr;
        io_uring_sqe* sqes = nullptr;
        io_uring_cqe* cqes = nullptr;
        uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_flags = nullptr, *sq_array = nullptr;
        uint32_t *cq_head = nullptr, *cq_tail = nullptr;
        uint32_t sq_mask = 0, cq_mask = 0;
        uint8_t* buf_ptr = nullptr;
        size_t buf_bytes = 0;
        std::vector<int> slot_idx;
        std::vector<int> free_slots;

        ~Ds4IoRing() { close_ring(); }
        bool ready() const { return ring_fd >= 0; }
        uint8_t* slot_ptr(int slot) const { return buf_ptr + (size_t) slot * kMaxRow; }

        bool init(int want_qd, bool want_sqpoll) {
            close_ring();
            want_qd = std::max(8, std::min(128, want_qd));
            unsigned entries = 16;
            while ((int) entries < want_qd && entries < 256) entries <<= 1;
            io_uring_params p{};
            int fd = -1;
#ifdef IORING_SETUP_SQPOLL
            if (want_sqpoll) {
                p.flags = IORING_SETUP_SQPOLL;
                p.sq_thread_idle = 2000;
                fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
                if (fd >= 0) sqpoll = true;
                else std::memset(&p, 0, sizeof(p));
            }
#else
            (void) want_sqpoll;
#endif
            if (fd < 0) fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
            if (fd < 0) return false;
            ring_fd = fd;
            sq_entries = p.sq_entries;
            cq_entries = p.cq_entries;
            qd = std::min(want_qd, (int) sq_entries);
            sq_ring_sz = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
            cq_ring_sz = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(io_uring_cqe);
            single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if (single_mmap) sq_ring_sz = cq_ring_sz = std::max(sq_ring_sz, cq_ring_sz);
            sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
            if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; close_ring(); return false; }
            if (single_mmap) cq_ptr = sq_ptr;
            else {
                cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
                if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; close_ring(); return false; }
            }
            sqes_sz = (size_t) p.sq_entries * sizeof(io_uring_sqe);
            sqes = (io_uring_sqe*) ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
            if (sqes == MAP_FAILED) { sqes = nullptr; close_ring(); return false; }
            uint8_t* sqb = (uint8_t*) sq_ptr;
            uint8_t* cqb = (uint8_t*) cq_ptr;
            sq_head = (uint32_t*) (sqb + p.sq_off.head);
            sq_tail = (uint32_t*) (sqb + p.sq_off.tail);
            sq_flags = (uint32_t*) (sqb + p.sq_off.flags);
            sq_mask = *(uint32_t*) (sqb + p.sq_off.ring_mask);
            sq_array = (uint32_t*) (sqb + p.sq_off.array);
            cq_head = (uint32_t*) (cqb + p.cq_off.head);
            cq_tail = (uint32_t*) (cqb + p.cq_off.tail);
            cq_mask = *(uint32_t*) (cqb + p.cq_off.ring_mask);
            cqes = (io_uring_cqe*) (cqb + p.cq_off.cqes);
            buf_bytes = (size_t) qd * kMaxRow;
            void* raw = nullptr;
            if (::posix_memalign(&raw, 4096, buf_bytes) != 0 || raw == nullptr) { close_ring(); return false; }
            buf_ptr = (uint8_t*) raw;
            std::memset(buf_ptr, 0, buf_bytes);
#if defined(__NR_io_uring_register) && defined(IORING_REGISTER_BUFFERS) && defined(IORING_OP_READ_FIXED)
            struct iovec iov{buf_ptr, buf_bytes};
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) buf_reg = true;
#endif
            slot_idx.assign((size_t) qd, -1);
            free_slots.reserve((size_t) qd);
            return true;
        }

        void close_ring() {
#if defined(__NR_io_uring_register) && defined(IORING_UNREGISTER_BUFFERS)
            if (ring_fd >= 0 && buf_reg)
                (void) ::syscall(__NR_io_uring_register, ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
#endif
            if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
            if (cq_ptr && !single_mmap) ::munmap(cq_ptr, cq_ring_sz);
            cq_ptr = nullptr;
            if (sq_ptr) { ::munmap(sq_ptr, sq_ring_sz); sq_ptr = nullptr; }
            if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
            if (buf_ptr) { std::free(buf_ptr); buf_ptr = nullptr; }
            buf_bytes = 0;
            qd = 0;
            buf_reg = sqpoll = false;
        }
    };
#endif

    struct RamRange { int file; uint64_t off, n; uint8_t* base; size_t mapped, delta; };
    struct MapRange { int file; uint64_t off, n; const uint8_t* base; size_t len; };
    std::vector<RamRange> ram_;
    std::vector<MapRange> maps_;
    bool ram_only_ = false;
    bool copy_ram(int file, uint64_t off, uint64_t n, void* dst) const {
        for (const auto& r : ram_) if (r.file == file && off >= r.off && n <= r.n && off - r.off <= r.n - n) {
            std::memcpy(dst, r.base + r.delta + (size_t) (off - r.off), (size_t) n); return true;
        }
        return false;
    }
    bool copy_map(int file, uint64_t off, uint64_t n, void* dst) const {
        for (const auto& m : maps_)
            if (m.file == file && off >= m.off && n <= m.n && off - m.off <= m.n - n) {
                std::memcpy(dst, m.base + (off - m.off), (size_t) n);
                return true;
            }
        return false;
    }
    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        Ds4IoRing ring;
        bool ring_tried = false;
#endif
        for (;;) {
            Job job;
            bool is_fg = true;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty() || !qlo_.empty(); });
                if (quit_ && q_.empty() && qlo_.empty()) break;
                is_fg = !q_.empty();
                std::deque<Job>& q = is_fg ? q_ : qlo_;   // (the batches read ahead only after the rest)
                job = q.front();
                q.pop_front();
            }
            if (!is_fg && !ram_only_) maya::opt::hush_yield_bg(nullptr, 200);
            maya::opt::HushGuard hush_fg(is_fg && !ram_only_);
            EgBatch& b = *job.b;
            int done = 0;
            if (job.zone) {
                read_zone(fds, ufds, buf, b, job);
                done = (int) job.rows.size();
            } else {
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
                if (!ram_only_ && iouring_on() && (job.i1 - job.i0) >= 2 && std::getenv("DS4_EG_CHECK") == nullptr) {
                    if (!ring_tried) {
                        ring_tried = true;
                        (void) ring.init(iouring_qd(), iouring_sqpoll());
                    }
                    if (ring.ready()) {
                        read_batch_uring(ring, fds, ufds, al, b, job.i0, job.i1, buf);
                        done = job.i1 - job.i0;
                    } else {
                        for (int i = job.i0; i < job.i1; ++i)
                            b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                        done = job.i1 - job.i0;
                    }
                } else
#endif
                {
                    for (int i = job.i0; i < job.i1; ++i)
                        b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                    done = job.i1 - job.i0;
                }
            }
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(done, std::memory_order_acq_rel) == done) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    void read_batch_uring(Ds4IoRing& ring, std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al,
                          EgBatch& b, int i0, int i1, std::vector<uint8_t>& buf) {
        auto get_fd = [&](int file) -> int {
            if (file < 0 || file >= (int) fds.size()) return -1;
            if (fds[(size_t) file] == os::kBadFd) {
                fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
                static const bool eg_random = [] {
                    const char* v = std::getenv("MAYA_DS4_EG_RANDOM");
                    if (v == nullptr) v = std::getenv("DS4_EG_RANDOM");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                if (eg_random && fds[(size_t) file] != os::kBadFd)
                    (void) posix_fadvise(fds[(size_t) file], 0, 0, POSIX_FADV_RANDOM);
            }
            return (int) fds[(size_t) file];
        };
        ring.free_slots.clear();
        for (int s = ring.qd - 1; s >= 0; --s) ring.free_slots.push_back(s);
        int next_i = i0;
        int in_flight = 0;
        bool ring_ok = true;
        while (next_i < i1 || in_flight > 0) {
            uint32_t to_submit = 0;
            if (ring_ok) {
                uint32_t tail = *ring.sq_tail;
                const uint32_t head = __atomic_load_n(ring.sq_head, __ATOMIC_ACQUIRE);
                while (next_i < i1 && !ring.free_slots.empty() && (tail - head) < ring.sq_entries) {
                    const int i = next_i++;
                    const EgRead& r = b.reads[(size_t) i];
                    const int f = (r.n > 0 && r.n <= Ds4IoRing::kMaxRow) ? get_fd(r.file) : -1;
                    if (f < 0) {
                        b.ok[(size_t) i] = read(fds, ufds, al, r, buf) ? 1 : 0;
                        continue;
                    }
                    const int slot = ring.free_slots.back();
                    ring.free_slots.pop_back();
                    const uint32_t idx = tail & ring.sq_mask;
                    io_uring_sqe& sqe = ring.sqes[idx];
                    std::memset(&sqe, 0, sizeof(sqe));
#if defined(IORING_OP_READ_FIXED)
                    if (ring.buf_reg) {
                        sqe.opcode = IORING_OP_READ_FIXED;
                        sqe.buf_index = 0;
                    } else {
                        sqe.opcode = IORING_OP_READ;
                    }
#else
                    sqe.opcode = IORING_OP_READ;
#endif
                    sqe.fd = f;
                    sqe.off = r.off;
                    sqe.addr = (uint64_t) (uintptr_t) ring.slot_ptr(slot);
                    sqe.len = r.n;
                    sqe.user_data = (uint64_t) (uint32_t) slot;
                    ring.sq_array[idx] = idx;
                    ring.slot_idx[(size_t) slot] = i;
                    ++tail;
                    ++to_submit;
                    ++in_flight;
                }
                if (to_submit > 0) __atomic_store_n(ring.sq_tail, tail, __ATOMIC_RELEASE);
            } else {
                while (next_i < i1) {
                    const int i = next_i++;
                    b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
                }
            }
            if (in_flight == 0) break;
            const uint32_t min_complete =
                (uint32_t) std::min(in_flight, (next_i >= i1 || !ring_ok) ? in_flight : std::max(1, ring.qd / 4));
            bool need_enter = (to_submit > 0 || min_complete > 0);
            unsigned flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u;
            uint32_t enter_submit = to_submit;
#if defined(IORING_SQ_NEED_WAKEUP) && defined(IORING_ENTER_SQ_WAKEUP)
            if (ring.sqpoll) {
                const bool wake = (__atomic_load_n(ring.sq_flags, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) != 0;
                if (wake) flags |= IORING_ENTER_SQ_WAKEUP;
                enter_submit = 0;
                need_enter = wake || (min_complete > 0 && (*ring.cq_head == __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE)));
            }
#endif
            if (need_enter) {
                for (;;) {
                    const long rc = ::syscall(__NR_io_uring_enter, ring.ring_fd, enter_submit, min_complete, flags, nullptr, 0);
                    if (rc < 0) {
                        if (errno == EINTR) continue;
                        ring_ok = false;
                        break;
                    }
                    break;
                }
                if (!ring_ok && in_flight > 0) {
                    // Drain any remaining uncompleted rows synchronously via read()
                    for (int s = 0; s < ring.qd; ++s) {
                        const int ri = ring.slot_idx[(size_t) s];
                        if (ri >= 0) {
                            ring.slot_idx[(size_t) s] = -1;
                            b.ok[(size_t) ri] = read(fds, ufds, al, b.reads[(size_t) ri], buf) ? 1 : 0;
                        }
                    }
                    in_flight = 0;
                    continue;
                }
            }
            uint32_t chead = *ring.cq_head;
            const uint32_t ctail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                const io_uring_cqe& cqe = ring.cqes[chead & ring.cq_mask];
                const int slot = (int) (uint32_t) cqe.user_data;
                const int32_t res = cqe.res;
                ++chead;
                if (slot >= 0 && slot < ring.qd) {
                    const int i = ring.slot_idx[(size_t) slot];
                    ring.slot_idx[(size_t) slot] = -1;
                    --in_flight;
                    if (i >= 0) {
                        const EgRead& r = b.reads[(size_t) i];
                        const uint8_t* ptr = ring.slot_ptr(slot);
                        if (res == (int32_t) r.n) {
                            if (r.mx8) {
                                for (uint32_t k = 0; k < r.n / 33; ++k) {
                                    r.scales[k] = ptr[(size_t) k * 33];
                                    std::memcpy(r.dst + (size_t) k * 32, ptr + (size_t) k * 33 + 1, 32);
                                }
                                b.ok[(size_t) i] = 1;
                            } else {
                                std::memcpy(r.dst, ptr, r.n);
                                if (r.n2 == 0 || copy_map(r.file2, r.off2, r.n2, r.scales)) {
                                    b.ok[(size_t) i] = 1;
                                } else {
                                    const int f2 = get_fd(r.file2);
                                    b.ok[(size_t) i] =
                                        (f2 >= 0 && os::pread_full((os::fd_t) f2, r.scales, r.n2, r.off2)) ? 1 : 0;
                                }
                            }
                        } else {
                            b.ok[(size_t) i] = read(fds, ufds, al, r, buf) ? 1 : 0;
                        }
                    }
                    ring.free_slots.push_back(slot);
                }
            }
            __atomic_store_n(ring.cq_head, chead, __ATOMIC_RELEASE);
        }
    }
#endif
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al, const EgRead& r,
              std::vector<uint8_t>& buf) {
        if (ram_only_) {
            if (!r.mx8) {
                return copy_ram(r.file, r.off, r.n, r.dst) &&
                       (r.n2 == 0 || copy_ram(r.file2, r.off2, r.n2, r.scales));
            }
            buf.resize(r.n);
            if (!copy_ram(r.file, r.off, r.n, buf.data())) return false;
            for (uint32_t k = 0; k < r.n / 33; ++k) {
                r.scales[k] = buf[(size_t) k * 33];
                std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
            }
            return true;
        }
        if (r.mx8 && r.file >= 0 && (size_t) r.file < direct_.size() && direct_[(size_t) r.file] &&
            os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) r.file]);
            if (u != os::kBadFd && os::pread_unbuffered(u, al, r.n, r.off)) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buffered too)
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    os::fd_t& f2 = fds[(size_t) r.file];
                    if (f2 == os::kBadFd) f2 = os::open_ro(paths_[(size_t) r.file]);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            }   // (else buffered, below)
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) {
                fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
#if !defined(_WIN32)
                // MAYA_DS4_EG_RANDOM=1 (opt-in, DS4_EG_RANDOM too): no readahead on this
                // reader's descriptors.  A row is ~1-2 KB at a hashed offset, so a buffered read's readahead window is
                // mostly waste that can push the CPU lane's experts out of the page cache (a 2x MI50 box with 62 GiB,
                // #505); on a V100 with 61 GB it made 2K-8K prompts 3-4% slower, so it stays off unless asked for
                static const bool eg_random = [] {
                    const char* v = std::getenv("MAYA_DS4_EG_RANDOM");
                    if (v == nullptr) v = std::getenv("DS4_EG_RANDOM");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                if (eg_random && fds[(size_t) file] != os::kBadFd) (void) posix_fadvise(fds[(size_t) file], 0, 0, POSIX_FADV_RANDOM);
#endif
            }
            return fds[(size_t) file];
        };
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            if (r.n2 == 0) return true;
            if (copy_map(r.file2, r.off2, r.n2, r.scales)) return true;
            const os::fd_t f2 = fd(r.file2);
            return f2 != os::kBadFd && os::pread_full(f2, r.scales, r.n2, r.off2);
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }

    std::vector<std::string> paths_;
    std::vector<char> direct_;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads [i0, i1)
        bool zone = false;
        uint64_t off = 0;
        uint32_t n = 0;       // aligned read span
        uint32_t need = 0;    // actual payload extent (may be shorter at the file's tail)
        std::vector<int> rows;
    };
    void read_zone(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, std::vector<uint8_t>& buf,
                   EgBatch& b, const Job& job) {
        const int file = b.reads[(size_t) job.rows[0]].file;
        const bool direct = file >= 0 && (size_t) file < direct_.size() && direct_[(size_t) file];
        bool ok = false;
        if (direct) {
            os::fd_t& u = ufds[(size_t) file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) file]);
            if (u != os::kBadFd) {
                buf.resize((size_t) job.n + os::kDirectAlign);
                uint8_t* dst = buf.data() + (os::kDirectAlign - (uintptr_t) buf.data() % os::kDirectAlign) % os::kDirectAlign;
                ok = os::pread_unbuffered_aligned(u, dst, job.need, job.off, 512);
                if (ok) {
                    for (int i : job.rows) {
                        const EgRead& r = b.reads[(size_t) i];
                        std::memcpy(r.dst, dst + (r.off - job.off), r.n);
                        b.ok[(size_t) i] = 1;
                    }
                }
            }
        }
        if (!ok) {
            os::fd_t& f = fds[(size_t) file];
            if (f == os::kBadFd) f = os::open_ro(paths_[(size_t) file]);
            if (f != os::kBadFd) {
                buf.resize(job.need);
                ok = os::pread_full(f, buf.data(), job.need, job.off);
                if (ok) {
                    for (int i : job.rows) {
                        const EgRead& r = b.reads[(size_t) i];
                        std::memcpy(r.dst, buf.data() + (r.off - job.off), r.n);
                        b.ok[(size_t) i] = 1;
                    }
                }
            }
        }
    }
    std::deque<Job> q_, qlo_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace maya::ds4
