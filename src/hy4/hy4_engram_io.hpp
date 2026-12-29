// src/hy4/hy4_engram_io.hpp - High-throughput deduplicated, offset-sorted, bounded-QD io_uring SSD-Engram reader
// for maya-hy4 (zero external dependencies; clean multi-threaded sorted pread fallback on non-io_uring kernels).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include "hy4_pack.hpp"
#include "../core/lmx_cpu_opt.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace hy4 {

// Minimal zero-dependency Linux io_uring reader for bounded-QD random NVMe Engram lookups.
// Keeps queue depth in the sweet spot for DRAM-less QLC NVMe drives (default QD=64) while issuing
// reads in strictly ascending file-offset order with zero mmap_lock contention.
class EgIoRing {
public:
    EgIoRing() = default;
    ~EgIoRing() { close_ring(); }
    EgIoRing(const EgIoRing&) = delete;
    EgIoRing& operator=(const EgIoRing&) = delete;

    bool init(int qd = 64) {
        close_ring();
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
        const char* env = std::getenv("HY4_EG_IOURING");
        if (env && *env && std::atoi(env) == 0) return false;
        qd = std::max(8, std::min(256, qd));
        // Round up to power of two for ring sizing
        unsigned entries = 16;
        while ((int) entries < qd && entries < 256) entries <<= 1;
        io_uring_params p{};
        const char* sqp_env = std::getenv("HY4_EG_SQPOLL");
        const bool want_sqpoll = sqp_env && *sqp_env && std::atoi(sqp_env) != 0;
        const char* fix_env = std::getenv("HY4_EG_IOURING_FIXED");
        want_fixed_ = fix_env && *fix_env && std::atoi(fix_env) != 0;
        int fd = -1;
#ifdef IORING_SETUP_SQPOLL
        if (want_sqpoll) {
            p.flags = IORING_SETUP_SQPOLL;
            p.sq_thread_idle = 2000;
            fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
            if (fd >= 0) {
                sqpoll_ = true;
            } else {
                std::memset(&p, 0, sizeof(p));
            }
        }
#else
        (void) want_sqpoll;
#endif
        if (fd < 0) fd = (int) ::syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return false;
        ring_fd_ = fd;
        sq_entries_ = p.sq_entries;
        cq_entries_ = p.cq_entries;
        qd_ = std::min(qd, (int) sq_entries_);

        sq_ring_sz_ = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
        cq_ring_sz_ = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(io_uring_cqe);
        single_mmap_ = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            const size_t mx = std::max(sq_ring_sz_, cq_ring_sz_);
            sq_ring_sz_ = cq_ring_sz_ = mx;
        }
        sq_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                         IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) {
            sq_ptr_ = nullptr;
            close_ring();
            return false;
        }
        if (single_mmap_) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                             IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) {
                cq_ptr_ = nullptr;
                close_ring();
                return false;
            }
        }
        sqes_sz_ = (size_t) p.sq_entries * sizeof(io_uring_sqe);
        sqes_ = (io_uring_sqe*) ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                                       IORING_OFF_SQES);
        if (sqes_ == MAP_FAILED) {
            sqes_ = nullptr;
            close_ring();
            return false;
        }
        uint8_t* sqb = (uint8_t*) sq_ptr_;
        uint8_t* cqb = (uint8_t*) cq_ptr_;
        sq_head_ = (uint32_t*) (sqb + p.sq_off.head);
        sq_tail_ = (uint32_t*) (sqb + p.sq_off.tail);
        sq_flags_ = (uint32_t*) (sqb + p.sq_off.flags);
        sq_mask_ = *(uint32_t*) (sqb + p.sq_off.ring_mask);
        sq_array_ = (uint32_t*) (sqb + p.sq_off.array);

        cq_head_ = (uint32_t*) (cqb + p.cq_off.head);
        cq_tail_ = (uint32_t*) (cqb + p.cq_off.tail);
        cq_mask_ = *(uint32_t*) (cqb + p.cq_off.ring_mask);
        cqes_ = (io_uring_cqe*) (cqb + p.cq_off.cqes);

        // Pre-allocate 4 KiB-aligned scratch slot buffers (kMaxSpan bytes each) so zero heap allocations occur per
        // chunk and IORING_REGISTER_BUFFERS (HY4_EG_IOURING_FIXED=1) pins pages once at init.
        buf_bytes_ = (size_t) qd_ * kMaxSpan;
        void* raw_buf = nullptr;
        if (::posix_memalign(&raw_buf, 4096, buf_bytes_) != 0 || raw_buf == nullptr) {
            close_ring();
            return false;
        }
        buf_ptr_ = (uint8_t*) raw_buf;
        std::memset(buf_ptr_, 0, buf_bytes_);
#if defined(__NR_io_uring_register) && defined(IORING_REGISTER_BUFFERS) && defined(IORING_OP_READ_FIXED)
        if (want_fixed_) {
            struct iovec iov{};
            iov.iov_base = buf_ptr_;
            iov.iov_len = buf_bytes_;
            if (::syscall(__NR_io_uring_register, ring_fd_, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
                buf_reg_ = true;
            }
        }
#endif
        slot_span_.assign((size_t) qd_, -1);
        free_slots_.resize((size_t) qd_);
        for (int i = 0; i < qd_; ++i) free_slots_[(size_t) i] = i;
        return true;
#else
        (void) qd;
        return false;
#endif
    }

    bool ready() const { return ring_fd_ >= 0; }
    int qd() const { return qd_; }

    static constexpr uint32_t kMaxSpan = 8192;

    struct Span {
        uint64_t off;
        uint32_t len;
        uint32_t r0, r1;
    };

    // Execute sorted file reads at bounded QD, invoking on_span(span_idx, data_ptr) as each completes.
    // Returns true if all spans completed cleanly; cancels early if cancel && cancel->load().
    template <class Fn>
    bool read_spans(int fd, const Span* spans, int n_spans, Fn&& on_span,
                    const std::atomic<bool>* cancel = nullptr) {
#if defined(__linux__) && defined(__NR_io_uring_enter)
        if (ring_fd_ < 0 || fd < 0 || n_spans <= 0) return n_spans <= 0;
#if defined(__NR_io_uring_register) && defined(IORING_REGISTER_FILES) && defined(IOSQE_FIXED_FILE)
        if ((want_fixed_ || sqpoll_) && reg_fd_ != fd) {
            if (file_reg_) {
                (void) ::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
                file_reg_ = false;
                reg_fd_ = -1;
            }
            int fds[1] = {fd};
            if (::syscall(__NR_io_uring_register, ring_fd_, IORING_REGISTER_FILES, fds, 1) == 0) {
                file_reg_ = true;
                reg_fd_ = fd;
            }
        }
#endif
        free_slots_.clear();
        for (int i = qd_ - 1; i >= 0; --i) free_slots_.push_back(i);
        int next_s = 0;
        int in_flight = 0;
        bool ok = true;

        auto pread_fallback = [&](int si, uint8_t* dst) -> bool {
            const Span& sp = spans[si];
            size_t got = 0;
            while (got < sp.len) {
                const ssize_t r = ::pread(fd, dst + got, sp.len - got, (off_t) (sp.off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                got += (size_t) r;
            }
            return true;
        };

        while ((next_s < n_spans && !(cancel && cancel->load(std::memory_order_relaxed))) || in_flight > 0) {
            const bool cancelling = cancel && cancel->load(std::memory_order_relaxed);
            uint32_t to_submit = 0;
            if (!cancelling) {
                uint32_t tail = *sq_tail_;
                const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                while (next_s < n_spans && !free_slots_.empty() && (tail - head) < sq_entries_) {
                    const int slot = free_slots_.back();
                    free_slots_.pop_back();
                    const int si = next_s++;
                    const Span& sp = spans[si];
                    const uint32_t idx = tail & sq_mask_;
                    io_uring_sqe& sqe = sqes_[idx];
                    std::memset(&sqe, 0, sizeof(sqe));
#if defined(IORING_OP_READ_FIXED)
                    if (buf_reg_) {
                        sqe.opcode = IORING_OP_READ_FIXED;
                        sqe.buf_index = 0;
                    } else {
                        sqe.opcode = IORING_OP_READ;
                    }
#else
                    sqe.opcode = IORING_OP_READ;
#endif
#if defined(IOSQE_FIXED_FILE)
                    if (file_reg_) {
                        sqe.flags |= IOSQE_FIXED_FILE;
                        sqe.fd = 0;
                    } else {
                        sqe.fd = fd;
                    }
#else
                    sqe.fd = fd;
#endif
                    sqe.off = sp.off;
                    sqe.addr = (uint64_t) (uintptr_t) (buf_ptr_ + (size_t) slot * kMaxSpan);
                    sqe.len = sp.len;
                    sqe.user_data = (uint64_t) (uint32_t) slot;
                    sq_array_[idx] = idx;
                    slot_span_[(size_t) slot] = si;
                    ++tail;
                    ++to_submit;
                    ++in_flight;
                }
                if (to_submit > 0) __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);
            }

            // Determine how many completions to wait for: when draining or at full QD, wait for at least 1
            // (batching wait when QD is deep keeps syscall rate minimal while overlapping NVMe with scattering).
            const uint32_t min_complete =
                in_flight > 0 ? (uint32_t) std::min(in_flight, (next_s >= n_spans || cancelling) ? in_flight
                                                                                                  : std::max(1, qd_ / 4))
                              : 0u;
            bool need_enter = (to_submit > 0 || min_complete > 0);
            unsigned enter_flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u;
            uint32_t enter_submit = to_submit;
#if defined(IORING_SQ_NEED_WAKEUP) && defined(IORING_ENTER_SQ_WAKEUP)
            if (sqpoll_) {
                const bool wakeup = (__atomic_load_n(sq_flags_, __ATOMIC_ACQUIRE) & IORING_SQ_NEED_WAKEUP) != 0;
                if (wakeup) enter_flags |= IORING_ENTER_SQ_WAKEUP;
                enter_submit = 0;
                need_enter = wakeup || (min_complete > 0 && (*cq_head_ == __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE)));
            }
#endif
            if (need_enter) {
                for (;;) {
                    const long r = ::syscall(__NR_io_uring_enter, ring_fd_, enter_submit, min_complete, enter_flags, nullptr, 0);
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        ok = false;
                        break;
                    }
                    break;
                }
                if (!ok) break;
            }

            // Reap all available CQEs
            uint32_t chead = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (chead != ctail) {
                const io_uring_cqe& cqe = cqes_[chead & cq_mask_];
                const int slot = (int) (uint32_t) cqe.user_data;
                const int32_t res = cqe.res;
                ++chead;
                if (slot >= 0 && slot < qd_) {
                    const int si = slot_span_[(size_t) slot];
                    slot_span_[(size_t) slot] = -1;
                    --in_flight;
                    uint8_t* ptr = buf_ptr_ + (size_t) slot * kMaxSpan;
                    if (!cancelling && si >= 0) {
                        if (res == (int32_t) spans[si].len) {
                            on_span(si, ptr);
                        } else if (pread_fallback(si, ptr)) {
                            on_span(si, ptr);
                        } else {
                            ok = false;
                        }
                    }
                    free_slots_.push_back(slot);
                }
            }
            __atomic_store_n(cq_head_, chead, __ATOMIC_RELEASE);
        }
        return ok;
#else
        (void) fd; (void) spans; (void) n_spans; (void) on_span; (void) cancel;
        return false;
#endif
    }

    void close_ring() {
#if defined(__linux__)
#if defined(__NR_io_uring_register)
        if (ring_fd_ >= 0) {
#ifdef IORING_UNREGISTER_FILES
            if (file_reg_) (void) ::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_FILES, nullptr, 0);
#endif
#ifdef IORING_UNREGISTER_BUFFERS
            if (buf_reg_) (void) ::syscall(__NR_io_uring_register, ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
#endif
        }
#endif
        if (sqes_) {
            ::munmap(sqes_, sqes_sz_);
            sqes_ = nullptr;
        }
        if (cq_ptr_ && !single_mmap_) {
            ::munmap(cq_ptr_, cq_ring_sz_);
        }
        cq_ptr_ = nullptr;
        if (sq_ptr_) {
            ::munmap(sq_ptr_, sq_ring_sz_);
            sq_ptr_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
#endif
        if (buf_ptr_) {
            std::free(buf_ptr_);
            buf_ptr_ = nullptr;
        }
        buf_bytes_ = 0;
        sq_entries_ = cq_entries_ = 0;
        qd_ = 0;
        want_fixed_ = false;
        buf_reg_ = false;
        file_reg_ = false;
        sqpoll_ = false;
        reg_fd_ = -1;
    }

private:
    int ring_fd_ = -1;
    int qd_ = 0;
    uint32_t sq_entries_ = 0, cq_entries_ = 0;
    size_t sq_ring_sz_ = 0, cq_ring_sz_ = 0, sqes_sz_ = 0;
    bool single_mmap_ = false;
    bool want_fixed_ = false, buf_reg_ = false, file_reg_ = false, sqpoll_ = false;
    int reg_fd_ = -1;
    void* sq_ptr_ = nullptr;
    void* cq_ptr_ = nullptr;
#if defined(__linux__)
    io_uring_sqe* sqes_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
#endif
    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_flags_ = nullptr;
    uint32_t sq_mask_ = 0;
    uint32_t* sq_array_ = nullptr;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t cq_mask_ = 0;
    uint8_t* buf_ptr_ = nullptr;
    size_t buf_bytes_ = 0;
    std::vector<int> slot_span_;
    std::vector<int> free_slots_;
};

// Reusable scratch workspace for one Engram module gather (avoids per-call heap allocations).
struct EgGatherScratch {
    struct Req {
        uint64_t row;
        uint32_t slot;   // t * cols + col
    };
    std::vector<Req> reqs;
    std::vector<EgIoRing::Span> spans;
};

// Gather all T tokens' Engram rows for module `e` using hash-once + deduplication + file-offset sorting +
// same-page coalescing + bounded-QD io_uring (or pread fallback). Bit-for-bit identical to engram_row().
// `tok_win` contains tokens at positions [p0 - hist_len, p0 + T), so position (p0 + t - sft) is at
// index (hist_len + t - sft) when (t - sft) >= -hist_len (otherwise pad).
inline bool eg_gather_module_fast(
    const Engram& eg, int e, const int* tok_win, int hist_len, int T, size_t rb,
    uint64_t eg_file_off, int eg_fd, const uint8_t* eg_table, const uint8_t* eg_scale,
    const std::vector<uint8_t>& eg_col_pinned, bool eg_all_pinned,
    uint8_t* dst_mod, float* dst_valid, float* dst_scale_mod,
    EgIoRing* ring, EgGatherScratch& sc, const std::atomic<bool>* cancel = nullptr,
    maya::opt::EgRowLru* lru = nullptr, bool fg_hush = true)
{
    const int n = eg.ngram, cols = eg.cols();
    const uint64_t* mult = eg.mult.data() + (size_t) e * (size_t) n;
    const uint64_t* primes = eg.primes.data() + (size_t) e * (size_t) cols;
    const uint64_t* offs = eg.offsets.data() + (size_t) e * (size_t) cols;
    auto cid = [&](int tk) -> int64_t {
        return tk < 0 || tk >= eg.vocab ? -1 : (int64_t) eg.token_map[(size_t) tk];
    };
    auto bf16_val = [](const uint8_t* p) -> float {
        uint16_t sb;
        std::memcpy(&sb, p, 2);
        const uint32_t u = (uint32_t) sb << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    const bool can_fd = eg_fd >= 0 && !eg_all_pinned;
    sc.reqs.clear();
    if (can_fd) sc.reqs.reserve((size_t) T * (size_t) cols);

    for (int t = 0; t < T; ++t) {
        if (cancel && (t & 255) == 0 && cancel->load(std::memory_order_relaxed)) return false;
        uint64_t toks[8];
        const int64_t c0 = cid(tok_win[hist_len + t]);
        const bool dead = c0 < 0;
        toks[0] = (uint64_t) (dead ? eg.pad : c0);
        for (int sft = 1; sft < n; ++sft) {
            const int idx = hist_len + t - sft;
            const int64_t c = idx < 0 ? -1 : cid(tok_win[idx]);
            toks[sft] = (uint64_t) (c < 0 ? eg.pad : c);
        }
        uint64_t rolling = toks[0] * mult[0];
        for (int oo = 1; oo < n; ++oo) {
            rolling ^= toks[oo] * mult[oo];
            for (int h = 0; h < eg.heads; ++h) {
                const int col = (oo - 1) * eg.heads + h;
                const uint64_t row = rolling % primes[col] + offs[col];
                const uint32_t slot = (uint32_t) ((size_t) t * (size_t) cols + (size_t) col);
                if (eg_scale != nullptr && dst_scale_mod != nullptr) {
                    dst_scale_mod[slot] = bf16_val(eg_scale + row * 2);
                }
                const bool col_pin = eg_all_pinned || (!eg_col_pinned.empty() &&
                                                       eg_col_pinned[(size_t) e * (size_t) cols + (size_t) col] != 0);
                if (!can_fd || col_pin) {
                    std::memcpy(dst_mod + (size_t) slot * rb, eg_table + row * (uint64_t) rb, rb);
                } else if (lru && lru->enabled() && lru->get(row, dst_mod + (size_t) slot * rb)) {
                    // Fixed-RAM 4-way sharded LRU hit (HY4_EG_LRU_MB): zero NVMe I/O!
                } else {
                    sc.reqs.push_back({row, slot});
                }
            }
        }
        if (e == 0 && dst_valid != nullptr) dst_valid[t] = dead ? 0.0f : 1.0f;
    }

    if (sc.reqs.empty()) return true;
    if (cancel && cancel->load(std::memory_order_relaxed)) return false;

    // 1. Sort by row ascending -> ascending LBA/file-offset order + exact duplicate rows adjacent.
    std::sort(sc.reqs.begin(), sc.reqs.end(), [](const EgGatherScratch::Req& a, const EgGatherScratch::Req& b) {
        return a.row < b.row;
    });

    // 2. Coalesce identical rows and rows falling within the same 4 KiB page (0 extra bytes read from NVMe).
    sc.spans.clear();
    sc.spans.reserve(sc.reqs.size());
    const uint32_t nreq = (uint32_t) sc.reqs.size();
    for (uint32_t i = 0; i < nreq;) {
        const uint64_t lo = eg_file_off + sc.reqs[i].row * (uint64_t) rb;
        uint64_t hi = lo + (uint64_t) rb;
        uint32_t j = i + 1;
        while (j < nreq) {
            const uint64_t nlo = eg_file_off + sc.reqs[j].row * (uint64_t) rb;
            const uint64_t nhi = nlo + (uint64_t) rb;
            // Merge if duplicate/overlapping OR within the same 4 KiB page as the current span end.
            if (nhi - lo <= (uint64_t) EgIoRing::kMaxSpan && (nlo >> 12) <= ((hi - 1) >> 12)) {
                if (nhi > hi) hi = nhi;
                ++j;
            } else {
                break;
            }
        }
        sc.spans.push_back({lo, (uint32_t) (hi - lo), i, j});
        i = j;
    }

    auto scatter = [&](int si, const uint8_t* data) {
        const EgIoRing::Span& sp = sc.spans[(size_t) si];
        uint64_t prev_row = UINT64_MAX;
        for (uint32_t k = sp.r0; k < sp.r1; ++k) {
            const EgGatherScratch::Req& rq = sc.reqs[k];
            const size_t rel = (size_t) ((eg_file_off + rq.row * (uint64_t) rb) - sp.off);
            const uint8_t* src_p = data + rel;
            std::memcpy(dst_mod + (size_t) rq.slot * rb, src_p, rb);
            if (lru && lru->enabled() && rq.row != prev_row) {
                lru->put(rq.row, src_p);
                prev_row = rq.row;
            }
        }
    };

    // HUSH gate (HY4_HUSH=1): foreground reads signal background prefetchers to yield;
    // background prefetchers pause briefly while foreground NVMe reads are in flight.
    if (!fg_hush) maya::opt::hush_yield_bg(cancel, 200);
    maya::opt::HushGuard hush_fg(fg_hush);

    // 3. Issue bounded-QD io_uring reads (fast path) or sorted pread fallback.
    if (ring && ring->ready()) {
        if (ring->read_spans(eg_fd, sc.spans.data(), (int) sc.spans.size(), scatter, cancel)) {
            return !(cancel && cancel->load(std::memory_order_relaxed));
        }
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
    }

#if defined(__linux__)
    // Fallback: sorted pread (multi-threaded for large prompt chunks, inline for small token windows)
    const int nsp = (int) sc.spans.size();
    auto do_range = [&](int a, int b) {
        uint8_t tmp[EgIoRing::kMaxSpan];
        for (int si = a; si < b; ++si) {
            if (cancel && (si & 63) == 0 && cancel->load(std::memory_order_relaxed)) return;
            const EgIoRing::Span& sp = sc.spans[(size_t) si];
            size_t got = 0;
            bool rd_ok = true;
            while (got < sp.len) {
                const ssize_t r = ::pread(eg_fd, tmp + got, sp.len - got, (off_t) (sp.off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    rd_ok = false;
                    break;
                }
                if (r == 0) {
                    rd_ok = false;
                    break;
                }
                got += (size_t) r;
            }
            if (rd_ok) {
                scatter(si, tmp);
            } else {
                // Ultimate fallback: direct mmap read
                for (uint32_t k = sp.r0; k < sp.r1; ++k) {
                    const EgGatherScratch::Req& rq = sc.reqs[k];
                    std::memcpy(dst_mod + (size_t) rq.slot * rb, eg_table + rq.row * (uint64_t) rb, rb);
                }
            }
        }
    };
    if (nsp >= 256) {
        const int nt = 8;
        std::vector<std::thread> th;
        th.reserve((size_t) nt);
        const int per = (nsp + nt - 1) / nt;
        for (int w = 0; w < nt; ++w) {
            const int a = w * per, b = std::min(nsp, a + per);
            if (a < b) th.emplace_back(do_range, a, b);
        }
        for (auto& t : th) t.join();
    } else {
        do_range(0, nsp);
    }
    return !(cancel && cancel->load(std::memory_order_relaxed));
#else
    for (const EgGatherScratch::Req& rq : sc.reqs) {
        std::memcpy(dst_mod + (size_t) rq.slot * rb, eg_table + rq.row * (uint64_t) rb, rb);
    }
    return true;
#endif
}

}  // namespace hy4
