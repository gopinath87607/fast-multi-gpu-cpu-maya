// engine/src/nemochonk/nc_direct_io.hpp - Portable Linux O_DIRECT aligned file I/O + CRC32C integrity helpers.
// Used for:
//   1. STRATA_NC_ODIRECT=1 page-cache-free Safetensors/GGUF tensor reads on Linux NVMe.
//   2. 5-tier Hybrid Radix Cache NVMe session checkpoint spillover with CRC32C + checkpoint identity header.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Inspired by LocalMaxxer O_DIRECT NVMe paging (MIT) and NimbleChonk ChonkStream CRC32C session safety (MIT).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// ---- Castagnoli CRC32C (polynomial 0x82F63B78, bit-reflected) ----
inline uint32_t nc_crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const uint32_t* table = []() -> const uint32_t* {
        static uint32_t tbl[256];
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            tbl[i] = c;
        }
        return tbl;
    }();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

inline uint32_t nc_crc32c(const void* data, size_t len) noexcept {
    return nc_crc32c_update(0u, data, len);
}

// Page-aligned RAII buffer for O_DIRECT transfers.
struct AlignedDirectBuf {
    uint8_t* ptr = nullptr;
    size_t   cap = 0;

    AlignedDirectBuf() = default;
    ~AlignedDirectBuf() { reset(); }
    AlignedDirectBuf(const AlignedDirectBuf&) = delete;
    AlignedDirectBuf& operator=(const AlignedDirectBuf&) = delete;

    void reset() noexcept {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(size_t bytes, size_t align = 4096u) noexcept {
        if (bytes <= cap && ptr != nullptr) return true;
        reset();
        const size_t alloc_sz = (bytes + align - 1u) & ~(align - 1u);
#if defined(_WIN32)
        ptr = static_cast<uint8_t*>(_aligned_malloc(alloc_sz, align));
        if (!ptr) return false;
#else
        void* p = nullptr;
        if (::posix_memalign(&p, align, alloc_sz) != 0 || !p) return false;
        ptr = static_cast<uint8_t*>(p);
#endif
        cap = alloc_sz;
        return true;
    }
};

// Thread-safe positional O_DIRECT reader with automatic buffered fallback.
inline bool nc_direct_pread_aligned(int fd, uint64_t file_size, uint64_t offset,
                                    void* dst, size_t nbytes, bool is_odirect,
                                    std::string& err) {
    if (nbytes == 0) return true;
#if !defined(_WIN32)
    if (!is_odirect) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                err = "pread failed (errno=" + std::to_string(errno) + ")";
                return false;
            }
            done += (size_t)r;
        }
        return true;
    }

    // O_DIRECT path: align [offset, offset+nbytes) to 4096-byte sectors via thread-local bounce buffer.
    constexpr size_t kAlign = 4096u;
    constexpr size_t kChunk = 4u << 20; // 4 MiB aligned chunks
    thread_local AlignedDirectBuf bounce;
    if (!bounce.ensure(kChunk + 2u * kAlign, kAlign)) {
        err = "O_DIRECT bounce allocation failed";
        return false;
    }

    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t cur_off = offset;
    size_t rem = nbytes;
    while (rem > 0) {
        const uint64_t aligned_off = cur_off & ~uint64_t(kAlign - 1u);
        const size_t lead = (size_t)(cur_off - aligned_off);
        const size_t want_from_chunk = std::min(rem, kChunk);
        size_t read_len = (lead + want_from_chunk + kAlign - 1u) & ~(kAlign - 1u);
        if (file_size > 0 && aligned_off + read_len > file_size) {
            // Final partial sector at EOF: O_DIRECT returns exact bytes up to EOF.
            const uint64_t rem_file = (file_size > aligned_off) ? (file_size - aligned_off) : 0ULL;
            if (rem_file < lead + want_from_chunk) {
                err = "O_DIRECT read past EOF";
                return false;
            }
        }
        ssize_t got = -1;
        for (;;) {
            got = ::pread(fd, bounce.ptr, read_len, (off_t)aligned_off);
            if (got < 0 && errno == EINTR) continue;
            break;
        }
        if (got < 0) {
            err = "O_DIRECT pread failed (errno=" + std::to_string(errno) + ")";
            return false;
        }
        if ((size_t)got < lead + want_from_chunk) {
            err = "O_DIRECT short read (" + std::to_string(got) + " < " +
                  std::to_string(lead + want_from_chunk) + ")";
            return false;
        }
        std::memcpy(out, bounce.ptr + lead, want_from_chunk);
        out += want_from_chunk;
        cur_off += want_from_chunk;
        rem -= want_from_chunk;
    }
    return true;
#else
    (void)fd; (void)file_size; (void)offset; (void)dst; (void)is_odirect;
    err = "nc_direct_pread_aligned unsupported on Win32 fd";
    return false;
#endif
}

// Open read-only fd with optional O_DIRECT (silently falls back to buffered O_RDONLY if FS rejects O_DIRECT).
inline int nc_open_ro_maybe_direct(const std::string& path, bool want_odirect, bool& out_is_odirect) noexcept {
    out_is_odirect = false;
#if !defined(_WIN32)
#if defined(O_DIRECT)
    if (want_odirect) {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            out_is_odirect = true;
            return fd;
        }
    }
#endif
    return ::open(path.c_str(), O_RDONLY);
#else
    (void)path; (void)want_odirect;
    return -1;
#endif
}

// ---- Page-aligned CRC32C NVMe checkpoint file format (for 5-tier Hybrid Radix Cache) ----
struct NcDirectDiskHeader {
    char     magic[8];          // "NCRDX001"
    uint32_t version;           // 1
    uint32_t header_crc32c;     // CRC32C of bytes [0..sizeof) with header_crc32c zeroed
    uint64_t ckpt_id;           // model + quant + KV-format fingerprint
    uint64_t payload_bytes;     // exact payload length in bytes
    uint32_t payload_crc32c;    // CRC32C of payload[0..payload_bytes)
    uint32_t flags;             // reserved (0)
    uint64_t aux_meta[4];       // optional caller metadata (e.g. token count, hash, timestamp)
};
static_assert(sizeof(NcDirectDiskHeader) <= 4096u, "Header must fit in one 4 KiB page");

inline constexpr size_t kNcDirectHeaderPageBytes = 4096u;

inline bool nc_direct_write_crc32c_file(const std::string& path,
                                        const void* payload,
                                        size_t payload_bytes,
                                        uint64_t ckpt_id,
                                        std::string& err,
                                        bool want_odirect = true,
                                        const uint64_t aux_meta[4] = nullptr) {
#if !defined(_WIN32)
    constexpr size_t kAlign = kNcDirectHeaderPageBytes;
    const std::string tmp_path = path + ".tmp";

    bool used_direct = false;
    int fd = -1;
#if defined(O_DIRECT)
    if (want_odirect) {
        fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd >= 0) used_direct = true;
    }
#endif
    if (fd < 0) {
        fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            err = "open failed for " + tmp_path + " (errno=" + std::to_string(errno) + ")";
            return false;
        }
    }

    NcDirectDiskHeader hdr{};
    std::memcpy(hdr.magic, "NCRDX001", 8);
    hdr.version = 1u;
    hdr.header_crc32c = 0u;
    hdr.ckpt_id = ckpt_id;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.payload_crc32c = (payload && payload_bytes > 0) ? nc_crc32c(payload, payload_bytes) : 0u;
    hdr.flags = 0u;
    if (aux_meta) {
        for (int i = 0; i < 4; ++i) hdr.aux_meta[i] = aux_meta[i];
    }
    hdr.header_crc32c = nc_crc32c(&hdr, sizeof(hdr));

    AlignedDirectBuf page;
    constexpr size_t kChunk = 4u << 20;
    if (!page.ensure(kChunk, kAlign)) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        err = "aligned write buffer allocation failed";
        return false;
    }

    auto write_all = [&](const uint8_t* src, size_t n) -> bool {
        size_t done = 0;
        while (done < n) {
            ssize_t w = ::write(fd, src + done, n - done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                err = "write failed on " + tmp_path + " (errno=" + std::to_string(errno) + ")";
                return false;
            }
            done += (size_t)w;
        }
        return true;
    };

    // Write 4 KiB header page
    std::memset(page.ptr, 0, kAlign);
    std::memcpy(page.ptr, &hdr, sizeof(hdr));
    if (!write_all(page.ptr, kAlign)) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }

    // Write payload in aligned chunks (pad final sector if O_DIRECT, then ftruncate to exact size)
    const uint8_t* p = static_cast<const uint8_t*>(payload);
    size_t rem = payload_bytes;
    while (rem > 0) {
        const size_t n = std::min(rem, kChunk);
        std::memcpy(page.ptr, p, n);
        size_t wn = n;
        if (used_direct && (n & (kAlign - 1u)) != 0u) {
            wn = (n + kAlign - 1u) & ~(kAlign - 1u);
            std::memset(page.ptr + n, 0, wn - n);
        }
        if (!write_all(page.ptr, wn)) {
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        p += n;
        rem -= n;
    }

    // Truncate back to exact header + payload size (safe with O_DIRECT on Linux)
    if (used_direct && (payload_bytes & (kAlign - 1u)) != 0u) {
        int tr_rc = ::ftruncate(fd, (off_t)(kAlign + payload_bytes));
        (void)tr_rc;
    }
    ::close(fd);

    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        err = "rename failed: " + tmp_path + " -> " + path;
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
#else
    (void)want_odirect;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "fopen wb failed: " + path; return false; }
    NcDirectDiskHeader hdr{};
    std::memcpy(hdr.magic, "NCRDX001", 8);
    hdr.version = 1u;
    hdr.ckpt_id = ckpt_id;
    hdr.payload_bytes = (uint64_t)payload_bytes;
    hdr.payload_crc32c = (payload && payload_bytes > 0) ? nc_crc32c(payload, payload_bytes) : 0u;
    if (aux_meta) {
        for (int i = 0; i < 4; ++i) hdr.aux_meta[i] = aux_meta[i];
    }
    hdr.header_crc32c = nc_crc32c(&hdr, sizeof(hdr));
    std::vector<uint8_t> hpage(kNcDirectHeaderPageBytes, 0u);
    std::memcpy(hpage.data(), &hdr, sizeof(hdr));
    bool ok = (std::fwrite(hpage.data(), 1, hpage.size(), f) == hpage.size());
    if (ok && payload_bytes > 0) ok = (std::fwrite(payload, 1, payload_bytes, f) == payload_bytes);
    std::fclose(f);
    if (!ok) err = "fwrite failed: " + path;
    return ok;
#endif
}

inline bool nc_direct_peek_crc32c_header(const std::string& path,
                                         NcDirectDiskHeader& hdr_out,
                                         std::string& err,
                                         bool want_odirect = true) {
#if !defined(_WIN32)
    bool is_od = false;
    int fd = nc_open_ro_maybe_direct(path, want_odirect, is_od);
    if (fd < 0) {
        err = "cannot open checkpoint: " + path;
        return false;
    }
    struct stat st{};
    const uint64_t fsz = (::fstat(fd, &st) == 0 && st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
    if (fsz < kNcDirectHeaderPageBytes) {
        ::close(fd);
        err = "checkpoint truncated (<4 KiB): " + path;
        return false;
    }
    std::vector<uint8_t> hbuf(sizeof(NcDirectDiskHeader));
    bool ok = nc_direct_pread_aligned(fd, fsz, 0, hbuf.data(), hbuf.size(), is_od, err);
    ::close(fd);
    if (!ok) return false;
#else
    (void)want_odirect;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open checkpoint: " + path; return false; }
    std::vector<uint8_t> hbuf(sizeof(NcDirectDiskHeader));
    bool ok = (std::fread(hbuf.data(), 1, hbuf.size(), f) == hbuf.size());
    std::fclose(f);
    if (!ok) { err = "truncated checkpoint header: " + path; return false; }
#endif
    std::memcpy(&hdr_out, hbuf.data(), sizeof(NcDirectDiskHeader));
    if (std::memcmp(hdr_out.magic, "NCRDX001", 8) != 0 || hdr_out.version != 1u) {
        err = "invalid checkpoint magic/version in " + path;
        return false;
    }
    const uint32_t saved_crc = hdr_out.header_crc32c;
    NcDirectDiskHeader tmp = hdr_out;
    tmp.header_crc32c = 0u;
    if (nc_crc32c(&tmp, sizeof(tmp)) != saved_crc) {
        err = "checkpoint header CRC32C mismatch in " + path;
        return false;
    }
    return true;
}

inline bool nc_direct_read_crc32c_file(const std::string& path,
                                       uint64_t expected_ckpt_id,
                                       std::vector<uint8_t>& payload_out,
                                       std::string& err,
                                       bool want_odirect = true,
                                       NcDirectDiskHeader* hdr_out = nullptr) {
    NcDirectDiskHeader hdr{};
    if (!nc_direct_peek_crc32c_header(path, hdr, err, want_odirect)) return false;
    if (expected_ckpt_id != 0ULL && hdr.ckpt_id != expected_ckpt_id) {
        err = "checkpoint identity mismatch (file=" + std::to_string(hdr.ckpt_id) +
              " expected=" + std::to_string(expected_ckpt_id) + ")";
        return false;
    }
    payload_out.resize((size_t)hdr.payload_bytes);
    if (hdr.payload_bytes > 0) {
#if !defined(_WIN32)
        bool is_od = false;
        int fd = nc_open_ro_maybe_direct(path, want_odirect, is_od);
        if (fd < 0) {
            err = "cannot open checkpoint: " + path;
            return false;
        }
        struct stat st{};
        const uint64_t fsz = (::fstat(fd, &st) == 0 && st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
        bool ok = nc_direct_pread_aligned(
            fd, fsz, kNcDirectHeaderPageBytes, payload_out.data(), payload_out.size(), is_od, err);
        ::close(fd);
        if (!ok) return false;
#else
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open checkpoint: " + path; return false; }
        std::fseek(f, (long)kNcDirectHeaderPageBytes, SEEK_SET);
        bool ok = (std::fread(payload_out.data(), 1, payload_out.size(), f) == payload_out.size());
        std::fclose(f);
        if (!ok) { err = "truncated checkpoint payload: " + path; return false; }
#endif
        const uint32_t got_crc = nc_crc32c(payload_out.data(), payload_out.size());
        if (got_crc != hdr.payload_crc32c) {
            payload_out.clear();
            err = "checkpoint payload CRC32C mismatch in " + path;
            return false;
        }
    }
    if (hdr_out) *hdr_out = hdr;
    return true;
}

}  // namespace strata::nemochonk
