// engine/src/nemochonk/nc_safetensors.hpp - Fast multi-shard safetensors reader reusing Strata safetensors_lite.hpp.
#pragma once

#include "safetensors_lite.hpp"
#include "nc_direct_io.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct TensorLoc {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t abs_offset = 0;  // byte offset from start of shard file
    uint64_t nbytes = 0;
};

struct SafetensorsDir {
    std::string dir;
    std::vector<std::string> shard_paths;
    std::vector<int> shard_fds;  // persistent read-only fds for fast thread-safe pread()
    std::vector<uint64_t> shard_sizes;
    std::vector<uint8_t> shard_odirect;
    std::unordered_map<std::string, TensorLoc> tensors;
    bool auto_dontneed = false;

    SafetensorsDir() = default;
    ~SafetensorsDir() { close(); }
    SafetensorsDir(const SafetensorsDir&) = delete;
    SafetensorsDir& operator=(const SafetensorsDir&) = delete;

    void drop_page_cache() const {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        for (int fd : shard_fds) {
            if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
    }

    void close() {
        if (auto_dontneed) drop_page_cache();
#if !defined(_WIN32)
        for (int fd : shard_fds) {
            if (fd >= 0) ::close(fd);
        }
#endif
        shard_fds.clear();
        shard_sizes.clear();
        shard_odirect.clear();
        shard_paths.clear();
        tensors.clear();
        auto_dontneed = false;
    }

    bool open(const std::string& model_dir, std::string& err) {
        close();
        dir = model_dir;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            err = "model path is not a directory: " + dir;
            return false;
        }
        std::vector<std::string> files;
        for (auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            std::string fn = ent.path().filename().string();
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                files.push_back(ent.path().string());
            }
        }
        if (files.empty()) {
            err = "no .safetensors files in " + dir;
            return false;
        }
        std::sort(files.begin(), files.end());
        shard_paths = std::move(files);
        shard_fds.assign(shard_paths.size(), -1);
        shard_sizes.assign(shard_paths.size(), 0);
        shard_odirect.assign(shard_paths.size(), 0);
        tensors.reserve(80000);
        uint64_t total_shard_bytes = 0;
        const bool want_odirect = []() {
            const char* e = std::getenv("STRATA_NC_ODIRECT");
            return e != nullptr && std::atoi(e) != 0;
        }();

        for (size_t s = 0; s < shard_paths.size(); ++s) {
            std::error_code sz_ec;
            uint64_t fsz = fs::file_size(shard_paths[s], sz_ec);
            if (!sz_ec) {
                shard_sizes[s] = fsz;
                total_shard_bytes += fsz;
            }
            strata::image::StFile st;
            std::string serr = strata::image::st_read_header(shard_paths[s], st);
            if (!serr.empty()) {
                err = "safetensors header error (" + shard_paths[s] + "): " + serr;
                close();
                return false;
            }
#if !defined(_WIN32)
            bool is_od = false;
            int fd = nc_open_ro_maybe_direct(shard_paths[s], want_odirect, is_od);
            if (fd < 0) {
                err = "cannot open shard: " + shard_paths[s];
                close();
                return false;
            }
            shard_fds[s] = fd;
            shard_odirect[s] = is_od ? 1 : 0;
#endif
            for (const auto& kv : st.tensors) {
                TensorLoc loc;
                loc.shard_idx = (int)s;
                loc.dtype = kv.second.dtype;
                loc.shape = kv.second.shape;
                loc.abs_offset = st.data_start + kv.second.begin;
                loc.nbytes = kv.second.end - kv.second.begin;
                tensors.emplace(kv.first, std::move(loc));
            }
        }
#if !defined(_WIN32)
        const char* dn_env = std::getenv("STRATA_NC_DONTNEED");
        if (dn_env != nullptr) {
            auto_dontneed = (std::atoi(dn_env) != 0);
        } else {
            long pages = ::sysconf(_SC_PHYS_PAGES);
            long pg_sz = ::sysconf(_SC_PAGESIZE);
            uint64_t phys_bytes = (pages > 0 && pg_sz > 0) ? (uint64_t)pages * (uint64_t)pg_sz : 0ULL;
            auto_dontneed = (phys_bytes > 0ULL && total_shard_bytes * 2ULL > phys_bytes);
        }
#endif
        return true;
    }

    const TensorLoc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(const TensorLoc& loc, void* dst, size_t expected_bytes, std::string& err) const {
        if (loc.nbytes != expected_bytes) {
            err = "size mismatch: got " + std::to_string(loc.nbytes) + " expected " + std::to_string(expected_bytes);
            return false;
        }
#if !defined(_WIN32)
        int fd = shard_fds[(size_t)loc.shard_idx];
        const bool is_od = ((size_t)loc.shard_idx < shard_odirect.size()) && (shard_odirect[(size_t)loc.shard_idx] != 0);
        const uint64_t fsz = ((size_t)loc.shard_idx < shard_sizes.size()) ? shard_sizes[(size_t)loc.shard_idx] : 0ULL;
        if (!nc_direct_pread_aligned(fd, fsz, loc.abs_offset, dst, expected_bytes, is_od, err)) {
            err = shard_paths[(size_t)loc.shard_idx] + ": " + err;
            return false;
        }
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (!is_od && auto_dontneed && expected_bytes >= (1u << 20)) {
            (void)::posix_fadvise(fd, (off_t)loc.abs_offset, (off_t)expected_bytes, POSIX_FADV_DONTNEED);
        }
#endif
        return true;
#else
        FILE* f = std::fopen(shard_paths[(size_t)loc.shard_idx].c_str(), "rb");
        if (!f) { err = "fopen failed"; return false; }
        if (_fseeki64(f, (long long)loc.abs_offset, SEEK_SET) != 0) { std::fclose(f); err = "seek failed"; return false; }
        size_t got = std::fread(dst, 1, expected_bytes, f);
        std::fclose(f);
        if (got != expected_bytes) { err = "short fread"; return false; }
        return true;
#endif
    }

    bool read_named_raw(const std::string& name, void* dst, size_t expected_bytes, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) {
            err = "missing tensor: " + name;
            return false;
        }
        if (!read_into(*loc, dst, expected_bytes, err)) {
            err = name + ": " + err;
            return false;
        }
        return true;
    }

    bool read_as_f32(const std::string& name, std::vector<float>& out, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        out.resize(expected_elems);
        if (loc->dtype == "F32") {
            return read_into(*loc, out.data(), expected_elems * sizeof(float), err);
        } else if (loc->dtype == "BF16") {
            std::vector<uint16_t> raw(expected_elems);
            if (!read_into(*loc, raw.data(), expected_elems * sizeof(uint16_t), err)) return false;
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return true;
        } else {
            err = name + ": unsupported dtype for f32 load: " + loc->dtype;
            return false;
        }
    }

    bool read_bf16(const std::string& name, void* dst, size_t expected_elems, std::string& err) const {
        const TensorLoc* loc = find(name);
        if (!loc) { err = "missing tensor: " + name; return false; }
        if (loc->dtype == "BF16") {
            return read_into(*loc, dst, expected_elems * 2, err);
        }
        if (loc->dtype == "F32") {
            std::vector<float> f32(expected_elems);
            if (!read_into(*loc, f32.data(), expected_elems * 4, err)) return false;
            auto* out = static_cast<uint16_t*>(dst);
            for (size_t i = 0; i < expected_elems; ++i) {
                uint32_t u;
                std::memcpy(&u, &f32[i], 4);
                uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
                out[i] = static_cast<uint16_t>((u + round_bias) >> 16);
            }
            return true;
        }
        err = name + ": expected BF16/F32, got " + loc->dtype;
        return false;
    }
};

}  // namespace strata::nemochonk
