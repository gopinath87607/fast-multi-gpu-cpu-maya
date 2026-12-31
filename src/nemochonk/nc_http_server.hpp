// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_radix_cache.hpp"
#include "nc_spec.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#  include <arpa/inet.h>
#  include <dlfcn.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <signal.h>
#  include <spawn.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#  include <cuda_runtime.h>
extern char** environ;
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
#endif

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string web_dir;
    bool open_browser = false;
    std::string default_reasoning_effort = "max";
    float default_temp = 1.0f;
    float default_top_p = 1.0f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    int default_max_tokens = 0; // 0 = unlimited up to remaining context window
};

#ifndef _WIN32
struct NcNvmlGpuRead {
    bool valid = false;
    std::string name;
    int util = 0;
    double power = 0.0;
    double power_limit = 0.0;
    int temp = 0;
    int pcie_gen = 0;
    int pcie_gen_max = 0;
    int pcie_width = 0;
    double pcie_rx_mb = -1.0;
    uint64_t mem_used = 0;
    uint64_t mem_total = 0;
};

class NcNvmlMonitor {
    struct nvmlUtilization_t { unsigned int gpu; unsigned int memory; };
    struct nvmlMemory_t { unsigned long long total; unsigned long long free; unsigned long long used; };
    using nvmlDevice_t = void*;
    void* lib_ = nullptr;
    bool ready_ = false;
    mutable std::mutex nvml_mu_;
    std::vector<nvmlDevice_t> devs_;
    std::vector<std::string> names_;
    std::vector<int> max_gen_;
    int (*pInit_)() = nullptr;
    int (*pByPci_)(const char*, nvmlDevice_t*) = nullptr;
    int (*pName_)(nvmlDevice_t, char*, unsigned int) = nullptr;
    int (*pUtil_)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
    int (*pPower_)(nvmlDevice_t, unsigned int*) = nullptr;
    int (*pPowerLim_)(nvmlDevice_t, unsigned int*) = nullptr;
    int (*pTemp_)(nvmlDevice_t, int, unsigned int*) = nullptr;
    int (*pMem_)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
    int (*pPcieGen_)(nvmlDevice_t, unsigned int*) = nullptr;
    int (*pPcieGenMax_)(nvmlDevice_t, unsigned int*) = nullptr;
    int (*pPcieWidth_)(nvmlDevice_t, unsigned int*) = nullptr;
    int (*pPcieThroughput_)(nvmlDevice_t, int, unsigned int*) = nullptr;
public:
    void init(const std::vector<int>& gpu_ids) {
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib_) return;
        pInit_      = reinterpret_cast<decltype(pInit_)>(dlsym(lib_, "nvmlInit_v2"));
        pByPci_     = reinterpret_cast<decltype(pByPci_)>(dlsym(lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
        pName_      = reinterpret_cast<decltype(pName_)>(dlsym(lib_, "nvmlDeviceGetName"));
        pUtil_      = reinterpret_cast<decltype(pUtil_)>(dlsym(lib_, "nvmlDeviceGetUtilizationRates"));
        pPower_     = reinterpret_cast<decltype(pPower_)>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        pPowerLim_  = reinterpret_cast<decltype(pPowerLim_)>(dlsym(lib_, "nvmlDeviceGetEnforcedPowerLimit"));
        pTemp_      = reinterpret_cast<decltype(pTemp_)>(dlsym(lib_, "nvmlDeviceGetTemperature"));
        pMem_       = reinterpret_cast<decltype(pMem_)>(dlsym(lib_, "nvmlDeviceGetMemoryInfo"));
        pPcieGen_   = reinterpret_cast<decltype(pPcieGen_)>(dlsym(lib_, "nvmlDeviceGetCurrPcieLinkGeneration"));
        pPcieGenMax_= reinterpret_cast<decltype(pPcieGenMax_)>(dlsym(lib_, "nvmlDeviceGetMaxPcieLinkGeneration"));
        pPcieWidth_ = reinterpret_cast<decltype(pPcieWidth_)>(dlsym(lib_, "nvmlDeviceGetCurrPcieLinkWidth"));
        pPcieThroughput_ = reinterpret_cast<decltype(pPcieThroughput_)>(dlsym(lib_, "nvmlDeviceGetPcieThroughput"));
        if (!pInit_ || !pByPci_ || pInit_() != 0) return;
        devs_.resize(gpu_ids.size(), nullptr);
        names_.resize(gpu_ids.size());
        max_gen_.assign(gpu_ids.size(), 0);
        for (size_t i = 0; i < gpu_ids.size(); ++i) {
            char pci[32] = {};
            if (cudaDeviceGetPCIBusId(pci, sizeof(pci), gpu_ids[i]) == cudaSuccess) {
                nvmlDevice_t h = nullptr;
                if (pByPci_(pci, &h) == 0 && h) {
                    devs_[i] = h;
                    char nm[96] = {};
                    if (pName_ && pName_(h, nm, sizeof(nm)) == 0) names_[i] = nm;
                    unsigned int mg = 0;
                    if (pPcieGenMax_ && pPcieGenMax_(h, &mg) == 0) max_gen_[i] = (int)mg;
                }
            }
        }
        ready_ = true;
    }
    ~NcNvmlMonitor() { if (lib_) dlclose(lib_); }
    std::string combined_names() const {
        std::string out;
        for (size_t i = 0; i < names_.size(); ++i) {
            if (i) out += " + ";
            out += names_[i].empty() ? ("GPU " + std::to_string(i)) : names_[i];
        }
        return out;
    }
    std::vector<NcNvmlGpuRead> sample() const {
        std::lock_guard<std::mutex> lk(nvml_mu_);
        std::vector<NcNvmlGpuRead> out(devs_.size());
        if (!ready_) return out;
        for (size_t i = 0; i < devs_.size(); ++i) {
            nvmlDevice_t h = devs_[i];
            if (!h) continue;
            auto& r = out[i];
            r.valid = true;
            r.name = names_[i];
            r.pcie_gen_max = max_gen_[i];
            nvmlUtilization_t u{};
            if (pUtil_ && pUtil_(h, &u) == 0) r.util = (int)u.gpu;
            unsigned int v = 0;
            if (pPower_ && pPower_(h, &v) == 0) r.power = (double)v / 1000.0;
            if (pPowerLim_ && pPowerLim_(h, &v) == 0) r.power_limit = (double)v / 1000.0;
            if (pTemp_ && pTemp_(h, 0, &v) == 0) r.temp = (int)v;
            if (pPcieGen_ && pPcieGen_(h, &v) == 0) r.pcie_gen = (int)v;
            if (pPcieWidth_ && pPcieWidth_(h, &v) == 0) r.pcie_width = (int)v;
            // NVML_PCIE_UTIL_RX_BYTES = 1 (KB/s -> MB/s)
            if (pPcieThroughput_ && pPcieThroughput_(h, 1, &v) == 0) r.pcie_rx_mb = (double)v / 1024.0;
            nvmlMemory_t mem{};
            if (pMem_ && pMem_(h, &mem) == 0) { r.mem_total = (uint64_t)mem.total; r.mem_used = (uint64_t)mem.used; }
        }
        return out;
    }
};

struct NcHostRead {
    double cpu_pct = -1.0;
    double cpu_temp = -1.0;
    uint64_t ram_total = 0;
    uint64_t ram_used = 0;
    double disk_read_mb = -1.0;
    double disk_write_mb = -1.0;
};

class NcHostMonitor {
    std::string cpu_name_;
    int cores_ = 0;
    int threads_ = 0;
    bool have_cpu_ = false;
    uint64_t prev_idle_ = 0;
    uint64_t prev_total_ = 0;
    bool have_disk_ = false;
    uint64_t prev_r_sec_ = 0;
    uint64_t prev_w_sec_ = 0;
    std::chrono::steady_clock::time_point prev_disk_tp_{};
    std::vector<std::string> temp_files_;

    static bool is_whole_disk(const std::string& dev) {
        if (dev.rfind("nvme", 0) == 0) return dev.find('p') == std::string::npos && dev.find('n') != std::string::npos;
        if (dev.size() >= 3 && (dev.rfind("sd", 0) == 0 || dev.rfind("vd", 0) == 0 || dev.rfind("hd", 0) == 0)) {
            return !std::isdigit((unsigned char)dev.back());
        }
        return false;
    }

public:
    void init() {
        threads_ = (int)std::thread::hardware_concurrency();
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        int phys_id = -1, core_id = -1;
        std::vector<std::pair<int, int>> seen_cores;
        while (std::getline(f, line)) {
            if (cpu_name_.empty() && line.rfind("model name", 0) == 0) {
                auto p = line.find(':');
                if (p != std::string::npos) {
                    std::string v = line.substr(p + 1);
                    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                    cpu_name_ = v;
                }
            } else if (line.rfind("physical id", 0) == 0) {
                auto p = line.find(':');
                if (p != std::string::npos) phys_id = std::atoi(line.c_str() + p + 1);
            } else if (line.rfind("core id", 0) == 0) {
                auto p = line.find(':');
                if (p != std::string::npos) core_id = std::atoi(line.c_str() + p + 1);
            } else if (line.empty()) {
                if (phys_id >= 0 && core_id >= 0) {
                    std::pair<int, int> k{phys_id, core_id};
                    if (std::find(seen_cores.begin(), seen_cores.end(), k) == seen_cores.end()) seen_cores.push_back(k);
                }
                phys_id = core_id = -1;
            }
        }
        if (phys_id >= 0 && core_id >= 0) {
            std::pair<int, int> k{phys_id, core_id};
            if (std::find(seen_cores.begin(), seen_cores.end(), k) == seen_cores.end()) seen_cores.push_back(k);
        }
        cores_ = seen_cores.empty() ? threads_ : (int)seen_cores.size();

        // Discover CPU hwmon / thermal_zone sensors once.
        std::error_code ec;
        if (std::filesystem::is_directory("/sys/class/hwmon", ec)) {
            for (const auto& entry : std::filesystem::directory_iterator("/sys/class/hwmon", ec)) {
                std::ifstream nf(entry.path() / "name");
                std::string nm;
                if (!std::getline(nf, nm)) continue;
                if (nm == "coretemp" || nm == "k10temp" || nm == "zenpower" || nm == "cpu_thermal") {
                    for (const auto& fe : std::filesystem::directory_iterator(entry.path(), ec)) {
                        std::string fn = fe.path().filename().string();
                        if (fn.rfind("temp", 0) == 0 && fn.size() > 6 && fn.compare(fn.size() - 6, 6, "_input") == 0) {
                            temp_files_.push_back(fe.path().string());
                        }
                    }
                }
            }
        }
        if (temp_files_.empty() && std::filesystem::is_directory("/sys/class/thermal", ec)) {
            for (const auto& entry : std::filesystem::directory_iterator("/sys/class/thermal", ec)) {
                std::ifstream tf(entry.path() / "type");
                std::string tp;
                if (std::getline(tf, tp) && (tp == "x86_pkg_temp" || tp.find("cpu") != std::string::npos)) {
                    auto p = entry.path() / "temp";
                    if (std::filesystem::is_regular_file(p, ec)) temp_files_.push_back(p.string());
                }
            }
        }
        (void)sample();
    }

    const std::string& cpu_name() const { return cpu_name_; }
    int cores() const { return cores_; }
    int threads() const { return threads_; }

    NcHostRead sample() {
        NcHostRead r;
        // 1. CPU %
        {
            std::ifstream f("/proc/stat");
            std::string tag;
            uint64_t u = 0, n = 0, s = 0, id = 0, iw = 0, irq = 0, sirq = 0, st = 0;
            if (f >> tag >> u >> n >> s >> id >> iw >> irq >> sirq >> st && tag == "cpu") {
                uint64_t idle = id + iw;
                uint64_t tot = u + n + s + id + iw + irq + sirq + st;
                if (have_cpu_ && tot > prev_total_) {
                    double dt = (double)(tot - prev_total_);
                    double di = (double)(idle >= prev_idle_ ? idle - prev_idle_ : 0);
                    r.cpu_pct = std::clamp(100.0 * (dt - di) / dt, 0.0, 100.0);
                }
                prev_idle_ = idle;
                prev_total_ = tot;
                have_cpu_ = true;
            }
        }
        // 2. RAM (MemTotal - MemAvailable)
        {
            std::ifstream f("/proc/meminfo");
            std::string k;
            uint64_t val = 0;
            std::string unit;
            uint64_t mem_tot = 0, mem_avail = 0;
            while (f >> k >> val >> unit) {
                if (k == "MemTotal:") mem_tot = val * 1024ull;
                else if (k == "MemAvailable:") mem_avail = val * 1024ull;
                if (mem_tot && mem_avail) break;
            }
            if (mem_tot > 0) {
                r.ram_total = mem_tot;
                r.ram_used = (mem_tot > mem_avail) ? (mem_tot - mem_avail) : 0;
            }
        }
        // 3. CPU temperature (hottest sensor)
        {
            double best = -1.0;
            for (const auto& tf : temp_files_) {
                std::ifstream f(tf);
                long mv = 0;
                if (f >> mv && mv > 0) {
                    double c = (mv > 1000) ? ((double)mv / 1000.0) : (double)mv;
                    if (c > 0.0 && c < 130.0) best = std::max(best, c);
                }
            }
            r.cpu_temp = best;
        }
        // 4. Disk read/write MB/s
        {
            std::ifstream f("/proc/diskstats");
            std::string line;
            uint64_t rs = 0, ws = 0;
            while (std::getline(f, line)) {
                std::istringstream iss(line);
                int maj = 0, min = 0;
                std::string dev;
                uint64_t f1 = 0, f2 = 0, rsec = 0, f4 = 0, f5 = 0, f6 = 0, wsec = 0;
                if (iss >> maj >> min >> dev >> f1 >> f2 >> rsec >> f4 >> f5 >> f6 >> wsec) {
                    if (is_whole_disk(dev)) { rs += rsec; ws += wsec; }
                }
            }
            auto now = std::chrono::steady_clock::now();
            if (have_disk_) {
                double dt = std::chrono::duration<double>(now - prev_disk_tp_).count();
                if (dt > 0.05) {
                    double dr = (rs >= prev_r_sec_) ? (double)(rs - prev_r_sec_) * 512.0 / (1024.0 * 1024.0) / dt : 0.0;
                    double dw = (ws >= prev_w_sec_) ? (double)(ws - prev_w_sec_) * 512.0 / (1024.0 * 1024.0) / dt : 0.0;
                    r.disk_read_mb = dr;
                    r.disk_write_mb = dw;
                }
            }
            prev_r_sec_ = rs;
            prev_w_sec_ = ws;
            prev_disk_tp_ = now;
            have_disk_ = true;
        }
        return r;
    }
};
#endif

using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                            src[pos] == '\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

// Compact JSON re-serializer for request sub-objects (tool parameters / call arguments).
static inline std::string jval_to_json(const JVal& v) {
    switch (v.type) {
        case JVal::Null: return "null";
        case JVal::Bool: return v.b ? "true" : "false";
        case JVal::Num: { char b[64]; std::snprintf(b, sizeof b, "%.17g", v.n); return b; }
        case JVal::Str: return "\"" + json_escape(v.s) + "\"";
        case JVal::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) { if (i) o += ","; o += jval_to_json(v.arr[i]); }
            return o + "]";
        }
        case JVal::Obj: {
            std::string o = "{";
            bool first = true;
            for (const auto& kv : v.obj) { if (!first) o += ","; first = false; o += "\"" + json_escape(kv.first) + "\":" + jval_to_json(kv.second); }
            return o + "}";
        }
    }
    return "null";
}

// Python tojson-style (spaced) serializer, matching the chat template's own tool block exactly.
static inline std::string jval_to_json_spaced(const JVal& v) {
    switch (v.type) {
        case JVal::Null: return "null";
        case JVal::Bool: return v.b ? "true" : "false";
        case JVal::Num: { char b[64]; std::snprintf(b, sizeof b, "%.17g", v.n); return b; }
        case JVal::Str: return "\"" + json_escape(v.s) + "\"";
        case JVal::Arr: {
            std::string o = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) { if (i) o += ", "; o += jval_to_json_spaced(v.arr[i]); }
            return o + "]";
        }
        case JVal::Obj: {
            std::string o = "{";
            bool first = true;
            // schemas: type, properties, required first, the rest alphabetical after them
            static const char* order[3] = {"type", "properties", "required"};
            for (int k = 0; k < 3; ++k) {
                auto it = v.obj.find(order[k]);
                if (it == v.obj.end()) continue;
                if (!first) o += ", ";
                first = false;
                o += "\"" + json_escape(it->first) + "\": " + jval_to_json_spaced(it->second);
            }
            for (const auto& kv : v.obj) {
                if (kv.first == "type" || kv.first == "properties" || kv.first == "required") continue;
                if (!first) o += ", ";
                first = false;
                o += "\"" + json_escape(kv.first) + "\": " + jval_to_json_spaced(kv.second);
            }
            return o + "}";
        }
    }
    return "null";
}

struct ToolCallOut { std::string name; std::string args; };

static inline bool json_is_valid_object(const std::string& s) {
    JVal v;
    JParser p{s, 0};
    if (!p.parse_value(v) || v.type != JVal::Obj) return false;
    p.skip_ws();
    return p.pos == s.size();
}

static inline std::string canonical_tool_calls_key(const std::vector<ToolCallOut>& tcs) {
    std::string out;
    for (const auto& tc : tcs) {
        if (tc.name.empty()) continue;
        out += "[TOOL_CALLS]" + tc.name + "[ARGS]" + strata::nemochonk::nc_canonicalize_json_str(tc.args);
    }
    return out;
}

static inline std::string canonical_tool_calls_key(const std::vector<TekkenTokenizer::ChatToolCall>& tcs) {
    std::string out;
    for (const auto& tc : tcs) {
        if (tc.name.empty()) continue;
        out += "[TOOL_CALLS]" + tc.name + "[ARGS]" + strata::nemochonk::nc_canonicalize_json_str(tc.arguments);
    }
    return out;
}

static inline bool is_valid_tool_name(const std::string& name) {
    if (name.empty() || name.size() > 256) return false;
    for (unsigned char c : name) {
        if (c < 0x20 || c == '[' || c == ']') return false;
    }
    return true;
}

// Scans [TOOL_CALLS]name[ARGS]{...} call blocks out of generated text; malformed blocks are left as text.
static std::vector<ToolCallOut> parse_tool_calls(const std::string& text, std::string& cleaned) {
    std::vector<ToolCallOut> out;
    cleaned = text;
    const std::string open = "[TOOL_CALLS]";
    const std::string argk = "[ARGS]";
    size_t pos = 0;
    while (true) {
        size_t b = cleaned.find(open, pos);
        if (b == std::string::npos) break;
        size_t ns = b + open.size();
        size_t next_open = cleaned.find(open, ns);
        size_t ak = cleaned.find(argk, ns);
        if (ak == std::string::npos) break;
        // Literal [TOOL_CALLS] in prose before a real call: skip to the later marker instead of swallowing prose.
        if (next_open != std::string::npos && next_open < ak) {
            pos = next_open;
            continue;
        }
        std::string name = cleaned.substr(ns, ak - ns);
        while (!name.empty() && (name.back() == ' ' || name.back() == '\n' || name.back() == '\r' || name.back() == '\t')) name.pop_back();
        while (!name.empty() && (name.front() == ' ' || name.front() == '\n' || name.front() == '\r' || name.front() == '\t')) name.erase(0, 1);
        if (!is_valid_tool_name(name)) {
            pos = ak + argk.size();
            continue;
        }
        size_t br = ak + argk.size();
        while (br < cleaned.size() && (cleaned[br] == ' ' || cleaned[br] == '\n' || cleaned[br] == '\r' || cleaned[br] == '\t')) ++br;
        if (br >= cleaned.size() || cleaned[br] != '{') {
            pos = ak + argk.size();
            continue;
        }
        int depth = 0;
        size_t i = br;
        bool in_str = false, esc = false;
        for (; i < cleaned.size(); ++i) {
            const char c = cleaned[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') ++depth;
                else if (c == '}') { --depth; if (depth == 0) { ++i; break; } }
            }
        }
        if (depth != 0) {
            pos = ns;
            continue;
        }
        std::string args = cleaned.substr(br, i - br);
        if (!json_is_valid_object(args)) {
            pos = ns;
            continue;
        }
        ToolCallOut tc; tc.name = std::move(name); tc.args = std::move(args);
        out.push_back(std::move(tc));
        cleaned.erase(b, i - b);
        pos = b;
    }
    return out;
}

// Holds back only a possible prefix of [TOOL_CALLS] while streaming prose with tools enabled.
// Once [TOOL_CALLS] appears in `pending`, sets `saw_tool_marker = true` and buffers the remainder.
static inline std::string split_stream_content_for_tools(std::string& pending, bool& saw_tool_marker) {
    if (saw_tool_marker || pending.empty()) return {};
    static const std::string kOpen = "[TOOL_CALLS]";
    size_t hit = pending.find(kOpen);
    if (hit != std::string::npos) {
        std::string safe = pending.substr(0, hit);
        pending.erase(0, hit);
        saw_tool_marker = true;
        return safe;
    }
    size_t hold = 0;
    const size_t max_h = std::min(kOpen.size() - 1, pending.size());
    for (size_t n = max_h; n > 0; --n) {
        if (pending.compare(pending.size() - n, n, kOpen, 0, n) == 0) {
            hold = n;
            break;
        }
    }
    const size_t emit_n = pending.size() - hold;
    if (emit_n == 0) return {};
    std::string ready = pending.substr(0, emit_n);
    pending.erase(0, emit_n);
    return ready;
}

static inline bool find_stop_seq_match(const std::string& text,
                                       const std::vector<std::string>& stop_seqs,
                                       size_t& out_pos) {
    bool found = false;
    size_t best = std::string::npos;
    for (const auto& s : stop_seqs) {
        if (s.empty()) continue;
        size_t p = text.find(s);
        if (p != std::string::npos && (!found || p < best)) {
            found = true;
            best = p;
        }
    }
    if (found) out_pos = best;
    return found;
}

static inline size_t max_stop_seq_len(const std::vector<std::string>& stop_seqs) {
    size_t m = 0;
    for (const auto& s : stop_seqs) m = std::max(m, s.size());
    return m;
}

static inline std::string resolve_reasoning_effort(const JVal& jreq, const std::string& default_eff) {
    std::string eff = default_eff;
    if (const auto* re = jreq.get("reasoning_effort")) eff = re->as_str(eff);
    if (const auto* ctk = jreq.get("chat_template_kwargs")) {
        if (const auto* et = ctk->get("enable_thinking")) {
            if (et->type == JVal::Bool && !et->b) eff = "none";
        }
        if (const auto* re2 = ctk->get("reasoning_effort")) eff = re2->as_str(eff);
    }
    return eff;
}

static inline bool build_tools_header(const JVal& jreq,
                                      const std::string& reasoning_effort,
                                      TekkenTokenizer::ToolsHeader& out_hdr) {
    out_hdr = {};
    const auto* jt = jreq.get("tools");
    if (!jt || jt->type != JVal::Arr || jt->arr.empty()) return false;
    std::string arr = "[";
    bool first = true;
    for (const auto& t : jt->arr) {
        if (t.type != JVal::Obj) continue;
        const auto* fn = t.get("function");
        if (!fn || fn->type != JVal::Obj) continue;
        const auto* nm = fn->get("name");
        const auto* de = fn->get("description");
        const auto* pa = fn->get("parameters");
        std::string name = nm ? nm->as_str("") : "";
        if (name.empty()) continue;
        if (!first) arr += ", ";
        first = false;
        arr += "{\"type\": \"function\", \"function\": {\"name\": \"" + json_escape(name) +
               "\", \"description\": \"" + json_escape(de ? de->as_str("") : "") + "\", \"parameters\": ";
        arr += pa ? jval_to_json_spaced(*pa) : "{}";
        arr += "}}";
    }
    arr += "]";
    if (first) return false;
    out_hdr.tools_json = std::move(arr);
    std::string eff = reasoning_effort;
    if (eff.empty() || eff == "auto") eff = "high";
    else if (eff == "xhigh") eff = "max";
    else if (eff == "none") eff = "low";
    if (eff != "low" && eff != "high" && eff != "max") eff = "high";
    out_hdr.settings_json = "{\"reasoning_effort\": \"" + json_escape(eff) + "\"}";
    return true;
}

static inline void parse_tool_choice(const JVal& jreq, std::string& out_mode, std::string& out_fn) {
    out_mode = "auto";
    out_fn.clear();
    const auto* tc = jreq.get("tool_choice");
    if (!tc) return;
    if (tc->type == JVal::Str) {
        if (tc->s == "none" || tc->s == "auto" || tc->s == "required") out_mode = tc->s;
    } else if (tc->type == JVal::Obj) {
        const auto* ty = tc->get("type");
        std::string t = ty ? ty->as_str("") : "";
        if (t == "none") {
            out_mode = "none";
        } else if (t == "any" || t == "required") {
            out_mode = "required";
        } else if (t == "function") {
            if (const auto* fn = tc->get("function"); fn && fn->type == JVal::Obj) {
                if (const auto* nm = fn->get("name"); nm && nm->type == JVal::Str && !nm->s.empty()) {
                    out_mode = "function";
                    out_fn = nm->s;
                }
            }
        } else if (t == "tool") {
            if (const auto* nm = tc->get("name"); nm && nm->type == JVal::Str && !nm->s.empty()) {
                out_mode = "function";
                out_fn = nm->s;
            }
        }
    }
}

static inline void parse_assistant_tool_calls(const JVal& jm,
                                              std::vector<TekkenTokenizer::ChatToolCall>& out) {
    out.clear();
    const auto* tc = jm.get("tool_calls");
    if (!tc || tc->type != JVal::Arr) return;
    for (const auto& c : tc->arr) {
        if (c.type != JVal::Obj) continue;
        const auto* fn = c.get("function");
        if (!fn || fn->type != JVal::Obj) continue;
        const auto* nm = fn->get("name");
        const auto* ar = fn->get("arguments");
        std::string name = nm ? nm->as_str("") : "";
        if (name.empty()) continue;
        std::string args = ar ? (ar->type == JVal::Str ? ar->s : jval_to_json(*ar)) : "{}";
        const auto* cid = c.get("id");
        std::string id = (cid && cid->type == JVal::Str) ? cid->s : "";
        out.push_back({std::move(name), std::move(args), std::move(id)});
    }
}

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#else
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline void send_bytes_response(nc_sock_t fd, int status_code, const char* status_text,
                                       const char* content_type, const std::string& body,
                                       const char* extra_headers = nullptr) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << (extra_headers ? extra_headers : "")
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    if (send_str(fd, hdr) && !body.empty()) {
        send_all(fd, body.data(), body.size());
    }
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text, const std::string& body) {
    send_bytes_response(fd, status_code, status_text, "application/json; charset=utf-8", body, "Cache-Control: no-store\r\n");
}

static inline const char* mime_type_for_path(const std::string& path) {
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) return "application/octet-stream";
    std::string ext = path.substr(dot);
    for (char& c : ext) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs")   return "text/javascript; charset=utf-8";
    if (ext == ".css")                   return "text/css; charset=utf-8";
    if (ext == ".svg")                   return "image/svg+xml";
    if (ext == ".png")                   return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".json" || ext == ".webmanifest") return "application/json; charset=utf-8";
    if (ext == ".woff2")                 return "font/woff2";
    if (ext == ".woff")                  return "font/woff";
    return "application/octet-stream";
}

static inline bool read_static_web_file(const std::filesystem::path& web_root,
                                        const std::string& req_subpath,
                                        std::string& out_bytes,
                                        const char*& out_mime) {
    if (web_root.empty()) return false;
    std::string clean = req_subpath;
    while (!clean.empty() && clean.front() == '/') clean.erase(clean.begin());
    if (clean.empty()) clean = "index.html";
    if (clean.find("..") != std::string::npos || clean.find('\\') != std::string::npos) return false;
    std::error_code ec;
    auto base = std::filesystem::weakly_canonical(web_root, ec);
    if (ec) return false;
    auto target = std::filesystem::weakly_canonical(base / clean, ec);
    if (ec) return false;
    std::string bstr = base.string();
    std::string tstr = target.string();
    if (bstr.empty() || tstr.size() <= bstr.size() || tstr.compare(0, bstr.size(), bstr) != 0 ||
        (tstr[bstr.size()] != '/' && tstr[bstr.size()] != '\\')) {
        return false;
    }
    if (!std::filesystem::is_regular_file(target, ec)) return false;
    std::ifstream ifs(target, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0 || sz > 32 * 1024 * 1024) return false;
    out_bytes.resize((size_t)sz);
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(&out_bytes[0], sz)) return false;
    out_mime = mime_type_for_path(clean);
    return true;
}

static inline void open_url_in_browser(const std::string& url) {
#if !defined(_WIN32)
    pid_t pid = ::fork();
    if (pid == 0) {
        int devnull = ::open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            (void)::dup2(devnull, STDIN_FILENO);
            (void)::dup2(devnull, STDOUT_FILENO);
            (void)::dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }
        ::execlp("xdg-open", "xdg-open", url.c_str(), (char*)nullptr);
        ::_exit(127);
    }
#else
    (void)url;
#endif
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static constexpr size_t kMaxHttpHeaderBytes = 64 * 1024;
static constexpr size_t kMaxHttpBodyBytes   = 64 * 1024 * 1024;

static inline void apply_socket_timeouts(nc_sock_t fd, int timeout_s = 30) {
#ifdef _WIN32
    DWORD ms = (DWORD)(timeout_s * 1000);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    struct timeval tv{};
    tv.tv_sec = timeout_s;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

static inline bool parse_hex_size_strict(const std::string& s, size_t& out_sz) {
    if (s.empty()) return false;
    size_t val = 0;
    for (char c : s) {
        size_t d = 0;
        if (c >= '0' && c <= '9') d = (size_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (size_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (size_t)(c - 'A' + 10);
        else return false;
        if (val > (std::numeric_limits<size_t>::max() - d) / 16u) return false;
        val = val * 16u + d;
    }
    out_sz = val;
    return true;
}

static inline bool parse_content_length_header(const std::string& val, size_t max_bytes,
                                               size_t& out_len, bool& out_too_large) {
    out_len = 0;
    out_too_large = false;
    size_t b = val.find_first_not_of(" \t");
    if (b == std::string::npos) return false;
    size_t e = val.find_last_not_of(" \t");
    size_t n = 0;
    for (size_t i = b; i <= e; ++i) {
        unsigned char c = (unsigned char)val[i];
        if (c < '0' || c > '9') return false;
        size_t d = (size_t)(c - '0');
        if (n > (std::numeric_limits<size_t>::max() - d) / 10u) {
            out_too_large = true;
            return false;
        }
        n = n * 10u + d;
        if (n > max_bytes) {
            out_too_large = true;
            return false;
        }
    }
    out_len = n;
    return true;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out,
                                       size_t max_bytes = kMaxHttpBodyBytes) {
    out.clear();
    size_t p = 0;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) return false;
        std::string hex = raw.substr(p, crlf - p);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        while (!hex.empty() && (hex.back() == ' ' || hex.back() == '\t')) hex.pop_back();
        while (!hex.empty() && (hex.front() == ' ' || hex.front() == '\t')) hex.erase(hex.begin());
        size_t sz = 0;
        if (!parse_hex_size_strict(hex, sz)) return false;
        p = crlf + 2;
        if (sz == 0) {
            // Require terminating CRLF after empty trailer section (or after trailers ending in CRLFCRLF).
            if (p + 2 <= raw.size() && raw.compare(p, 2, "\r\n") == 0) return true;
            return raw.find("\r\n\r\n", p) != std::string::npos;
        }
        if (sz > max_bytes || max_bytes - out.size() < sz) return false;
        if (raw.size() - p < sz + 2u) return false;
        out.append(raw, p, sz);
        p += sz;
        if (raw.compare(p, 2, "\r\n") != 0) return false;
        p += 2;
    }
    return false;
}

enum class HttpReadResult { Ok, Error, PayloadTooLarge, HeaderTooLarge };

static inline HttpReadResult read_http_request(nc_sock_t fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return HttpReadResult::Error;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end == std::string::npos && buf.size() > kMaxHttpHeaderBytes) {
            return HttpReadResult::HeaderTooLarge;
        }
        if (hdr_end != std::string::npos && hdr_end > kMaxHttpHeaderBytes) {
            return HttpReadResult::HeaderTooLarge;
        }
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        if (req.method.empty() || req.path.empty()) return HttpReadResult::Error;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    std::string rest = buf.substr(hdr_end + 4);
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        // Parse chunks incrementally from socket so payload bytes containing "\r\n0\r\n\r\n" never truncate.
        req.body.clear();
        size_t rpos = 0;
        auto recv_more = [&]() -> bool {
#ifdef _WIN32
            int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
            if (n <= 0) return false;
            rest.append(tmp, (size_t)n);
            return rest.size() - rpos <= kMaxHttpBodyBytes + kMaxHttpHeaderBytes;
        };
        for (;;) {
            size_t crlf = std::string::npos;
            while ((crlf = rest.find("\r\n", rpos)) == std::string::npos) {
                if (rest.size() - rpos > kMaxHttpHeaderBytes) return HttpReadResult::Error;
                if (!recv_more()) return HttpReadResult::Error;
            }
            std::string hex = rest.substr(rpos, crlf - rpos);
            size_t semi = hex.find(';');
            if (semi != std::string::npos) hex.resize(semi);
            while (!hex.empty() && (hex.back() == ' ' || hex.back() == '\t')) hex.pop_back();
            while (!hex.empty() && (hex.front() == ' ' || hex.front() == '\t')) hex.erase(hex.begin());
            size_t sz = 0;
            if (!parse_hex_size_strict(hex, sz)) return HttpReadResult::Error;
            rpos = crlf + 2;
            if (sz == 0) {
                for (;;) {
                    if (rest.size() - rpos >= 2 && rest.compare(rpos, 2, "\r\n") == 0) {
                        return HttpReadResult::Ok;
                    }
                    if (rest.find("\r\n\r\n", rpos) != std::string::npos) {
                        return HttpReadResult::Ok;
                    }
                    if (rest.size() - rpos > kMaxHttpHeaderBytes) return HttpReadResult::HeaderTooLarge;
                    if (!recv_more()) return HttpReadResult::Error;
                }
            }
            if (sz > kMaxHttpBodyBytes || kMaxHttpBodyBytes - req.body.size() < sz) {
                return HttpReadResult::PayloadTooLarge;
            }
            while (rest.size() - rpos < sz + 2u) {
                if (!recv_more()) return HttpReadResult::Error;
            }
            req.body.append(rest, rpos, sz);
            rpos += sz;
            if (rest.compare(rpos, 2, "\r\n") != 0) return HttpReadResult::Error;
            rpos += 2;
            if (rpos > 65536) {
                rest.erase(0, rpos);
                rpos = 0;
            }
        }
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        bool too_large = false;
        if (!parse_content_length_header(cl_it->second, kMaxHttpBodyBytes, content_len, too_large)) {
            return too_large ? HttpReadResult::PayloadTooLarge : HttpReadResult::Error;
        }
    }
    while (rest.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return HttpReadResult::Error;
        rest.append(tmp, (size_t)n);
        if (rest.size() > content_len && rest.size() > kMaxHttpBodyBytes) {
            return HttpReadResult::PayloadTooLarge;
        }
    }
    if (rest.size() > content_len) rest.resize(content_len);
    req.body = std::move(rest);
    return HttpReadResult::Ok;
}

static inline std::string extract_message_text(const JVal& content_val) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            if (!t || t->as_str() == "text" || t->as_str() == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            }
        }
        return out;
    }
    return {};
}

struct NcAssistantTokenCache {
    struct Entry {
        std::string reasoning;
        std::string content;
        std::string tool_calls_key;
        uint64_t clock = 0;
        std::vector<int> tokens;
    };

    std::mutex mu;
    uint64_t clock = 0;
    std::vector<Entry> entries;
    static constexpr size_t kMaxEntries = 32;

    bool lookup(const std::string& reasoning, const std::string& content,
                const std::string& tool_calls_key, std::vector<int>& out_toks) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.content == content && e.reasoning == reasoning && e.tool_calls_key == tool_calls_key) {
                e.clock = ++clock;
                out_toks = e.tokens;
                return true;
            }
        }
        return false;
    }

    bool lookup(const std::string& reasoning, const std::string& content, std::vector<int>& out_toks) {
        return lookup(reasoning, content, "", out_toks);
    }

    void put(const std::string& reasoning, const std::string& content,
             const std::string& tool_calls_key, const std::vector<int>& toks) {
        if (toks.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.content == content && e.reasoning == reasoning && e.tool_calls_key == tool_calls_key) {
                e.clock = ++clock;
                e.tokens = toks;
                return;
            }
        }
        if (entries.size() >= kMaxEntries) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry& a, const Entry& b) { return a.clock < b.clock; });
            if (victim != entries.end()) entries.erase(victim);
        }
        entries.push_back({reasoning, content, tool_calls_key, ++clock, toks});
    }

    void put(const std::string& reasoning, const std::string& content, const std::vector<int>& toks) {
        put(reasoning, content, "", toks);
    }
};

struct NcImageCache {
    struct Entry {
        std::string url;
        uint64_t clock = 0;
        std::vector<int> tokens;
        uint64_t hash = 0;
        std::shared_ptr<const NcEncodedImage> enc;
    };

    std::mutex mu;
    uint64_t clock = 0;
    std::vector<Entry> entries;
    static constexpr size_t kMaxEntries = 16;

    bool lookup_tokens(const std::string& url, std::vector<int>& out_toks, uint64_t& out_hash) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.url == url) {
                e.clock = ++clock;
                out_toks = e.tokens;
                out_hash = e.hash;
                return true;
            }
        }
        return false;
    }

    bool lookup_encoded(const std::string& url, std::shared_ptr<const NcEncodedImage>& out_enc) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.url == url && e.enc) {
                e.clock = ++clock;
                out_enc = e.enc;
                return true;
            }
        }
        return false;
    }

    bool lookup_encoded(const std::string& url, NcEncodedImage& out_enc) {
        std::shared_ptr<const NcEncodedImage> sp;
        if (!lookup_encoded(url, sp) || !sp) return false;
        out_enc = *sp;
        return true;
    }

    void put_tokens(const std::string& url, const std::vector<int>& toks, uint64_t hash) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.url == url) {
                e.clock = ++clock;
                e.tokens = toks;
                e.hash = hash;
                return;
            }
        }
        if (entries.size() >= kMaxEntries) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry& a, const Entry& b) { return a.clock < b.clock; });
            if (victim != entries.end()) entries.erase(victim);
        }
        Entry e;
        e.url = url;
        e.clock = ++clock;
        e.tokens = toks;
        e.hash = hash;
        entries.push_back(std::move(e));
    }

    void put_encoded(const std::string& url, const NcEncodedImage& enc) {
        auto sp = std::make_shared<NcEncodedImage>(enc);
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.url == url) {
                e.clock = ++clock;
                e.tokens = sp->token_ids;
                e.hash = sp->content_hash;
                e.enc = std::move(sp);
                return;
            }
        }
        if (entries.size() >= kMaxEntries) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry& a, const Entry& b) { return a.clock < b.clock; });
            if (victim != entries.end()) entries.erase(victim);
        }
        Entry e;
        e.url = url;
        e.clock = ++clock;
        e.tokens = sp->token_ids;
        e.hash = sp->content_hash;
        e.enc = std::move(sp);
        entries.push_back(std::move(e));
    }
};

static inline std::string extract_part_image_url(const JVal& part) {
    const auto* t = part.get("type");
    const std::string ts = t ? t->as_str() : std::string();
    if (ts == "image_url" || ts == "input_image") {
        if (const auto* iu = part.get("image_url")) {
            if (iu->type == JVal::Str) return iu->s;
            if (iu->type == JVal::Obj) {
                if (const auto* u = iu->get("url")) {
                    if (u->type == JVal::Str) return u->s;
                }
            }
        }
        if (const auto* u = part.get("url")) {
            if (u->type == JVal::Str) return u->s;
        }
    } else if (ts == "image") {
        if (const auto* u = part.get("url")) {
            if (u->type == JVal::Str) return u->s;
        }
        if (const auto* src = part.get("source")) {
            if (src->type == JVal::Obj) {
                if (const auto* u = src->get("url")) {
                    if (u->type == JVal::Str) return u->s;
                }
                if (const auto* d = src->get("data")) {
                    if (d->type == JVal::Str && !d->s.empty()) {
                        return "data:image/png;base64," + d->s;
                    }
                }
            }
        }
    }
    return {};
}

static inline bool extract_message_parts(const JVal& content_val,
                                         const NcConfig& cfg,
                                         bool vision_enabled,
                                         NcImageCache& img_cache,
                                         TekkenTokenizer::ChatMessage& out_msg,
                                         std::vector<std::string>& out_img_urls,
                                         std::string& err) {
    if (content_val.type == JVal::Str) {
        out_msg.content = content_val.s;
        return true;
    }
    if (content_val.type != JVal::Arr) {
        out_msg.content.clear();
        return true;
    }

    bool any_image = false;
    for (const auto& part : content_val.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* t = part.get("type");
        const std::string ts = t ? t->as_str() : std::string();
        if (ts == "image_url" || ts == "input_image" || ts == "image") {
            any_image = true;
            break;
        }
    }
    if (!any_image) {
        out_msg.content = extract_message_text(content_val);
        return true;
    }
    if (!vision_enabled) {
        err = "Multimodal image input passed, but vision encoder is disabled or absent on this model";
        return false;
    }

    std::string plain_acc;
    for (const auto& part : content_val.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* t = part.get("type");
        const std::string ts = t ? t->as_str() : std::string();
        if (ts == "image_url" || ts == "input_image" || ts == "image") {
            std::string url = extract_part_image_url(part);
            if (url.empty()) {
                err = "Empty or unrecognized image content part";
                return false;
            }
            std::vector<int> img_toks;
            uint64_t img_hash = 0;
            if (!img_cache.lookup_tokens(url, img_toks, img_hash)) {
                if (!NcVisionEncoder::inspect_image_tokens(url, cfg, img_toks, &img_hash, err)) {
                    return false;
                }
                img_cache.put_tokens(url, img_toks, img_hash);
            }
            TekkenTokenizer::ContentPart pt;
            pt.is_image = true;
            pt.image_tokens = std::move(img_toks);
            pt.image_hash = img_hash;
            out_msg.parts.push_back(std::move(pt));
            out_img_urls.push_back(std::move(url));
        } else if (ts.empty() || ts == "text" || ts == "input_text") {
            const auto* txt = part.get("text");
            if (txt && txt->type == JVal::Str && !txt->s.empty()) {
                if (!plain_acc.empty()) plain_acc.push_back('\n');
                plain_acc += txt->s;
                TekkenTokenizer::ContentPart pt;
                pt.is_image = false;
                pt.text = txt->s;
                out_msg.parts.push_back(std::move(pt));
            }
        }
    }
    out_msg.content = std::move(plain_acc);
    return true;
}

struct HttpReqRecord {
    double time_epoch_s = 0.0;
    int prompt_tokens = 0;
    int reused = 0;
    int output_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double hit_rate = 0.0;
    double duration_s = 0.0;
    uint64_t drafts_accepted = 0;
    uint64_t drafts_offered = 0;
    std::string spec_kind = "off";
    double spec_avg_len = 0.0;
    double draft_tok_s = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    std::string finish = "stop";
};

struct LiveSlotSnap {
    int slot = 0;
    uint64_t req_id = 0;
    bool prefilling = true;
    int prompt_tokens = 0;
    int prompt_read = 0;
    int prompt_total = 0;
    int reused = 0;
    int generated = 0;
    int max_tokens = 0;
    double tok_s = 0.0;
    double pp_tok_s = 0.0;
    double elapsed_s = 0.0;
    std::string spec_kind = "off";
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_steps = 0;
    double spec_avg_len = 0.0;
    double spec_draft_tok_s = 0.0;
    double spec_accept_tok_s = 0.0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
};

struct NcServerMetrics {
    std::mutex mu;
    std::string live_state = "idle";
    int active = 0;
    int writing = 0;
    int queued = 0;
    int live_prompt_tokens = 0;
    int live_prompt_read = 0;
    int live_prompt_reused = 0;
    bool live_pf_active = false;
    int live_pf_read = 0;
    int live_pf_total = 0;
    int live_pf_reused = 0;
    int live_generated = 0;
    int live_max_tokens = 0;
    double live_elapsed_s = 0.0;
    double live_tok_s = 0.0;
    double live_ms_tok = 0.0;
    double live_prefill_tok_s = 0.0;
    bool prefill_sampled_this_req = false;
    double pending_prefill_hist = 0.0;
    double live_vram_hit = 0.0;
    double live_cpu_per_tok = 0.0;
    double live_promo_per_tok = 0.0;
    bool have_tier_live = false;
    uint64_t live_draft_acc = 0;
    uint64_t live_draft_off = 0;
    std::string live_spec_kind = "off";
    uint64_t live_spec_steps = 0;
    double live_spec_avg_len = 0.0;
    double live_draft_tok_s = 0.0;
    double live_accept_tok_s = 0.0;
    double live_draft_ms = 0.0;
    double live_verify_ms = 0.0;
    uint64_t total_draft_acc = 0;
    uint64_t total_draft_off = 0;
    uint64_t total_spec_steps = 0;
    double total_draft_ms = 0.0;
    double total_verify_ms = 0.0;
    double live_tier_time = 0.0;
    std::vector<LiveSlotSnap> live_slots;
    double start_epoch_s = now_epoch_s();
    uint64_t requests_served = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_reused_tokens = 0;
    uint64_t total_output_tokens = 0;
    uint64_t total_decoded_tokens = 0;
    double total_prompt_ms = 0.0;
    double total_decode_ms = 0.0;
    double peak_decode_tok_s = 0.0;
    int peak_decode_tokens = 0;
    double peak_decode_time = 0.0;
    std::deque<HttpReqRecord> recent;
    std::deque<double> hist_tok_s;
    std::deque<double> hist_prefill_tok_s;
    std::deque<double> hist_gpu_util;
    std::deque<double> hist_gpu_power;
    std::deque<double> hist_gpu_temp;
    std::deque<double> hist_gpu_mem_used;
    std::deque<double> hist_gpu_pcie_rx_mb;
    std::deque<double> hist_ram_used;
    std::deque<double> hist_cpu;
    std::deque<double> hist_cpu_temp;
    std::deque<double> hist_disk_read_mb;
    std::deque<double> hist_tier_cpu;
    std::deque<double> hist_tier_promo;
    std::deque<double> hist_tier_vram_hit;
#ifndef _WIN32
    NcHostRead last_host{};
#endif

    static void push_hist(std::deque<double>& q, double v) {
        q.push_back(v);
        if (q.size() > 60) q.pop_front();
    }

    static double now_epoch_s() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
};

} // namespace http_detail

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn,
                                  std::atomic<bool>* stop_flag = nullptr) {
    using namespace http_detail;
    (void)sample_fn;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    std::filesystem::path web_root;
    bool has_web_ui = false;
    if (!scfg.web_dir.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::path(scfg.web_dir) / "index.html", ec)) {
            web_root = scfg.web_dir;
            has_web_ui = true;
        }
    }

    const std::string browser_host = (scfg.host == "0.0.0.0" || scfg.host.empty()) ? "127.0.0.1" : scfg.host;
    const std::string ui_url = "http://" + browser_host + ":" + std::to_string(scfg.port) + "/";
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] Web UI (%s): %s\n"
        "[nc-http] model=%s gpus=%d slots=%d kv_pool=%d peer=%d mtp=%d (depth=%d) max_ctx=%d vram_experts=%d/%d\n",
        scfg.host.c_str(), scfg.port,
        has_web_ui ? web_root.string().c_str() : "built-in status", ui_url.c_str(),
        model_id.c_str(), pl.num_gpus, eng.max_slots(), pl.kv_pool_tokens, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts);
    std::fflush(stderr);

    if (scfg.open_browser) {
        open_url_in_browser(ui_url);
    }

    http_detail::NcImageCache img_cache;
    http_detail::NcAssistantTokenCache asst_cache;
    NcRadixCache radix_cache;
    {
        const char* rdir = std::getenv("STRATA_NC_RADIX_DISK_DIR");
        const char* rgb  = std::getenv("STRATA_NC_RADIX_DISK_GB");
        const char* rmin = std::getenv("STRATA_NC_RADIX_DISK_MIN_TOKS");
        if (rdir && rdir[0] != '\0') {
            double max_gb = (rgb && rgb[0] != '\0') ? std::atof(rgb) : 32.0;
            int min_toks  = (rmin && rmin[0] != '\0') ? std::atoi(rmin) : 4096;
            radix_cache.configure_disk(rdir, max_gb, min_toks);
            std::fprintf(stderr, "[nc-http] 5-tier Hybrid Radix Cache NVMe spillover enabled: dir=%s budget=%.1f GiB min_toks=%d\n",
                         rdir, max_gb, min_toks);
        }
    }
    std::atomic<uint64_t> req_counter{0};
    NcServerMetrics metrics;
#ifndef _WIN32
    NcNvmlMonitor nvml;
    nvml.init(pl.gpu_ids);
    NcHostMonitor host_mon;
    host_mon.init();
#endif

    const std::string repo_root_str = [&]() -> std::string {
        std::error_code ec;
        if (!web_root.empty()) {
            auto p = std::filesystem::weakly_canonical(web_root, ec).parent_path().parent_path();
            if (std::filesystem::is_regular_file(p / "serve" / "models.py", ec)) return p.string();
        }
        auto cwd = std::filesystem::current_path(ec);
        if (std::filesystem::is_regular_file(cwd / "serve" / "models.py", ec)) return cwd.string();
        return cwd.string();
    }();
    std::mutex models_cache_mu;
    std::string models_cache_json;
    double models_cache_ts = 0.0;

    double total_vram_gb = 0.0;
    for (size_t i = 0; i < pl.expert_vram_gib.size(); ++i) {
        double act_g = (i < pl.act_gib.size()) ? pl.act_gib[i] : 0.0;
        double dr_g = (i < pl.drafter_gib.size()) ? pl.drafter_gib[i] : 0.0;
        total_vram_gb += pl.expert_vram_gib[i] + pl.dense_gib[i] + pl.kv_state_gib[i] + act_g + dr_g;
    }
    const double total_expert_vram_gb = [&]() {
        double s = pl.peer_expert_vram_gib;
        for (double x : pl.expert_vram_gib) s += x;
        return s;
    }();
    const double total_ram_gb = pl.expert_ram_gib;

    std::atomic<bool> stop_sampler{false};
    std::thread sampler([&]() {
        while (!stop_sampler.load(std::memory_order_acquire)) {
            for (int s = 0; s < 10 && !stop_sampler.load(std::memory_order_acquire); ++s) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (stop_sampler.load(std::memory_order_acquire)) break;
            double sum_u = 0.0, sum_p = 0.0, sum_pcie = 0.0;
            int max_t = 0, n_v = 0, n_pcie = 0;
            uint64_t sum_mu = 0;
#ifndef _WIN32
            auto gr = nvml.sample();
            for (const auto& r : gr) {
                if (!r.valid) continue;
                ++n_v;
                sum_u += (double)r.util;
                sum_p += r.power;
                max_t = std::max(max_t, r.temp);
                sum_mu += r.mem_used;
                if (r.pcie_rx_mb >= 0.0) { sum_pcie += r.pcie_rx_mb; ++n_pcie; }
            }
            NcHostRead hr = host_mon.sample();
#endif
            std::lock_guard<std::mutex> lk(metrics.mu);
            const double tps = (metrics.live_state == "generating" || metrics.writing > 0) ? metrics.live_tok_s : 0.0;
            double pps = 0.0;
            if ((metrics.live_pf_active || metrics.live_state == "reading") && metrics.live_prefill_tok_s > 0.0) {
                pps = metrics.live_prefill_tok_s;
                metrics.prefill_sampled_this_req = true;
            } else if (metrics.pending_prefill_hist > 0.0) {
                pps = metrics.pending_prefill_hist;
                metrics.pending_prefill_hist = 0.0;
            }
            http_detail::NcServerMetrics::push_hist(metrics.hist_tok_s, tps);
            http_detail::NcServerMetrics::push_hist(metrics.hist_prefill_tok_s, pps);
            http_detail::NcServerMetrics::push_hist(metrics.hist_gpu_util, n_v > 0 ? (sum_u / (double)n_v) : 0.0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_gpu_power, sum_p);
            http_detail::NcServerMetrics::push_hist(metrics.hist_gpu_temp, (double)max_t);
            http_detail::NcServerMetrics::push_hist(metrics.hist_gpu_mem_used, (double)sum_mu);
            http_detail::NcServerMetrics::push_hist(metrics.hist_gpu_pcie_rx_mb, n_pcie > 0 ? sum_pcie : 0.0);
#ifndef _WIN32
            metrics.last_host = hr;
            http_detail::NcServerMetrics::push_hist(metrics.hist_ram_used,
                hr.ram_used > 0 ? (double)hr.ram_used : (total_ram_gb * (1024.0 * 1024.0 * 1024.0)));
            http_detail::NcServerMetrics::push_hist(metrics.hist_cpu, hr.cpu_pct >= 0.0 ? hr.cpu_pct : 0.0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_cpu_temp, hr.cpu_temp >= 0.0 ? hr.cpu_temp : 0.0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_disk_read_mb, hr.disk_read_mb >= 0.0 ? hr.disk_read_mb : 0.0);
#else
            http_detail::NcServerMetrics::push_hist(metrics.hist_ram_used, total_ram_gb * (1024.0 * 1024.0 * 1024.0));
#endif
            const bool active_gen = (metrics.live_state == "generating" || metrics.writing > 0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_tier_cpu, active_gen ? metrics.live_cpu_per_tok : 0.0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_tier_promo, active_gen ? metrics.live_promo_per_tok : 0.0);
            http_detail::NcServerMetrics::push_hist(metrics.hist_tier_vram_hit, active_gen ? metrics.live_vram_hit : 0.0);
        }
    });
    struct SamplerGuard {
        std::atomic<bool>& st;
        std::thread& th;
        ~SamplerGuard() { st.store(true, std::memory_order_release); if (th.joinable()) th.join(); }
    } sampler_guard{stop_sampler, sampler};

    struct ReqImgRef {
        std::string url;
        int num_rows = 0;
    };

    struct HttpGenJob {
        uint64_t req_id = 0;
        int64_t created_ts = 0;
        std::string comp_id;
        std::vector<int> prompt_ids;
        std::vector<uint64_t> prompt_hashes;
        std::vector<ReqImgRef> req_images;
        std::map<std::string, NcVisionImage> pre_imgs;
        std::map<std::string, std::shared_ptr<const NcEncodedImage>> pre_encoded_imgs;
        float temp = 1.0f, top_p = 1.0f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        int max_tokens = 128;
        bool stream = false;
        bool ablate_on = false;

        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> out_toks;
        bool done = false;
        bool has_error = false;
        std::string error_msg;
        int reused = 0;
        int rem = 0;
        int gen_cnt = 0;
        double pp_ms = 0.0;
        double tg_ms = 0.0;
        double hit_pct = 0.0;
        double mtp_pct = 0.0;
        std::atomic<bool> cancel{false};
    };

    const char* api_key_env = std::getenv("STRATA_NC_API_KEY");
    const std::string server_api_key = (api_key_env && api_key_env[0] != '\0') ? std::string(api_key_env) : std::string();
    std::mutex active_jobs_mu;
    std::unordered_map<std::string, std::weak_ptr<HttpGenJob>> active_jobs;
    std::mutex active_socks_mu;
    std::unordered_map<uint64_t, nc_sock_t> active_socks;
    std::condition_variable active_conns_cv;
    std::atomic<uint64_t> next_conn_id{1};
    std::atomic<int> active_conns{0};
    static constexpr int kMaxConcurrentConns = 64;

    std::mutex sched_mu;
    std::condition_variable sched_cv;
    std::deque<std::shared_ptr<HttpGenJob>> pending_jobs;
    std::atomic<bool> stop_sched{false};

    eng.set_stop_flag(stop_flag);

    std::thread sched_thread([&]() {
        const int S = eng.max_slots();
        struct ActiveSlot {
            std::shared_ptr<HttpGenJob> job;
            std::mt19937_64 rng;
            int reused = 0;
            int rem = 0;
            int pp_done = 0;
            int next_id = 0;
            int gen_cnt = 0;
            bool prefilling = true;
            std::vector<NcEncodedImage> rem_images;
            size_t img_tok_cursor = 0;
            std::chrono::steady_clock::time_point t_pp0, t_tg0, last_tok_tp, last_log_tp;
            double pp_ms = 0.0;
            double pp_tok_s_cur = 0.0;
            double tg_ema_tps = 0.0;
            int win_toks = 0;
            double win_dec_ms = 0.0;
            double dec_active_ms = 0.0;
            double win_tps = 0.0;
            uint64_t slot_drafted = 0;
            uint64_t slot_accepted = 0;
            uint64_t slot_spec_steps = 0;
            uint64_t slot_mtp_drafted = 0;
            double slot_draft_ms = 0.0;
            double slot_verify_ms = 0.0;
            double slot_draft_ms_ema = 0.0;
            double slot_verify_ms_ema = 0.0;
            double slot_draft_tps_ema = 0.0;
            double slot_accept_tps_ema = 0.0;
            std::string slot_spec_kind = "off";
            uint64_t start_lookups = 0, start_hits = 0, start_peer = 0, start_drafted = 0, start_acc = 0;
            std::unique_ptr<NcSpecSession> spec;
        };
        std::vector<std::unique_ptr<ActiveSlot>> slots((size_t)S);
        std::vector<bool> slot_busy((size_t)S, false);
        auto win_t0 = std::chrono::steady_clock::now();
        auto last_hb_tp = win_t0;
        // Experimental prefill/decode separation modes (default = legacy lockstep mixed batch):
        //   STRATA_NC_SCHED=separate : run prefill alone full-throttle; decode pauses until prefills finish.
        //   STRATA_NC_SCHED=burst    : alternate exclusive prefill quantum + decode burst, never mixing.
        static const int sched_mode = []() {
            const char* e = std::getenv("STRATA_NC_SCHED");
            if (!e) return 0;
            if (std::string(e) == "separate") return 1;
            if (std::string(e) == "burst") return 2;
            return 0;
        }();
        static const int burst_prefill_q = []() {
            const char* e = std::getenv("STRATA_NC_PREFILL_Q");
            int v = e ? std::atoi(e) : 1024;
            return std::max(1, v);
        }();
        static const int burst_decode_steps = []() {
            const char* e = std::getenv("STRATA_NC_DECODE_BURST");
            int v = e ? std::atoi(e) : 16;
            return std::max(1, v);
        }();
        int burst_dec_left = 0;
        int win_toks = 0;
        double win_dec_ms = 0.0;
        bool win_had_prefill = false;
        int prev_wrt_cnt = 0;
        double last_tok_s = 0.0;
        double last_ms_tok = 0.0;

        auto ema_upd = [](double prev, double cur, double alpha) {
            return (prev > 0.0) ? ((1.0 - alpha) * prev + alpha * cur) : cur;
        };

        auto record_slot_spec = [&](int s, const char* kind, bool count_for_draft_rate,
                                    int drafted, int accepted, double draft_ms, double verify_ms) {
            if (s < 0 || s >= S || !slots[(size_t)s] || drafted <= 0) return;
            auto& as = *slots[(size_t)s];
            as.slot_spec_kind = kind;
            as.slot_drafted += (uint64_t)drafted;
            as.slot_accepted += (uint64_t)accepted;
            as.slot_spec_steps += 1;
            if (draft_ms > 0.0) as.slot_draft_ms += draft_ms;
            if (verify_ms > 0.0) as.slot_verify_ms += verify_ms;
            if (count_for_draft_rate && draft_ms > 0.05) {
                as.slot_mtp_drafted += (uint64_t)drafted;
                as.slot_draft_ms_ema = ema_upd(as.slot_draft_ms_ema, draft_ms, 0.25);
                as.slot_draft_tps_ema = ema_upd(as.slot_draft_tps_ema, 1000.0 * (double)drafted / draft_ms, 0.25);
            }
            if (verify_ms > 0.05) {
                as.slot_verify_ms_ema = ema_upd(as.slot_verify_ms_ema, verify_ms, 0.25);
            }
            const double tot_ms = draft_ms + verify_ms;
            if (tot_ms > 0.05) {
                as.slot_accept_tps_ema = ema_upd(as.slot_accept_tps_ema, 1000.0 * (double)accepted / tot_ms, 0.25);
            }
        };

        auto finish_slot = [&](int s, bool cancelled, bool failed, const std::string& ferr) {
            auto& as = slots[(size_t)s];
            if (!as) return;
            auto job = as->job;
            if (!failed && !cancelled) {
                eng.save_slot_kv_checkpoint(s);
                std::vector<uint64_t> fin_hashes;
                if (eng.slot_kv_hashes(s, fin_hashes)) {
                    const int kv_v = (eng.ablate_active() && job->ablate_on) ? 1 : 0;
                    radix_cache.record_turn_anchor(fin_hashes, kv_v, true);
                    if (radix_cache.disk_enabled() && (int)fin_hashes.size() >= radix_cache.min_disk_tokens()) {
                        std::string dpath = radix_cache.make_disk_path(fin_hashes, kv_v);
                        uint64_t fbytes = 0;
                        std::string derr;
                        if (eng.save_slot_to_disk(s, dpath, &fbytes, derr)) {
                            radix_cache.register_disk_checkpoint(fin_hashes, kv_v, dpath, fbytes);
                        }
                    }
                }
            }
            eng.release_slot_active(s);
            const auto& st = eng.stats();
            const uint64_t dl = st.total_expert_lookups - as->start_lookups;
            const uint64_t dh = (st.vram_expert_hits - as->start_hits) + (st.peer_expert_hits - as->start_peer);
            // Exact per-slot speculative counts (never cross-contaminates concurrent slots).
            const uint64_t dd = as->slot_drafted;
            const uint64_t da = as->slot_accepted;
            const double hit_pct = dl > 0 ? (100.0 * (double)dh / (double)dl) : 0.0;
            const double mtp_pct = dd > 0 ? (100.0 * (double)da / (double)dd) : 0.0;
            const double req_draft_tps = (as->slot_draft_ms > 0.5 && as->slot_mtp_drafted > 0)
                ? (1000.0 * (double)as->slot_mtp_drafted / as->slot_draft_ms) : 0.0;
            const double req_avg_len = as->slot_spec_steps > 0
                ? (1.0 + (double)da / (double)as->slot_spec_steps) : 0.0;
            const double req_draft_ms = (as->slot_spec_steps > 0 && as->slot_draft_ms > 0.0)
                ? (as->slot_draft_ms / (double)as->slot_spec_steps) : 0.0;
            const double req_verify_ms = (as->slot_spec_steps > 0 && as->slot_verify_ms > 0.0)
                ? (as->slot_verify_ms / (double)as->slot_spec_steps) : 0.0;
            const double end_ep = NcServerMetrics::now_epoch_s();
            const int pp_n = (int)job->prompt_ids.size();
            const int pred_n = std::max(0, as->gen_cnt - 1);
            const double tg_ms = (as->prefilling || pred_n <= 0) ? 0.0 :
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - as->t_tg0).count();
            const double pp_tps = as->rem > 0 ? ((double)as->rem / std::max(as->pp_ms / 1000.0, 1e-9)) : 0.0;
            const double tg_tps = (pred_n > 0 && tg_ms > 0.0) ? ((double)pred_n / (tg_ms / 1000.0)) : 0.0;

            {
                std::lock_guard<std::mutex> lk(job->mu);
                job->reused = as->reused;
                job->rem = as->rem;
                job->pp_ms = as->pp_ms;
                job->tg_ms = tg_ms;
                job->gen_cnt = as->gen_cnt;
                job->hit_pct = hit_pct;
                job->mtp_pct = mtp_pct;
                if (failed) {
                    job->has_error = true;
                    job->error_msg = ferr;
                }
                job->done = true;
            }
            job->cv.notify_all();

            if (!failed && as->gen_cnt > 0) {
                std::lock_guard<std::mutex> lk(metrics.mu);
                metrics.requests_served++;
                metrics.total_prompt_tokens += (uint64_t)pp_n;
                metrics.total_reused_tokens += (uint64_t)as->reused;
                metrics.total_output_tokens += (uint64_t)as->gen_cnt;
                metrics.total_prompt_ms += as->pp_ms;
                if (pred_n > 0 && tg_ms > 0.0) {
                    metrics.total_decoded_tokens += (uint64_t)pred_n;
                    metrics.total_decode_ms += tg_ms;
                }
                if (as->gen_cnt >= 32 && tg_tps > metrics.peak_decode_tok_s) {
                    metrics.peak_decode_tok_s = tg_tps;
                    metrics.peak_decode_tokens = as->gen_cnt;
                    metrics.peak_decode_time = end_ep;
                }
                HttpReqRecord rec;
                rec.time_epoch_s = end_ep;
                rec.prompt_tokens = pp_n;
                rec.reused = as->reused;
                rec.output_tokens = as->gen_cnt;
                rec.prompt_ms = as->pp_ms;
                rec.decode_ms = tg_ms;
                rec.prefill_tok_s = pp_tps;
                rec.decode_tok_s = tg_tps;
                rec.hit_rate = hit_pct / 100.0;
                rec.duration_s = (as->pp_ms + tg_ms) / 1000.0;
                rec.drafts_accepted = da;
                rec.drafts_offered = dd;
                rec.spec_kind = as->slot_spec_kind;
                rec.spec_avg_len = req_avg_len;
                rec.draft_tok_s = req_draft_tps;
                rec.draft_ms = req_draft_ms;
                rec.verify_ms = req_verify_ms;
                rec.finish = cancelled ? "cancel" : ((as->gen_cnt >= job->max_tokens) ? "length" : "stop");
                metrics.recent.push_back(std::move(rec));
                if (metrics.recent.size() > 32) metrics.recent.pop_front();
            }

            as.reset();
            slot_busy[(size_t)s] = false;
            bool any_pf = false;
            for (int k = 0; k < S; ++k) if (slots[(size_t)k] && slots[(size_t)k]->prefilling) { any_pf = true; break; }
            if (!any_pf) {
                eng.set_hold_borrow(false);
                std::string rerr;
                eng.release_held_borrow(rerr);
            }
        };

        auto sync_live_metrics = [&](int q_size) {
            int act_cnt = 0, wrt_cnt = 0, pf_cnt = 0;
            int show_s = -1;
            int pref_s = -1;
            const auto now = std::chrono::steady_clock::now();
            std::vector<LiveSlotSnap> slot_snaps;
            slot_snaps.reserve((size_t)S);

            uint64_t agg_drafted = 0, agg_accepted = 0, agg_steps = 0;
            double agg_draft_tps = 0.0, agg_accept_tps = 0.0;
            double sum_draft_ms = 0.0, sum_verify_ms = 0.0;
            int n_draft_ms = 0, n_verify_ms = 0;
            bool any_df2 = false, any_mtp = false, any_lookup = false;
            double sum_slot_tps = 0.0;

            for (int i = 0; i < S; ++i) {
                if (!slots[(size_t)i]) continue;
                auto& as = *slots[(size_t)i];
                ++act_cnt;
                if (as.prefilling) {
                    ++pf_cnt;
                    if (pref_s < 0) pref_s = i;
                } else {
                    ++wrt_cnt;
                    // Smooth per-slot decode pace strictly over decode time (never collapses during prefill pauses).
                    if (as.win_toks > 0 && as.win_dec_ms > 0.0) {
                        const bool seed = (as.win_tps <= 0.0 && as.win_dec_ms >= 250.0);
                        const bool tick = (as.win_tps > 0.0 && as.win_dec_ms >= 1000.0);
                        if (seed || tick) {
                            const double raw_s = 1000.0 * (double)as.win_toks / as.win_dec_ms;
                            as.win_tps = (as.win_tps > 0.0) ? (0.65 * as.win_tps + 0.35 * raw_s) : raw_s;
                            as.win_toks = 0;
                            as.win_dec_ms = 0.0;
                        }
                    }
                    if (as.slot_drafted > 0) {
                        agg_drafted += as.slot_drafted;
                        agg_accepted += as.slot_accepted;
                        agg_steps += as.slot_spec_steps;
                        if (as.slot_spec_kind == "dflash2") any_df2 = true;
                        else if (as.slot_spec_kind == "mtp") any_mtp = true;
                        else if (as.slot_spec_kind == "lookup") any_lookup = true;
                        if (as.slot_draft_tps_ema > 0.0) agg_draft_tps += as.slot_draft_tps_ema;
                        if (as.slot_accept_tps_ema > 0.0) agg_accept_tps += as.slot_accept_tps_ema;
                        if (as.slot_draft_ms_ema > 0.0) { sum_draft_ms += as.slot_draft_ms_ema; ++n_draft_ms; }
                        if (as.slot_verify_ms_ema > 0.0) { sum_verify_ms += as.slot_verify_ms_ema; ++n_verify_ms; }
                    }
                }
                if (show_s < 0) {
                    show_s = i;
                } else {
                    const auto& sh = *slots[(size_t)show_s];
                    if (sh.prefilling && !as.prefilling) show_s = i;
                    else if (sh.prefilling == as.prefilling && as.job->req_id > sh.job->req_id) show_s = i;
                }
                LiveSlotSnap sp;
                sp.slot = i;
                sp.req_id = as.job->req_id;
                sp.prefilling = as.prefilling;
                sp.prompt_tokens = (int)as.job->prompt_ids.size();
                sp.prompt_read = as.reused + as.pp_done;
                sp.prompt_total = sp.prompt_tokens;
                sp.reused = as.reused;
                sp.generated = as.gen_cnt;
                sp.max_tokens = as.job->max_tokens;
                sp.elapsed_s = std::chrono::duration<double>(now - (as.prefilling ? as.t_pp0 : as.t_tg0)).count();
                if (as.prefilling) {
                    double avg_pp = (as.pp_ms > 1.0 && as.pp_done > 0) ? (1000.0 * (double)as.pp_done / as.pp_ms) : 0.0;
                    sp.pp_tok_s = (as.pp_tok_s_cur > 0.0) ? as.pp_tok_s_cur : avg_pp;
                } else {
                    double avg_slot_tps = (as.dec_active_ms > 1.0 && as.gen_cnt > 1)
                        ? (1000.0 * (double)(as.gen_cnt - 1) / as.dec_active_ms) : as.tg_ema_tps;
                    sp.tok_s = (as.win_tps > 0.0) ? as.win_tps : avg_slot_tps;
                    sum_slot_tps += sp.tok_s;
                    sp.spec_kind = as.slot_spec_kind;
                    sp.spec_drafted = as.slot_drafted;
                    sp.spec_accepted = as.slot_accepted;
                    sp.spec_steps = as.slot_spec_steps;
                    sp.spec_avg_len = as.slot_spec_steps > 0
                        ? (1.0 + (double)as.slot_accepted / (double)as.slot_spec_steps) : 0.0;
                    sp.spec_draft_tok_s = as.slot_draft_tps_ema;
                    sp.spec_accept_tok_s = as.slot_accept_tps_ema;
                    sp.spec_draft_ms = as.slot_draft_ms_ema;
                    sp.spec_verify_ms = as.slot_verify_ms_ema;
                }
                slot_snaps.push_back(std::move(sp));
            }

            if (wrt_cnt == 0) {
                last_tok_s = 0.0;
                last_ms_tok = 0.0;
                win_toks = 0;
                win_dec_ms = 0.0;
                win_had_prefill = (pf_cnt > 0);
                win_t0 = now;
                prev_wrt_cnt = 0;
            } else {
                if (wrt_cnt != prev_wrt_cnt) {
                    // Concurrency level changed: restart aggregate window cleanly so we don't blend 1-slot with N-slot.
                    if (prev_wrt_cnt > 0) {
                        last_tok_s = 0.0;
                        last_ms_tok = 0.0;
                    }
                    win_toks = 0;
                    win_dec_ms = 0.0;
                    win_t0 = now;
                    prev_wrt_cnt = wrt_cnt;
                }
                const double win_el = std::chrono::duration<double>(now - win_t0).count();
                const bool seed_agg = (last_tok_s <= 0.0 && win_dec_ms >= 250.0 && win_toks > 0);
                const bool tick_agg = (last_tok_s > 0.0 && win_dec_ms >= 1000.0 && win_toks > 0);
                if (seed_agg || tick_agg) {
                    const double raw_agg = 1000.0 * (double)win_toks / std::max(win_dec_ms, 1e-3);
                    last_tok_s = (last_tok_s > 0.0) ? (0.65 * last_tok_s + 0.35 * raw_agg) : raw_agg;
                    win_toks = 0;
                    win_dec_ms = 0.0;
                    win_had_prefill = (pf_cnt > 0);
                    win_t0 = now;
                } else if (win_el >= 2.0 && win_dec_ms == 0.0) {
                    // Hold steady last_tok_s during exclusive prefill pauses instead of collapsing to 0–1 tok/s.
                    win_had_prefill = (pf_cnt > 0);
                    win_t0 = now;
                }
            }
            const double display_tok_s = (wrt_cnt > 0) ? ((last_tok_s > 0.0) ? last_tok_s : sum_slot_tps) : 0.0;
            int total_active_gen = 0;
            for (const auto& sp : slot_snaps) {
                if (!sp.prefilling) total_active_gen += sp.generated;
            }
            const std::string agg_spec_kind = any_df2 ? "dflash2" : (any_mtp ? "mtp" : (any_lookup ? "lookup" : "off"));
            const double agg_avg_len = agg_steps > 0 ? (1.0 + (double)agg_accepted / (double)agg_steps) : 0.0;
            const double agg_draft_ms = n_draft_ms > 0 ? (sum_draft_ms / (double)n_draft_ms) : 0.0;
            const double agg_verify_ms = n_verify_ms > 0 ? (sum_verify_ms / (double)n_verify_ms) : 0.0;
            const auto& lst = eng.stats();
            static uint64_t prev_tier_lookups = 0, prev_tier_hits = 0, prev_tier_cpu = 0, prev_tier_promo = 0;
            const int exp_per_tok = std::max(1, eng.config().num_moe_layers * eng.config().num_experts_per_tok);
            double hit_now = lst.total_expert_lookups > 0
                ? (double)(lst.vram_expert_hits + lst.peer_expert_hits) / (double)lst.total_expert_lookups : 0.0;
            double cpu_per_tok = -1.0, promo_per_tok = -1.0;
            if (lst.total_expert_lookups > prev_tier_lookups) {
                const uint64_t dl = lst.total_expert_lookups - prev_tier_lookups;
                const uint64_t dh = (lst.vram_expert_hits + lst.peer_expert_hits >= prev_tier_hits)
                    ? (lst.vram_expert_hits + lst.peer_expert_hits - prev_tier_hits) : 0;
                const uint64_t dc = (lst.cpu_expert_misses >= prev_tier_cpu) ? (lst.cpu_expert_misses - prev_tier_cpu) : 0;
                const uint64_t dp = (lst.lru_promotions >= prev_tier_promo) ? (lst.lru_promotions - prev_tier_promo) : 0;
                if (dl >= (uint64_t)exp_per_tok) {
                    hit_now = (double)dh / (double)dl;
                    cpu_per_tok = (double)dc * (double)exp_per_tok / (double)dl;
                    promo_per_tok = (double)dp * (double)exp_per_tok / (double)dl;
                    prev_tier_lookups = lst.total_expert_lookups;
                    prev_tier_hits = lst.vram_expert_hits + lst.peer_expert_hits;
                    prev_tier_cpu = lst.cpu_expert_misses;
                    prev_tier_promo = lst.lru_promotions;
                }
            }
            {
                std::lock_guard<std::mutex> lk(metrics.mu);
                metrics.queued = q_size;
                metrics.active = act_cnt;
                metrics.writing = wrt_cnt;
                metrics.live_state = (wrt_cnt > 0) ? "generating" : (pf_cnt > 0 ? "reading" : "idle");
                metrics.live_tok_s = display_tok_s;
                if (wrt_cnt > 0 && total_active_gen >= 32 && display_tok_s > metrics.peak_decode_tok_s) {
                    metrics.peak_decode_tok_s = display_tok_s;
                    metrics.peak_decode_tokens = total_active_gen;
                    metrics.peak_decode_time = NcServerMetrics::now_epoch_s();
                }
                metrics.live_ms_tok = (wrt_cnt > 0) ? last_ms_tok : 0.0;
                metrics.live_vram_hit = hit_now;
                if (cpu_per_tok >= 0.0) {
                    metrics.live_cpu_per_tok = cpu_per_tok;
                    metrics.live_promo_per_tok = promo_per_tok;
                    metrics.have_tier_live = true;
                }
                // Active-window exact sums (not lifetime counters).
                metrics.live_draft_acc = agg_accepted;
                metrics.live_draft_off = agg_drafted;
                metrics.live_spec_kind = agg_spec_kind;
                metrics.live_spec_steps = agg_steps;
                metrics.live_spec_avg_len = agg_avg_len;
                metrics.live_draft_tok_s = agg_draft_tps;
                metrics.live_accept_tok_s = agg_accept_tps;
                metrics.live_draft_ms = agg_draft_ms;
                metrics.live_verify_ms = agg_verify_ms;
                // Lifetime totals from engine stats.
                metrics.total_draft_acc = lst.mtp_accepted;
                metrics.total_draft_off = lst.mtp_drafted;
                metrics.total_spec_steps = lst.mtp_steps;
                metrics.total_draft_ms = lst.mtp_draft_ms;
                metrics.total_verify_ms = lst.mtp_verify_ms;
                metrics.live_tier_time = NcServerMetrics::now_epoch_s();
                metrics.live_pf_active = (pf_cnt > 0);
                if (pref_s >= 0) {
                    const auto& pas = *slots[(size_t)pref_s];
                    metrics.live_pf_read = pas.reused + pas.pp_done;
                    metrics.live_pf_total = (int)pas.job->prompt_ids.size();
                    metrics.live_pf_reused = pas.reused;
                    double pps_live = (pas.pp_tok_s_cur > 0.0) ? pas.pp_tok_s_cur
                        : ((pas.pp_ms > 1.0 && pas.pp_done > 0) ? (1000.0 * (double)pas.pp_done / pas.pp_ms) : 0.0);
                    if (pps_live > 0.0) metrics.live_prefill_tok_s = pps_live;
                } else if (act_cnt == 0) {
                    metrics.live_pf_read = 0;
                    metrics.live_pf_total = 0;
                    metrics.live_pf_reused = 0;
                }
                if (show_s >= 0) {
                    const auto& as = *slots[(size_t)show_s];
                    metrics.live_prompt_tokens = (int)as.job->prompt_ids.size();
                    metrics.live_prompt_read = as.reused + as.pp_done;
                    metrics.live_prompt_reused = as.reused;
                    metrics.live_generated = as.gen_cnt;
                    metrics.live_max_tokens = as.job->max_tokens;
                    metrics.live_elapsed_s = std::chrono::duration<double>(
                        now - (as.prefilling ? as.t_pp0 : as.t_tg0)).count();
                }
                metrics.live_slots = std::move(slot_snaps);
            }
            if (act_cnt > 0 && std::chrono::duration<double>(now - last_hb_tp).count() >= 3.0) {
                last_hb_tp = now;
                std::fprintf(stderr,
                    "[nc-http] LIVE active=%d (w=%d r=%d q=%d) tok_s=%.1f step=%.1fms hit=%.1f%% kv=%d/%d (swap=%d)",
                    act_cnt, wrt_cnt, pf_cnt, q_size, display_tok_s, last_ms_tok, 100.0 * hit_now,
                    eng.kv_pool_pages_used(), eng.kv_pool_pages_total(), eng.kv_swapped_slots());
                if (agg_drafted > 0) {
                    const double spct = 100.0 * (double)agg_accepted / (double)agg_drafted;
                    std::fprintf(stderr, " %s=%.0f%%(%llu/%llu)@%.0fdt/s(%.2ft/st)",
                        agg_spec_kind.c_str(), spct,
                        (unsigned long long)agg_accepted, (unsigned long long)agg_drafted,
                        agg_draft_tps, agg_avg_len);
                }
                for (int i = 0; i < S; ++i) {
                    if (!slots[(size_t)i]) continue;
                    const auto& sa = *slots[(size_t)i];
                    if (sa.prefilling) {
                        double pct = sa.rem > 0 ? (100.0 * (double)sa.pp_done / (double)sa.rem) : 100.0;
                        std::fprintf(stderr, " | s%d(r #%llu):%d/%d(%.0f%%)@%.0ft/s",
                            i, (unsigned long long)sa.job->req_id, sa.reused + sa.pp_done,
                            (int)sa.job->prompt_ids.size(), pct, sa.pp_tok_s_cur);
                    } else {
                        double avg_s = (sa.dec_active_ms > 1.0 && sa.gen_cnt > 1)
                            ? (1000.0 * (double)(sa.gen_cnt - 1) / sa.dec_active_ms) : sa.tg_ema_tps;
                        double stps = (sa.win_tps > 0.0) ? sa.win_tps : avg_s;
                        std::fprintf(stderr, " | s%d(w #%llu):%d@%.1ft/s",
                            i, (unsigned long long)sa.job->req_id, sa.gen_cnt, stps);
                        if (sa.slot_drafted > 0) {
                            std::fprintf(stderr, "[%s:%.0f%%]", sa.slot_spec_kind.c_str(),
                                100.0 * (double)sa.slot_accepted / (double)sa.slot_drafted);
                        }
                    }
                }
                std::fprintf(stderr, "\n");
                std::fflush(stderr);
            }
        };

        auto last_eprof_flush = std::chrono::steady_clock::now();
        for (;;) {
            if (stop_sched.load(std::memory_order_acquire) ||
                (stop_flag && stop_flag->load(std::memory_order_acquire))) {
                break;
            }
            {
                const auto now_ep = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now_ep - last_eprof_flush).count() >= 300.0) {
                    last_eprof_flush = now_ep;
                    eng.flush_expert_profile(false);
                }
            }
            // 1. Check cancellations
            for (int i = 0; i < S; ++i) {
                if (slots[(size_t)i] && slots[(size_t)i]->job->cancel.load(std::memory_order_acquire)) {
                    finish_slot(i, true, false, "");
                }
            }

            // 2. Admit queued requests into idle slots
            int q_left = 0;
            for (;;) {
                std::shared_ptr<HttpGenJob> next_job;
                {
                    std::lock_guard<std::mutex> lk(sched_mu);
                    if (stop_sched.load(std::memory_order_acquire)) break;
                    if (!pending_jobs.empty()) {
                        for (int i = 0; i < S; ++i) {
                            if (!slot_busy[(size_t)i]) { next_job = pending_jobs.front(); pending_jobs.pop_front(); break; }
                        }
                    }
                    q_left = (int)pending_jobs.size();
                }
                if (!next_job) break;
                if (next_job->cancel.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> lk(next_job->mu);
                    next_job->done = true;
                    next_job->cv.notify_all();
                    continue;
                }
                std::string aerr;
                const int pp_tot = (int)next_job->prompt_ids.size();
                const int kv_variant = (eng.ablate_active() && next_job->ablate_on) ? 1 : 0;
                int s = eng.acquire_slot_for_prompt(next_job->prompt_ids.data(), pp_tot,
                                                    next_job->prompt_hashes.data(), slot_busy, aerr,
                                                    kv_variant);
                if (s < 0) {
                    std::lock_guard<std::mutex> lk(sched_mu);
                    pending_jobs.push_front(std::move(next_job));
                    q_left = (int)pending_jobs.size();
                    break;
                }
                slot_busy[(size_t)s] = true;
                if (eng.ablate_active()) eng.set_slot_ablate(s, next_job->ablate_on);
                auto as = std::make_unique<ActiveSlot>();
                as->job = next_job;
                as->rng.seed(next_job->seed);
                as->reused = eng.slot_cur_pos(s);
                {
                    const bool exact_cont = (as->reused > 0 && as->reused == pp_tot);
                    auto rres = radix_cache.resolve(next_job->prompt_hashes, kv_variant, as->reused, exact_cont);
                    if (rres.tier == RadixTier::NVME_RADIX && !rres.disk_path.empty()) {
                        std::string derr;
                        if (eng.load_slot_from_disk(s, rres.disk_path, &slot_busy, derr)) {
                            as->reused = eng.slot_cur_pos(s);
                            std::fprintf(stderr, "[nc-http] #%llu NVME-RADIX restore slot=%d %d/%d tokens (%s)\n",
                                         (unsigned long long)next_job->req_id, s, as->reused, pp_tot,
                                         rres.disk_path.c_str());
                        } else {
                            std::fprintf(stderr, "[nc-http] #%llu NVME-RADIX skipped (%s)\n",
                                         (unsigned long long)next_job->req_id, derr.c_str());
                        }
                    }
                }
                as->rem = pp_tot - as->reused;
                as->t_pp0 = std::chrono::steady_clock::now();
                as->last_log_tp = as->t_pp0;
                const auto& est = eng.stats();
                as->start_lookups = est.total_expert_lookups;
                as->start_hits    = est.vram_expert_hits;
                as->start_peer    = est.peer_expert_hits;
                as->start_drafted = est.mtp_drafted;
                as->start_acc     = est.mtp_accepted;

                {
                    std::lock_guard<std::mutex> lk(metrics.mu);
                    metrics.prefill_sampled_this_req = false;
                    metrics.live_prefill_tok_s = 0.0;
                }

                // Encode uncached images for [reused .. pp_tot)
                bool img_ok = true;
                std::string img_err;
                if (!next_job->req_images.empty()) {
                    const int img_tok_id = eng.config().vis_image_token_id;
                    const int skip_img_rows = (int)std::count(next_job->prompt_ids.begin(), next_job->prompt_ids.begin() + as->reused, img_tok_id);
                    const int rem_img_rows  = (int)std::count(next_job->prompt_ids.begin() + as->reused, next_job->prompt_ids.end(), img_tok_id);
                    if (rem_img_rows > 0) {
                        const int H = eng.config().dim;
                        NcEncodedImage slice;
                        slice.grid_w = rem_img_rows;
                        slice.grid_h = 1;
                        slice.embeddings_bf16.reserve((size_t)rem_img_rows * (size_t)H);
                        int row_cursor = 0;
                        for (const auto& ri : next_job->req_images) {
                            const int r_end = row_cursor + ri.num_rows;
                            if (r_end > skip_img_rows) {
                                NcEncodedImage eimg;
                                std::shared_ptr<const NcEncodedImage> cached_sp;
                                if (img_cache.lookup_encoded(ri.url, cached_sp) && cached_sp) {
                                    eimg = *cached_sp;
                                } else {
                                    auto pit = next_job->pre_encoded_imgs.find(ri.url);
                                    if (pit != next_job->pre_encoded_imgs.end() && pit->second) {
                                        eimg = *pit->second;
                                        img_cache.put_encoded(ri.url, eimg);
                                    } else {
                                        auto vit = next_job->pre_imgs.find(ri.url);
                                        if (vit == next_job->pre_imgs.end()) {
                                            img_ok = false;
                                            img_err = "image cache entry evicted before encode";
                                            break;
                                        }
                                        if (!eng.encode_image(vit->second, eimg, img_err)) {
                                            img_ok = false;
                                            break;
                                        }
                                        img_cache.put_encoded(ri.url, eimg);
                                    }
                                }
                                const int take_from = std::max(0, skip_img_rows - row_cursor);
                                if (take_from < eimg.num_img_tokens()) {
                                    slice.embeddings_bf16.insert(
                                        slice.embeddings_bf16.end(),
                                        eimg.embeddings_bf16.begin() + (size_t)take_from * (size_t)H,
                                        eimg.embeddings_bf16.end());
                                }
                            }
                            row_cursor = r_end;
                        }
                        if (img_ok) {
                            const size_t got_rows = slice.embeddings_bf16.size() / (size_t)std::max(1, H);
                            if ((int)got_rows != rem_img_rows) {
                                img_ok = false;
                                img_err = "image embedding count mismatch with [IMG] tokens: encoded " +
                                          std::to_string(got_rows) + " rows for " + std::to_string(rem_img_rows) + " tokens";
                            } else {
                                as->rem_images.push_back(std::move(slice));
                            }
                        }
                    }
                }
                slots[(size_t)s] = std::move(as);
                {
                    int act_now = 0;
                    for (int k = 0; k < S; ++k) if (slots[(size_t)k]) ++act_now;
                    std::fprintf(stderr,
                        "[nc-http] #%llu ADMIT slot=%d active=%d/%d queued=%d prompt=%d (reused=%d, rem=%d)\n",
                        (unsigned long long)next_job->req_id, s, act_now, S, q_left, pp_tot,
                        slots[(size_t)s]->reused, slots[(size_t)s]->rem);
                    std::fflush(stderr);
                }
                if (!img_ok) {
                    finish_slot(s, false, true, img_err);
                }
            }

            if (stop_sched.load(std::memory_order_acquire)) {
                for (int i = 0; i < S; ++i) finish_slot(i, true, false, "");
                break;
            }

            int prefill_s = -1;
            std::vector<int> dec_slots;
            for (int i = 0; i < S; ++i) {
                if (!slots[(size_t)i]) continue;
                if (slots[(size_t)i]->prefilling) { if (prefill_s < 0) prefill_s = i; }
                else dec_slots.push_back(i);
            }

            if (prefill_s < 0 && dec_slots.empty()) {
                sync_live_metrics(q_left);
                std::unique_lock<std::mutex> lk(sched_mu);
                sched_cv.wait_for(lk, std::chrono::seconds(30), [&]() {
                    return stop_sched.load(std::memory_order_acquire) || !pending_jobs.empty();
                });
                if (stop_sched.load(std::memory_order_acquire)) break;
                continue;
            }

            // 3. Zero-pause mixed prefill+decode scheduling:
            // - Prefill + active decode(s) -> run BOTH in one lockstep mixed batch (no stop-the-world pauses!)
            // - Prefill alone              -> full-speed chunked forward_slot_tokens (up to 4K)
            // - Decode alone               -> release held borrow once, then pure batched/speculative decode
            static const int mix_T_cfg = []() {
                const char* e = std::getenv("STRATA_NC_MIX_T");
                int v = e ? std::atoi(e) : 1024;
                return std::clamp(v, 16, 4096);
            }();

            auto commit_prefill_progress = [&](int pf_s, int take, double step_ms, bool is_final,
                                               int first_tok, bool no_other_dec) {
                auto& as = *slots[(size_t)pf_s];
                auto& job = *as.job;
                as.pp_done += take;
                as.pp_ms += step_ms;
                const double chunk_pps = (double)take / std::max(step_ms / 1000.0, 1e-9);
                const double avg_pps = (double)as.pp_done / std::max(as.pp_ms / 1000.0, 1e-9);
                as.pp_tok_s_cur = avg_pps;
                const auto t_now = std::chrono::steady_clock::now();
                {
                    std::lock_guard<std::mutex> lk(metrics.mu);
                    metrics.live_pf_active = !is_final;
                    metrics.live_pf_read = as.reused + as.pp_done;
                    metrics.live_pf_total = (int)job.prompt_ids.size();
                    metrics.live_pf_reused = as.reused;
                    if (avg_pps > 0.0) metrics.live_prefill_tok_s = avg_pps;
                    if (no_other_dec) {
                        metrics.live_prompt_read = as.reused + as.pp_done;
                        metrics.live_elapsed_s = std::chrono::duration<double>(t_now - as.t_pp0).count();
                    }
                    if (is_final && !metrics.prefill_sampled_this_req) {
                        metrics.pending_prefill_hist = avg_pps;
                        if (metrics.hist_prefill_tok_s.size() < 2) {
                            http_detail::NcServerMetrics::push_hist(metrics.hist_prefill_tok_s, 0.0);
                            http_detail::NcServerMetrics::push_hist(metrics.hist_tok_s, 0.0);
                            http_detail::NcServerMetrics::push_hist(metrics.hist_prefill_tok_s, avg_pps);
                            http_detail::NcServerMetrics::push_hist(metrics.hist_tok_s, 0.0);
                            metrics.pending_prefill_hist = 0.0;
                        }
                    }
                }
                if (as.rem >= 512 && (is_final || std::chrono::duration<double>(t_now - as.last_log_tp).count() >= 1.5)) {
                    as.last_log_tp = t_now;
                    double pct = as.rem > 0 ? (100.0 * (double)as.pp_done / (double)as.rem) : 100.0;
                    std::fprintf(stderr,
                        "[nc-http] #%llu PREFILL slot=%d %d/%d (tot=%d/%d, %.1f%%) chunk=%d @ %.1f tok/s (avg %.1f tok/s) kv=%d/%d\n",
                        (unsigned long long)job.req_id, pf_s, as.pp_done, as.rem,
                        as.reused + as.pp_done, (int)job.prompt_ids.size(), pct, take, chunk_pps, avg_pps,
                        eng.kv_pool_pages_used(), eng.kv_pool_pages_total());
                    std::fflush(stderr);
                }
                if (is_final) {
                    eng.save_slot_kv_checkpoint(pf_s);
                    {
                        const int kv_v = (eng.ablate_active() && job.ablate_on) ? 1 : 0;
                        radix_cache.record_turn_anchor(job.prompt_hashes, kv_v, true);
                        if (radix_cache.disk_enabled() && (int)job.prompt_hashes.size() >= radix_cache.min_disk_tokens()) {
                            std::string dpath = radix_cache.make_disk_path(job.prompt_hashes, kv_v);
                            uint64_t fbytes = 0;
                            std::string derr;
                            if (eng.save_slot_to_disk(pf_s, dpath, &fbytes, derr)) {
                                radix_cache.register_disk_checkpoint(job.prompt_hashes, kv_v, dpath, fbytes);
                            }
                        }
                    }
                    as.spec = std::make_unique<NcSpecSession>(eng, opts);
                    as.spec->seed_prompt(job.prompt_ids, eng.config());
                    as.spec->seed_token(first_tok);
                    as.next_id = first_tok;
                    as.gen_cnt = 1;
                    as.prefilling = false;
                    as.t_tg0 = t_now;
                    as.last_tok_tp = t_now;
                    as.last_log_tp = t_now;
                    {
                        std::lock_guard<std::mutex> lk(job.mu);
                        job.out_toks.push_back(first_tok);
                    }
                    job.cv.notify_one();
                    if (first_tok == TekkenTokenizer::ID_EOS || as.gen_cnt >= job.max_tokens) {
                        finish_slot(pf_s, false, false, "");
                    }
                }
            };

            auto commit_decode_step = [&](int s, const int* toks, int n,
                                          std::chrono::steady_clock::time_point t_step, bool seed_spec,
                                          double step_ms) {
                auto& as = *slots[(size_t)s];
                auto& job = *as.job;
                bool done_tok = false;
                int added = 0;
                {
                    std::lock_guard<std::mutex> lk(job.mu);
                    for (int k = 0; k < n; ++k) {
                        int tok_i = toks[k];
                        if (seed_spec && as.spec) as.spec->seed_token(tok_i);
                        job.out_toks.push_back(tok_i);
                        ++as.gen_cnt;
                        ++added;
                        as.next_id = tok_i;
                        if (tok_i == TekkenTokenizer::ID_EOS || as.gen_cnt >= job.max_tokens) {
                            done_tok = true;
                            break;
                        }
                    }
                }
                const double dt_ms = std::chrono::duration<double, std::milli>(t_step - as.last_tok_tp).count();
                as.last_tok_tp = t_step;
                if (dt_ms > 0.5 && added > 0) {
                    double inst_tps = 1000.0 * (double)added / dt_ms;
                    as.tg_ema_tps = (as.tg_ema_tps > 0.0) ? (0.80 * as.tg_ema_tps + 0.20 * inst_tps) : inst_tps;
                }
                if (step_ms > 0.0) {
                    as.win_dec_ms += step_ms;
                    as.dec_active_ms += step_ms;
                }
                as.win_toks += added;
                win_toks += added;
                job.cv.notify_one();
                if (done_tok) finish_slot(s, false, false, "");
            };

            // Full-prompt KV cache hit (reused == prompt length): there are no prompt tokens left
            // to run. The restored checkpoint already holds the hidden state of the final prompt
            // token, so project it through the LM head to obtain the first output token.
            if (prefill_s >= 0 && slots[(size_t)prefill_s]) {
                auto& as = *slots[(size_t)prefill_s];
                if (as.prefilling && as.rem == as.pp_done) {
                    auto& job = *as.job;
                    int first_tok = 0;
                    std::string serr;
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!eng.sample_saved_h_logits(prefill_s, job.temp, job.top_p, job.min_p, job.top_k,
                                                   as.rng, first_tok, serr)) {
                        finish_slot(prefill_s, false, true, serr);
                    } else {
                        const double step_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        commit_prefill_progress(prefill_s, 0, step_ms, true, first_tok, dec_slots.empty());
                    }
                    continue;
                }
            }

            if (sched_mode == 2 && (prefill_s < 0 || dec_slots.empty())) {
                burst_dec_left = 0;
            }
            const bool burst_decoding = (sched_mode == 2 && prefill_s >= 0 && !dec_slots.empty() && burst_dec_left > 0);

            bool ran_mixed_step = false;
            if (sched_mode == 0 && prefill_s >= 0 && !dec_slots.empty()) {
                auto& as = *slots[(size_t)prefill_s];
                auto& job = *as.job;
                const int left = as.rem - as.pp_done;
                const int mix_T = std::min(mix_T_cfg, std::max(1, opts.max_chunk));
                const int pg_tot = std::max(1, eng.kv_pool_pages_total());
                const int pg_sz = std::max(1, pl.kv_page_size);

                std::vector<NcBatchStepItem> items;
                std::vector<int> batch_sids;
                const int pf_base_pos = eng.slot_cur_pos(prefill_s);
                int dec_pages = 0;
                int mix_take = std::max(1, std::min(left, std::max(1, mix_T - 1)));
                for (int s : dec_slots) {
                    const auto& das = *slots[(size_t)s];
                    const int next_dec_cnt = (int)items.size() + 1;
                    const int next_take = std::max(1, std::min(left, std::max(1, mix_T - next_dec_cnt)));
                    const int pf_pages = (pf_base_pos + next_take + pg_sz - 1) / pg_sz;
                    const int need_p = (eng.slot_cur_pos(s) + pg_sz) / pg_sz;
                    if (pf_pages + dec_pages + need_p > pg_tot) break;
                    dec_pages += need_p;
                    mix_take = next_take;
                    items.push_back({s, das.next_id, das.job->temp, das.job->top_p, das.job->min_p, das.job->top_k, &slots[(size_t)s]->rng});
                    items.back().ablate = das.job->ablate_on;
                    batch_sids.push_back(s);
                }

                if (!items.empty()) {
                    ran_mixed_step = true;
                    win_had_prefill = true;
                    const int take = mix_take;
                    const bool is_final = (as.pp_done + take == as.rem);
                    bool more_pf = !is_final;
                    if (!more_pf) {
                        for (int k = 0; k < S; ++k) if (k != prefill_s && slots[(size_t)k] && slots[(size_t)k]->prefilling) { more_pf = true; break; }
                    }
                    eng.set_hold_borrow(true);

                    const int off = as.reused + as.pp_done;
                    std::vector<const uint16_t*> pf_emb_ov;
                    size_t next_img_cursor = as.img_tok_cursor;
                    if (!as.rem_images.empty()) {
                        const int img_tok_id = eng.config().vis_image_token_id;
                        const int H_dim = eng.config().dim;
                        const auto& flat = as.rem_images[0].embeddings_bf16;
                        const size_t total_rows = flat.size() / (size_t)std::max(1, H_dim);
                        int chunk_img_rows = 0;
                        for (int j = 0; j < take; ++j) {
                            if (job.prompt_ids[(size_t)(off + j)] == img_tok_id) ++chunk_img_rows;
                        }
                        if (chunk_img_rows > 0) {
                            if (next_img_cursor + (size_t)chunk_img_rows > total_rows) {
                                finish_slot(prefill_s, false, true,
                                            "image embedding count mismatch with [IMG] tokens");
                                continue;
                            }
                            pf_emb_ov.assign((size_t)take, nullptr);
                            for (int j = 0; j < take; ++j) {
                                if (job.prompt_ids[(size_t)(off + j)] == img_tok_id) {
                                    pf_emb_ov[(size_t)j] = flat.data() + next_img_cursor * (size_t)H_dim;
                                    ++next_img_cursor;
                                }
                            }
                        }
                    }

                    NcMixedPrefillSlice pf_slice;
                    pf_slice.slot_id = prefill_s;
                    pf_slice.token_ids = job.prompt_ids.data() + off;
                    pf_slice.P = take;
                    pf_slice.need_logit = is_final;
                    pf_slice.temp = job.temp;
                    pf_slice.top_p = job.top_p;
                    pf_slice.min_p = job.min_p;
                    pf_slice.top_k = job.top_k;
                    pf_slice.rng = &as.rng;
                    pf_slice.token_hashes = job.prompt_hashes.data() + off;
                    pf_slice.emb_overrides = pf_emb_ov.empty() ? nullptr : pf_emb_ov.data();
                    pf_slice.ablate = job.ablate_on;

                    std::vector<int> dec_nxts;
                    int pf_first_tok = 0;
                    std::string merr;
                    const auto ts0 = std::chrono::steady_clock::now();
                    if (!eng.step_mixed_batch(items, &pf_slice, dec_nxts, is_final ? &pf_first_tok : nullptr, merr)) {
                        for (int s : batch_sids) finish_slot(s, false, true, merr);
                        finish_slot(prefill_s, false, true, merr);
                    } else {
                        const auto t_step = std::chrono::steady_clock::now();
                        const double step_ms = std::chrono::duration<double, std::milli>(t_step - ts0).count();
                        as.img_tok_cursor = next_img_cursor;
                        last_ms_tok = ema_upd(last_ms_tok, step_ms, 0.25);
                        win_dec_ms += step_ms;
                        for (size_t i = 0; i < batch_sids.size(); ++i) {
                            int tok_i = dec_nxts[i];
                            commit_decode_step(batch_sids[i], &tok_i, 1, t_step, true, step_ms);
                        }
                        commit_prefill_progress(prefill_s, take, step_ms, is_final, pf_first_tok, false);
                        if (!more_pf) {
                            eng.set_hold_borrow(false);
                            std::string rerr;
                            eng.release_held_borrow(rerr);
                        }
                    }
                }
            }

            if (!ran_mixed_step && prefill_s >= 0 && !burst_decoding) {
                win_had_prefill = true;
                auto& as = *slots[(size_t)prefill_s];
                auto& job = *as.job;
                const int left = as.rem - as.pp_done;
                const int mix_cap = std::min(mix_T_cfg, std::max(1, opts.max_chunk));
                const int take = (sched_mode == 2 && !dec_slots.empty())
                               ? std::min(left, burst_prefill_q)
                               : (sched_mode == 0 && !dec_slots.empty())
                                   ? std::min(left, mix_cap)
                                   : left;
                const bool is_final = (as.pp_done + take == as.rem);
                const int off = as.reused + as.pp_done;
                std::vector<NcEncodedImage> rem_img_slice;
                const std::vector<NcEncodedImage>* img_p = nullptr;
                size_t next_img_cursor = as.img_tok_cursor;
                if (!as.rem_images.empty()) {
                    const int img_tok_id = eng.config().vis_image_token_id;
                    const int H_dim = eng.config().dim;
                    const auto& flat = as.rem_images[0].embeddings_bf16;
                    const size_t total_rows = flat.size() / (size_t)std::max(1, H_dim);
                    int chunk_img_rows = 0;
                    for (int j = 0; j < take; ++j) {
                        if (job.prompt_ids[(size_t)(off + j)] == img_tok_id) ++chunk_img_rows;
                    }
                    if (chunk_img_rows > 0) {
                        if (next_img_cursor + (size_t)chunk_img_rows > total_rows) {
                            finish_slot(prefill_s, false, true,
                                        "image embedding count mismatch with [IMG] tokens");
                            continue;
                        }
                        const size_t end_row = next_img_cursor + (size_t)chunk_img_rows;
                        NcEncodedImage sl_im;
                        sl_im.embeddings_bf16.assign(
                            flat.data() + next_img_cursor * (size_t)H_dim,
                            flat.data() + end_row * (size_t)H_dim);
                        sl_im.grid_w = chunk_img_rows;
                        sl_im.grid_h = 1;
                        rem_img_slice.push_back(std::move(sl_im));
                        img_p = &rem_img_slice;
                        next_img_cursor = end_row;
                    }
                }
                bool more_pf = !is_final;
                if (!more_pf) {
                    for (int k = 0; k < S; ++k) if (k != prefill_s && slots[(size_t)k] && slots[(size_t)k]->prefilling) { more_pf = true; break; }
                }
                eng.set_hold_borrow(more_pf);

                sync_live_metrics(q_left);
                auto on_pp_prog = [&](int read_tok, int /*tot*/, double el_ms) {
                    const double tot_ms = as.pp_ms + el_ms;
                    const int done_toks = as.pp_done + read_tok;
                    const double avg_pp = (tot_ms > 0.5) ? (1000.0 * (double)done_toks / tot_ms) : 0.0;
                    const double cur_pp = (el_ms > 0.5) ? (1000.0 * (double)read_tok / el_ms) : avg_pp;
                    const double show_pp = (avg_pp > 0.0) ? avg_pp : cur_pp;
                    as.pp_tok_s_cur = show_pp;
                    const auto t_now = std::chrono::steady_clock::now();
                    {
                        std::lock_guard<std::mutex> lk(metrics.mu);
                        metrics.live_pf_active = true;
                        metrics.live_pf_read = as.reused + done_toks;
                        metrics.live_pf_total = (int)job.prompt_ids.size();
                        metrics.live_pf_reused = as.reused;
                        if (show_pp > 0.0) metrics.live_prefill_tok_s = show_pp;
                        if (dec_slots.empty()) {
                            metrics.live_prompt_read = as.reused + done_toks;
                            metrics.live_elapsed_s = std::chrono::duration<double>(t_now - as.t_pp0).count();
                        }
                        for (auto& sl : metrics.live_slots) {
                            if (sl.slot == prefill_s) {
                                sl.prompt_read = as.reused + done_toks;
                                if (show_pp > 0.0) sl.pp_tok_s = show_pp;
                                sl.elapsed_s = std::chrono::duration<double>(t_now - as.t_pp0).count();
                                break;
                            }
                        }
                    }
                    if (std::chrono::duration<double>(t_now - as.last_log_tp).count() >= 2.0) {
                        as.last_log_tp = t_now;
                        double pct = as.rem > 0 ? (100.0 * (double)done_toks / (double)as.rem) : 100.0;
                        std::fprintf(stderr,
                            "[nc-http] #%llu PREFILL slot=%d %d/%d (tot=%d/%d, %.1f%%) @ %.1f tok/s (avg %.1f tok/s) kv=%d/%d\n",
                            (unsigned long long)job.req_id, prefill_s, done_toks, as.rem,
                            as.reused + done_toks, (int)job.prompt_ids.size(), pct, cur_pp, avg_pp,
                            eng.kv_pool_pages_used(), eng.kv_pool_pages_total());
                        std::fflush(stderr);
                    }
                };

                std::string ferr;
                int tmp_id = 0;
                const auto t_pf0 = std::chrono::steady_clock::now();
                if (!eng.forward_slot_tokens(prefill_s, job.prompt_ids.data() + off, take, false,
                                             nullptr, is_final ? &tmp_id : nullptr, ferr, on_pp_prog,
                                             img_p, job.prompt_hashes.data() + off)) {
                    finish_slot(prefill_s, false, true, ferr);
                    continue;
                }
                as.img_tok_cursor = next_img_cursor;
                if (is_final && job.temp > 0.0f) {
                    if (!eng.sample_slot_last_logits_gpu(prefill_s, job.temp, job.top_p, job.min_p, job.top_k, as.rng, tmp_id, ferr)) {
                        finish_slot(prefill_s, false, true, ferr);
                        continue;
                    }
                }
                const double chunk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
                commit_prefill_progress(prefill_s, take, chunk_ms, is_final, tmp_id, dec_slots.empty());
                if (sched_mode == 2 && !dec_slots.empty()) burst_dec_left = burst_decode_steps;
            } else if (!ran_mixed_step && !dec_slots.empty()) {
                if (sched_mode == 2 && prefill_s >= 0) {
                    // Burst mode: keep the borrowed tail lent across decode bursts (workspace switches to perm)
                    // so repeated prefill quanta do not pay borrow_end + borrow_begin host restore copies.
                    eng.set_hold_borrow(true);
                } else {
                    eng.set_hold_borrow(false);
                    {
                        std::string rerr;
                        eng.release_held_borrow(rerr);
                    }
                }
                auto ts0 = std::chrono::steady_clock::now();
                int step_toks_emitted = 0;
                if (dec_slots.size() == 1) {
                    const int s = dec_slots[0];
                    auto& as = *slots[(size_t)s];
                    auto& job = *as.job;
                    eng.set_active_slot(s);
                    std::vector<int> step_toks;
                    NcSpecStepInfo sinfo;
                    std::string serr;
                    if (!as.spec->step(eng, as.next_id, job.max_tokens - as.gen_cnt,
                                       job.temp, job.top_p, job.min_p, job.top_k, as.rng, step_toks, serr, &sinfo)) {
                        finish_slot(s, false, true, serr);
                    } else if (!step_toks.empty()) {
                        const auto t_step = std::chrono::steady_clock::now();
                        const double s_ms = std::chrono::duration<double, std::milli>(t_step - ts0).count();
                        step_toks_emitted += (int)step_toks.size();
                        if (sinfo.used_spec && sinfo.drafted > 0) {
                            const char* sk = sinfo.from_lookup ? "lookup" : (sinfo.from_dflash2 ? "dflash2" : "mtp");
                            record_slot_spec(s, sk,
                                             !sinfo.from_lookup,
                                             sinfo.drafted, sinfo.accepted, sinfo.draft_ms, sinfo.verify_ms);
                        }
                        commit_decode_step(s, step_toks.data(), (int)step_toks.size(), t_step, false, s_ms);
                    }
                } else {
                    const int pg_tot = std::max(1, eng.kv_pool_pages_total());
                    const int pg_sz = std::max(1, pl.kv_page_size);
                    size_t bi0 = 0;
                    while (bi0 < dec_slots.size()) {
                        std::vector<NcBatchStepItem> items;
                        std::vector<int> batch_sids;
                        int acc_pages = 0;
                        while (bi0 < dec_slots.size()) {
                            const int s = dec_slots[bi0];
                            const auto& as = *slots[(size_t)s];
                            int need_p = (eng.slot_cur_pos(s) + pg_sz) / pg_sz;
                            if (!items.empty() && acc_pages + need_p > pg_tot) break;
                            acc_pages += need_p;
                            items.push_back({s, as.next_id, as.job->temp, as.job->top_p, as.job->min_p, as.job->top_k, &slots[(size_t)s]->rng});
                            items.back().ablate = as.job->ablate_on;
                            batch_sids.push_back(s);
                            ++bi0;
                        }
                        std::vector<std::vector<int>> nxts;
                        std::vector<NcBatchMtpSlotStat> bm_stats;
                        std::string berr;
                        const auto tb0 = std::chrono::steady_clock::now();
                        if (!eng.step_batch_slots_mtp(items, opts.mtp_depth, nxts, berr, &bm_stats)) {
                            for (int s : batch_sids) finish_slot(s, false, true, berr);
                        } else {
                            const auto t_step = std::chrono::steady_clock::now();
                            const double b_ms = std::chrono::duration<double, std::milli>(t_step - tb0).count();
                            for (size_t i = 0; i < batch_sids.size(); ++i) {
                                if (i < bm_stats.size() && bm_stats[i].used_mtp) {
                                    record_slot_spec(batch_sids[i], bm_stats[i].used_dflash2 ? "dflash2" : "mtp", true,
                                                     bm_stats[i].drafted, bm_stats[i].accepted,
                                                     bm_stats[i].draft_ms, bm_stats[i].verify_ms);
                                }
                                const auto& tv = nxts[i];
                                if (!tv.empty()) {
                                    step_toks_emitted += (int)tv.size();
                                    commit_decode_step(batch_sids[i], tv.data(), (int)tv.size(), t_step, true, b_ms);
                                }
                            }
                        }
                    }
                }
                const auto ts1 = std::chrono::steady_clock::now();
                const double step_ms_tot = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                // Per-answer ms/token (divides out speculative multi-token emissions, not raw step latency).
                if (step_toks_emitted > 0) {
                    const double per_ans_ms_tok = (step_ms_tot * (double)dec_slots.size()) / (double)step_toks_emitted;
                    last_ms_tok = ema_upd(last_ms_tok, per_ans_ms_tok, 0.25);
                }
                win_dec_ms += step_ms_tot;
            }
            if (sched_mode == 2 && burst_decoding && burst_dec_left > 0) --burst_dec_left;
            sync_live_metrics(q_left);
        }
        // Wake any in-flight or queued HTTP client threads so shutdown drains cleanly without hanging.
        for (int i = 0; i < S; ++i) {
            if (slots[(size_t)i]) finish_slot(i, true, false, "");
        }
        std::deque<std::shared_ptr<HttpGenJob>> leftover;
        {
            std::lock_guard<std::mutex> lk(sched_mu);
            leftover.swap(pending_jobs);
        }
        for (auto& j : leftover) {
            {
                std::lock_guard<std::mutex> lk(j->mu);
                j->done = true;
            }
            j->cv.notify_all();
        }
    });
    struct SchedGuard {
        NcEngine& eng_ref;
        std::atomic<bool>& st;
        std::condition_variable& cv;
        std::thread& th;
        ~SchedGuard() {
            st.store(true, std::memory_order_release);
            cv.notify_all();
            if (th.joinable()) th.join();
            eng_ref.set_stop_flag(nullptr);
        }
    } sched_guard{eng, stop_sched, sched_cv, sched_thread};

    auto handle_client = [&](nc_sock_t cli, uint64_t conn_id) {
        bool cli_closed = false;
        auto close_cli_once = [&]() {
            if (cli_closed) return;
            cli_closed = true;
            std::lock_guard<std::mutex> lk(active_socks_mu);
            active_socks.erase(conn_id);
            nc_close_sock(cli);
        };
        struct ConnGuard {
            std::atomic<int>& cnt;
            std::mutex& mu;
            std::condition_variable& cv;
            std::function<void()> close_fn;
            ~ConnGuard() {
                close_fn();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cnt.fetch_sub(1, std::memory_order_acq_rel);
                }
                cv.notify_all();
            }
        } conn_guard{active_conns, active_socks_mu, active_conns_cv, close_cli_once};
        apply_socket_timeouts(cli, 30);
        HttpRequest req;
        HttpReadResult rr = read_http_request(cli, req);
        if (rr == HttpReadResult::PayloadTooLarge) {
            send_json_response(cli, 413, "Payload Too Large", "{\"error\":{\"message\":\"Request body exceeds 64 MiB limit\",\"type\":\"invalid_request_error\"}}");
            close_cli_once();
            return;
        }
        if (rr == HttpReadResult::HeaderTooLarge) {
            send_json_response(cli, 431, "Request Header Fields Too Large", "{\"error\":{\"message\":\"Request headers exceed 64 KiB limit\",\"type\":\"invalid_request_error\"}}");
            close_cli_once();
            return;
        }
        if (rr != HttpReadResult::Ok) {
            close_cli_once();
            return;
        }

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            close_cli_once();
            return;
        }

        const bool is_static_or_health =
            (req.method == "GET" && (req.path == "/" || req.path == "/index.html" ||
                                     req.path.rfind("/web/", 0) == 0 || req.path.rfind("/fonts/", 0) == 0 ||
                                     req.path == "/favicon.ico" || req.path == "/health" || req.path == "/v1/health"));
        if (!server_api_key.empty() && !is_static_or_health) {
            std::string got;
            auto ait = req.headers.find("authorization");
            if (ait != req.headers.end() && ait->second.rfind("Bearer ", 0) == 0) {
                got = ait->second.substr(7);
            } else {
                auto xit = req.headers.find("x-api-key");
                if (xit != req.headers.end()) got = xit->second;
            }
            if (got != server_api_key) {
                send_json_response(cli, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"invalid_request_error\"}}");
                close_cli_once();
                return;
            }
        }

        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            std::string body;
            const char* mime = "text/html; charset=utf-8";
            if (has_web_ui && read_static_web_file(web_root, "index.html", body, mime)) {
                send_bytes_response(cli, 200, "OK", mime, body, "Cache-Control: no-cache\r\n");
            } else {
                std::string fallback =
                    "<!doctype html><html><body style=\"font-family:system-ui;background:#19191d;color:#eee;padding:32px\">"
                    "<h2>strata-nemochonk API ready</h2><p>Pass <code>--web-dir /path/to/serve/web</code> to serve the Strata Web UI, "
                    "or connect an OpenAI client to <code>/v1</code>.</p></body></html>";
                send_bytes_response(cli, 200, "OK", "text/html; charset=utf-8", fallback);
            }
            close_cli_once();
            return;
        }

        if (req.method == "GET" && (req.path.rfind("/web/", 0) == 0 || req.path.rfind("/fonts/", 0) == 0 || req.path == "/favicon.ico")) {
            std::string rel = (req.path == "/favicon.ico") ? "icon-32.png"
                            : (req.path.rfind("/fonts/", 0) == 0) ? req.path.substr(1)
                            : req.path.substr(5);
            std::string body;
            const char* mime = "application/octet-stream";
            if (has_web_ui && read_static_web_file(web_root, rel, body, mime)) {
                send_bytes_response(cli, 200, "OK", mime, body, "Cache-Control: no-cache\r\n");
            } else {
                send_json_response(cli, 404, "Not Found", "{\"error\":\"Not found\"}");
            }
            close_cli_once();
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            uint64_t done_n = req_counter.load(std::memory_order_relaxed);
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"model_label\":\"" << json_escape(model_id)
                << "\",\"max_context\":" << opts.max_ctx
                << ",\"images\":" << (pl.vision_loaded ? "true" : "false")
                << ",\"text_only\":" << (!eng.config().has_vision ? "true" : "false")
                << ",\"kv\":\"" << (pl.kv_fp8 ? "fp8" : "bf16") << "\""
                << ",\"api_key\":" << (server_api_key.empty() ? "false" : "true")
                << ",\"mcp_tools\":false"
                << ",\"history_thinking\":true"
                << ",\"thinking_levels\":[\"none\",\"low\",\"high\",\"max\"]"
                << ",\"ablate\":{\"available\":" << (eng.ablate_active() ? "true" : "false")
                << ",\"default\":" << ((eng.ablate_active() && opts.ablate_default) ? "true" : "false")
                << ",\"why\":\"" << (eng.ablate_active() ? "" : "no refusal direction loaded for this model") << "\"}"
                << ",\"version\":\"strata-nemochonk\""
                << ",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"dflash2\":" << (pl.dflash2_loaded ? "true" : "false")
                << ",\"dflash2_depth\":" << pl.dflash2_depth
                << ",\"spec_mode\":\"" << json_escape(opts.spec_mode) << "\""
                << ",\"borrow\":" << (pl.borrow_enabled ? "true" : "false")
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << done_n;
            {
                const auto rs = radix_cache.stats();
                oss << ",\"radix\":{\"disk_enabled\":" << (radix_cache.disk_enabled() ? "true" : "false")
                    << ",\"nodes\":" << rs.nodes_count
                    << ",\"anchors\":" << rs.anchors_count
                    << ",\"hits\":{\"msg_continue\":" << rs.hits_msg_continue
                    << ",\"turn_rewind\":" << rs.hits_turn_rewind
                    << ",\"exact_prefix\":" << rs.hits_exact_prefix
                    << ",\"radix_rewind\":" << rs.hits_radix_rewind
                    << ",\"nvme_radix\":" << rs.hits_nvme_radix
                    << ",\"miss\":" << rs.misses << "}"
                    << ",\"disk\":{\"saves\":" << rs.disk_saves
                    << ",\"loads\":" << rs.disk_loads
                    << ",\"superseded\":" << rs.disk_superseded
                    << ",\"evictions\":" << rs.disk_evictions
                    << ",\"bytes_used\":" << rs.disk_bytes_used
                    << ",\"bytes_budget\":" << rs.disk_bytes_budget << "}}";
            }
            oss
                << ",\"defaults\":{\"reasoning_effort\":\"" << json_escape(scfg.default_reasoning_effort)
                << "\",\"temperature\":" << scfg.default_temp
                << ",\"top_p\":" << scfg.default_top_p
                << ",\"top_k\":" << scfg.default_top_k
                << ",\"min_p\":" << scfg.default_min_p << "}}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }

        if (req.method == "GET" && req.path == "/metrics") {
#ifndef _WIN32
            auto gpu_reads = nvml.sample();
            const std::string gpu_names_str = nvml.combined_names();
#endif
            constexpr double GIB_B = 1024.0 * 1024.0 * 1024.0;
            const bool spec_can = (opts.spec_max_draft > 0 && opts.spec_mode != "none");
            const bool spec_sfx = spec_can && (opts.spec_mode == "auto" || opts.spec_mode == "suffix");
            const bool spec_df2 = spec_can && pl.dflash2_loaded && (opts.spec_mode == "auto" || opts.spec_mode == "dflash2");
            const bool spec_mtp = spec_can && pl.mtp_loaded && !spec_df2 && (opts.spec_mode == "auto" || opts.spec_mode == "mtp");
            std::string spec_json = "[";
            if (spec_df2) spec_json += "\"DFlash2\"";
            if (spec_mtp) { if (spec_json.size() > 1) spec_json += ","; spec_json += "\"MTP\""; }
            if (spec_sfx) {
                if (spec_json.size() > 1) spec_json += ",";
                spec_json += "\"Suffix\"";
            }
            spec_json += "]";
            std::ostringstream oss;
            std::lock_guard<std::mutex> lk(metrics.mu);
            const double now_s = NcServerMetrics::now_epoch_s();
            const bool show_pf = metrics.live_pf_active || (metrics.live_state == "reading");
            static const bool batch_mtp_cfg = []() {
                const char* e = std::getenv("STRATA_NC_BATCH_MTP");
                return e != nullptr && std::atoi(e) != 0;
            }();
            static const bool batch_df2_cfg = []() {
                const char* e = std::getenv("STRATA_NC_BATCH_DF2");
                return (e == nullptr) || (std::atoi(e) != 0);
            }();
            const bool batch_mtp_on = (batch_mtp_cfg && pl.mtp_loaded) || (batch_df2_cfg && pl.dflash2_loaded);
            const double tot_draft_tps = (metrics.total_draft_ms > 0.5 && metrics.total_draft_off > 0)
                ? (1000.0 * (double)metrics.total_draft_off / metrics.total_draft_ms) : 0.0;
            const int total_vram_slots_all = pl.total_vram_experts + pl.total_peer_experts;
            oss << "{\"time\":" << now_s
                << ",\"engine\":{\"model\":\"" << json_escape(model_id)
                << "\",\"model_label\":\"" << json_escape(model_id)
                << "\",\"engine_kind\":\"nemochonk\""
                << ",\"backend\":\"cuda\",\"max_context\":" << opts.max_ctx
                << ",\"trained_context\":" << pl.trained_ctx
                << ",\"kv\":\"" << (pl.kv_fp8 ? "fp8" : "bf16") << "\""
                << ",\"total_slots\":" << eng.max_slots()
                << ",\"kv_resident\":" << pl.kv_pool_tokens
                << ",\"kv_pages_used\":" << eng.kv_pool_pages_used()
                << ",\"kv_pages_total\":" << eng.kv_pool_pages_total()
                << ",\"kv_swapped\":" << eng.kv_swapped_slots()
                << ",\"images\":" << (pl.vision_loaded ? "true" : "false")
                << ",\"experts\":" << pl.total_moe_experts
                << ",\"vram_slots\":" << total_vram_slots_all
                << ",\"expert_slots\":" << total_vram_slots_all
                << ",\"vram_gb\":" << total_expert_vram_gb
                << ",\"ram_gb\":" << total_ram_gb
                << ",\"borrow\":" << (pl.borrow_enabled ? 1 : 0)
                << ",\"numa_interleaved\":" << (pl.numa_interleaved ? "true" : "false")
                << ",\"dflash\":" << (pl.dflash2_loaded ? 1 : 0)
                << ",\"mtp\":" << (pl.mtp_loaded ? 1 : 0)
                << ",\"lookup\":" << (spec_sfx ? 1 : 0)
                << ",\"mtp_loaded\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"dflash2_loaded\":" << (pl.dflash2_loaded ? "true" : "false")
                << ",\"dflash2_depth\":" << pl.dflash2_depth
                << ",\"batch_mtp\":" << (batch_mtp_on ? "true" : "false")
                << ",\"speculation\":" << spec_json << "}"
                << ",\"live\":{\"state\":\"" << metrics.live_state
                << "\",\"active\":" << metrics.active
                << ",\"queued\":" << metrics.queued
                << ",\"writing\":" << metrics.writing
                << ",\"prefilling\":" << (metrics.live_pf_active ? "true" : "false")
                << ",\"prompt_tokens\":" << metrics.live_prompt_tokens
                << ",\"prompt_read\":" << (show_pf ? std::to_string(metrics.live_pf_active ? metrics.live_pf_read : metrics.live_prompt_read) : std::string("null"))
                << ",\"prompt_total\":" << (show_pf ? std::to_string(metrics.live_pf_active ? metrics.live_pf_total : metrics.live_prompt_tokens) : std::string("null"))
                << ",\"prompt_reused\":" << (metrics.live_state != "idle" ? std::to_string(metrics.live_prompt_reused) : std::string("null"))
                << ",\"generated\":" << metrics.live_generated
                << ",\"max_tokens\":" << metrics.live_max_tokens
                << ",\"elapsed_s\":" << metrics.live_elapsed_s
                << ",\"tok_s\":" << (((metrics.live_state == "generating" || metrics.writing > 0) && metrics.live_tok_s > 0.0) ? std::to_string(metrics.live_tok_s) : std::string("null"))
                << ",\"prefill_tok_s_mean\":" << ((metrics.live_state != "idle" && metrics.live_prefill_tok_s > 0.0) ? std::to_string(metrics.live_prefill_tok_s) : std::string("null"))
                << ",\"spec_kind\":\"" << metrics.live_spec_kind << "\""
                << ",\"spec_drafted\":" << metrics.live_draft_off
                << ",\"spec_accepted\":" << metrics.live_draft_acc
                << ",\"spec_steps\":" << metrics.live_spec_steps
                << ",\"spec_avg_len\":" << metrics.live_spec_avg_len
                << ",\"draft_tok_s\":" << metrics.live_draft_tok_s
                << ",\"accept_tok_s\":" << metrics.live_accept_tok_s
                << ",\"draft_ms\":" << metrics.live_draft_ms
                << ",\"verify_ms\":" << metrics.live_verify_ms
                << ",\"slots\":[";
            for (size_t si = 0; si < metrics.live_slots.size(); ++si) {
                if (si) oss << ',';
                const auto& sl = metrics.live_slots[si];
                oss << "{\"id\":" << sl.slot
                    << ",\"req_id\":" << sl.req_id
                    << ",\"state\":\"" << (sl.prefilling ? "reading" : "writing") << "\""
                    << ",\"prompt_tokens\":" << sl.prompt_tokens
                    << ",\"prompt_read\":" << sl.prompt_read
                    << ",\"prompt_total\":" << sl.prompt_total
                    << ",\"reused\":" << sl.reused
                    << ",\"generated\":" << sl.generated
                    << ",\"max_tokens\":" << sl.max_tokens
                    << ",\"tok_s\":" << sl.tok_s
                    << ",\"pp_tok_s\":" << sl.pp_tok_s
                    << ",\"elapsed_s\":" << sl.elapsed_s
                    << ",\"spec_kind\":\"" << sl.spec_kind << "\""
                    << ",\"spec_drafted\":" << sl.spec_drafted
                    << ",\"spec_accepted\":" << sl.spec_accepted
                    << ",\"spec_steps\":" << sl.spec_steps
                    << ",\"spec_pct\":" << (sl.spec_drafted > 0 ? std::to_string(100.0 * (double)sl.spec_accepted / (double)sl.spec_drafted) : std::string("null"))
                    << ",\"spec_avg_len\":" << sl.spec_avg_len
                    << ",\"spec_draft_tok_s\":" << sl.spec_draft_tok_s
                    << ",\"spec_accept_tok_s\":" << sl.spec_accept_tok_s
                    << ",\"spec_draft_ms\":" << sl.spec_draft_ms
                    << ",\"spec_verify_ms\":" << sl.spec_verify_ms << "}";
            }
            oss << "]}";
            auto emit_arr_raw = [&](const char* key, const std::deque<double>& q, bool comma) {
                if (comma) oss << ',';
                oss << "\"" << key << "\":[";
                for (size_t i = 0; i < q.size(); ++i) {
                    if (i) oss << ',';
                    oss << q[i];
                }
                oss << "]";
            };
            oss << ",\"tiers\":{\"now\":{\"time\":" << (metrics.live_tier_time > 0.0 ? metrics.live_tier_time : now_s)
                << ",\"vram_used\":" << total_vram_slots_all
                << ",\"ram_used\":" << std::max(0, pl.total_moe_experts - total_vram_slots_all)
                << ",\"vram_gb\":" << total_expert_vram_gb
                << ",\"ram_gb\":" << total_ram_gb
                << ",\"ms_tok\":" << (metrics.live_ms_tok > 0.0 ? std::to_string(metrics.live_ms_tok) : std::string("null"))
                << ",\"vram_hit\":" << metrics.live_vram_hit
                << ",\"cpu\":" << (metrics.have_tier_live ? std::to_string(metrics.live_cpu_per_tok) : std::string("null"))
                << ",\"promo\":" << (metrics.have_tier_live ? std::to_string(metrics.live_promo_per_tok) : std::string("null"))
                << ",\"draft_acc\":" << metrics.live_draft_acc
                << ",\"draft_off\":" << metrics.live_draft_off << "},\"history\":{";
            emit_arr_raw("cpu", metrics.hist_tier_cpu, false);
            emit_arr_raw("promo", metrics.hist_tier_promo, true);
            emit_arr_raw("vram_hit", metrics.hist_tier_vram_hit, true);
            oss << "}}"
                << ",\"gpu_map\":[";
            for (int i = 0; i < pl.num_gpus; ++i) {
                if (i) oss << ',';
                uint64_t w_b = (uint64_t)(pl.dense_gib[(size_t)i] * GIB_B);
                uint64_t dr_b = (i < (int)pl.drafter_gib.size()) ? (uint64_t)(pl.drafter_gib[(size_t)i] * GIB_B) : 0;
                uint64_t kv_b = (uint64_t)(pl.kv_state_gib[(size_t)i] * GIB_B);
                uint64_t act_b = (i < (int)pl.act_gib.size()) ? (uint64_t)(pl.act_gib[(size_t)i] * GIB_B) : 0;
                uint64_t pool_b = (uint64_t)(pl.expert_vram_gib[(size_t)i] * GIB_B);
                uint64_t free_b = (i < (int)pl.free_gib.size()) ? (uint64_t)(pl.free_gib[(size_t)i] * GIB_B) : 0;
                uint64_t tot_b = w_b + dr_b + kv_b + act_b + pool_b + free_b;
                std::string gname;
#ifndef _WIN32
                if ((size_t)i < gpu_reads.size() && gpu_reads[(size_t)i].valid) {
                    if (gpu_reads[(size_t)i].mem_total > 0) tot_b = gpu_reads[(size_t)i].mem_total;
                    if (gpu_reads[(size_t)i].mem_total >= gpu_reads[(size_t)i].mem_used) {
                        free_b = gpu_reads[(size_t)i].mem_total - gpu_reads[(size_t)i].mem_used;
                    }
                    gname = gpu_reads[(size_t)i].name;
                }
#endif
                uint64_t used_acc = w_b + dr_b + kv_b + act_b + pool_b + free_b;
                uint64_t rest_b = (tot_b > used_acc) ? (tot_b - used_acc) : 0;
                uint64_t borrow_b = (i < (int)pl.borrow_gib.size()) ? (uint64_t)(pl.borrow_gib[(size_t)i] * GIB_B) : 0;
                int gpu_slots = (i < (int)pl.vram_slots_total.size() && pl.vram_slots_total[(size_t)i] > 0)
                    ? pl.vram_slots_total[(size_t)i]
                    : (i < (int)pl.vram_slots_per_moe.size() ? pl.vram_slots_per_moe[(size_t)i] : 0);
                oss << "{\"dev\":" << i
                    << ",\"index\":" << (i < (int)pl.gpu_ids.size() ? pl.gpu_ids[(size_t)i] : i)
                    << ",\"name\":\"" << json_escape(gname) << "\""
                    << ",\"total\":" << tot_b
                    << ",\"free\":" << free_b
                    << ",\"ctx\":" << opts.max_ctx
                    << ",\"slots\":" << gpu_slots
                    << ",\"drafter\":" << dr_b
                    << ",\"borrow\":" << borrow_b
                    << ",\"layers\":[" << (i < (int)pl.block_start.size() ? pl.block_start[(size_t)i] : 0)
                    << "," << (i < (int)pl.block_end.size() ? pl.block_end[(size_t)i] : 0) << "]"
                    << ",\"parts\":{\"weights\":" << w_b << ",\"drafter\":" << dr_b << ",\"kv\":" << kv_b
                    << ",\"act\":" << act_b << ",\"pool\":" << pool_b << ",\"rest\":" << rest_b << "}}";
            }
            oss << "],\"hardware\":{\"gpus\":[";
#ifndef _WIN32
            double sum_util = 0.0, sum_pwr = 0.0, sum_plim = 0.0, sum_pcie_rx = 0.0;
            uint64_t sum_mem_u = 0, sum_mem_t = 0;
            int n_nvml = 0, n_pcie_rx = 0, max_temp = 0, min_gen = 0, min_gen_max = 0, min_w = 0;
            for (size_t i = 0; i < gpu_reads.size(); ++i) {
                if (i) oss << ',';
                const auto& r = gpu_reads[i];
                if (r.valid) {
                    ++n_nvml;
                    sum_util += (double)r.util;
                    sum_pwr += r.power;
                    sum_plim += r.power_limit;
                    sum_mem_u += r.mem_used;
                    sum_mem_t += r.mem_total;
                    max_temp = std::max(max_temp, r.temp);
                    min_gen = (min_gen == 0 || (r.pcie_gen > 0 && r.pcie_gen < min_gen)) ? r.pcie_gen : min_gen;
                    min_gen_max = (min_gen_max == 0 || (r.pcie_gen_max > 0 && r.pcie_gen_max < min_gen_max)) ? r.pcie_gen_max : min_gen_max;
                    min_w = (min_w == 0 || (r.pcie_width > 0 && r.pcie_width < min_w)) ? r.pcie_width : min_w;
                    if (r.pcie_rx_mb >= 0.0) { sum_pcie_rx += r.pcie_rx_mb; ++n_pcie_rx; }
                }
                oss << "{\"index\":" << (i < pl.gpu_ids.size() ? pl.gpu_ids[i] : (int)i)
                    << ",\"util\":" << r.util
                    << ",\"power\":" << r.power
                    << ",\"power_limit\":" << r.power_limit
                    << ",\"temp\":" << r.temp
                    << ",\"pcie_gen\":" << r.pcie_gen
                    << ",\"pcie_gen_max\":" << (r.pcie_gen_max > 0 ? r.pcie_gen_max : r.pcie_gen)
                    << ",\"pcie_width\":" << r.pcie_width
                    << ",\"pcie_rx_mb\":" << (r.pcie_rx_mb >= 0.0 ? std::to_string(r.pcie_rx_mb) : std::string("null"))
                    << ",\"mem_used\":" << r.mem_used
                    << ",\"mem_total\":" << r.mem_total << "}";
            }
            oss << "]";
            if (n_nvml > 0) {
                oss << ",\"gpu_util\":" << (sum_util / (double)n_nvml)
                    << ",\"gpu_power\":" << sum_pwr
                    << ",\"gpu_power_limit\":" << sum_plim
                    << ",\"gpu_temp\":" << max_temp
                    << ",\"gpu_mem_used\":" << sum_mem_u
                    << ",\"gpu_mem_total\":" << sum_mem_t
                    << ",\"gpu_pcie_gen\":" << min_gen
                    << ",\"gpu_pcie_gen_max\":" << (min_gen_max > 0 ? min_gen_max : min_gen)
                    << ",\"gpu_pcie_width\":" << min_w;
                if (n_pcie_rx > 0) oss << ",\"gpu_pcie_rx_mb\":" << sum_pcie_rx;
            }
            const auto& hr = metrics.last_host;
            if (hr.cpu_pct >= 0.0) oss << ",\"cpu\":" << hr.cpu_pct;
            if (hr.cpu_temp >= 0.0) oss << ",\"cpu_temp\":" << hr.cpu_temp;
            oss << ",\"ram_used\":" << (hr.ram_used > 0 ? hr.ram_used : (uint64_t)(total_ram_gb * GIB_B));
            if (hr.ram_total > 0) oss << ",\"ram_total\":" << hr.ram_total;
            if (hr.disk_read_mb >= 0.0) oss << ",\"disk_read_mb\":" << hr.disk_read_mb;
            if (hr.disk_write_mb >= 0.0) oss << ",\"disk_write_mb\":" << hr.disk_write_mb;
            oss << ",\"ram_used_gb\":" << total_ram_gb << "}"
                << ",\"hardware_static\":{\"gpu_backend\":\"CUDA\",\"gpu_count\":" << pl.num_gpus
                << ",\"gpu_vram_gb\":" << total_vram_gb
                << ",\"psutil\":true";
            if (!gpu_names_str.empty()) oss << ",\"gpu_name\":\"" << json_escape(gpu_names_str) << "\"";
            if (!host_mon.cpu_name().empty()) oss << ",\"cpu_name\":\"" << json_escape(host_mon.cpu_name()) << "\"";
            if (host_mon.cores() > 0) oss << ",\"cores\":" << host_mon.cores();
            if (host_mon.threads() > 0) oss << ",\"threads\":" << host_mon.threads();
#else
            oss << "]";
            oss << ",\"ram_used\":" << (uint64_t)(total_ram_gb * GIB_B)
                << ",\"ram_used_gb\":" << total_ram_gb << "}"
                << ",\"hardware_static\":{\"gpu_backend\":\"CUDA\",\"gpu_count\":" << pl.num_gpus
                << ",\"gpu_vram_gb\":" << total_vram_gb;
#endif
            oss << "}";
            oss << ",\"totals\":{\"requests\":" << metrics.requests_served
                << ",\"since\":" << metrics.start_epoch_s
                << ",\"prompt_tokens\":" << metrics.total_prompt_tokens
                << ",\"reused\":" << metrics.total_reused_tokens
                << ",\"output_tokens\":" << metrics.total_output_tokens
                << ",\"decoded_tokens\":" << metrics.total_decoded_tokens
                << ",\"prompt_ms\":" << metrics.total_prompt_ms
                << ",\"decode_ms\":" << metrics.total_decode_ms
                << ",\"draft_accepted\":" << metrics.total_draft_acc
                << ",\"draft_offered\":" << metrics.total_draft_off
                << ",\"spec_steps\":" << metrics.total_spec_steps
                << ",\"draft_ms\":" << metrics.total_draft_ms
                << ",\"verify_ms\":" << metrics.total_verify_ms
                << ",\"draft_tok_s\":" << tot_draft_tps;
            if (metrics.peak_decode_tok_s > 0.0) {
                oss << ",\"peak_decode\":{\"tok_s\":" << metrics.peak_decode_tok_s
                    << ",\"tokens\":" << metrics.peak_decode_tokens
                    << ",\"time\":" << metrics.peak_decode_time << "}";
            }
            auto emit_arr = [&](const char* key, const std::deque<double>& q) {
                oss << ",\"" << key << "\":[";
                for (size_t i = 0; i < q.size(); ++i) {
                    if (i) oss << ',';
                    oss << q[i];
                }
                oss << "]";
            };
            oss << "},\"history\":{\"tok_s\":[";
            for (size_t i = 0; i < metrics.hist_tok_s.size(); ++i) {
                if (i) oss << ',';
                oss << metrics.hist_tok_s[i];
            }
            oss << "]";
            emit_arr("prefill_tok_s_mean", metrics.hist_prefill_tok_s);
            emit_arr("gpu_util", metrics.hist_gpu_util);
            emit_arr("gpu_power", metrics.hist_gpu_power);
            emit_arr("gpu_temp", metrics.hist_gpu_temp);
            emit_arr("gpu_mem_used", metrics.hist_gpu_mem_used);
            emit_arr("gpu_pcie_rx_mb", metrics.hist_gpu_pcie_rx_mb);
            emit_arr("cpu", metrics.hist_cpu);
            emit_arr("cpu_temp", metrics.hist_cpu_temp);
            emit_arr("ram_used", metrics.hist_ram_used);
            emit_arr("disk_read_mb", metrics.hist_disk_read_mb);
            oss << "},\"requests\":[";
            size_t rcnt = 0;
            for (auto it = metrics.recent.rbegin(); it != metrics.recent.rend(); ++it) {
                if (rcnt++) oss << ',';
                oss << "{\"time\":" << it->time_epoch_s
                    << ",\"prompt_tokens\":" << it->prompt_tokens
                    << ",\"reused\":" << it->reused
                    << ",\"output_tokens\":" << it->output_tokens
                    << ",\"prompt_ms\":" << it->prompt_ms
                    << ",\"decode_ms\":" << it->decode_ms
                    << ",\"prefill_tok_s\":" << (it->prefill_tok_s > 0.0 ? std::to_string(it->prefill_tok_s) : std::string("null"))
                    << ",\"decode_tok_s\":" << (it->decode_tok_s > 0.0 ? std::to_string(it->decode_tok_s) : std::string("null"))
                    << ",\"hit_rate\":" << it->hit_rate
                    << ",\"duration_s\":" << it->duration_s
                    << ",\"drafts_accepted\":" << it->drafts_accepted
                    << ",\"drafts_offered\":" << it->drafts_offered
                    << ",\"spec_kind\":\"" << it->spec_kind << "\""
                    << ",\"spec_avg_len\":" << it->spec_avg_len
                    << ",\"draft_tok_s\":" << it->draft_tok_s
                    << ",\"draft_ms\":" << it->draft_ms
                    << ",\"verify_ms\":" << it->verify_ms
                    << ",\"finish\":\"" << it->finish << "\"}";
            }
            oss << "]}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }

        if (req.method == "GET" && req.path == "/metrics/prometheus") {
#ifndef _WIN32
            auto gpu_reads = nvml.sample();
#endif
            std::lock_guard<std::mutex> lk(metrics.mu);
            std::ostringstream oss;
            oss << "# HELP strata_nc_requests_total Finished requests since server start\n"
                << "# TYPE strata_nc_requests_total counter\n"
                << "strata_nc_requests_total " << metrics.requests_served << "\n"
                << "# HELP strata_nc_prompt_tokens_total Prompt tokens processed\n"
                << "# TYPE strata_nc_prompt_tokens_total counter\n"
                << "strata_nc_prompt_tokens_total " << metrics.total_prompt_tokens << "\n"
                << "# HELP strata_nc_output_tokens_total Output tokens generated\n"
                << "# TYPE strata_nc_output_tokens_total counter\n"
                << "strata_nc_output_tokens_total " << metrics.total_output_tokens << "\n"
                << "# HELP strata_nc_decode_tok_s Live decode throughput (tokens/s)\n"
                << "# TYPE strata_nc_decode_tok_s gauge\n"
                << "strata_nc_decode_tok_s " << metrics.live_tok_s << "\n"
                << "# HELP strata_nc_vram_hit_ratio Share of routed experts served from VRAM\n"
                << "# TYPE strata_nc_vram_hit_ratio gauge\n"
                << "strata_nc_vram_hit_ratio " << metrics.live_vram_hit << "\n"
                << "# HELP strata_nc_expert_slots_vram Routed expert slots cached in VRAM\n"
                << "# TYPE strata_nc_expert_slots_vram gauge\n"
                << "strata_nc_expert_slots_vram " << (pl.total_vram_experts + pl.total_peer_experts) << "\n"
                << "# HELP strata_nc_experts_total Total routed experts in model\n"
                << "# TYPE strata_nc_experts_total gauge\n"
                << "strata_nc_experts_total " << pl.total_moe_experts << "\n";
#ifndef _WIN32
            for (size_t i = 0; i < gpu_reads.size(); ++i) {
                if (!gpu_reads[i].valid) continue;
                int idx = (i < pl.gpu_ids.size()) ? pl.gpu_ids[i] : (int)i;
                oss << "strata_nc_gpu_util_pct{gpu=\"" << idx << "\"} " << gpu_reads[i].util << "\n"
                    << "strata_nc_gpu_power_watts{gpu=\"" << idx << "\"} " << gpu_reads[i].power << "\n"
                    << "strata_nc_gpu_temp_celsius{gpu=\"" << idx << "\"} " << gpu_reads[i].temp << "\n"
                    << "strata_nc_gpu_mem_used_bytes{gpu=\"" << idx << "\"} " << gpu_reads[i].mem_used << "\n";
            }
            if (metrics.last_host.cpu_pct >= 0.0) oss << "strata_nc_cpu_pct " << metrics.last_host.cpu_pct << "\n";
            if (metrics.last_host.ram_used > 0) oss << "strata_nc_ram_used_bytes " << metrics.last_host.ram_used << "\n";
#endif
            send_bytes_response(cli, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", oss.str());
            close_cli_once();
            return;
        }

        if (req.method == "GET" && req.path == "/mcp") {
            send_json_response(cli, 200, "OK", "{\"servers\":[],\"tools\":0}");
            close_cli_once();
            return;
        }
        if ((req.method == "GET" || req.method == "POST") && req.path == "/settings") {
            send_json_response(cli, 200, "OK", "{\"shared\":false,\"defaults\":null}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/models") {
            std::string body;
            const double now_s = NcServerMetrics::now_epoch_s();
            {
                std::lock_guard<std::mutex> lk(models_cache_mu);
                if (!models_cache_json.empty() && (now_s - models_cache_ts) < 5.0) {
                    body = models_cache_json;
                }
            }
#ifndef _WIN32
            if (body.empty() && !repo_root_str.empty()) {
                int fds[2];
                if (::pipe(fds) == 0) {
                    ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
                    ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
                    ::fcntl(fds[0], F_SETFL, O_NONBLOCK);
                    posix_spawn_file_actions_t fa;
                    posix_spawn_file_actions_init(&fa);
                    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
                    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
                    posix_spawn_file_actions_addclose(&fa, fds[0]);
                    posix_spawn_file_actions_addclose(&fa, fds[1]);
                    static const char* kPyScript =
                        "import json,os,sys; from pathlib import Path; "
                        "r=Path(sys.argv[1]); sys.path.insert(0,str(r/'serve')); sys.path.insert(0,str(r/'tools')); "
                        "import models; cfg=os.environ.get('STRATA_NC_CONFIG_PATH') or None; "
                        "out=models.listing(r,cfg); "
                        "out.update(restarts=False,running=Path(cfg).name if cfg else None,restarting=None,"
                        "deleted=None,loaded=True,can_unload=False,pull=None,leftovers=None); "
                        "print(json.dumps(out))";
                    char* argv[] = {
                        const_cast<char*>("python3"),
                        const_cast<char*>("-c"),
                        const_cast<char*>(kPyScript),
                        const_cast<char*>(repo_root_str.c_str()),
                        nullptr
                    };
                    pid_t pid = -1;
                    int sp_rc = ::posix_spawnp(&pid, "python3", &fa, nullptr, argv, environ);
                    posix_spawn_file_actions_destroy(&fa);
                    ::close(fds[1]);
                    if (sp_rc == 0 && pid > 0) {
                        std::string out;
                        char buf[4096];
                        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                        bool timed_out = false;
                        for (;;) {
                            int rem_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                                deadline - std::chrono::steady_clock::now()).count();
                            if (rem_ms <= 0) { timed_out = true; break; }
                            struct pollfd pfd{fds[0], POLLIN | POLLHUP, 0};
                            int pr = ::poll(&pfd, 1, rem_ms);
                            if (pr < 0) { if (errno == EINTR) continue; break; }
                            if (pr == 0) { timed_out = true; break; }
                            ssize_t n = ::read(fds[0], buf, sizeof(buf));
                            if (n > 0) out.append(buf, (size_t)n);
                            else if (n == 0) break;
                            else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) break;
                        }
                        ::close(fds[0]);
                        if (timed_out) { ::kill(pid, SIGKILL); }
                        int status = 0;
                        ::waitpid(pid, &status, 0);
                        if (!timed_out && WIFEXITED(status) && WEXITSTATUS(status) == 0 && !out.empty() && out.front() == '{') {
                            body = std::move(out);
                            std::lock_guard<std::mutex> lk(models_cache_mu);
                            models_cache_json = body;
                            models_cache_ts = now_s;
                        }
                    } else {
                        ::close(fds[0]);
                    }
                }
            }
#endif
            if (body.empty()) {
                std::ostringstream oss;
                oss << "{\"models\":[{\"file\":\"running\",\"path\":\"" << json_escape(opts.model_dir)
                    << "\",\"model\":\"" << json_escape(model_id)
                    << "\",\"shown\":\"" << json_escape(model_id)
                    << "\",\"family\":\"nemochonk\",\"quant\":\"NemoChonk\",\"backend\":\"cuda\""
                    << ",\"running\":true,\"ok\":true,\"missing\":null,\"folder\":\"" << json_escape(opts.model_dir)
                    << "\",\"port\":" << scfg.port
                    << ",\"settings\":{\"context\":" << opts.max_ctx << ",\"draft\":\"" << json_escape(opts.spec_mode)
                    << "\",\"gpus\":[";
                for (size_t i = 0; i < pl.gpu_ids.size(); ++i) { if (i) oss << ','; oss << pl.gpu_ids[i]; }
                oss << "],\"images\":" << (pl.vision_loaded ? "true" : "false")
                    << ",\"kv\":\"" << (pl.kv_fp8 ? "fp8" : "bf16") << "\",\"parallel\":" << eng.max_slots()
                    << ",\"env\":{}},\"setup\":{},\"choices\":{\"images\":" << (eng.config().has_vision ? "true" : "false")
                    << ",\"text_only\":" << (!eng.config().has_vision ? "true" : "false")
                    << ",\"draft\":[\"auto\",\"none\"]}}],\"gpus\":[],\"contexts\":[8192,32768,131072,262144,524288,1048576]"
                    << ",\"restarts\":false,\"running\":\"running\",\"loaded\":true,\"can_unload\":false}";
                body = oss.str();
            }
            send_json_response(cli, 200, "OK", body);
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/report") {
            std::lock_guard<std::mutex> lk(metrics.mu);
            std::ostringstream oss;
            oss << "FastMaya / strata-nemochonk report\n"
                << "Model: " << model_id << "\n"
                << "Model dir: " << opts.model_dir << "\n"
                << "Context: " << opts.max_ctx << " (trained " << pl.trained_ctx << "), KV: " << (pl.kv_fp8 ? "FP8" : "BF16") << "\n"
                << "Experts: " << (pl.total_vram_experts + pl.total_peer_experts) << " / " << pl.total_moe_experts
                << " in VRAM (" << total_expert_vram_gb << " GiB), RAM backing " << total_ram_gb << " GiB\n"
                << "Speculation: mode=" << opts.spec_mode << " dflash2=" << (pl.dflash2_loaded ? "on" : "off")
                << " mtp=" << (pl.mtp_loaded ? "on" : "off") << " borrow=" << (pl.borrow_enabled ? "on" : "off") << "\n"
                << "Vision: " << (pl.vision_loaded ? "on" : (eng.config().has_vision ? "off" : "text-only")) << "\n"
                << "GPUs (" << pl.num_gpus << "):\n";
            for (int i = 0; i < pl.num_gpus; ++i) {
                int gid = (i < (int)pl.gpu_ids.size()) ? pl.gpu_ids[(size_t)i] : i;
                int gs = (i < (int)pl.vram_slots_total.size()) ? pl.vram_slots_total[(size_t)i] : 0;
                oss << "  GPU " << gid << ": blocks [" << pl.block_start[(size_t)i] << "," << pl.block_end[(size_t)i]
                    << ") dense=" << pl.dense_gib[(size_t)i] << "GiB kv=" << pl.kv_state_gib[(size_t)i]
                    << "GiB pool=" << pl.expert_vram_gib[(size_t)i] << "GiB (" << gs << " slots)\n";
            }
            oss << "Requests served: " << metrics.requests_served
                << " (prompt=" << metrics.total_prompt_tokens << ", output=" << metrics.total_output_tokens << ")\n";
            send_bytes_response(cli, 200, "OK", "text/plain; charset=utf-8", oss.str());
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/savings") {
            send_json_response(cli, 200, "OK", "{\"usd\":null,\"models\":[],\"price_list\":[]}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/usage") {
            send_json_response(cli, 200, "OK", "{\"period\":null,\"totals\":null,\"rows\":[],\"chart\":{\"unit\":\"day\",\"bars\":[]}}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/catalog") {
            send_json_response(cli, 200, "OK", "{\"models\":[],\"pull\":null}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/slots") {
            std::lock_guard<std::mutex> lk(metrics.mu);
            std::ostringstream oss;
            oss << "[";
            int ns = std::max(1, eng.max_slots());
            for (int i = 0; i < ns; ++i) {
                if (i) oss << ',';
                bool proc = false;
                for (const auto& sl : metrics.live_slots) if (sl.slot == i) { proc = true; break; }
                oss << "{\"id\":" << i << ",\"n_ctx\":" << opts.max_ctx << ",\"is_processing\":" << (proc ? "true" : "false") << "}";
            }
            oss << "]";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/v1/status") {
            std::lock_guard<std::mutex> lk(metrics.mu);
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"engine\":\"strata-nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"state\":\"" << metrics.live_state << "\",\"active\":" << metrics.active
                << ",\"queued\":" << metrics.queued << ",\"max_context\":" << opts.max_ctx
                << ",\"vram_slots\":" << (pl.total_vram_experts + pl.total_peer_experts)
                << ",\"experts\":" << pl.total_moe_experts << "}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/context") {
            std::ostringstream oss;
            oss << "{\"context\":" << opts.max_ctx << ",\"min\":4096,\"max\":" << opts.max_ctx
                << ",\"editable\":false,\"vram_slots\":" << (pl.total_vram_experts + pl.total_peer_experts)
                << ",\"vram_gb\":" << total_expert_vram_gb << "}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/port") {
            send_json_response(cli, 200, "OK", "{\"port\":" + std::to_string(scfg.port) + ",\"editable\":false}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/update") {
            send_json_response(cli, 200, "OK", "{\"available\":false,\"state\":null}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/turbo") {
            send_json_response(cli, 200, "OK", "{\"enabled\":false,\"supported\":false}");
            close_cli_once();
            return;
        }
        if (req.method == "GET" && req.path == "/api/thinking-budget") {
            send_json_response(cli, 200, "OK", "{\"budget\":null,\"supported\":false,\"saved\":null}");
            close_cli_once();
            return;
        }
        if (req.method == "POST" && req.path == "/api/tokens") {
            JVal jt;
            JParser jp{req.body, 0};
            int cnt = 0;
            if (jp.parse_value(jt) && jt.type == JVal::Obj) {
                if (const auto* jmsgs = jt.get("messages")) {
                    if (jmsgs->type == JVal::Arr) {
                        std::vector<TekkenTokenizer::ChatMessage> cmsgs;
                        std::vector<std::string> tok_urls;
                        std::string tok_err;
                        for (const auto& jm : jmsgs->arr) {
                            if (jm.type != JVal::Obj) continue;
                            TekkenTokenizer::ChatMessage m;
                            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
                            if (const auto* c = jm.get("content")) {
                                if (!http_detail::extract_message_parts(*c, eng.config(), pl.vision_loaded,
                                                                        img_cache, m, tok_urls, tok_err)) {
                                    m.content = extract_message_text(*c);
                                }
                            }
                            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
                            if (m.role == "tool") {
                                if (const auto* tid = jm.get("tool_call_id"); tid && tid->type == JVal::Str) m.tool_call_id = tid->s;
                                else if (const auto* cid = jm.get("call_id"); cid && cid->type == JVal::Str) m.tool_call_id = cid->s;
                            }
                            if (m.role == "assistant") {
                                parse_assistant_tool_calls(jm, m.tool_calls);
                                asst_cache.lookup(m.reasoning_content, m.content,
                                                  canonical_tool_calls_key(m.tool_calls), m.exact_tokens);
                            }
                            cmsgs.push_back(std::move(m));
                        }
                        std::string re = resolve_reasoning_effort(jt, scfg.default_reasoning_effort);
                        std::string tc_mode, tc_fn;
                        parse_tool_choice(jt, tc_mode, tc_fn);
                        TekkenTokenizer::ToolsHeader tools_hdr;
                        const bool has_th = (tc_mode != "none") && build_tools_header(jt, re, tools_hdr);
                        cnt = (int)tok.encode_chat_v15_messages(cmsgs, re, nullptr, nullptr, has_th ? &tools_hdr : nullptr).size();
                    }
                } else if (const auto* jtxt = jt.get("text")) {
                    if (jtxt->type == JVal::Str) cnt = (int)tok.encode_plain(jtxt->s).size();
                }
            }
            send_json_response(cli, 200, "OK", "{\"tokens\":" + std::to_string(cnt) + "}");
            close_cli_once();
            return;
        }
        if (req.method == "POST" && req.path == "/v1/strata/cancel") {
            bool cancelled = false;
            JVal jc;
            JParser jp{req.body, 0};
            if (jp.parse_value(jc) && jc.type == JVal::Obj) {
                if (const auto* idv = jc.get("id")) {
                    std::string cid = idv->as_str("");
                    if (!cid.empty()) {
                        std::shared_ptr<HttpGenJob> target;
                        {
                            std::lock_guard<std::mutex> lk(active_jobs_mu);
                            auto it = active_jobs.find(cid);
                            if (it != active_jobs.end()) target = it->second.lock();
                        }
                        if (target) {
                            target->cancel.store(true, std::memory_order_release);
                            sched_cv.notify_one();
                            cancelled = true;
                        }
                    }
                }
            }
            send_json_response(cli, 200, "OK", std::string("{\"ok\":true,\"cancelled\":") + (cancelled ? "true}" : "false}"));
            close_cli_once();
            return;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":" << eng.max_slots()
                << ",\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str());
            close_cli_once();
            return;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}");
            close_cli_once();
            return;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
            close_cli_once();
            return;
        }

        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}");
            close_cli_once();
            return;
        }

        std::vector<ReqImgRef> req_images;
        std::vector<std::string> req_img_urls;
        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.reserve(jmsgs->arr.size());
        std::string part_err;
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) {
                size_t prev_urls = req_img_urls.size();
                if (!http_detail::extract_message_parts(*c, eng.config(), pl.vision_loaded,
                                                        img_cache, m, req_img_urls, part_err)) {
                    send_json_response(cli, 400, "Bad Request",
                                       "{\"error\":{\"message\":\"" + json_escape(part_err) + "\",\"type\":\"invalid_request_error\"}}");
                    close_cli_once();
                    return;
                }
                if (req_img_urls.size() > prev_urls) {
                    size_t ui = prev_urls;
                    for (const auto& pt : m.parts) {
                        if (!pt.is_image) continue;
                        int nrows = (int)std::count(pt.image_tokens.begin(), pt.image_tokens.end(),
                                                    eng.config().vis_image_token_id);
                        req_images.push_back({req_img_urls[ui++], nrows});
                    }
                }
            }
            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
            if (m.role == "tool") {
                if (const auto* tid = jm.get("tool_call_id"); tid && tid->type == JVal::Str) m.tool_call_id = tid->s;
                else if (const auto* cid = jm.get("call_id"); cid && cid->type == JVal::Str) m.tool_call_id = cid->s;
            }
            if (m.role == "assistant") {
                parse_assistant_tool_calls(jm, m.tool_calls);
                asst_cache.lookup(m.reasoning_content, m.content,
                                  canonical_tool_calls_key(m.tool_calls), m.exact_tokens);
            }
            msgs.push_back(std::move(m));
        }

        bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        int req_max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) req_max_tokens = mt->as_int(req_max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) req_max_tokens = mt2->as_int(req_max_tokens);

        float temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        float top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        float min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        int top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        uint64_t seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;
        bool req_ablate = false, has_ablate = false;
        if (const auto* ja = jreq.get("ablate")) {
            has_ablate = true;
            if (ja->type == JVal::Bool) {
                req_ablate = ja->b;
            } else if (ja->type == JVal::Num) {
                req_ablate = (ja->as_int(0) != 0);
            } else {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"ablate must be a boolean\",\"type\":\"invalid_request_error\"}}");
                close_cli_once();
                return;
            }
            if (req_ablate && !eng.ablate_active()) {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"ablate: this model has no refusal direction loaded\",\"type\":\"invalid_request_error\"}}");
                close_cli_once();
                return;
            }
        }

        // Resolve per-request reasoning_effort / enable_thinking BEFORE constructing [MODEL_SETTINGS].
        std::string reasoning_effort = resolve_reasoning_effort(jreq, scfg.default_reasoning_effort);

        // Parse tool_choice ("none"|"auto"|"required"|named function) & parallel_tool_calls (default: true).
        std::string tool_choice_mode, tool_choice_fn;
        parse_tool_choice(jreq, tool_choice_mode, tool_choice_fn);
        bool parallel_tool_calls = true;
        if (const auto* ptc = jreq.get("parallel_tool_calls"); ptc && ptc->type == JVal::Bool) {
            parallel_tool_calls = ptc->b;
        }

        // OpenAI tools -> structured [AVAILABLE_TOOLS] + [MODEL_SETTINGS] header (suppressed when tool_choice=="none").
        TekkenTokenizer::ToolsHeader tools_hdr;
        bool has_tools = (tool_choice_mode != "none") && build_tools_header(jreq, reasoning_effort, tools_hdr);
        const bool force_tool_call = has_tools && (tool_choice_mode == "required" || tool_choice_mode == "function");

        std::vector<std::string> stop_seqs;
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) stop_seqs.push_back(it.s);
                }
            }
        }

        std::vector<uint64_t> prompt_hashes;
        std::vector<int> prompt_ids = tok.encode_chat_v15_messages(msgs, force_tool_call ? std::string("none") : reasoning_effort,
                                                                   &prompt_hashes,
                                                                   nullptr, has_tools ? &tools_hdr : nullptr);
        std::string forced_tool_prefix;
        std::vector<int> forced_prefix_ids;
        if (force_tool_call && !msgs.empty() && msgs.back().role != "assistant") {
            prompt_ids.push_back(9); // [TOOL_CALLS]
            prompt_hashes.push_back((uint64_t)9);
            forced_prefix_ids.push_back(9);
            forced_tool_prefix = "[TOOL_CALLS]";
            if (tool_choice_mode == "function" && !tool_choice_fn.empty()) {
                auto fn_ids = tok.encode_plain(tool_choice_fn);
                for (int t : fn_ids) {
                    prompt_ids.push_back(t);
                    prompt_hashes.push_back((uint64_t)(uint32_t)t);
                    forced_prefix_ids.push_back(t);
                }
                prompt_ids.push_back(32); // [ARGS]
                prompt_hashes.push_back((uint64_t)32);
                forced_prefix_ids.push_back(32);
                forced_tool_prefix += tool_choice_fn + "[ARGS]";
            }
        }
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}");
            close_cli_once();
            return;
        }
        int room = opts.max_ctx - (int)prompt_ids.size();
        int max_tokens = (req_max_tokens > 0) ? std::min(req_max_tokens, room) : room;

        // Pin cache hits directly on the job and preprocess misses before acquiring the engine.
        std::map<std::string, NcVisionImage> pre_imgs;
        std::map<std::string, std::shared_ptr<const NcEncodedImage>> pre_encoded_imgs;
        for (const auto& ri : req_images) {
            std::shared_ptr<const NcEncodedImage> cached_enc;
            if (img_cache.lookup_encoded(ri.url, cached_enc) && cached_enc) {
                pre_encoded_imgs.emplace(ri.url, std::move(cached_enc));
                continue;
            }
            if (pre_imgs.count(ri.url)) continue;
            NcVisionImage vimg;
            std::string img_err;
            if (!NcVisionEncoder::preprocess_image(ri.url, eng.config(), vimg, img_err)) {
                send_json_response(cli, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}");
                close_cli_once();
                return;
            }
            pre_imgs.emplace(ri.url, std::move(vimg));
        }

        auto job = std::make_shared<HttpGenJob>();
        job->req_id = ++req_counter;
        job->created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        job->comp_id = "chatcmpl-nc-" + std::to_string(job->created_ts) + "-" + std::to_string(job->req_id);
        job->prompt_ids = std::move(prompt_ids);
        job->prompt_hashes = std::move(prompt_hashes);
        job->req_images = std::move(req_images);
        job->pre_imgs = std::move(pre_imgs);
        job->pre_encoded_imgs = std::move(pre_encoded_imgs);
        job->temp = temp;
        job->top_p = top_p;
        job->min_p = min_p;
        job->top_k = top_k;
        job->seed = seed;
        job->max_tokens = max_tokens;
        job->stream = stream;
        {
            const bool ab_loaded = eng.ablate_active();
            const bool ab_def = ab_loaded && opts.ablate_default;
            job->ablate_on = has_ablate ? (ab_loaded && req_ablate) : ab_def;
        }
        {
            std::lock_guard<std::mutex> lk(active_jobs_mu);
            active_jobs[job->comp_id] = job;
        }
        struct ActiveJobGuard {
            std::mutex& mu;
            std::unordered_map<std::string, std::weak_ptr<HttpGenJob>>& map;
            const std::string& id;
            ~ActiveJobGuard() { std::lock_guard<std::mutex> lk(mu); map.erase(id); }
        } aj_guard{active_jobs_mu, active_jobs, job->comp_id};

        bool shutting_down = false;
        {
            std::lock_guard<std::mutex> lk(sched_mu);
            if (stop_sched.load(std::memory_order_acquire)) {
                shutting_down = true;
            } else {
                pending_jobs.push_back(job);
            }
        }
        if (shutting_down) {
            send_json_response(cli, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"Server is shutting down\",\"type\":\"server_error\"}}");
            close_cli_once();
            return;
        }
        sched_cv.notify_one();

        bool sse_started = false;
        bool client_alive = true;
        bool in_think = false;
        bool hit_stop_seq = false;
        bool saw_tool_marker = !forced_tool_prefix.empty();
        const size_t stop_hold_max = stop_seqs.empty() ? 0 : (max_stop_seq_len(stop_seqs) - 1);
        std::string utf8_pending;
        std::string reasoning_acc, content_acc = forced_tool_prefix, content_hold, tool_buf = forced_tool_prefix;
        std::vector<int> gen_ids = forced_prefix_ids;
        const char* finish_reason = "length";
        auto last_sock_write = std::chrono::steady_clock::now();

        auto send_sse_raw = [&](const std::string& s) -> bool {
            last_sock_write = std::chrono::steady_clock::now();
            return send_str(cli, s);
        };

        auto ensure_sse_header = [&]() -> bool {
            if (!stream || sse_started) return client_alive;
            sse_started = true;
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            client_alive = send_sse_raw(sse_hdr);
            if (client_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                client_alive = send_sse_raw(c0.str());
            }
            return client_alive;
        };

        auto send_sse_delta = [&](const std::string& field, const std::string& text) -> bool {
            if (text.empty()) return true;
            if (!ensure_sse_header()) return false;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << job->created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\""
               << json_escape(text) << "\"},\"finish_reason\":null}]}\n\n";
            return send_sse_raw(ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) {
                reasoning_acc += piece;
                return stream ? send_sse_delta("reasoning_content", piece) : true;
            }
            content_acc += piece;
            if (!stream) return true;
            if (!ensure_sse_header()) return false;
            if (has_tools) {
                tool_buf += piece;
                if (stop_seqs.empty()) {
                    std::string safe = split_stream_content_for_tools(tool_buf, saw_tool_marker);
                    if (!safe.empty() && !send_sse_delta("content", safe)) return false;
                }
                if (std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - last_sock_write).count() >= 2) {
                    if (!send_sse_raw(": keep-alive\n\n")) return false;
                }
                return true;
            }
            if (!stop_seqs.empty()) {
                content_hold += piece;
                return true;
            }
            return send_sse_delta("content", piece);
        };

        auto flush_stop_hold = [&]() -> bool {
            if (!stream || has_tools || stop_seqs.empty() || content_hold.size() <= stop_hold_max) return true;
            const size_t emit_n = content_hold.size() - stop_hold_max;
            std::string safe = content_hold.substr(0, emit_n);
            content_hold.erase(0, emit_n);
            return send_sse_delta("content", safe);
        };

        auto check_stop = [&]() -> bool {
            if (stop_seqs.empty() || in_think) return false;
            size_t hit_pos = 0;
            if (find_stop_seq_match(content_acc, stop_seqs, hit_pos)) {
                // Flush any held content strictly before the matched stop sequence.
                const size_t already_sent = content_acc.size() - content_hold.size();
                content_acc.resize(hit_pos);
                if (stream && !has_tools && hit_pos > already_sent) {
                    const size_t keep_n = hit_pos - already_sent;
                    std::string safe = content_hold.substr(0, std::min(keep_n, content_hold.size()));
                    content_hold.clear();
                    if (!send_sse_delta("content", safe)) client_alive = false;
                } else {
                    content_hold.clear();
                }
                if (has_tools && tool_buf.size() > content_acc.size()) {
                    tool_buf = content_acc;
                }
                return true;
            }
            return false;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            if (stream && !ensure_sse_header()) { client_alive = false; return false; }
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = true;
                gen_ids.push_back(tid);
                return (int)(gen_ids.size() - forced_prefix_ids.size()) < max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                gen_ids.push_back(tid);
                return (int)(gen_ids.size() - forced_prefix_ids.size()) < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (!emit_piece(ready, in_think)) { client_alive = false; return false; }
            }
            if (check_stop()) {
                hit_stop_seq = true;
                finish_reason = "stop";
                return false;
            }
            if (!flush_stop_hold()) { client_alive = false; return false; }
            gen_ids.push_back(tid);
            if (has_tools && !parallel_tool_calls && !in_think && saw_tool_marker) {
                std::string dummy_clean;
                auto cur_tcs = parse_tool_calls(content_acc, dummy_clean);
                if (!cur_tcs.empty()) {
                    hit_stop_seq = true;
                    finish_reason = "stop";
                    return false;
                }
            }
            return (int)(gen_ids.size() - forced_prefix_ids.size()) < max_tokens;
        };

        bool had_err = false;
        std::string err_msg;
        for (;;) {
            std::deque<int> batch;
            bool is_done = false;
            {
                std::unique_lock<std::mutex> lk(job->mu);
                if (stream) {
                    while (!job->done && job->out_toks.empty()) {
                        if (job->cv.wait_for(lk, std::chrono::seconds(10), [&]() { return !job->out_toks.empty() || job->done; })) break;
                        lk.unlock();
                        bool alive = ensure_sse_header() && send_str(cli, ": keep-alive\n\n");
                        lk.lock();
                        if (!alive) {
                            client_alive = false;
                            job->cancel.store(true, std::memory_order_release);
                            sched_cv.notify_one();
                            break;
                        }
                    }
                } else {
                    job->cv.wait(lk, [&]() { return !job->out_toks.empty() || job->done; });
                }
                batch.swap(job->out_toks);
                is_done = job->done;
                had_err = job->has_error;
                if (had_err) err_msg = job->error_msg;
            }
            if (!client_alive) break;
            if (had_err) {
                if (!sse_started) {
                    send_json_response(cli, 500, "Internal Server Error",
                                       "{\"error\":{\"message\":\"" + json_escape(err_msg) + "\",\"type\":\"server_error\"}}");
                    close_cli_once();
                    return;
                } else {
                    send_str(cli, "data: {\"error\":{\"message\":\"" + json_escape(err_msg) + "\",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
                    close_cli_once();
                    return;
                }
            }
            bool stop_local = false;
            for (int tid : batch) {
                if (!consume_token(tid)) {
                    stop_local = true;
                    break;
                }
            }
            if (!client_alive || hit_stop_seq) {
                job->cancel.store(true, std::memory_order_release);
                sched_cv.notify_one();
                break;
            }
            if (is_done || stop_local) break;
        }

        if (client_alive) {
            std::unique_lock<std::mutex> lk(job->mu);
            job->cv.wait(lk, [&]() { return job->done; });
        }

        if (!utf8_pending.empty()) {
            if (client_alive) emit_piece(utf8_pending, in_think);
            else {
                if (in_think) reasoning_acc += utf8_pending;
                else content_acc += utf8_pending;
            }
            utf8_pending.clear();
        }
        // Extract tool calls BEFORE storing assistant cache entry so follow-up turns
        // (which send content="" + tool_calls=[...]) hit exact-token KV prefix reuse.
        std::vector<ToolCallOut> tool_calls;
        std::string tool_calls_json = "[]";
        std::string tail_content_to_stream;
        if (has_tools) {
            const std::string raw_content = content_acc;
            std::string cleaned;
            tool_calls = parse_tool_calls(raw_content, cleaned);
            std::vector<ToolCallOut> keep;
            for (auto& tc : tool_calls) if (!tc.name.empty()) keep.push_back(tc);
            if (!parallel_tool_calls && keep.size() > 1) keep.resize(1);
            tool_calls = std::move(keep);
            if (!stop_seqs.empty()) {
                tail_content_to_stream = cleaned;
            } else if (!tool_buf.empty()) {
                std::string cleaned_tail;
                (void)parse_tool_calls(tool_buf, cleaned_tail);
                tail_content_to_stream = std::move(cleaned_tail);
            }
            content_acc = std::move(cleaned);
            if (!tool_calls.empty()) {
                std::string arr = "[";
                for (size_t i = 0; i < tool_calls.size(); ++i) {
                    if (i) arr += ",";
                    arr += "{\"index\":" + std::to_string(i) + ",\"id\":\"call_" +
                           std::to_string(job->req_id) + "_" + std::to_string(i + 1) +
                           "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                           json_escape(tool_calls[i].name) + "\",\"arguments\":\"" + json_escape(tool_calls[i].args) + "\"}}";
                }
                arr += "]";
                tool_calls_json = std::move(arr);
            }
        } else if (stream && !content_hold.empty() && !hit_stop_seq) {
            tail_content_to_stream = std::move(content_hold);
            content_hold.clear();
        }
        if (client_alive && !hit_stop_seq && !gen_ids.empty()) {
            asst_cache.put(reasoning_acc, content_acc, canonical_tool_calls_key(tool_calls), gen_ids);
        }

        int pp_n = (int)job->prompt_ids.size();
        int reused = 0, rem = 0, gen_cnt = 0;
        double pp_ms = 0.0, tg_ms = 0.0, hit_pct = 0.0, mtp_pct = 0.0;
        {
            std::lock_guard<std::mutex> lk(job->mu);
            reused = job->reused;
            rem = job->rem;
            gen_cnt = job->gen_cnt;
            pp_ms = job->pp_ms;
            tg_ms = job->tg_ms;
            hit_pct = job->hit_pct;
            mtp_pct = job->mtp_pct;
        }
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (rem > 0 && pp_ms > 0.0) ? ((double)rem / (pp_ms / 1000.0)) : 0.0;
        const double tg_tps = (pred_n > 0 && tg_ms > 0.0) ? ((double)pred_n / (tg_ms / 1000.0)) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << reused << "}}"
             << ",\"timings\":{\"cache_n\":" << reused << ",\"prompt_n\":" << rem
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_token_ms\":" << ((rem > 0 && pp_ms > 0.0) ? std::to_string(pp_ms / (double)rem) : std::string("null"))
             << ",\"prompt_per_second\":" << (pp_tps > 0.0 ? std::to_string(pp_tps) : std::string("null"))
             << ",\"predicted_n\":" << gen_cnt
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_token_ms\":" << ((pred_n > 0 && tg_ms > 0.0) ? std::to_string(tg_ms / (double)pred_n) : std::string("null"))
             << ",\"predicted_per_second\":" << (tg_tps > 0.0 ? std::to_string(tg_tps) : std::string("null"))
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        if (stream) {
            if (client_alive && sse_started) {
                if (!tail_content_to_stream.empty()) {
                    std::ostringstream cd;
                    cd << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                       << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                       << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(tail_content_to_stream) << "\"},\"finish_reason\":null}]}\n\n";
                    send_str(cli, cd.str());
                }
                if (has_tools && !tool_calls.empty()) {
                    std::ostringstream tc;
                    tc << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                       << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                       << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" << tool_calls_json << "},\"finish_reason\":null}]}\n\n";
                    send_str(cli, tc.str());
                }
                const char* fr = (!tool_calls.empty()) ? "tool_calls" : finish_reason;
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fr << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else {
            std::ostringstream body;
            body << "{\"id\":\"" << job->comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << job->created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                 << json_escape(content_acc) << "\"";
            if (!reasoning_acc.empty()) {
                body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            }
            if (!tool_calls.empty()) {
                body << ",\"tool_calls\":" << tool_calls_json;
            }
            const char* fr = (!tool_calls.empty()) ? "tool_calls" : finish_reason;
            body << "},\"finish_reason\":\"" << fr << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str());
        }

        std::fprintf(stderr,
            "[nc-http] #%llu %s pp=%d/%d (reused=%d, %.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% spec=%.1f%% finish=%s\n",
            (unsigned long long)job->req_id, stream ? "SSE" : "JSON",
            rem, pp_n, reused, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
        close_cli_once();
    };

    for (;;) {
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) break;
#ifdef _WIN32
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 500000};
        int pr = ::select(0, &rfds, nullptr, nullptr, &tv);
        if (pr <= 0) continue;
#else
        struct pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 500);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0 || !(pfd.revents & POLLIN)) continue;
#endif
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        if (active_conns.fetch_add(1, std::memory_order_acq_rel) >= kMaxConcurrentConns) {
            active_conns.fetch_sub(1, std::memory_order_acq_rel);
            apply_socket_timeouts(cli, 2);
            send_json_response(cli, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"Too many concurrent connections\",\"type\":\"server_error\"}}");
            nc_close_sock(cli);
            continue;
        }
        const uint64_t conn_id = next_conn_id.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(active_socks_mu);
            active_socks[conn_id] = cli;
        }
        std::thread(handle_client, cli, conn_id).detach();
    }

    nc_close_sock(srv);
    stop_sched.store(true, std::memory_order_release);
    sched_cv.notify_all();
    if (sched_thread.joinable()) sched_thread.join();
    eng.set_stop_flag(nullptr);
    // Unblock any detached HTTP handlers stalled in recv()/send() and wait cleanly until all exit.
    {
        std::lock_guard<std::mutex> lk(active_socks_mu);
        for (const auto& kv : active_socks) {
#ifdef _WIN32
            ::shutdown(kv.second, SD_BOTH);
#else
            ::shutdown(kv.second, SHUT_RDWR);
#endif
        }
    }
    {
        std::unique_lock<std::mutex> lk(active_socks_mu);
        active_conns_cv.wait(lk, [&]() { return active_conns.load(std::memory_order_acquire) == 0; });
    }
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
