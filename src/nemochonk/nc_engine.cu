// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_borrow.hpp"
#include "nc_dflash2.hpp"
#include "nc_direct_io.hpp"
#include "nc_engram.hpp"
#include "nc_nvfp4.hpp"
#include "maya/route_pred.hpp"
#include "maya/topic_prior.hpp"
#include "maya/head2_bf16.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <unordered_map>

#if !defined(_WIN32)
#include <cctype>
#include <cerrno>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
    // Per-slice quant types (tiered TernaryNet expert stacks mix T3_2/U9_2 between logical experts).
    NcQuantType q1 = NcQuantType::UNKNOWN;
    NcQuantType q2 = NcQuantType::UNKNOWN;
    // TernaryNet per-output-row F32 scales (null for non-tiered formats).
    const float* w1_row_scale = nullptr;
    const float* w2_row_scale = nullptr;
    // Tiered expert stacks: stack row indices and raw byte sizes for parallel file loading.
    int stack_row1 = -1;
    int stack_row2 = -1;
    size_t raw1 = 0, raw2 = 0;   // on-disk raw byte sizes (for stack slicing)
    size_t dec1 = 0, dec2 = 0;   // pre-decoded host arena byte sizes
};

#if !defined(_WIN32)
inline std::vector<int> parse_sysfs_int_list(const char* path) noexcept {
    std::vector<int> out;
    FILE* fp = std::fopen(path, "r");
    if (!fp) return out;
    char buf[512] = {};
    if (std::fgets(buf, sizeof(buf), fp)) {
        const char* p = buf;
        while (*p) {
            while (*p && !std::isdigit((unsigned char)*p)) ++p;
            if (!*p) break;
            char* end1 = nullptr;
            long a = std::strtol(p, &end1, 10);
            long b = a;
            if (end1 && *end1 == '-') {
                char* end2 = nullptr;
                b = std::strtol(end1 + 1, &end2, 10);
                p = end2;
            } else {
                p = end1;
            }
            for (long n = a; n <= b && n < 65536; ++n) {
                if (n >= 0) out.push_back((int)n);
            }
        }
    }
    std::fclose(fp);
    return out;
}

inline std::vector<int> detect_online_numa_list() noexcept {
    auto nodes = parse_sysfs_int_list("/sys/devices/system/node/online");
    std::vector<int> uniq;
    for (int n : nodes) {
        if (n >= 0 && n < 256 && std::find(uniq.begin(), uniq.end(), n) == uniq.end()) uniq.push_back(n);
    }
    return uniq;
}

inline void detect_online_numa_nodes(unsigned long mask[4], int& node_count) noexcept {
    mask[0] = mask[1] = mask[2] = mask[3] = 0;
    node_count = 0;
    for (int n : detect_online_numa_list()) {
        const size_t wi = (size_t)n / (sizeof(unsigned long) * 8);
        const size_t bi = (size_t)n % (sizeof(unsigned long) * 8);
        if (wi < 4 && ((mask[wi] >> bi) & 1ul) == 0ul) {
            mask[wi] |= (1ul << bi);
            node_count++;
        }
    }
}

inline size_t query_numa_node_avail_bytes(int node) noexcept {
    if (node < 0) return 0;
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", node);
    FILE* fp = std::fopen(path, "r");
    if (!fp) return 0;
    char line[256];
    size_t mem_free_kb = 0, file_pages_kb = 0, active_file_kb = 0, inactive_file_kb = 0, mem_total_kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        unsigned long long val = 0;
        if (std::sscanf(line, "Node %*d MemTotal: %llu kB", &val) == 1) mem_total_kb = (size_t)val;
        else if (std::sscanf(line, "Node %*d MemFree: %llu kB", &val) == 1) mem_free_kb = (size_t)val;
        else if (std::sscanf(line, "Node %*d FilePages: %llu kB", &val) == 1) file_pages_kb = (size_t)val;
        else if (std::sscanf(line, "Node %*d Active(file): %llu kB", &val) == 1) active_file_kb = (size_t)val;
        else if (std::sscanf(line, "Node %*d Inactive(file): %llu kB", &val) == 1) inactive_file_kb = (size_t)val;
    }
    std::fclose(fp);
    size_t reclaim_kb = file_pages_kb > 0 ? file_pages_kb : (active_file_kb + inactive_file_kb);
    size_t avail_kb = mem_free_kb + reclaim_kb;
    if (avail_kb == 0) avail_kb = mem_total_kb;
    return avail_kb * 1024ull;
}

inline void pin_thread_to_numa_node(int node) noexcept {
#if defined(__linux__)
    if (node < 0) return;
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    auto cpus = parse_sysfs_int_list(path);
    if (cpus.empty()) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int added = 0;
    for (int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &mask);
            added++;
        }
    }
    if (added > 0) (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &mask);
#else
    (void)node;
#endif
}

struct ScopedNumaBind {
    bool active = false;
    int old_mode = 0;
    unsigned long old_mask[4] = {};

    explicit ScopedNumaBind(int node) noexcept {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
        const char* env_il = std::getenv("STRATA_NC_NUMA_INTERLEAVE");
        if (!env_il) env_il = std::getenv("MAYA_NC_NUMA_INTERLEAVE");
        if (node < 0 || node >= 256 || (env_il && (std::atoi(env_il) == 0 || std::atoi(env_il) >= 2))) return;
        if (::syscall(SYS_get_mempolicy, &old_mode, old_mask, (unsigned long)(sizeof(old_mask) * 8), nullptr, 0ul) != 0) {
            old_mode = 0;
        }
        unsigned long bmask[4] = {};
        const size_t wi = (size_t)node / (sizeof(unsigned long) * 8);
        const size_t bi = (size_t)node % (sizeof(unsigned long) * 8);
        bmask[wi] = (1ul << bi);
        if (::syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, bmask, (unsigned long)(sizeof(bmask) * 8)) == 0) {
            active = true;
        }
#else
        (void)node;
#endif
    }
    ~ScopedNumaBind() noexcept {
#if defined(__linux__) && defined(SYS_set_mempolicy)
        if (!active) return;
        const bool need_mask = (old_mode != 0 && old_mode != 4);
        (void)::syscall(SYS_set_mempolicy, old_mode, need_mask ? old_mask : nullptr,
                        need_mask ? (unsigned long)(sizeof(old_mask) * 8) : 0ul);
#endif
    }
    ScopedNumaBind(const ScopedNumaBind&) = delete;
    ScopedNumaBind& operator=(const ScopedNumaBind&) = delete;
};

inline int detect_gpu_numa_node(int dev_id) noexcept {
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev_id) != cudaSuccess) return -1;
    for (int i = 0; bdf[i]; ++i) bdf[i] = (char)std::tolower((unsigned char)bdf[i]);
    char path[160] = {};
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bdf);
    FILE* fp = std::fopen(path, "r");
    if (!fp) return -1;
    int node = -1;
    if (std::fscanf(fp, "%d", &node) != 1) node = -1;
    std::fclose(fp);
    return (node >= 0 && node < 256) ? node : -1;
}

inline double detect_gpu_pcie_bw_gbs(int dev_id, size_t free_bytes) noexcept {
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), dev_id) == cudaSuccess) {
        for (int i = 0; bdf[i]; ++i) bdf[i] = (char)std::tolower((unsigned char)bdf[i]);
        char wpath[160] = {}, spath[160] = {}, mspath[160] = {};
        std::snprintf(wpath, sizeof(wpath), "/sys/bus/pci/devices/%s/current_link_width", bdf);
        std::snprintf(spath, sizeof(spath), "/sys/bus/pci/devices/%s/current_link_speed", bdf);
        std::snprintf(mspath, sizeof(mspath), "/sys/bus/pci/devices/%s/max_link_speed", bdf);
        int width = 0;
        double gts = 0.0, max_gts = 0.0;
        if (FILE* fw = std::fopen(wpath, "r")) {
            if (std::fscanf(fw, "%d", &width) != 1) width = 0;
            std::fclose(fw);
        }
        if (FILE* fs = std::fopen(spath, "r")) {
            if (std::fscanf(fs, "%lf", &gts) != 1) gts = 0.0;
            std::fclose(fs);
        }
        if (FILE* fm = std::fopen(mspath, "r")) {
            if (std::fscanf(fm, "%lf", &max_gts) != 1) max_gts = 0.0;
            std::fclose(fm);
        }
        // GPUs idle in PCIe Gen1 (2.5 GT/s) before load; floor to Gen3 (8.0 GT/s) when hardware supports >= Gen3
        // so compute-vs-stream ratios in the cost-aware DP splitter are not distorted by power saving.
        if (gts > 0.0 && gts < 5.0 && max_gts >= 8.0) {
            gts = std::min(max_gts, 8.0);
        }
        if (width > 0 && gts > 0.0) {
            // Account for 8b/10b (Gen1/2) vs 128b/130b (Gen3/4/5) encoding and ~80% practical DMA efficiency.
            const double enc = (gts < 7.0) ? 0.80 : (128.0 / 130.0);
            const double raw_gbs = (gts * enc / 8.0) * (double)width;
            return std::max(1.5, raw_gbs * 0.80);
        }
    }
    return (free_bytes < (10ULL << 30)) ? 6.5 : 12.5;
}
#else
struct ScopedNumaBind { explicit ScopedNumaBind(int) noexcept {} };
inline void pin_thread_to_numa_node(int) noexcept {}
inline int detect_gpu_numa_node(int) noexcept { return -1; }
inline double detect_gpu_pcie_bw_gbs(int, size_t free_bytes) noexcept {
    return (free_bytes < (10ULL << 30)) ? 6.5 : 12.5;
}
#endif

// Contiguous host expert buffer backed by THP + NUMA-local mbind + cudaHostRegister on multi-socket Linux
// (gracefully falls back to NUMA-interleaved or unpinned heap allocation if unavailable).
struct HostArena {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool used_mmap = false;
    bool numa_interleaved = false;
    int numa_bound_node = -1;
    bool cuda_pinned = false;

    HostArena() = default;
    ~HostArena() { reset(); }
    HostArena(const HostArena&) = delete;
    HostArena& operator=(const HostArena&) = delete;
    HostArena(HostArena&& o) noexcept
        : ptr(o.ptr), bytes(o.bytes), used_mmap(o.used_mmap), numa_interleaved(o.numa_interleaved),
          numa_bound_node(o.numa_bound_node), cuda_pinned(o.cuda_pinned) {
        o.ptr = nullptr; o.bytes = 0; o.used_mmap = false; o.numa_interleaved = false;
        o.numa_bound_node = -1; o.cuda_pinned = false;
    }
    HostArena& operator=(HostArena&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr; bytes = o.bytes; used_mmap = o.used_mmap; numa_interleaved = o.numa_interleaved;
            numa_bound_node = o.numa_bound_node; cuda_pinned = o.cuda_pinned;
            o.ptr = nullptr; o.bytes = 0; o.used_mmap = false; o.numa_interleaved = false;
            o.numa_bound_node = -1; o.cuda_pinned = false;
        }
        return *this;
    }

    uint8_t* get() const noexcept { return ptr; }

    void pin_cuda() noexcept {
        if (!ptr || bytes == 0 || cuda_pinned) return;
        const char* env_pin = std::getenv("STRATA_NC_PIN_HOST");
        if (env_pin && std::atoi(env_pin) == 0) return;
        if (cudaHostRegister(ptr, bytes, cudaHostRegisterPortable) == cudaSuccess) {
            cuda_pinned = true;
        } else {
            cudaGetLastError();
        }
    }

    void reset() noexcept {
        if (ptr) {
            if (cuda_pinned) {
                cudaHostUnregister(ptr);
                cudaGetLastError();
                cuda_pinned = false;
            }
#if !defined(_WIN32)
            if (used_mmap) ::munmap(ptr, bytes);
            else delete[] ptr;
#else
            delete[] ptr;
#endif
            ptr = nullptr;
        }
        bytes = 0;
        used_mmap = false;
        numa_interleaved = false;
        numa_bound_node = -1;
        cuda_pinned = false;
    }

    bool alloc(size_t nbytes, int prefer_numa = -1) {
        reset();
        if (nbytes == 0) return true;
#if !defined(_WIN32)
        void* m = ::mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            (void)::madvise(m, nbytes, MADV_HUGEPAGE);
#endif
            const char* env_il = std::getenv("STRATA_NC_NUMA_INTERLEAVE");
            if (!env_il) env_il = std::getenv("MAYA_NC_NUMA_INTERLEAVE");
            const bool force_il = (env_il && std::atoi(env_il) >= 2);
            const bool want_numa = (!env_il || std::atoi(env_il) != 0);
            if (want_numa) {
#ifdef SYS_mbind
                if (prefer_numa >= 0 && !force_il) {
                    unsigned long bmask[4] = {};
                    const size_t wi = (size_t)prefer_numa / (sizeof(unsigned long) * 8);
                    const size_t bi = (size_t)prefer_numa % (sizeof(unsigned long) * 8);
                    if (wi < 4) {
                        bmask[wi] = (1ul << bi);
                        if (::syscall(SYS_mbind, m, nbytes, 2 /* MPOL_BIND */, bmask, (unsigned long)(sizeof(bmask) * 8), 0ul) == 0) {
                            numa_bound_node = prefer_numa;
                        }
                    }
                } else {
                    unsigned long mask[4] = {};
                    int nodes = 0;
                    detect_online_numa_nodes(mask, nodes);
                    if (nodes > 1) {
                        if (::syscall(SYS_mbind, m, nbytes, 3 /* MPOL_INTERLEAVE */, mask, (unsigned long)(sizeof(mask) * 8), 0ul) == 0) {
                            numa_interleaved = true;
                        }
                    }
                }
#endif
            }
            ptr = static_cast<uint8_t*>(m);
            bytes = nbytes;
            used_mmap = true;
            return true;
        }
#endif
        ptr = new uint8_t[nbytes];
        bytes = nbytes;
        used_mmap = false;
        return true;
    }
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    int inter_dim = 0;  // per-layer routed expert hidden width (supports ml5_mxfp4_pruned_v1; shared expert stays cfg.expert_hidden_dim)
    ExpertBytes eb;
    bool is_kquant = false;
    bool is_bf16 = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;

    // TernaryNet tiered routed experts (mistral-large5 GGUF): 465 T3_2 experts + 47 U9_2 experts per layer,
    // separate maps/scales per stack, variable-size host slices, and two-pool size-classed VRAM cache.
    bool tiered_experts = false;
    bool tiered_split_pools = false;
    int  tiered_n_hi = 0;
    ExpertBytes eb_u9{};     // large tier (U9_2_D, ~11.16 MiB)
    ExpertBytes eb_t3{};     // small tier (T3_2_D, ~5.91 MiB)
    int  u9_slots = 0;       // slots [0 .. u9_slots - 1] hold U9 experts (permanent, never borrowed)
    int  t3_slots = 0;       // slots [u9_slots .. u9_slots + t3_slots - 1] hold T3 experts (tail borrowable)
    uint8_t* d_u9_pool = nullptr;
    size_t u9_slot_stride = 0;
    uint8_t* d_t3_pool = nullptr;
    size_t t3_slot_stride = 0;
    std::vector<uint8_t> expert_is_large; // [E]: 1 if expert needs U9 slot, 0 if fits in T3 slot
    std::string gguf_up_exps_hi, gguf_down_exps_hi;
    std::string gguf_up_map_lo, gguf_up_map_hi, gguf_down_map_lo, gguf_down_map_hi;
    std::string gguf_up_scale_lo, gguf_up_scale_hi, gguf_down_scale_lo, gguf_down_scale_hi;
    std::vector<float> up_scale_lo, up_scale_hi, down_scale_lo, down_scale_hi;
    // Prism Hadamard metadata for expert stacks: up_exps reads transformed latent (width L),
    // down_exps reads transformed clamped-ReLU^2 intermediate (width I).
    int up_exps_hadamard_block = 0;
    int down_exps_hadamard_block = 0;
    const float* up_exps_hadamard_signs = nullptr;
    const float* down_exps_hadamard_signs = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    HostArena host_arena;
    size_t host_arena_bytes = 0;
    int host_numa_node = -1;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (slot stride = sum_eb when slot-major borrowed)
    uint8_t* d_expert_pool = nullptr;
    size_t gpu_slot_stride = 0;
    int vram_slots = 0;
    int active_vram_slots = 0;
    std::vector<int> lent_experts;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> eprof_hits;
    int eprof_layer_idx = -1;
    uint64_t lru_clock = 0;
    uint32_t token_tick = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    uint64_t last_promo_step = 0;
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }
    const float* host_w1_rowscale(int e) const { return slices[(size_t)e].w1_row_scale; }
    const float* host_w2_rowscale(int e) const { return slices[(size_t)e].w2_row_scale; }
    NcQuantType host_w1_qtype(int e) const {
        const NcQuantType q = slices[(size_t)e].q1;
        return (q == NcQuantType::UNKNOWN) ? w1_qtype : q;
    }
    NcQuantType host_w2_qtype(int e) const {
        const NcQuantType q = slices[(size_t)e].q2;
        return (q == NcQuantType::UNKNOWN) ? w2_qtype : q;
    }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb_arg) const {
        if (tiered_split_pools) {
            if (slot < u9_slots) return d_u9_pool + (size_t)slot * u9_slot_stride;
            return d_t3_pool + (size_t)(slot - u9_slots) * t3_slot_stride;
        }
        const size_t stride = gpu_slot_stride ? gpu_slot_stride : eb_arg.total();
        return d_expert_pool + (size_t)slot * stride;
    }
    size_t gpu_slot_w1_packed(int slot) const {
        if (tiered_split_pools) return (slot < u9_slots) ? eb_u9.w1_packed : eb_t3.w1_packed;
        return eb.w1_packed;
    }
    size_t gpu_slot_total(int slot) const {
        if (tiered_split_pools) return (slot < u9_slots) ? eb_u9.total() : eb_t3.total();
        return eb.total();
    }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb_arg) const { return gpu_slot_base(slot, eb_arg); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb_arg) const {
        const ExpertBytes& e = tiered_split_pools ? ((slot < u9_slots) ? eb_u9 : eb_t3) : eb_arg;
        return gpu_w1_p(slot, eb_arg) + e.w1_packed;
    }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb_arg) const {
        const ExpertBytes& e = tiered_split_pools ? ((slot < u9_slots) ? eb_u9 : eb_t3) : eb_arg;
        return gpu_w1_p(slot, eb_arg) + e.w1_packed + e.w1_scale;
    }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb_arg) const {
        const ExpertBytes& e = tiered_split_pools ? ((slot < u9_slots) ? eb_u9 : eb_t3) : eb_arg;
        return gpu_w2_p(slot, eb_arg) + e.w2_packed;
    }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
    int moe_ord = -1;
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;

    // Optional T=1 and T=2..4 (spec verify) CUDA Graph captures for static per-block sub-segments
    static constexpr int VERIFY_GRAPH_N = 3; // index = chunk - 2 for chunk in {2, 3, 4}
    cudaGraphExec_t graph_router_t1 = nullptr;
    std::vector<cudaGraphExec_t> graph_gdp_shared_t1; // indexed by slot_id (bakes slot GDP state ptr)
    std::vector<cudaGraphExec_t> graph_dense_t1;      // indexed by slot_id (bakes slot GDP state ptr)
    std::vector<cudaGraphExec_t> graph_gdp_none_t1;   // indexed by slot_id (bakes slot GDP state ptr)
    cudaGraphExec_t graph_dsa_shared_t1 = nullptr;
    cudaGraphExec_t graph_moe_up_t1 = nullptr;

    cudaGraphExec_t graph_router_tv[VERIFY_GRAPH_N] = {};
    std::vector<cudaGraphExec_t> graph_gdp_shared_tv[VERIFY_GRAPH_N]; // indexed by slot_id
    std::vector<cudaGraphExec_t> graph_dense_tv[VERIFY_GRAPH_N];      // indexed by slot_id
    std::vector<cudaGraphExec_t> graph_gdp_none_tv[VERIFY_GRAPH_N];   // indexed by slot_id
    cudaGraphExec_t graph_dsa_shared_tv[VERIFY_GRAPH_N] = {};
    cudaGraphExec_t graph_moe_up_tv[VERIFY_GRAPH_N] = {};
};

struct GdpState {
    __nv_bfloat16* q_conv_all = nullptr; // [num_slots, q_dim * 3]
    __nv_bfloat16* k_conv_all = nullptr; // [num_slots, k_dim * 3]
    __nv_bfloat16* v_conv_all = nullptr; // [num_slots, v_dim * 3]
    float* ssm_all = nullptr;            // [num_slots, nv * v_hd * qk_hd]
    // Shared on-device history for zero-replay MTP/Suffix verify rollback [perm_T, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;

    __nv_bfloat16* q_conv_slot(int s, int dq) const { return q_conv_all + (size_t)s * (size_t)dq * 3u; }
    __nv_bfloat16* k_conv_slot(int s, int dk) const { return k_conv_all + (size_t)s * (size_t)dk * 3u; }
    __nv_bfloat16* v_conv_slot(int s, int dv) const { return v_conv_all + (size_t)s * (size_t)dv * 3u; }
    float* ssm_slot(int s, size_t s_elems) const { return ssm_all + (size_t)s * s_elems; }
};

struct DsaCache {
    bool kv_fp8 = false;
    bool kv_wht4 = false;
    __nv_bfloat16* k_cache = nullptr;
    __nv_bfloat16* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    uint8_t*       k_cache_fp8 = nullptr;
    uint8_t*       v_cache_fp8 = nullptr;
    uint8_t*       idx_k_cache_fp8 = nullptr;
    float*         k_scale = nullptr;
    float*         v_scale = nullptr;
    float*         idx_k_scale = nullptr;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
    uint8_t        q1[MAX_K];
    uint8_t        q2[MAX_K];
};

// Packed single-DMA grouped MoE descriptor ring for small T (T=2..4 verify / concurrent decode):
// eliminates 3 separate H2D DMAs + per-layer ev_h2d_groups sync on every MoE layer.
struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_T = 64;
    static constexpr int MAX_G = 64;
    int32_t        tok_idx[MAX_T];
    float          weights[MAX_T];
    GpuExpertGroup groups[MAX_G];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int STREAM_BATCH  = 16;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GRP_PKT_RING  = 8;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int idx_tile = IDX_TILE;
    int dev_id = 0;
    int gpu_slot_idx = -1;
    int numa_node = -1;
    int numa_part_idx = 0;
    int numa_part_count = 1;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    // Prism Hadamard-folded weight support (TernaryNet mistral-large5 GGUF): per-width sign vectors on this GPU
    // and a [max_M, max_K] BF16 input-transform scratch shared by folded U27_1 dense weights on this GPU.
    std::unordered_map<int, float*> had_signs;
    __nv_bfloat16* d_had_scratch = nullptr;
    const float* had_signs_for(int width) const {
        auto it = had_signs.find(width);
        return (it == had_signs.end()) ? nullptr : it->second;
    }
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;
    bool   any_odd_k = false;

    // Expert-Pool Tail Lend & Borrow workspace state
    int    perm_T = 1;
    bool   borrow_active = false;
    bool   borrow_is_tiered_t3 = false;
    bool   borrowed = false;
    bool   ws_on_tail = false;
    int    tail_ws_T = 0;
    int    borrow_start_slot = 0;
    int    keep_slots = 0;
    int    borrow_tail_k = 0;
    size_t expert_slot_stride = 0;
    size_t borrow_bytes = 0;
    size_t perm_deq_elems = 0;
    size_t prefill_deq_elems = 0;
    size_t perm_had_elems = 0;
    size_t prefill_had_elems = 0;
    size_t cur_deq_elems = 0;
    size_t cur_moe_task_cap = 0;
    size_t exp_stream_slot_stride = 0;
    uint8_t* d_u9_arena = nullptr;
    uint8_t* d_expert_arena = nullptr;
    uint8_t* d_perm_ws = nullptr;
    uint8_t* d_prefill_ws = nullptr;
    NcWorkspaceLayout perm_layout{};
    NcWorkspaceLayout prefill_layout{};

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions & streamed prefill on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;
    int         decode_promos_this_step = 0;
    uint8_t*    h_exp_stream[2] = {};
    cudaEvent_t ev_exp_h2d[2] = {};
    cudaEvent_t ev_exp_used[2] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    // Refusal-direction ablation per-GPU table ([n_blocks][dim] unit rows + per-layer scale + row flags)
    float*   d_ablate_dir = nullptr;
    uint8_t* d_ablate_flags = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;
    float*         d_gdp_prep = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    __nv_bfloat16* d_moe_gather = nullptr;
    uint8_t*       d_exp_stream = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & 640B H2D task packet!)
    uint8_t*       d_router_d2h = nullptr;
    uint8_t*       h_router_d2h = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int            task_pkt_cur = 0;
    GpuGroupPacket* d_grp_pkt = nullptr;
    GpuGroupPacket* h_grp_pkt = nullptr;
    int             grp_pkt_cur = 0;
    cudaEvent_t    ev_router = nullptr;
    cudaEvent_t    ev_h2d_groups = nullptr;
    cudaEvent_t    ev_bridge = nullptr;
    cudaEvent_t    ev_mixer_done = nullptr;
    cudaEvent_t    ev_batch_meta = nullptr;
    bool           batch_meta_pending = false;
    bool           h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    // Double-buffered pipelined prefill bridge/embedding staging (zero cross-GPU contention!)
    float*         h_bridge_out[2] = {};
    cudaEvent_t    ev_bridge_ready[2] = {};
    cudaEvent_t    ev_bridge_consumed[2] = {};
    uint16_t*      h_emb_ring[2] = {};
    cudaEvent_t    ev_emb_done[2] = {};
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;
    std::vector<int> touched_experts;

    NcGdpRollbackLayer* d_gdp_rollback = nullptr;
    int                 n_gdp_rollback = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    maya::head2::Head2DeviceMat output_head2;
    uint8_t*       d_draft_head_packed = nullptr; // optional draft-only MXFP4 block-32 copy of output_w
    uint8_t*       d_draft_head_scale = nullptr;
    int            draft_head_n = 0;
    int            draft_head_k = 0;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    static constexpr int MAX_VERIFY_CANDS = 512;
    float*         d_logits = nullptr;
    float*         h_logits_pinned = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_ids = nullptr;
    float*         d_cand_vals = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_max_l = nullptr;
    int32_t*       h_cand_ids = nullptr;
    float*         h_cand_vals = nullptr;
    int32_t*       h_cand_cnt = nullptr;
    float*         h_cand_max_l = nullptr;

    // Multi-slot Paged KV page tables & batched decode metadata
    int32_t*       d_block_tables = nullptr;
    int32_t*       d_batch_meta = nullptr;
    int32_t*       h_batch_meta = nullptr;
    int            num_slots_alloc = 1;
    int            batch_meta_stride = 1;
    int            max_pages_per_slot = 0;
    std::vector<int> synced_slot_pages;

    const int32_t* slot_bt(int slot_id) const {
        return d_block_tables ? (d_block_tables + (size_t)slot_id * (size_t)max_pages_per_slot) : nullptr;
    }
    int32_t* batch_slots_dev() const { return d_batch_meta; }
    int32_t* batch_pos_dev()   const { return d_batch_meta + batch_meta_stride; }
    int32_t* batch_phys_dev()  const { return d_batch_meta + 2 * batch_meta_stride; }
    int32_t* batch_eff_dev()   const { return d_batch_meta + 3 * batch_meta_stride; }
    __nv_bfloat16* saved_last_h_slot(int slot_id, int H) const {
        return d_saved_last_h ? (d_saved_last_h + (size_t)slot_id * (size_t)H) : nullptr;
    }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void apply_workspace(uint8_t* base, const NcWorkspaceLayout& l, bool is_gguf, bool is_last_gpu, bool with_mtp,
                         size_t deq_elems = 0) {
        auto ptr = [&](size_t off) -> uint8_t* { return base + off; };
        d_streams       = reinterpret_cast<float*>(ptr(l.streams));
        d_emb_in        = reinterpret_cast<__nv_bfloat16*>(ptr(l.emb_in));
        d_normed        = reinterpret_cast<__nv_bfloat16*>(ptr(l.normed));
        d_shortcut      = reinterpret_cast<__nv_bfloat16*>(ptr(l.shortcut));
        d_mixer_out     = reinterpret_cast<__nv_bfloat16*>(ptr(l.mixer_out));
        d_ffn_in        = reinterpret_cast<__nv_bfloat16*>(ptr(l.ffn_in));
        d_ffn_out       = reinterpret_cast<__nv_bfloat16*>(ptr(l.ffn_out));
        d_shared_out    = reinterpret_cast<__nv_bfloat16*>(ptr(l.shared_out));
        d_routed_out    = reinterpret_cast<__nv_bfloat16*>(ptr(l.routed_out));

        d_gdp_fused     = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_fused));
        d_dsa_fused     = reinterpret_cast<__nv_bfloat16*>(ptr(l.dsa_fused));
        d_gdp_q         = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_q));
        d_gdp_k         = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_k));
        d_gdp_v         = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_v));
        d_gdp_q_c       = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_q_c));
        d_gdp_k_c       = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_k_c));
        d_gdp_v_c       = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_v_c));
        d_gdp_gate      = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_gate));
        d_gdp_decay     = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_decay));
        d_gdp_beta      = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_beta));
        d_gdp_o         = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_o));
        d_gdp_onorm     = reinterpret_cast<__nv_bfloat16*>(ptr(l.gdp_onorm));
        d_gdp_prep      = (l.gdp_prep > 0) ? reinterpret_cast<float*>(ptr(l.gdp_prep)) : nullptr;

        d_dsa_q         = reinterpret_cast<__nv_bfloat16*>(ptr(l.dsa_q));
        d_dsa_k         = reinterpret_cast<__nv_bfloat16*>(ptr(l.dsa_k));
        d_dsa_v         = reinterpret_cast<__nv_bfloat16*>(ptr(l.dsa_v));
        d_dsa_o         = reinterpret_cast<__nv_bfloat16*>(ptr(l.dsa_o));
        d_idx_qin       = reinterpret_cast<__nv_bfloat16*>(ptr(l.idx_qin));
        d_idx_q         = reinterpret_cast<__nv_bfloat16*>(ptr(l.idx_q));
        d_idx_k         = reinterpret_cast<__nv_bfloat16*>(ptr(l.idx_k));
        d_idx_kn        = reinterpret_cast<__nv_bfloat16*>(ptr(l.idx_kn));
        d_idx_w         = reinterpret_cast<__nv_bfloat16*>(ptr(l.idx_w));
        d_idx_scores    = reinterpret_cast<float*>(ptr(l.idx_scores));
        d_idx_topk      = reinterpret_cast<int32_t*>(ptr(l.idx_topk));
        d_attn_split_o  = reinterpret_cast<float*>(ptr(l.attn_split_o));
        d_attn_split_ml = reinterpret_cast<float*>(ptr(l.attn_split_ml));

        d_dense_inter   = reinterpret_cast<__nv_bfloat16*>(ptr(l.dense_inter));
        d_shared_inter  = reinterpret_cast<__nv_bfloat16*>(ptr(l.shared_inter));
        d_router_logits = reinterpret_cast<float*>(ptr(l.router_logits));
        d_topk_ids      = reinterpret_cast<int32_t*>(ptr(l.topk_ids));
        d_topk_wts      = reinterpret_cast<float*>(ptr(l.topk_wts));
        d_latent_in     = reinterpret_cast<__nv_bfloat16*>(ptr(l.latent_in));
        d_latent_in_f32 = reinterpret_cast<float*>(ptr(l.latent_in_f32));
        d_latent_accum  = reinterpret_cast<float*>(ptr(l.latent_accum));
        d_latent_cpu_in = reinterpret_cast<float*>(ptr(l.latent_cpu_in));
        d_latent_normed = reinterpret_cast<__nv_bfloat16*>(ptr(l.latent_normed));
        d_moe_inter     = reinterpret_cast<__nv_bfloat16*>(ptr(l.moe_inter));
        d_moe_gather    = (l.moe_gather > 0) ? reinterpret_cast<__nv_bfloat16*>(ptr(l.moe_gather)) : nullptr;
        d_exp_stream    = (l.exp_stream > 0) ? ptr(l.exp_stream) : nullptr;

        d_w1_ptrs  = reinterpret_cast<const uint8_t**>(ptr(l.w1_ptrs));
        d_s1_ptrs  = reinterpret_cast<const uint8_t**>(ptr(l.s1_ptrs));
        d_w2_ptrs  = reinterpret_cast<const uint8_t**>(ptr(l.w2_ptrs));
        d_s2_ptrs  = reinterpret_cast<const uint8_t**>(ptr(l.s2_ptrs));
        d_task_tok = reinterpret_cast<int32_t*>(ptr(l.task_tok));
        d_task_wt  = reinterpret_cast<float*>(ptr(l.task_wt));
        d_groups   = reinterpret_cast<GpuExpertGroup*>(ptr(l.groups));

        d_moe_lat_q8   = is_gguf ? ptr(l.moe_lat_q8)   : nullptr;
        d_moe_glat_q8  = is_gguf ? ptr(l.moe_glat_q8)  : nullptr;
        d_moe_inter_q8 = is_gguf ? ptr(l.moe_inter_q8) : nullptr;

        if (is_last_gpu) {
            d_final_h    = reinterpret_cast<__nv_bfloat16*>(ptr(l.final_h));
            d_mtp_concat = with_mtp ? reinterpret_cast<__nv_bfloat16*>(ptr(l.mtp_concat)) : nullptr;
            d_mtp_x      = with_mtp ? reinterpret_cast<__nv_bfloat16*>(ptr(l.mtp_x))      : nullptr;
            d_mtp_res    = with_mtp ? reinterpret_cast<__nv_bfloat16*>(ptr(l.mtp_res))    : nullptr;
        }
        d_fp8_deq = (l.fp8_deq > 0) ? reinterpret_cast<__nv_bfloat16*>(ptr(l.fp8_deq)) : nullptr;
        d_had_scratch = (l.had_scratch > 0) ? reinterpret_cast<__nv_bfloat16*>(ptr(l.had_scratch)) : nullptr;
        cur_deq_elems = (l.fp8_deq > 0) ? deq_elems : 0;
        cur_moe_task_cap = l.moe_task_cap;
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_exp_h2d[i])  { cudaEventDestroy(ev_exp_h2d[i]); ev_exp_h2d[i] = nullptr; }
            if (ev_exp_used[i]) { cudaEventDestroy(ev_exp_used[i]); ev_exp_used[i] = nullptr; }
            if (h_exp_stream[i]) { cudaFreeHost(h_exp_stream[i]); h_exp_stream[i] = nullptr; }
        }
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        maya::head2::release_device(output_head2);
        output_w.head2 = nullptr;
        had_signs.clear();
        d_had_scratch = nullptr;
        d_act_q8 = nullptr;
        d_u9_arena = nullptr;
        d_expert_arena = nullptr;
        borrow_is_tiered_t3 = false;
        d_perm_ws = nullptr;
        d_prefill_ws = nullptr;
        d_block_tables = nullptr;
        d_batch_meta = nullptr;
        d_gdp_rollback = nullptr;
        n_gdp_rollback = 0;
        touched_experts.clear();
        d_draft_head_packed = nullptr;
        d_draft_head_scale = nullptr;
        draft_head_n = 0;
        draft_head_k = 0;
        num_slots_alloc = 1;
        max_pages_per_slot = 0;
        synced_slot_pages.clear();
        borrowed = false;
        ws_on_tail = false;
        borrow_start_slot = 0;
        borrow_active = false;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_batch_meta);
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_grp_pkt);
        free_host(h_router_d2h);
        free_host(h_logits_pinned);
        free_host(h_cand_ids);
        free_host(h_cand_vals);
        free_host(h_cand_cnt);
        free_host(h_cand_max_l);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_bridge_ready[i])    { cudaEventDestroy(ev_bridge_ready[i]);    ev_bridge_ready[i] = nullptr; }
            if (ev_bridge_consumed[i]) { cudaEventDestroy(ev_bridge_consumed[i]); ev_bridge_consumed[i] = nullptr; }
            if (ev_emb_done[i])        { cudaEventDestroy(ev_emb_done[i]);        ev_emb_done[i] = nullptr; }
            free_host(h_bridge_out[i]);
            free_host(h_emb_ring[i]);
        }
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        if (ev_bridge) { cudaEventDestroy(ev_bridge); ev_bridge = nullptr; }
        if (ev_mixer_done) { cudaEventDestroy(ev_mixer_done); ev_mixer_done = nullptr; }
        if (ev_batch_meta) { cudaEventDestroy(ev_batch_meta); ev_batch_meta = nullptr; }
        batch_meta_pending = false;
        h2d_groups_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    bool is_gguf = false;
    NcGgufDir mtp_gguf;
    bool mtp_is_gguf = false;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;
    NcVisionEncoder vision;
    int vis_gpu_slot = 0;

    // 100% lossless placement/prefetch hints (NimbleChonk RoutePred + Topics)
    maya::opt::RoutePred route_pred;
    bool route_pred_on = false;
    std::vector<int> moe_ord_to_block;
    std::unique_ptr<maya::opt::topics::Worker> topic_worker;
    std::vector<uint32_t> topic_counts;
    std::vector<float> topic_hist;
    int topic_toks = 0;
    int topic_upd_idx = 0;

    static constexpr int KV_PAGE_SIZE = NC_KV_PAGE_SIZE;

    // Multi-slot Paged KV & Host-RAM spillover swap structures
    struct SlotState {
        int pos = 0;
        int mtp_pos = 0;
        uint64_t last_use = 0;
        int kv_variant = 0;   // model-state variant of resident KV (e.g. ablate on/off)
        bool resident = true;
        bool active = false;
        std::vector<int32_t> pages;
        std::vector<int> kv_toks;
        std::vector<uint64_t> kv_hashes;
        std::vector<uint64_t> dsa_resident_hashes;
    };
    struct SwappedSlot {
        int pos = 0;
        int mtp_pos = 0;
        int kv_variant = 0;
        std::vector<int> kv_toks;
        std::vector<uint64_t> kv_hashes;
        std::vector<std::vector<__nv_bfloat16>> q_conv, k_conv, v_conv;
        std::vector<std::vector<float>> ssm;
        std::vector<uint16_t> saved_last_h;
        struct LayerKvDump {
            bool kv_fp8 = false;
            bool kv_wht4 = false;
            std::vector<uint8_t> k_raw, v_raw, ik_raw;
            std::vector<float> k_scale, v_scale, ik_scale;
        };
        std::vector<LayerKvDump> dsa_dumps;
    };

    // KV Prefix Cache + compact host GDP checkpoints (~26.6 MB per snapshot -> instant multi-turn/edit reuse!)
    struct GdpCheckpoint {
        int slot_id = 0;
        int pos = 0;
        int mtp_pos = 0;
        int kv_variant = 0;
        uint64_t use_clock = 0;
        std::vector<uint64_t> hashes;
        std::vector<std::vector<__nv_bfloat16>> q_conv, k_conv, v_conv;
        std::vector<std::vector<float>> ssm;
        std::vector<uint16_t> saved_last_h;
        // Detached cross-slot prefix checkpoints own refcounted references to the
        // physical DSA KV pages covering [0, pos).
        std::vector<int32_t> pages;
    };
    int num_slots = 1;
    int kv_pool_tokens = 0;
    int kv_pool_pages = 0;
    int max_pages_per_slot = 0;
    std::vector<SlotState> slots;
    std::vector<int32_t> free_kv_pages;
    // Reference counts for shared prefix pages. A physical page returns to
    // free_kv_pages only when the last slot referencing it drops its claim.
    std::vector<int32_t> kv_page_ref;
    uint64_t slot_lru_clock = 0;
    std::unordered_map<int, SwappedSlot> swapped_slots;
    std::vector<GdpCheckpoint> kv_ckpts;
    uint64_t kv_ckpt_clock = 0;
    // Detached aligned prefix snapshots for cross-slot sharing (prefix pages are
    // refcounted; only the host GDP state + hashes live here).
    std::vector<GdpCheckpoint> prefix_ckpts;
    uint64_t prefix_ckpt_clock = 0;
    static constexpr int PREFIX_CKPT_STRIDE = 16384;
    static constexpr size_t MAX_PREFIX_CKPTS = 32;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool hold_borrow = false;
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    bool kv_fp8_active = false;
    bool kv_wht4_active = false;
    bool dense_fp8_active = false;
    int  gdp_nvfp4_mode = 0;        // STRATA_NC_GDP_NVFP4=1 (QKVG) or 2 (QKVG+O), default 0 (off)
    int  nvfp4_linear_count = 0;
    bool vision_cpu_only = false;   // STRATA_NC_VISION_CPU=1 (0 B GPU VRAM host Pixtral encoder)
    bool use_t1_graphs = true;
    // Refusal-direction ablation (runtime projection only; weights untouched)
    bool                 ablate_loaded = false;
    bool                 ablate_default_on = true;
    std::vector<float>   ablate_dir;    // [n_blocks][dim] unit direction, same row replicated to every layer
    std::vector<float>   ablate_scale;  // [n_blocks] per-layer projection strength
    std::vector<uint8_t> slot_ablate;   // [num_slots] per-slot toggle (server sets it per request)
    uint8_t*             h_ablate_flags = nullptr;  // pinned [max_chunk] row flags for one step
    int                  ablate_flags_cap = 0;
    bool                 ablate_any_step = false;
    std::unique_ptr<NcEngram> engram;   // optional NemoSand cross-model Engram sidecar graft
    int  perm_T = 1;
    int  spec_verify_limit = 0;
    int  logits_rows_cap = 1;
    int  gdp_hist_slots = 1;
    NcDflash2Drafter dflash2;
    std::vector<float*> df2_read_logits;        // [n_taps] 3-float readout logit on owning GPU
    std::vector<__nv_bfloat16*> df2_norm_w_gpu; // [n_taps] norm.weight or next attn_norm copy on owning GPU
    bool df2_capture_taps = false;
    int  df2_pending_slot = -1;
    int  df2_pending_pos = -1;
    int  df2_pending_rows = 0;
    std::vector<uint16_t> df2_block_emb;

    // STRATA_NC_CAPTURE_TAPS=<path.ltd> (opt-in, default off; LocalMaxxer MIT-inspired):
    // Export quantized hidden-state tap datasets (.ltd) for training custom DFlash-2 drafters (nc_dflash2_trainer).
    struct LtdTapCapture {
        bool active = false;
        std::string path;
        FILE* fp = nullptr;
        int hidden_size = 0;
        int vocab_size = 0;
        int num_blocks = 0;
        std::vector<int32_t> layer_ids;
        std::vector<std::vector<uint16_t>> chunk_bf16;
        std::mutex mu;

        int tap_index(int b) const noexcept {
            for (size_t i = 0; i < layer_ids.size(); ++i)
                if (layer_ids[i] == b) return (int)i;
            return -1;
        }
        void close() {
            std::lock_guard<std::mutex> lk(mu);
            if (fp) { std::fclose(fp); fp = nullptr; }
            active = false;
            chunk_bf16.clear();
        }
        bool init_from_env(int H, int V, int n_blocks, const std::vector<int>* df2_layers) {
            close();
            const char* p = std::getenv("STRATA_NC_CAPTURE_TAPS");
            if (!p || !*p) return false;
            path = p;
            hidden_size = H;
            vocab_size = V;
            num_blocks = n_blocks;
            layer_ids.clear();
            if (const char* ls = std::getenv("STRATA_NC_CAPTURE_LAYERS"); ls && *ls) {
                const char* q = ls;
                while (*q) {
                    char* e = nullptr;
                    long v = std::strtol(q, &e, 10);
                    if (e == q) break;
                    if (v >= 0 && v < n_blocks) layer_ids.push_back((int32_t)v);
                    q = e;
                    while (*q == ',' || *q == ' ') ++q;
                }
            }
            if (layer_ids.empty() && df2_layers && !df2_layers->empty()) {
                for (int id : *df2_layers) layer_ids.push_back((int32_t)id);
            }
            if (layer_ids.empty()) {
                const int nt = std::min(5, std::max(1, n_blocks));
                for (int i = 0; i < nt; ++i) {
                    int b = (nt == 1) ? (n_blocks - 1) : (i * (n_blocks - 1)) / (nt - 1);
                    layer_ids.push_back((int32_t)b);
                }
            }
            fp = std::fopen(path.c_str(), "wb");
            if (!fp) {
                std::fprintf(stderr, "[nc] WARN STRATA_NC_CAPTURE_TAPS: failed to open %s for writing\n", path.c_str());
                return false;
            }
            const char magic[4] = {'L', 'T', 'D', '1'};
            const uint32_t hdr[5] = {
                1u, (uint32_t)H, (uint32_t)layer_ids.size(), (uint32_t)V, (uint32_t)n_blocks
            };
            std::fwrite(magic, 1, 4, fp);
            std::fwrite(hdr, sizeof(uint32_t), 5, fp);
            std::fwrite(layer_ids.data(), sizeof(int32_t), layer_ids.size(), fp);
            std::fflush(fp);
            chunk_bf16.resize(layer_ids.size());
            active = true;
            std::fprintf(stderr, "[nc] STRATA_NC_CAPTURE_TAPS: recording %zu layers (H=%d, V=%d) to %s\n",
                         layer_ids.size(), H, V, path.c_str());
            return true;
        }
        void flush_chunk(const int* toks, int pos0, int chunk) {
            if (!active || !fp || chunk <= 0) return;
            std::lock_guard<std::mutex> lk(mu);
            const int nt = (int)layer_ids.size();
            const size_t need = (size_t)chunk * (size_t)hidden_size;
            for (int ti = 0; ti < nt; ++ti) {
                if (chunk_bf16[(size_t)ti].size() < need) return;
            }
            const uint32_t rmagic = 0x31434552u; // "REC1"
            const uint32_t rT = (uint32_t)chunk;
            const int32_t rp0 = (int32_t)pos0;
            std::fwrite(&rmagic, sizeof(uint32_t), 1, fp);
            std::fwrite(&rT, sizeof(uint32_t), 1, fp);
            std::fwrite(&rp0, sizeof(int32_t), 1, fp);
            std::vector<int32_t> t32((size_t)chunk);
            for (int i = 0; i < chunk; ++i) t32[(size_t)i] = (int32_t)toks[i];
            std::fwrite(t32.data(), sizeof(int32_t), (size_t)chunk, fp);
            std::vector<float> scales((size_t)chunk);
            std::vector<int8_t> qbuf(need);
            for (int ti = 0; ti < nt; ++ti) {
                const uint16_t* src = chunk_bf16[(size_t)ti].data();
                for (int r = 0; r < chunk; ++r) {
                    const uint16_t* row = src + (size_t)r * (size_t)hidden_size;
                    float amax = 0.0f;
                    for (int j = 0; j < hidden_size; ++j) {
                        uint32_t u = (uint32_t)row[j] << 16;
                        float f; std::memcpy(&f, &u, 4);
                        float af = std::fabs(f);
                        if (af > amax) amax = af;
                    }
                    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    scales[(size_t)r] = sc;
                    int8_t* dst = qbuf.data() + (size_t)r * (size_t)hidden_size;
                    for (int j = 0; j < hidden_size; ++j) {
                        uint32_t u = (uint32_t)row[j] << 16;
                        float f; std::memcpy(&f, &u, 4);
                        int qi = (int)std::lrint(f * inv_sc);
                        dst[j] = (int8_t)std::clamp(qi, -127, 127);
                    }
                }
                std::fwrite(scales.data(), sizeof(float), (size_t)chunk, fp);
                std::fwrite(qbuf.data(), sizeof(int8_t), need, fp);
            }
            std::fflush(fp);
        }
    } ltd_cap;
    struct Bdf2AdaptState {
        double ema_plain_ms = 0.0;
        double ema_spec_ms = 0.0;
        double ema_spec_toks = 0.0;
        int    spec_samples = 0;
        int    plain_samples = 0;
        int    skip_remaining = 0;
        int    probe_left = 0;
    };
    Bdf2AdaptState bdf2_adapt[9];
    std::atomic<int> decode_promos_this_step{0};
    std::atomic<uint64_t> decode_step_seq{1};
    bool borrow_enabled = false;
    const std::atomic<bool>* stop_flag = nullptr;
    std::string eprof_path;
    std::vector<std::vector<uint64_t>> eprof_loaded_hits;
    bool eprof_loaded_from_disk = false;
    std::mutex eprof_mu;
    std::mutex vision_load_mu;
    uint64_t eprof_last_saved_obs = 0;
    bool prof_enabled = false;
    bool prof_detail = false;
    double prof_cpu_wait_ms = 0.0;
    double prof_bridge_ms = 0.0;
    double prof_gpu_ms[8] = {};
    double prof_head_ms = 0.0;
    int prof_dec_toks = 0;
    std::atomic<double> prof_pp_router_ms{0.0};
    std::atomic<double> prof_pp_mixer_ms{0.0};
    std::atomic<double> prof_pp_gmoe_ms{0.0};
    std::atomic<double> prof_pp_cpu_ms{0.0};
    std::atomic<double> prof_pp_borrow_ms{0.0};
    std::atomic<double> prof_pp_gpu_ms[8]{};
    std::atomic<double> prof_pp_gdp_ms[8]{};
    std::atomic<double> prof_pp_dsa_ms[8]{};
    std::atomic<double> prof_pp_dense_ms[8]{};
    std::atomic<double> prof_pp_moe_ms[8]{};
    std::atomic<double> prof_pp_vram_tc_ms[8]{};
    std::atomic<double> prof_pp_stream_ms[8]{};
    std::atomic<double> prof_pp_memcpy_ms[8]{};
    std::atomic<uint64_t> prof_pp_cold_bytes[8]{};
    std::mutex cpu_pool_mu;
    std::atomic<bool> cpu_pool_busy{false};

    struct NodeCpuPool {
        struct PrefillSub {
            std::unique_ptr<CpuMxfp4Pool> pool;
            std::atomic<bool> busy{false};
            std::mutex mu;
        };
        int node = -1;
        std::unique_ptr<CpuMxfp4Pool> pool;
        std::vector<std::unique_ptr<PrefillSub>> prefill_pools;
        std::mutex mu;
        std::atomic<bool> busy{false};
    };
    std::vector<int> numa_nodes_online;
    std::vector<size_t> numa_ram_bytes;
    std::vector<size_t> numa_ram_budget;
    size_t numa_interleaved_bytes = 0;
    std::vector<std::unique_ptr<NodeCpuPool>> node_cpu_pools;
    // Global/interleaved mode: disjoint per-GPU prefill subpools used only in concurrent
    // wavefront stages, so each GPU stage can overlap CPU cold-expert work without sharing
    // the main global pool (decode/mixed/short prompts still use the full global pool).
    std::vector<std::unique_ptr<NodeCpuPool::PrefillSub>> global_prefill_pools;

    void sort_hot_expert_order(int layer_idx, std::vector<int>& ord, int E) const {
        if (layer_idx < 0 || (size_t)layer_idx >= eprof_loaded_hits.size()) return;
        const auto& lh = eprof_loaded_hits[(size_t)layer_idx];
        if ((int)lh.size() != E) return;
        uint64_t lsum = 0;
        for (int e : ord) lsum += lh[(size_t)e];
        if (lsum == 0) return;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
            return lh[(size_t)a] > lh[(size_t)b];
        });
    }

    void init_and_load_expert_profile(const NcEngineOpts& opts, int nl, int E) {
        eprof_path.clear();
        eprof_loaded_hits.clear();
        eprof_loaded_from_disk = false;
        if (!opts.eprof || nl <= 0 || E <= 0) return;
        if (const char* env_p = std::getenv("STRATA_NC_EPROF_PATH")) {
            if (*env_p) eprof_path = env_p;
        }
        if (eprof_path.empty()) {
            const std::string& shard0 = is_gguf
                ? (!gguf.shard_paths().empty() ? gguf.shard_paths()[0] : std::string{})
                : (!st.shard_paths.empty() ? st.shard_paths[0] : std::string{});
            if (!shard0.empty()) eprof_path = shard0 + ".nc_eprof";
        }
        if (eprof_path.empty()) return;
        std::ifstream f(eprof_path, std::ios::binary);
        if (!f) return;
        char magic[8] = {};
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0) return;
        uint32_t fnl = 0, fne = 0, fhm = 0;
        f.read(reinterpret_cast<char*>(&fnl), 4);
        f.read(reinterpret_cast<char*>(&fne), 4);
        f.read(reinterpret_cast<char*>(&fhm), 4);
        if (!f || (int)fnl != nl || (int)fne != E) return;
        const size_t total_layers = (size_t)fnl + (fhm ? 1u : 0u);
        std::vector<std::vector<uint64_t>> hits(total_layers, std::vector<uint64_t>((size_t)E, 0));
        for (size_t il = 0; il < total_layers; ++il) {
            f.read(reinterpret_cast<char*>(hits[il].data()), (std::streamsize)((size_t)E * sizeof(uint64_t)));
            if (!f) return;
        }
        eprof_loaded_hits = std::move(hits);
        eprof_loaded_from_disk = true;
    }

    void save_expert_profile_if_ready(const NcEngineOpts& opts, int nl, int E,
                                      bool clear_state = true, bool force = false) {
        std::lock_guard<std::mutex> lk(eprof_mu);
        auto maybe_clear = [&]() {
            if (clear_state) {
                eprof_path.clear();
                eprof_loaded_hits.clear();
                eprof_loaded_from_disk = false;
                eprof_last_saved_obs = 0;
            }
        };
        if (!opts.eprof || eprof_path.empty() || nl <= 0 || E <= 0 || blocks.empty()) {
            maybe_clear();
            return;
        }
        if (const char* se = std::getenv("STRATA_NC_EPROF_SAVE")) {
            if (std::atoi(se) == 0) {
                maybe_clear();
                return;
            }
        }
        const uint32_t hm = mtp.loaded ? 1u : 0u;
        const size_t total_layers = (size_t)nl + (size_t)hm;
        std::vector<const std::vector<uint64_t>*> src_rows(total_layers, nullptr);
        for (const auto& bw : blocks) {
            if (bw.spec.ffn == FfnKind::MOE && bw.moe.eprof_layer_idx >= 0 &&
                (size_t)bw.moe.eprof_layer_idx < (size_t)nl &&
                (int)bw.moe.eprof_hits.size() == E) {
                src_rows[(size_t)bw.moe.eprof_layer_idx] = &bw.moe.eprof_hits;
            }
        }
        if (hm && mtp.moe.eprof_layer_idx == nl && (int)mtp.moe.eprof_hits.size() == E) {
            src_rows[(size_t)nl] = &mtp.moe.eprof_hits;
        }
        const bool force_refresh = (std::getenv("STRATA_NC_PROFILE_REFRESH") != nullptr &&
                                    std::atoi(std::getenv("STRATA_NC_PROFILE_REFRESH")) != 0);
        const uint64_t min_obs = force ? 64ULL
                               : ((!clear_state) ? 1024ULL
                               : ((eprof_loaded_from_disk && !force_refresh) ? 10240ULL : 640ULL));
        uint64_t max_layer_sum = 0;
        bool any_ok = false;
        for (size_t il = 0; il < total_layers; ++il) {
            if (!src_rows[il]) continue;
            uint64_t s = 0;
            for (uint64_t v : *src_rows[il]) s += v;
            if (s > max_layer_sum) max_layer_sum = s;
            if (s >= min_obs) any_ok = true;
        }
        if (!any_ok) {
            maybe_clear();
            return;
        }
        // Skip redundant periodic flushes when few new routing observations arrived.
        if (!clear_state && !force && max_layer_sum <= eprof_last_saved_obs + 1024ULL) {
            return;
        }
        const std::string tmp = eprof_path + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (f) {
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            const uint32_t unl = (uint32_t)nl, une = (uint32_t)E;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&unl), 4);
            f.write(reinterpret_cast<const char*>(&une), 4);
            f.write(reinterpret_cast<const char*>(&hm), 4);
            std::vector<uint64_t> row((size_t)E, 0);
            constexpr double recent_w = 0.8;
            for (size_t il = 0; il < total_layers; ++il) {
                const bool has_old = (il < eprof_loaded_hits.size() && (int)eprof_loaded_hits[il].size() == E);
                uint64_t new_sum = 0, old_sum = 0;
                if (src_rows[il]) for (uint64_t v : *src_rows[il]) new_sum += v;
                if (has_old) for (uint64_t v : eprof_loaded_hits[il]) old_sum += v;
                if (new_sum == 0) {
                    if (has_old) row = eprof_loaded_hits[il];
                    else std::fill(row.begin(), row.end(), 0);
                } else if (!has_old || old_sum == 0 || force_refresh) {
                    row = *src_rows[il];
                } else {
                    const double scale = (double)new_sum * ((1.0 - recent_w) / recent_w);
                    for (int e = 0; e < E; ++e) {
                        double v = (double)(*src_rows[il])[(size_t)e] +
                                   ((double)eprof_loaded_hits[il][(size_t)e] / (double)old_sum) * scale;
                        row[(size_t)e] = (uint64_t)std::llround(std::max(0.0, v));
                    }
                }
                f.write(reinterpret_cast<const char*>(row.data()), (std::streamsize)((size_t)E * sizeof(uint64_t)));
            }
            f.flush();
            if (f.good()) {
                f.close();
                std::error_code ec;
                std::filesystem::rename(tmp, eprof_path, ec);
                if (ec) {
                    std::filesystem::remove(tmp, ec);
                } else {
                    eprof_last_saved_obs = max_layer_sum;
                }
            } else {
                f.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
            }
        }
        maybe_clear();
    }

    void init_numa_topology() noexcept {
        numa_nodes_online.clear();
        numa_ram_bytes.clear();
        numa_ram_budget.clear();
        numa_interleaved_bytes = 0;
        node_cpu_pools.clear();
#if !defined(_WIN32)
        numa_nodes_online = detect_online_numa_list();
        for (int nd : numa_nodes_online) {
            size_t avail = query_numa_node_avail_bytes(nd);
            numa_ram_bytes.push_back(0);
            numa_ram_budget.push_back(avail > 0 ? (size_t)((double)avail * 0.85) : SIZE_MAX);
        }
#endif
    }

    int pick_host_numa_node(int preferred_numa, size_t need_bytes) const noexcept {
#if defined(_WIN32)
        (void)preferred_numa; (void)need_bytes;
        return -1;
#else
        const char* env_il = std::getenv("STRATA_NC_NUMA_INTERLEAVE");
        if (!env_il) env_il = std::getenv("MAYA_NC_NUMA_INTERLEAVE");
        if (env_il && (std::atoi(env_il) == 0 || std::atoi(env_il) >= 2)) return -1;
        if (numa_nodes_online.size() <= 1) return -1;

        if (preferred_numa >= 0) {
            for (size_t i = 0; i < numa_nodes_online.size(); ++i) {
                if (numa_nodes_online[i] == preferred_numa) {
                    if (numa_ram_bytes[i] + need_bytes <= numa_ram_budget[i]) {
                        return preferred_numa;
                    }
                    break;
                }
            }
        }
        // Preferred node unknown or over headroom budget: balance onto node with largest remaining RAM headroom
        size_t best_idx = 0;
        size_t best_headroom = 0;
        for (size_t i = 0; i < numa_nodes_online.size(); ++i) {
            size_t hr = (numa_ram_budget[i] > numa_ram_bytes[i]) ? (numa_ram_budget[i] - numa_ram_bytes[i]) : 0;
            if (i == 0 || hr > best_headroom) {
                best_headroom = hr;
                best_idx = i;
            }
        }
        return numa_nodes_online[best_idx];
#endif
    }

    void record_host_numa_alloc(int bound_node, bool interleaved, size_t nbytes) noexcept {
        if (nbytes == 0) return;
        if (bound_node >= 0) {
            for (size_t i = 0; i < numa_nodes_online.size(); ++i) {
                if (numa_nodes_online[i] == bound_node) {
                    numa_ram_bytes[i] += nbytes;
                    return;
                }
            }
        } else if (interleaved || numa_nodes_online.size() > 1) {
            numa_interleaved_bytes += nbytes;
        }
    }

    NodeCpuPool* get_node_cpu_pool(int host_numa_node) noexcept {
        if (host_numa_node >= 0) {
            for (auto& np : node_cpu_pools) {
                if (np && np->node == host_numa_node) return np.get();
            }
        }
        if (!cpu_pool && !node_cpu_pools.empty()) return node_cpu_pools[0].get();
        return nullptr;
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16,
                                const uint16_t* const* emb_overrides = nullptr) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                if (emb_overrides && emb_overrides[t]) {
                    std::memcpy(dst_bf16 + (size_t)t * H, emb_overrides[t], (size_t)H * 2);
                } else {
                    int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                    std::memcpy(dst_bf16 + (size_t)t * H,
                                tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                (size_t)H * 2);
                }
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                if (emb_overrides && emb_overrides[t]) {
                    std::memcpy(dst_bf16 + (size_t)t * H, emb_overrides[t], (size_t)H * 2);
                } else {
                    int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                    nc_dq::dequant_row_f32(tok_emb_qtype,
                                           tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                           tok_emb_f32_tmp.data(), H);
                    uint16_t* out = dst_bf16 + (size_t)t * H;
                    for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
                }
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        ltd_cap.close();
        node_cpu_pools.clear();
        cpu_pool.reset();
        for (auto& bw : blocks) bw.moe.host_arena.reset();
        mtp.moe.host_arena.reset();
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
        if (h_ablate_flags) { cudaFreeHost(h_ablate_flags); h_ablate_flags = nullptr; }
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void commit_promo(MoeLayerWeights& m) {
        if (!m.promo_in_flight) return;
        if (m.promo_ev) cudaEventSynchronize(m.promo_ev);
        for (int pi = 0; pi < m.promo_count; ++pi) {
            int c = m.promo_cands[pi];
            int sl = m.promo_slots[pi];
            m.expert_to_slot[(size_t)c] = sl;
            m.slot_to_expert[(size_t)sl] = c;
            m.slot_last_use[(size_t)sl] = ++m.lru_clock;
        }
        m.promo_in_flight = false;
        m.promo_count = 0;
    }

    std::vector<MoeLayerWeights*> gpu_moes_for(int gi, const NcPlacementSummary& pl) {
        std::vector<MoeLayerWeights*> out;
        for (int b = pl.block_start[(size_t)gi]; b < pl.block_end[(size_t)gi]; ++b) {
            if (blocks[(size_t)b].spec.ffn == FfnKind::MOE) out.push_back(&blocks[(size_t)b].moe);
        }
        if (mtp.loaded && mtp.gpu_slot == gi) out.push_back(&mtp.moe);
        return out;
    }

    bool borrow_begin_all(const NcPlacementSummary& pl, const NcConfig& cfg, const NcEngineOpts& opts,
                          int max_chunk_run, std::string& err) {
        const int n_gpus = (int)gpus.size();
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = gpus[(size_t)gi];
            if (!g.borrow_active) continue;
            if (g.ws_on_tail) {
                if (max_chunk_run <= g.tail_ws_T) continue;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (g.copy_stream) NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
                if (g.stream)      NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                g.apply_workspace(g.d_perm_ws, g.perm_layout, is_gguf, gi == n_gpus - 1, mtp.loaded, g.perm_deq_elems);
                g.ws_on_tail = false;
                g.tail_ws_T = 0;
            }
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.copy_stream) NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
            if (g.stream)      NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));

            auto moes = gpu_moes_for(gi, pl);
            const NcWorkspaceLayout* use_layout = &g.prefill_layout;
            NcWorkspaceLayout dyn_layout{};
            size_t use_deq = g.prefill_deq_elems;
            int need_tail = g.borrow_tail_k;
            const int total_slots = g.keep_slots + g.borrow_tail_k;
            if (max_chunk_run < opts.max_chunk && g.expert_slot_stride > 0) {
                const bool use_tc_s = (g.has_bf16_tc && !is_gguf && !moes.empty() && max_chunk_run >= 64 &&
                                       g.exp_stream_slot_stride > 0 && g.h_exp_stream[0] != nullptr);
                const size_t stream_b = use_tc_s ? ((size_t)(2 * GpuCtx::STREAM_BATCH) * g.exp_stream_slot_stride) : 0u;
                size_t deq_b = g.perm_deq_elems;
                if (!g.has_bf16_tc) {
                    deq_b = std::max(g.max_linear_elems, std::max(g.max_fp8_elems, g.max_deq_elems))
                          + (size_t)max_chunk_run * g.max_linear_io;
                } else if (max_chunk_run >= 64) {
                    deq_b = g.prefill_deq_elems;
                } else if (max_chunk_run > 4) {
                    deq_b = std::max(g.max_fp8_elems, g.max_deq_elems);
                }
                const int eff_had_k = std::max(
                    cfg.hadamard_present ? cfg.hadamard_max_k : 0,
                    gdp_nvfp4_mode > 0 ? (gdp_nvfp4_mode >= 2 ? std::max(cfg.dim, cfg.gdp_o_dim()) : cfg.dim) : 0);
                const size_t dyn_had = (eff_had_k > 0 && max_chunk_run > 16)
                    ? ((size_t)max_chunk_run * (size_t)eff_had_k)
                    : g.perm_had_elems;
                dyn_layout = compute_nc_workspace_layout(cfg, max_chunk_run, opts.max_ctx, is_gguf,
                                                         gi == n_gpus - 1, mtp.loaded, deq_b, stream_b, dyn_had);
                int dyn_tail = std::max(1, (int)((dyn_layout.total_bytes + 256u + g.expert_slot_stride - 1u) / g.expert_slot_stride));
                if (dyn_tail < g.borrow_tail_k) {
                    uint8_t* test_raw = g.d_expert_arena + (size_t)(total_slots - dyn_tail) * g.expert_slot_stride;
                    if (align256_ptr(test_raw) + dyn_layout.total_bytes <=
                        g.d_expert_arena + (size_t)total_slots * g.expert_slot_stride) {
                        need_tail = dyn_tail;
                        use_layout = &dyn_layout;
                        use_deq = deq_b;
                    }
                }
            }
            const int start_slot = std::max(g.keep_slots, total_slots - need_tail);

            if (!g.borrowed) {
                for (auto* mp : moes) {
                    commit_promo(*mp);
                    const int u9_off = g.borrow_is_tiered_t3 ? mp->u9_slots : 0;
                    const int active_keep = std::min(mp->vram_slots, u9_off + start_slot);
                    const int tail_cnt = std::max(0, mp->vram_slots - active_keep);
                    mp->lent_experts.assign((size_t)tail_cnt, -1);
                    for (int s = active_keep; s < mp->vram_slots; ++s) {
                        int e = mp->slot_to_expert[(size_t)s];
                        mp->lent_experts[(size_t)(s - active_keep)] = e;
                        if (e >= 0) mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->active_vram_slots = active_keep;
                }
                g.borrow_start_slot = start_slot;
                g.borrowed = true;
            } else if (start_slot < g.borrow_start_slot) {
                const int old_start = g.borrow_start_slot;
                for (auto* mp : moes) {
                    commit_promo(*mp);
                    const int u9_off = g.borrow_is_tiered_t3 ? mp->u9_slots : 0;
                    const int active_keep = std::min(mp->vram_slots, u9_off + start_slot);
                    const int prev_keep = std::min(mp->vram_slots, u9_off + old_start);
                    for (int s = active_keep; s < prev_keep; ++s) {
                        int e = mp->slot_to_expert[(size_t)s];
                        mp->lent_experts.push_back(e);
                        if (e >= 0) mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->active_vram_slots = active_keep;
                }
                g.borrow_start_slot = start_slot;
            }
            uint8_t* tail_raw = g.d_expert_arena + (size_t)start_slot * g.expert_slot_stride;
            g.apply_workspace(align256_ptr(tail_raw), *use_layout, is_gguf, gi == n_gpus - 1, mtp.loaded, use_deq);
            g.ws_on_tail = true;
            g.tail_ws_T = (use_layout == &dyn_layout) ? max_chunk_run : opts.max_chunk;
        }
        return true;
    }

    bool borrow_pause_all(std::string& err) {
        const int n_gpus = (int)gpus.size();
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = gpus[(size_t)gi];
            if (!g.ws_on_tail) continue;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.stream) NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            g.apply_workspace(g.d_perm_ws, g.perm_layout, is_gguf, gi == n_gpus - 1, mtp.loaded, g.perm_deq_elems);
            g.ws_on_tail = false;
            g.tail_ws_T = 0;
        }
        return true;
    }

    bool borrow_end_all(const NcPlacementSummary& pl, std::string& err) {
        const int n_gpus = (int)gpus.size();
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = gpus[(size_t)gi];
            if (!g.borrowed) continue;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.stream)      NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if (g.copy_stream) NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
        }

        std::vector<std::string> gerr((size_t)n_gpus);
        std::vector<std::thread> workers;
        workers.reserve((size_t)n_gpus);
        for (int gi = 0; gi < n_gpus; ++gi) {
            if (!gpus[(size_t)gi].borrowed) continue;
            workers.emplace_back([&, gi]() {
                auto& g = gpus[(size_t)gi];
                cudaError_t ce = cudaSetDevice(g.dev_id);
                if (ce != cudaSuccess) {
                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(setDevice): ") + cudaGetErrorString(ce);
                    return;
                }
                g.apply_workspace(g.d_perm_ws, g.perm_layout, is_gguf, gi == n_gpus - 1, mtp.loaded, g.perm_deq_elems);

                const bool use_pinned_batch = (g.h_exp_stream[0] != nullptr && g.h_exp_stream[1] != nullptr &&
                                               g.exp_stream_slot_stride > 0 && g.copy_stream != nullptr);
                size_t copied_in_ring = 0;
                auto moes = gpu_moes_for(gi, pl);
                for (auto* mp : moes) {
                    commit_promo(*mp);
                    const int active_keep = mp->active_vram_slots;
                    const int E = (int)mp->expert_to_slot.size();
                    const int tail_cnt = std::max(0, mp->vram_slots - active_keep);
                    std::vector<std::pair<uint64_t, int>> restore_cands;
                    if (tail_cnt > 0) {
                        std::vector<uint8_t> was_lent((size_t)E, 0);
                        for (int re0 : mp->lent_experts) {
                            if (re0 >= 0 && re0 < E) was_lent[(size_t)re0] = 1;
                        }
                        restore_cands.reserve((size_t)E);
                        for (int e = 0; e < E; ++e) {
                            auto fmt = mp->slices[(size_t)e].fmt;
                            if (mp->tiered_split_pools && e < (int)mp->expert_is_large.size() &&
                                mp->expert_is_large[(size_t)e] != 0) {
                                continue; // borrowed tail holds T3 (small) slots only
                            }
                            if ((fmt == ExpertFmt::MXFP4 || fmt == ExpertFmt::KQUANT || fmt == ExpertFmt::BF16) &&
                                mp->expert_to_slot[(size_t)e] < 0 &&
                                (mp->peer_expert_to_slot.empty() || mp->peer_expert_to_slot[(size_t)e] < 0)) {
                                const uint64_t hits = (e < (int)mp->expert_hits.size()) ? (uint64_t)mp->expert_hits[(size_t)e] : 0ULL;
                                const uint64_t key = (hits << 1) | (uint64_t)(was_lent[(size_t)e] ? 1u : 0u);
                                restore_cands.push_back({key, e});
                            }
                        }
                        std::stable_sort(restore_cands.begin(), restore_cands.end(),
                                         [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                                             return a.first > b.first;
                                         });
                    }
                    size_t rc_idx = 0;
                    for (int s = active_keep; s < mp->vram_slots; ++s) {
                        int re = (rc_idx < restore_cands.size()) ? restore_cands[rc_idx++].second : -1;
                        if (re >= 0) {
                            mp->slot_to_expert[(size_t)s] = re;
                            mp->expert_to_slot[(size_t)re] = s;
                            mp->slot_last_use[(size_t)s] = ++mp->lru_clock;
                            if (mp->tiered_experts) {
                                uint8_t* dst = mp->gpu_slot_base(s, mp->eb);
                                const size_t w1_off = mp->gpu_slot_w1_packed(s);
                                const auto& sl = mp->slices[(size_t)re];
                                cudaStream_t cp_st = (mp->host_arena.cuda_pinned && g.copy_stream != nullptr)
                                    ? g.copy_stream : g.stream;
                                ce = cudaMemcpyAsync(dst, mp->host_arena.get() + sl.w1_off, sl.dec1,
                                                     cudaMemcpyHostToDevice, cp_st);
                                if (ce != cudaSuccess) {
                                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(tiered w1): ") + cudaGetErrorString(ce);
                                    return;
                                }
                                ce = cudaMemcpyAsync(dst + w1_off, mp->host_arena.get() + sl.w2_off, sl.dec2,
                                                     cudaMemcpyHostToDevice, cp_st);
                                if (ce != cudaSuccess) {
                                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(tiered w2): ") + cudaGetErrorString(ce);
                                    return;
                                }
                            } else if (mp->host_arena.cuda_pinned && g.copy_stream != nullptr) {
                                ce = cudaMemcpyAsync(mp->gpu_slot_base(s, mp->eb), mp->host_w1_p(re),
                                                     mp->eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                                if (ce != cudaSuccess) {
                                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(pinned H2D): ") + cudaGetErrorString(ce);
                                    return;
                                }
                            } else if (use_pinned_batch && mp->eb.total() <= g.exp_stream_slot_stride) {
                                const size_t batch_idx = copied_in_ring / GpuCtx::STREAM_BATCH;
                                const int rs = (int)(batch_idx & 1u);
                                const size_t slot_in_half = copied_in_ring % GpuCtx::STREAM_BATCH;
                                if (batch_idx >= 2 && slot_in_half == 0) {
                                    ce = cudaEventSynchronize(g.ev_exp_h2d[rs]);
                                    if (ce != cudaSuccess) {
                                        gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(sync): ") + cudaGetErrorString(ce);
                                        return;
                                    }
                                }
                                uint8_t* h_dst = g.h_exp_stream[rs] + slot_in_half * g.exp_stream_slot_stride;
                                std::memcpy(h_dst, mp->host_w1_p(re), mp->eb.total());
                                ce = cudaMemcpyAsync(mp->gpu_slot_base(s, mp->eb), h_dst,
                                                     mp->eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                                if (ce != cudaSuccess) {
                                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(H2D): ") + cudaGetErrorString(ce);
                                    return;
                                }
                                if (slot_in_half + 1 == GpuCtx::STREAM_BATCH) {
                                    ce = cudaEventRecord(g.ev_exp_h2d[rs], g.copy_stream);
                                    if (ce != cudaSuccess) {
                                        gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(record): ") + cudaGetErrorString(ce);
                                        return;
                                    }
                                }
                                copied_in_ring++;
                            } else {
                                ce = cudaMemcpyAsync(mp->gpu_slot_base(s, mp->eb), mp->host_w1_p(re),
                                                     mp->eb.total(), cudaMemcpyHostToDevice, g.stream);
                                if (ce != cudaSuccess) {
                                    gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(fallback H2D): ") + cudaGetErrorString(ce);
                                    return;
                                }
                            }
                        }
                    }
                    mp->active_vram_slots = mp->vram_slots;
                    mp->lent_experts.clear();
                }
                if (g.copy_stream) {
                    ce = cudaStreamSynchronize(g.copy_stream);
                    if (ce != cudaSuccess && gerr[(size_t)gi].empty()) {
                        gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(copy sync): ") + cudaGetErrorString(ce);
                        return;
                    }
                }
                if (g.stream) {
                    ce = cudaStreamSynchronize(g.stream);
                    if (ce != cudaSuccess && gerr[(size_t)gi].empty()) {
                        gerr[(size_t)gi] = std::string("CUDA error in borrow_end_all(stream sync): ") + cudaGetErrorString(ce);
                        return;
                    }
                }
                g.borrowed = false;
                g.ws_on_tail = false;
                g.tail_ws_T = 0;
                g.borrow_start_slot = 0;
            });
        }
        for (auto& th : workers) th.join();
        for (int gi = 0; gi < n_gpus; ++gi) {
            if (!gerr[(size_t)gi].empty()) {
                err = gerr[(size_t)gi];
                return false;
            }
        }
        return true;
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    static inline uint8_t f32_to_fp8_e4m3_host(float x) {
        uint32_t fbits;
        std::memcpy(&fbits, &x, sizeof(float));
        uint8_t sign = (uint8_t)((fbits >> 24) & 0x80u);
        uint32_t abits = fbits & 0x7FFFFFFFu;
        float ax;
        std::memcpy(&ax, &abits, sizeof(float));
        if (!(ax < 448.0f)) return (uint8_t)(sign | 0x7Eu);
        if (ax < (1.0f / 64.0f)) {
            int m = (int)std::nearbyintf(ax * 512.0f);
            if (m >= 8) return (uint8_t)(sign | 0x08u);
            return (uint8_t)(sign | (uint8_t)std::max(0, m));
        }
        uint32_t exp_e4 = ((abits >> 23) & 0xFFu) - 120u;
        uint32_t m = (abits >> 20) & 0x7u;
        uint32_t rem = abits & 0xFFFFFu;
        uint32_t code = (exp_e4 << 3) | m;
        if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) code += 1u;
        if (code > 0x7Eu) code = 0x7Eu;
        return (uint8_t)(sign | (uint8_t)code);
    }

    static void encode_bf16_to_fp8_b32(const uint16_t* bf, int N, int K,
                                         std::vector<uint8_t>& out_fp8,
                                         std::vector<uint8_t>& out_e8m0) {
        const size_t wbytes = (size_t)N * (size_t)K;
        const size_t nb_k   = (size_t)(K / 32);
        const size_t sbytes = (size_t)N * nb_k;
        out_fp8.resize(wbytes);
        out_e8m0.resize(sbytes);
        const int n_thr = std::min(std::max(1, (int)std::thread::hardware_concurrency()), std::max(1, N / 16));
        auto worker = [&](int tid) {
            const int r0 = (N * tid) / n_thr;
            const int r1 = (N * (tid + 1)) / n_thr;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* src_row = bf + (size_t)r * (size_t)K;
                uint8_t* wdst = out_fp8.data() + (size_t)r * (size_t)K;
                uint8_t* sdst = out_e8m0.data() + (size_t)r * nb_k;
                for (size_t b = 0; b < nb_k; ++b) {
                    const uint16_t* grp = src_row + b * 32;
                    float vals[32];
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        uint32_t u = (uint32_t)grp[i] << 16;
                        float v;
                        std::memcpy(&v, &u, 4);
                        vals[i] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    if (amax == 0.0f) {
                        sdst[b] = 0;
                        std::memset(wdst + b * 32, 0, 32);
                        continue;
                    }
                    float need = amax / 448.0f;
                    uint32_t nbits;
                    std::memcpy(&nbits, &need, 4);
                    int exp_bits = (int)((nbits >> 23) & 0xFFu);
                    if (nbits & 0x7FFFFFu) exp_bits += 1; // ceil to exact power of 2 >= amax / 448
                    uint8_t e8m0 = (uint8_t)std::max(1, std::min(254, exp_bits));
                    uint32_t inv_bits = (uint32_t)(254 - (int)e8m0) << 23;
                    float inv_sc;
                    std::memcpy(&inv_sc, &inv_bits, 4);
                    sdst[b] = e8m0;
                    for (int i = 0; i < 32; ++i) {
                        wdst[b * 32 + i] = f32_to_fp8_e4m3_host(vals[i] * inv_sc);
                    }
                }
            }
        };
        if (n_thr <= 1) {
            worker(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) ts.emplace_back(worker, t);
            for (auto& th : ts) th.join();
        }
    }

    static bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, int max_ctx, const NcConfig& cfg,
                                bool kv_fp8, std::string& err, bool kv_wht4 = false) {
        dc.kv_wht4 = kv_wht4;
        dc.kv_fp8 = kv_fp8 || kv_wht4;
        if (kv_wht4) {
            const size_t kv_b = (size_t)(cfg.head_dim / 2);
            if (!(dc.k_cache_fp8     = g.dev_alloc<uint8_t>((size_t)max_ctx * kv_b, err))) return false;
            if (!(dc.v_cache_fp8     = g.dev_alloc<uint8_t>((size_t)max_ctx * kv_b, err))) return false;
            if (!(dc.idx_k_cache_fp8 = g.dev_alloc<uint8_t>((size_t)max_ctx * cfg.dsa_head_dim, err))) return false;
            if (!(dc.k_scale         = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
            if (!(dc.v_scale         = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
            if (!(dc.idx_k_scale     = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
        } else if (kv_fp8) {
            if (!(dc.k_cache_fp8     = g.dev_alloc<uint8_t>((size_t)max_ctx * cfg.head_dim, err))) return false;
            if (!(dc.v_cache_fp8     = g.dev_alloc<uint8_t>((size_t)max_ctx * cfg.head_dim, err))) return false;
            if (!(dc.idx_k_cache_fp8 = g.dev_alloc<uint8_t>((size_t)max_ctx * cfg.dsa_head_dim, err))) return false;
            if (!(dc.k_scale         = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
            if (!(dc.v_scale         = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
            if (!(dc.idx_k_scale     = g.dev_alloc<float>((size_t)max_ctx, err))) return false;
        } else {
            if (!(dc.k_cache     = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.head_dim, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.head_dim, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)max_ctx * cfg.dsa_head_dim, err))) return false;
        }
        return true;
    }

    static bool alloc_gdp_state(GpuCtx& g, GdpState& gs, const NcConfig& cfg,
                                int n_slots, int hist_n, std::string& err) {
        const size_t ns = (size_t)std::max(1, n_slots);
        const size_t s_elems = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        if (!(gs.q_conv_all = g.dev_alloc<__nv_bfloat16>(ns * cfg.gdp_q_dim() * 3u, err))) return false;
        if (!(gs.k_conv_all = g.dev_alloc<__nv_bfloat16>(ns * cfg.gdp_k_dim() * 3u, err))) return false;
        if (!(gs.v_conv_all = g.dev_alloc<__nv_bfloat16>(ns * cfg.gdp_v_dim() * 3u, err))) return false;
        if (!(gs.ssm_all    = g.dev_alloc<float>(ns * s_elems, err))) return false;
        if (hist_n > 1) {
            const size_t hn = (size_t)hist_n;
            if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>(hn * cfg.gdp_q_dim() * 3u, err))) return false;
            if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>(hn * cfg.gdp_k_dim() * 3u, err))) return false;
            if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>(hn * cfg.gdp_v_dim() * 3u, err))) return false;
            if (!(gs.ssm_hist    = g.dev_alloc<float>(hn * s_elems, err))) return false;
        }
        return true;
    }

    struct KvTargetRef {
        int gpu_idx = 0;
        DsaCache* cache = nullptr;
        int pos_lim = 0;
    };

    std::vector<KvTargetRef> collect_dsa_targets(int slot_pos, int mtp_pos) {
        std::vector<KvTargetRef> out;
        out.reserve(dsa_caches.size() + 1u);
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            out.push_back({bw.gpu_slot, &dsa_caches[(size_t)bw.spec.dsa_idx], slot_pos});
        }
        if (mtp.loaded && mtp_pos > 0) {
            out.push_back({mtp.gpu_slot, &mtp.cache, mtp_pos});
        }
        return out;
    }

    void sync_slot_page_tables(int s) {
        if (s < 0 || s >= num_slots) return;
        const auto& sl = slots[(size_t)s];
        const int cur = (int)sl.pages.size();
        for (auto& g : gpus) {
            if (!g.d_block_tables) continue;
            if ((int)g.synced_slot_pages.size() < num_slots) {
                g.synced_slot_pages.assign((size_t)num_slots, 0);
            }
            int synced = g.synced_slot_pages[(size_t)s];
            if (cur > synced) {
                cudaSetDevice(g.dev_id);
                cudaMemcpyAsync(g.d_block_tables + (size_t)s * (size_t)g.max_pages_per_slot + synced,
                                sl.pages.data() + synced,
                                (size_t)(cur - synced) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.stream);
                g.synced_slot_pages[(size_t)s] = cur;
            }
        }
    }

    int32_t alloc_kv_page_from_free() {
        int32_t p = free_kv_pages.back();
        free_kv_pages.pop_back();
        if (p >= 0 && p < (int)kv_page_ref.size()) kv_page_ref[(size_t)p] = 1;
        return p;
    }

    void retain_kv_page(int32_t p) {
        if (p >= 0 && p < (int)kv_page_ref.size()) ++kv_page_ref[(size_t)p];
    }

    void release_kv_page(int32_t p) {
        if (p < 0 || p >= (int)kv_page_ref.size()) return;
        int32_t& r = kv_page_ref[(size_t)p];
        if (r <= 0) return; // defensive: never double-free a page
        if (r > 1) {
            --r;
        } else {
            r = 0;
            free_kv_pages.push_back(p);
        }
    }

    void release_prefix_pages(GdpCheckpoint& cp) {
        for (int32_t p : cp.pages) release_kv_page(p);
        cp.pages.clear();
    }

    void clear_prefix_checkpoints() {
        for (auto& cp : prefix_ckpts) release_prefix_pages(cp);
        prefix_ckpts.clear();
    }

    static void report_cuda_error(cudaError_t e, const char* what, int line) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[nc] CUDA error at %s:%d: %s\n", what, line, cudaGetErrorString(e));
        }
    }

    void copy_dsa_cache_page(GpuCtx& g, DsaCache& c, int src_page, int dst_page, const NcConfig& cfg) {
        const size_t n = (size_t)KV_PAGE_SIZE;
        const size_t hd = (size_t)cfg.head_dim;
        const size_t ihd = (size_t)cfg.dsa_head_dim;
        const size_t sp = (size_t)src_page * n;
        const size_t dp = (size_t)dst_page * n;
        auto cp = [&](void* dst, const void* src, size_t bytes) {
            report_cuda_error(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g.stream), __FILE__, __LINE__);
        };
        if (c.kv_fp8) {
            const size_t kv_s = c.kv_wht4 ? (hd / 2u) : hd;
            if (c.k_cache_fp8) cp(c.k_cache_fp8 + dp * kv_s, c.k_cache_fp8 + sp * kv_s, n * kv_s);
            if (c.v_cache_fp8) cp(c.v_cache_fp8 + dp * kv_s, c.v_cache_fp8 + sp * kv_s, n * kv_s);
            if (c.idx_k_cache_fp8) cp(c.idx_k_cache_fp8 + dp * ihd, c.idx_k_cache_fp8 + sp * ihd, n * ihd);
            if (c.k_scale) cp(c.k_scale + dp, c.k_scale + sp, n * sizeof(float));
            if (c.v_scale) cp(c.v_scale + dp, c.v_scale + sp, n * sizeof(float));
            if (c.idx_k_scale) cp(c.idx_k_scale + dp, c.idx_k_scale + sp, n * sizeof(float));
        } else {
            if (c.k_cache) cp(c.k_cache + dp * hd, c.k_cache + sp * hd, n * hd * 2u);
            if (c.v_cache) cp(c.v_cache + dp * hd, c.v_cache + sp * hd, n * hd * 2u);
            if (c.idx_k_cache) cp(c.idx_k_cache + dp * ihd, c.idx_k_cache + sp * ihd, n * ihd * 2u);
        }
    }

    void copy_physical_page(int src_page, int dst_page, const NcConfig& cfg) {
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            auto& g = gpus[(size_t)bw.gpu_slot];
            cudaSetDevice(g.dev_id);
            copy_dsa_cache_page(g, dsa_caches[(size_t)bw.spec.dsa_idx], src_page, dst_page, cfg);
        }
        if (mtp.loaded) {
            auto& g = gpus[(size_t)mtp.gpu_slot];
            cudaSetDevice(g.dev_id);
            copy_dsa_cache_page(g, mtp.cache, src_page, dst_page, cfg);
        }
    }

    void capture_gdp_state_gpu(int slot, int gi, const NcConfig& cfg, GdpCheckpoint& ck) {
        auto& g = gpus[(size_t)gi];
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        const size_t q_sz = (size_t)cfg.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg.gdp_n_v_heads * (size_t)cfg.gdp_v_head_dim * (size_t)cfg.gdp_qk_head_dim;
        const int n_gdp = (int)gdp_states.size();
        if ((int)ck.q_conv.size() != n_gdp) return;
        bool queued = false;
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
            const int gidx = bw.spec.gdp_idx;
            const auto& gs = gdp_states[(size_t)gidx];
            ck.q_conv[(size_t)gidx].resize(q_sz);
            ck.k_conv[(size_t)gidx].resize(k_sz);
            ck.v_conv[(size_t)gidx].resize(v_sz);
            ck.ssm[(size_t)gidx].resize(s_sz);
            report_cuda_error(cudaMemcpyAsync(ck.q_conv[(size_t)gidx].data(), gs.q_conv_slot(slot, cfg.gdp_q_dim()), q_sz * 2u, cudaMemcpyDeviceToHost, g.stream), __FILE__, __LINE__);
            report_cuda_error(cudaMemcpyAsync(ck.k_conv[(size_t)gidx].data(), gs.k_conv_slot(slot, cfg.gdp_k_dim()), k_sz * 2u, cudaMemcpyDeviceToHost, g.stream), __FILE__, __LINE__);
            report_cuda_error(cudaMemcpyAsync(ck.v_conv[(size_t)gidx].data(), gs.v_conv_slot(slot, cfg.gdp_v_dim()), v_sz * 2u, cudaMemcpyDeviceToHost, g.stream), __FILE__, __LINE__);
            report_cuda_error(cudaMemcpyAsync(ck.ssm[(size_t)gidx].data(),    gs.ssm_slot(slot, s_sz),               s_sz * 4u, cudaMemcpyDeviceToHost, g.stream), __FILE__, __LINE__);
            queued = true;
        }
        if (queued) cudaStreamSynchronize(g.stream);
    }

    void capture_saved_last_h(int slot, const NcConfig& cfg, GdpCheckpoint& ck) {
        auto& gl = gpus.back();
        cudaSetDevice(gl.dev_id);
        cudaStreamSynchronize(gl.stream);
        ck.saved_last_h.resize((size_t)cfg.dim);
        report_cuda_error(cudaMemcpyAsync(ck.saved_last_h.data(), gl.saved_last_h_slot(slot, cfg.dim),
                                          (size_t)cfg.dim * 2u, cudaMemcpyDeviceToHost, gl.stream), __FILE__, __LINE__);
        cudaStreamSynchronize(gl.stream);
    }

    void store_prefix_checkpoint(GdpCheckpoint&& cp) {
        cp.slot_id = -1;
        cp.use_clock = ++prefix_ckpt_clock;
        for (auto& old : prefix_ckpts) {
            if (old.pos == cp.pos && old.kv_variant == cp.kv_variant && old.hashes == cp.hashes) {
                release_prefix_pages(old);
                old.use_clock = cp.use_clock;
                old.mtp_pos = cp.mtp_pos;
                old.q_conv = std::move(cp.q_conv);
                old.k_conv = std::move(cp.k_conv);
                old.v_conv = std::move(cp.v_conv);
                old.ssm = std::move(cp.ssm);
                old.saved_last_h = std::move(cp.saved_last_h);
                old.pages = std::move(cp.pages);
                return;
            }
        }
        if (prefix_ckpts.size() >= MAX_PREFIX_CKPTS) {
            size_t victim = 0;
            for (size_t i = 1; i < prefix_ckpts.size(); ++i) {
                if (prefix_ckpts[i].use_clock < prefix_ckpts[victim].use_clock) victim = i;
            }
            release_prefix_pages(prefix_ckpts[victim]);
            prefix_ckpts.erase(prefix_ckpts.begin() + (ptrdiff_t)victim);
        }
        prefix_ckpts.push_back(std::move(cp));
    }

    void shrink_slot_pages(int s, int new_pos) {
        if (s < 0 || s >= num_slots || new_pos < 0) return;
        auto& sl = slots[(size_t)s];
        const int keep_pages = (new_pos > 0) ? ((new_pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
        while ((int)sl.pages.size() > keep_pages) {
            release_kv_page(sl.pages.back());
            sl.pages.pop_back();
        }
        for (auto& g : gpus) {
            if ((int)g.synced_slot_pages.size() > s) {
                g.synced_slot_pages[(size_t)s] = std::min(g.synced_slot_pages[(size_t)s], (int)sl.pages.size());
            }
        }
        // A rewind (e.g. speculative draft rejection or checkpoint restore) invalidates
        // token/hash trackers and per-slot checkpoints beyond the new position; otherwise
        // a later prefix request could select a checkpoint whose DSA pages were released.
        if ((int)sl.kv_toks.size() > new_pos) sl.kv_toks.resize((size_t)new_pos);
        if ((int)sl.kv_hashes.size() > new_pos) sl.kv_hashes.resize((size_t)new_pos);
        if ((int)sl.dsa_resident_hashes.size() > new_pos) sl.dsa_resident_hashes.resize((size_t)new_pos);
        for (auto it = kv_ckpts.begin(); it != kv_ckpts.end();) {
            if (it->slot_id == s && it->pos > new_pos) it = kv_ckpts.erase(it);
            else ++it;
        }
    }

    void reset_slot_internal(int s, const NcConfig& cfg) {
        if (s < 0 || s >= num_slots) return;
        auto& sl = slots[(size_t)s];
        for (int32_t p : sl.pages) release_kv_page(p);
        sl.pages.clear();
        for (auto& g : gpus) {
            if ((int)g.synced_slot_pages.size() > s) g.synced_slot_pages[(size_t)s] = 0;
        }
        swapped_slots.erase(s);
        for (auto it = kv_ckpts.begin(); it != kv_ckpts.end();) {
            if (it->slot_id == s) it = kv_ckpts.erase(it);
            else ++it;
        }
        sl.pos = 0;
        sl.mtp_pos = 0;
        sl.kv_variant = 0;
        dflash2.reset_slot(s);
        sl.resident = true;
        sl.active = false;
        sl.kv_toks.clear();
        sl.kv_hashes.clear();
        sl.dsa_resident_hashes.clear();
        sl.kv_toks.reserve(256);

        if (!blocks.empty() && !gdp_states.empty()) {
            const size_t s_elems = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
            for (const auto& bw : blocks) {
                if (bw.spec.mixer != MixerKind::GDP) continue;
                auto& g = gpus[(size_t)bw.gpu_slot];
                auto& gs = gdp_states[(size_t)bw.spec.gdp_idx];
                cudaSetDevice(g.dev_id);
                cudaMemsetAsync(gs.q_conv_slot(s, cfg.gdp_q_dim()), 0, (size_t)cfg.gdp_q_dim() * 3u * 2u, g.stream);
                cudaMemsetAsync(gs.k_conv_slot(s, cfg.gdp_k_dim()), 0, (size_t)cfg.gdp_k_dim() * 3u * 2u, g.stream);
                cudaMemsetAsync(gs.v_conv_slot(s, cfg.gdp_v_dim()), 0, (size_t)cfg.gdp_v_dim() * 3u * 2u, g.stream);
                cudaMemsetAsync(gs.ssm_slot(s, s_elems), 0, s_elems * sizeof(float), g.stream);
            }
            for (auto& g : gpus) {
                cudaSetDevice(g.dev_id);
                cudaStreamSynchronize(g.stream);
            }
        }
    }

    bool evict_slot_to_host(int s, const NcConfig& cfg, std::string& err) {
        if (s < 0 || s >= num_slots) return true;
        auto& sl = slots[(size_t)s];
        if (!sl.resident || sl.pos <= 0) return true;

        SwappedSlot sw;
        // MTP cache can never legitimately extend past the slot's allocated KV pages; clamp
        // any desynced mtp_pos before sizing host dumps so the page loop stays in bounds.
        const int max_mtp_pos = (int)sl.pages.size() * KV_PAGE_SIZE;
        sw.pos = sl.pos;
        sw.mtp_pos = std::max(0, std::min(sl.mtp_pos, std::min(sl.pos, max_mtp_pos)));
        sw.kv_variant = sl.kv_variant;
        sw.kv_toks = sl.kv_toks;
        sw.kv_hashes = sl.kv_hashes;

        const size_t q_sz = (size_t)cfg.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        const int n_gdp = (int)gdp_states.size();
        sw.q_conv.resize((size_t)n_gdp);
        sw.k_conv.resize((size_t)n_gdp);
        sw.v_conv.resize((size_t)n_gdp);
        sw.ssm.resize((size_t)n_gdp);
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int gi = bw.spec.gdp_idx;
            const auto& g = gpus[(size_t)bw.gpu_slot];
            const auto& gs = gdp_states[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            sw.q_conv[(size_t)gi].resize(q_sz);
            sw.k_conv[(size_t)gi].resize(k_sz);
            sw.v_conv[(size_t)gi].resize(v_sz);
            sw.ssm[(size_t)gi].resize(s_sz);
            NC_CUDA_CHECK(cudaMemcpyAsync(sw.q_conv[(size_t)gi].data(), gs.q_conv_slot(s, cfg.gdp_q_dim()), q_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(sw.k_conv[(size_t)gi].data(), gs.k_conv_slot(s, cfg.gdp_k_dim()), k_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(sw.v_conv[(size_t)gi].data(), gs.v_conv_slot(s, cfg.gdp_v_dim()), v_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(sw.ssm[(size_t)gi].data(),    gs.ssm_slot(s, s_sz),            s_sz * 4u, cudaMemcpyDeviceToHost, g.stream));
        }

        auto& gl = gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        sw.saved_last_h.resize((size_t)cfg.dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(sw.saved_last_h.data(), gl.saved_last_h_slot(s, cfg.dim),
                                      (size_t)cfg.dim * 2u, cudaMemcpyDeviceToHost, gl.stream));

        auto targets = collect_dsa_targets(sl.pos, sw.mtp_pos);
        sw.dsa_dumps.resize(targets.size());
        const size_t hd = (size_t)cfg.head_dim;
        const size_t ihd = (size_t)cfg.dsa_head_dim;
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            auto& tgt = targets[ti];
            auto& g = gpus[(size_t)tgt.gpu_idx];
            auto& d = sw.dsa_dumps[ti];
            const int n_t = tgt.pos_lim;
            d.kv_fp8 = tgt.cache->kv_fp8;
            d.kv_wht4 = tgt.cache->kv_wht4;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (d.kv_fp8) {
                const size_t kv_s = d.kv_wht4 ? (hd / 2u) : hd;
                d.k_raw.resize((size_t)n_t * kv_s);
                d.v_raw.resize((size_t)n_t * kv_s);
                d.ik_raw.resize((size_t)n_t * ihd);
                d.k_scale.resize((size_t)n_t);
                d.v_scale.resize((size_t)n_t);
                d.ik_scale.resize((size_t)n_t);
            } else {
                d.k_raw.resize((size_t)n_t * hd * 2u);
                d.v_raw.resize((size_t)n_t * hd * 2u);
                d.ik_raw.resize((size_t)n_t * ihd * 2u);
            }
            const int n_pg = (n_t + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            if (n_pg > (int)sl.pages.size()) {
                err = "evict_slot_to_host: MTP page span exceeds slot pages";
                return false;
            }
            for (int lp = 0; lp < n_pg; ++lp) {
                const int cnt = std::min(KV_PAGE_SIZE, n_t - lp * KV_PAGE_SIZE);
                const size_t lt0 = (size_t)lp * KV_PAGE_SIZE;
                const size_t pt0 = (size_t)sl.pages[(size_t)lp] * KV_PAGE_SIZE;
                if (d.kv_fp8) {
                    const size_t kv_s = d.kv_wht4 ? (hd / 2u) : hd;
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.k_raw.data() + lt0 * kv_s, tgt.cache->k_cache_fp8 + pt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.v_raw.data() + lt0 * kv_s, tgt.cache->v_cache_fp8 + pt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_raw.data() + lt0 * ihd, tgt.cache->idx_k_cache_fp8 + pt0 * ihd, (size_t)cnt * ihd, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.k_scale.data() + lt0, tgt.cache->k_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.v_scale.data() + lt0, tgt.cache->v_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_scale.data() + lt0, tgt.cache->idx_k_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
                } else {
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.k_raw.data() + lt0 * hd * 2u, tgt.cache->k_cache + pt0 * hd, (size_t)cnt * hd * 2u, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.v_raw.data() + lt0 * hd * 2u, tgt.cache->v_cache + pt0 * hd, (size_t)cnt * hd * 2u, cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_raw.data() + lt0 * ihd * 2u, tgt.cache->idx_k_cache + pt0 * ihd, (size_t)cnt * ihd * 2u, cudaMemcpyDeviceToHost, g.stream));
                }
            }
        }
        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }

        for (int32_t p : sl.pages) release_kv_page(p);
        sl.pages.clear();
        for (auto& g : gpus) {
            if ((int)g.synced_slot_pages.size() > s) g.synced_slot_pages[(size_t)s] = 0;
        }
        sl.resident = false;
        sl.dsa_resident_hashes.clear();
        for (auto it = kv_ckpts.begin(); it != kv_ckpts.end();) {
            if (it->slot_id == s) it = kv_ckpts.erase(it);
            else ++it;
        }
        swapped_slots[s] = std::move(sw);
        return true;
    }

    bool reclaim_kv_pages(int needed, int keep_slot, const std::vector<bool>* protected_mask,
                          const NcConfig& cfg, std::string& err) {
        auto is_protected = [&](int s) -> bool {
            return (s >= 0 && s < num_slots && slots[(size_t)s].active) ||
                   (protected_mask && s >= 0 && s < (int)protected_mask->size() && (*protected_mask)[(size_t)s]);
        };
        while ((int)free_kv_pages.size() < needed) {
            int victim = -1;
            for (int i = 0; i < num_slots; ++i) {
                if (i == keep_slot || is_protected(i)) continue;
                const auto& sl = slots[(size_t)i];
                if (!sl.resident || sl.pages.empty()) continue;
                if (victim < 0 || sl.last_use < slots[(size_t)victim].last_use) victim = i;
            }
            if (victim >= 0) {
                reset_slot_internal(victim, cfg);
                continue;
            }
            int swap_victim = -1;
            for (int i = 0; i < num_slots; ++i) {
                if (i == keep_slot) continue;
                if (protected_mask && i < (int)protected_mask->size() && (*protected_mask)[(size_t)i]) continue;
                const auto& sl = slots[(size_t)i];
                if (!sl.resident || sl.pages.empty() || sl.pos <= 0) continue;
                if (swap_victim < 0 || sl.last_use < slots[(size_t)swap_victim].last_use) swap_victim = i;
            }
            if (swap_victim >= 0) {
                if (!evict_slot_to_host(swap_victim, cfg, err)) return false;
                if (slots[(size_t)swap_victim].resident &&
                    !slots[(size_t)swap_victim].pages.empty()) {
                    err = "reclaim_kv_pages: swap victim was not evicted";
                    return false;
                }
                continue;
            }
            // Last resort: drop the least-recently-used detached prefix checkpoint so its
            // refcounted pages return to the shared pool.
            if (!prefix_ckpts.empty()) {
                size_t victim = 0;
                for (size_t i = 1; i < prefix_ckpts.size(); ++i) {
                    if (prefix_ckpts[i].use_clock < prefix_ckpts[victim].use_clock) victim = i;
                }
                release_prefix_pages(prefix_ckpts[victim]);
                prefix_ckpts.erase(prefix_ckpts.begin() + (ptrdiff_t)victim);
                continue;
            }
            err = "Shared KV page pool exhausted (" + std::to_string(kv_pool_pages) + " pages / " +
                  std::to_string(kv_pool_tokens) + " tokens)";
            return false;
        }
        return true;
    }

    bool restore_slot_from_host(int s, const std::vector<bool>* busy_flags,
                                const NcConfig& cfg, std::string& err) {
        if (s < 0 || s >= num_slots) return true;
        auto& sl = slots[(size_t)s];
        if (sl.resident) return true;
        auto it = swapped_slots.find(s);
        if (it == swapped_slots.end()) {
            // No host dump exists: drop any stale pages and start this slot cleanly at pos 0.
            for (int32_t p : sl.pages) release_kv_page(p);
            sl.pages.clear();
            for (auto& g : gpus) {
                if ((int)g.synced_slot_pages.size() > s) g.synced_slot_pages[(size_t)s] = 0;
            }
            sl.resident = true;
            sl.pos = 0;
            sl.mtp_pos = 0;
            sl.kv_variant = 0;
            sl.kv_toks.clear();
            sl.kv_hashes.clear();
            sl.dsa_resident_hashes.clear();
            return true;
        }
        const auto& sw = it->second;
        const int need_pages = (sw.pos > 0) ? ((sw.pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
        if (need_pages > kv_pool_pages) {
            err = "Swapped slot exceeds shared KV pool size";
            return false;
        }
        auto targets = collect_dsa_targets(sw.pos, sw.mtp_pos);
        const size_t hd = (size_t)cfg.head_dim;
        const size_t ihd = (size_t)cfg.dsa_head_dim;
        if (targets.size() != sw.dsa_dumps.size()) {
            err = "restore_slot_from_host: swap dump target count mismatch";
            return false;
        }
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            const int n_t = targets[ti].pos_lim;
            const int n_pg = (n_t + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            const auto& d = sw.dsa_dumps[ti];
            const size_t per_tok = d.kv_wht4 ? (hd / 2u) : (d.kv_fp8 ? hd : hd * 2u);
            const size_t per_tok_ik = d.kv_fp8 ? ihd : ihd * 2u;
            if (n_pg > need_pages || d.k_raw.size() < (size_t)n_t * per_tok ||
                d.v_raw.size() < (size_t)n_t * per_tok || d.ik_raw.size() < (size_t)n_t * per_tok_ik ||
                (d.kv_fp8 && (d.k_scale.size() < (size_t)n_t || d.v_scale.size() < (size_t)n_t ||
                              d.ik_scale.size() < (size_t)n_t))) {
                // Validate before touching free_kv_pages so a bad dump cannot leak pages.
                err = "restore_slot_from_host: swap dump bounds mismatch";
                return false;
            }
        }
        if ((int)free_kv_pages.size() < need_pages) {
            if (!reclaim_kv_pages(need_pages, s, busy_flags, cfg, err)) return false;
        }
        sl.pages.resize((size_t)need_pages);
        for (int i = 0; i < need_pages; ++i) {
            sl.pages[(size_t)i] = alloc_kv_page_from_free();
        }

        const size_t q_sz = (size_t)cfg.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        for (const auto& bw : blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int gi = bw.spec.gdp_idx;
            auto& g = gpus[(size_t)bw.gpu_slot];
            auto& gs = gdp_states[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv_slot(s, cfg.gdp_q_dim()), sw.q_conv[(size_t)gi].data(), q_sz * 2u, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv_slot(s, cfg.gdp_k_dim()), sw.k_conv[(size_t)gi].data(), k_sz * 2u, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv_slot(s, cfg.gdp_v_dim()), sw.v_conv[(size_t)gi].data(), v_sz * 2u, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm_slot(s, s_sz),            sw.ssm[(size_t)gi].data(),    s_sz * 4u, cudaMemcpyHostToDevice, g.stream));
        }
        auto& gl = gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (!sw.saved_last_h.empty()) {
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.saved_last_h_slot(s, cfg.dim), sw.saved_last_h.data(),
                                          (size_t)cfg.dim * 2u, cudaMemcpyHostToDevice, gl.stream));
        }

        for (size_t ti = 0; ti < targets.size(); ++ti) {
            auto& tgt = targets[ti];
            auto& g = gpus[(size_t)tgt.gpu_idx];
            const auto& d = sw.dsa_dumps[ti];
            const int n_t = tgt.pos_lim;
            const int n_pg = (n_t + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for (int lp = 0; lp < n_pg; ++lp) {
                const int cnt = std::min(KV_PAGE_SIZE, n_t - lp * KV_PAGE_SIZE);
                const size_t lt0 = (size_t)lp * KV_PAGE_SIZE;
                const size_t pt0 = (size_t)sl.pages[(size_t)lp] * KV_PAGE_SIZE;
                if (d.kv_fp8) {
                    const size_t kv_s = d.kv_wht4 ? (hd / 2u) : hd;
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->k_cache_fp8 + pt0 * kv_s, d.k_raw.data() + lt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->v_cache_fp8 + pt0 * kv_s, d.v_raw.data() + lt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->idx_k_cache_fp8 + pt0 * ihd, d.ik_raw.data() + lt0 * ihd, (size_t)cnt * ihd, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->k_scale + pt0, d.k_scale.data() + lt0, (size_t)cnt * 4u, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->v_scale + pt0, d.v_scale.data() + lt0, (size_t)cnt * 4u, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->idx_k_scale + pt0, d.ik_scale.data() + lt0, (size_t)cnt * 4u, cudaMemcpyHostToDevice, g.stream));
                } else {
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->k_cache + pt0 * hd, d.k_raw.data() + lt0 * hd * 2u, (size_t)cnt * hd * 2u, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->v_cache + pt0 * hd, d.v_raw.data() + lt0 * hd * 2u, (size_t)cnt * hd * 2u, cudaMemcpyHostToDevice, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(tgt.cache->idx_k_cache + pt0 * ihd, d.ik_raw.data() + lt0 * ihd * 2u, (size_t)cnt * ihd * 2u, cudaMemcpyHostToDevice, g.stream));
                }
            }
        }

        sl.pos = sw.pos;
        sl.mtp_pos = sw.mtp_pos;
        sl.kv_variant = sw.kv_variant;
        sl.kv_toks = sw.kv_toks;
        sl.kv_hashes = sw.kv_hashes;
        sl.dsa_resident_hashes = sw.kv_hashes;
        sl.resident = true;
        sl.last_use = ++slot_lru_clock;
        for (auto& g : gpus) {
            if ((int)g.synced_slot_pages.size() > s) g.synced_slot_pages[(size_t)s] = 0;
        }
        sync_slot_page_tables(s);
        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        swapped_slots.erase(it);
        return true;
    }

    // Logical page indices in this slot that are currently shared and sit under the write
    // frontier. Such pages must be copied private before a forward/MTP write touches them.
    int collect_frontier_cow_pages(int s, int out_idx[2]) const {
        int n = 0;
        if (s < 0 || s >= num_slots) return 0;
        const auto& sl = slots[(size_t)s];
        if (!sl.resident || sl.pages.empty()) return 0;
        auto consider = [&](int tok_pos) {
            if (tok_pos < 0) return;
            const int pg = tok_pos / KV_PAGE_SIZE;
            if (pg < 0 || pg >= (int)sl.pages.size()) return;
            const int32_t p = sl.pages[(size_t)pg];
            if (p < 0 || p >= (int)kv_page_ref.size() || kv_page_ref[(size_t)p] <= 1) return;
            for (int i = 0; i < n; ++i) if (out_idx[i] == pg) return;
            if (n < 2) out_idx[n++] = pg;
        };
        if (sl.pos > 0 && (sl.pos % KV_PAGE_SIZE) != 0) consider(sl.pos);
        if (mtp.loaded && sl.pos > 0) consider(sl.pos - 1);
        return n;
    }

    bool ensure_slot_pages(int s, int needed_end_pos, const std::vector<bool>* busy_flags,
                           const NcConfig& cfg, std::string& err) {
        if (!restore_slot_from_host(s, busy_flags, cfg, err)) return false;
        auto& sl = slots[(size_t)s];
        const int need_pages = (needed_end_pos > 0) ? ((needed_end_pos + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE) : 0;
        if (need_pages > max_pages_per_slot) {
            err = "Context overflow: need " + std::to_string(need_pages) + " pages > max_pages " + std::to_string(max_pages_per_slot);
            return false;
        }
        int cow_idx[2] = {-1, -1};
        const int n_cow = collect_frontier_cow_pages(s, cow_idx);
        const int add = std::max(0, need_pages - (int)sl.pages.size());
        const int need_new = add + n_cow;
        if (need_new > 0 && (int)free_kv_pages.size() < need_new) {
            if (!reclaim_kv_pages(need_new, s, busy_flags, cfg, err)) return false;
        }
        if (n_cow > 0) {
            for (int i = 0; i < n_cow; ++i) {
                const int pg = cow_idx[i];
                const int32_t old_p = sl.pages[(size_t)pg];
                const int32_t new_p = alloc_kv_page_from_free();
                copy_physical_page(old_p, new_p, cfg);
                sl.pages[(size_t)pg] = new_p;
                release_kv_page(old_p);
            }
            for (auto& g : gpus) {
                if ((int)g.synced_slot_pages.size() > s) g.synced_slot_pages[(size_t)s] = 0;
            }
        }
        for (int i = 0; i < add; ++i) {
            sl.pages.push_back(alloc_kv_page_from_free());
        }
        sync_slot_page_tables(s);
        sl.last_use = ++slot_lru_clock;
        return true;
    }

    void upload_batch_meta(GpuCtx& g, int B, const int32_t* slots_arr, const int32_t* pos_arr, const int32_t* phys_arr) {
        if (!g.d_batch_meta || !g.h_batch_meta || B <= 0) return;
        const int ns = g.batch_meta_stride;
        // The pinned host staging buffer must not be overwritten while the previous
        // step's async H2D copy is still reading it. Wait for that copy's completion
        // event first (the tiny meta copy is almost always long finished by now).
        if (g.batch_meta_pending && g.ev_batch_meta) {
            cudaError_t we = cudaEventSynchronize(g.ev_batch_meta);
            if (we != cudaSuccess) {
                report_cuda_error(we, "upload_batch_meta(event)", __LINE__);
                return;
            }
            g.batch_meta_pending = false;
        }
        for (int i = 0; i < B; ++i) {
            g.h_batch_meta[0 * ns + i] = slots_arr[i];
            g.h_batch_meta[1 * ns + i] = pos_arr[i];
            g.h_batch_meta[2 * ns + i] = phys_arr[i];
        }
        cudaError_t ce = cudaMemcpyAsync(g.d_batch_meta, g.h_batch_meta, (size_t)(3 * ns) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, g.stream);
        if (ce != cudaSuccess) {
            report_cuda_error(ce, "upload_batch_meta(copy)", __LINE__);
            return;
        }
        if (g.ev_batch_meta) {
            cudaError_t ee = cudaEventRecord(g.ev_batch_meta, g.stream);
            if (ee != cudaSuccess) {
                report_cuda_error(ee, "upload_batch_meta(record)", __LINE__);
                cudaStreamSynchronize(g.stream);
                return;
            }
            g.batch_meta_pending = true;
        } else {
            cudaStreamSynchronize(g.stream);
        }
    }

    // Refusal-direction ablation: upload row flags once per step/chunk per GPU, then project
    // the unit direction out of sublayer output buffers in place before wide residual writes.
    // Always uploads when ablate_loaded=true so captured T=1 graphs see 0 flags when disabled.
    void upload_ablate_flags(GpuCtx& g, int T) {
        if (!ablate_loaded || !h_ablate_flags || !g.d_ablate_flags) return;
        if (T <= 0 || T > ablate_flags_cap) return;
        cudaSetDevice(g.dev_id);
        cudaMemcpyAsync(g.d_ablate_flags, h_ablate_flags, (size_t)T,
                        cudaMemcpyHostToDevice, g.stream);
    }

    // Graph-capture-safe variant (no cudaSetDevice); kernel early-exits when flags[r] == 0.
    void ablate_pre_write_nodev(GpuCtx& g, __nv_bfloat16* buf, int layer, int T, int H) {
        if (!ablate_loaded || buf == nullptr || !g.d_ablate_flags) return;
        if (layer < 0 || layer >= (int)ablate_scale.size()) return;
        const float sc = ablate_scale[(size_t)layer];
        if (sc == 0.0f || T <= 0 || T > ablate_flags_cap) return;
        float* dir = g.d_ablate_dir + (size_t)layer * (size_t)H;
        nc_ablate_rows_bf16(buf, dir, g.d_ablate_flags, sc, T, H, g.stream);
    }

    void ablate_pre_write(GpuCtx& g, __nv_bfloat16* buf, int layer, int T, int H) {
        if (!ablate_loaded || !ablate_any_step || buf == nullptr || !g.d_ablate_flags) return;
        if (layer < 0 || layer >= (int)ablate_scale.size()) return;
        const float sc = ablate_scale[(size_t)layer];
        if (sc == 0.0f || T <= 0 || T > ablate_flags_cap) return;
        cudaSetDevice(g.dev_id);
        float* dir = g.d_ablate_dir + (size_t)layer * (size_t)H;
        nc_ablate_rows_bf16(buf, dir, g.d_ablate_flags, sc, T, H, g.stream);
    }

    // Single-pass fused (update + optional extra_update) -> optional refusal-direction ablation -> wide write.
    // Graph-capture-safe (no cudaSetDevice); falls back cleanly for H > 6144 or R != 3.
    void wide_write_opt_ablate(GpuCtx& g, int layer, __nv_bfloat16* update,
                               const __nv_bfloat16* extra_update,
                               const float* d_write_param, const float* d_ret_param,
                               float max_forget, int T, int H, int R, bool prebaked,
                               bool graph_capture_mode) {
        const bool want_abl = ablate_loaded && (graph_capture_mode || ablate_any_step) &&
                              g.d_ablate_flags != nullptr && g.d_ablate_dir != nullptr &&
                              layer >= 0 && layer < (int)ablate_scale.size() &&
                              ablate_scale[(size_t)layer] != 0.0f &&
                              T > 0 && T <= ablate_flags_cap;
        if (want_abl) {
            const float sc = ablate_scale[(size_t)layer];
            const float* dir = g.d_ablate_dir + (size_t)layer * (size_t)H;
            if (R == 3 && (H & 3) == 0 && H <= 6144) {
                nc_wide_write_ablated(g.d_streams, update, extra_update,
                                      d_write_param, d_ret_param, max_forget,
                                      dir, g.d_ablate_flags, sc, T, H, R, g.stream, prebaked);
                return;
            }
            if (extra_update != nullptr) {
                nc_add_bf16(update, extra_update, g.d_ffn_out, (int64_t)T * H, g.stream);
                nc_ablate_rows_bf16(g.d_ffn_out, dir, g.d_ablate_flags, sc, T, H, g.stream);
                nc_wide_write(g.d_streams, g.d_ffn_out, nullptr, d_write_param, d_ret_param,
                              max_forget, T, H, R, g.stream, prebaked);
                return;
            }
            nc_ablate_rows_bf16(update, dir, g.d_ablate_flags, sc, T, H, g.stream);
        }
        nc_wide_write(g.d_streams, update, extra_update, d_write_param, d_ret_param,
                      max_forget, T, H, R, g.stream, prebaked);
    }

    // Single-pass fused optional ablation + wide write + next-sublayer read+RMSNorm (R=3, H<=6144).
    void wide_write_read_rmsnorm_opt_ablate(GpuCtx& g, int layer, __nv_bfloat16* update,
                                            const float* d_write_param, const float* d_ret_param,
                                            float max_forget, const float* d_read_param,
                                            const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                            int T, int H, int R, float eps, bool prebaked,
                                            bool graph_capture_mode) {
        const bool want_abl = ablate_loaded && (graph_capture_mode || ablate_any_step) &&
                              g.d_ablate_flags != nullptr && g.d_ablate_dir != nullptr &&
                              layer >= 0 && layer < (int)ablate_scale.size() &&
                              ablate_scale[(size_t)layer] != 0.0f &&
                              T > 0 && T <= ablate_flags_cap;
        if (want_abl) {
            const float sc = ablate_scale[(size_t)layer];
            const float* dir = g.d_ablate_dir + (size_t)layer * (size_t)H;
            nc_wide_write_read_rmsnorm_ablated(g.d_streams, update, nullptr,
                                               d_write_param, d_ret_param, max_forget,
                                               d_read_param, norm_w, out,
                                               dir, g.d_ablate_flags, sc,
                                               T, H, R, eps, g.stream, prebaked);
            return;
        }
        nc_wide_write_read_rmsnorm(g.d_streams, update, nullptr,
                                   d_write_param, d_ret_param, max_forget,
                                   d_read_param, norm_w, out,
                                   T, H, R, eps, g.stream, prebaked);
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true, bool allow_fp8 = true, bool force_fp8 = false) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if ((K & 15) != 0) g.any_odd_k = true;
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            const size_t elems = (size_t)N * (size_t)K;
            if ((dense_fp8_active || force_fp8) && allow_fp8 && (K & 31) == 0 && elems >= 65536u) {
                std::vector<uint16_t> raw(elems);
                if (!st.read_bf16(weight_name, raw.data(), elems, err)) return false;
                std::vector<uint8_t> wfp8, se8m0;
                encode_bf16_to_fp8_b32(raw.data(), N, K, wfp8, se8m0);
                out.qtype = NcQuantType::FP8_B32;
                out.is_fp8 = true;
                fp8_linear_count++;
                if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, elems);
                out.fp8  = g.dev_alloc<uint8_t>(wfp8.size(), err);
                out.e8m0 = g.dev_alloc<uint8_t>(se8m0.size(), err);
                if (!out.fp8 || !out.e8m0) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wfp8.data(),  wfp8.size(),  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(out.e8m0, se8m0.data(), se8m0.size(), cudaMemcpyHostToDevice));
                return true;
            }
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            return upload_bf16(g, weight_name, elems, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if ((K & 15) != 0) g.any_odd_k = true;

        if (is_bf16) {
            const size_t elems = (size_t)total_N * (size_t)K;
            std::vector<uint16_t> buf(elems);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t it_elems = (size_t)it.second * (size_t)K;
                if (!st.read_bf16(it.first, buf.data() + row_off * (size_t)K, it_elems, err)) return false;
                row_off += (size_t)it.second;
            }
            if (dense_fp8_active && (K & 31) == 0 && elems >= 65536u) {
                std::vector<uint8_t> wfp8, se8m0;
                encode_bf16_to_fp8_b32(buf.data(), total_N, K, wfp8, se8m0);
                out.qtype = NcQuantType::FP8_B32;
                out.is_fp8 = true;
                fp8_linear_count += (int)items.size();
                g.max_fp8_elems = std::max(g.max_fp8_elems, elems);
                out.fp8  = g.dev_alloc<uint8_t>(wfp8.size(), err);
                out.e8m0 = g.dev_alloc<uint8_t>(se8m0.size(), err);
                if (!out.fp8 || !out.e8m0) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wfp8.data(),  wfp8.size(),  cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(out.e8m0, se8m0.data(), se8m0.size(), cudaMemcpyHostToDevice));
                stacked = true;
                return true;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    // Read a Safetensors BF16 or FP8-E4M3 block-32 tensor directly as float32 [N, K] on host.
    bool st_read_linear_as_f32(const std::string& weight_name, int N, int K, float* dst, std::string& err) {
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }
        const size_t elems = (size_t)N * (size_t)K;
        if (loc->dtype == "BF16") {
            std::vector<uint16_t> raw(elems);
            if (!st.read_bf16(weight_name, raw.data(), elems, err)) return false;
            for (size_t i = 0; i < elems; ++i) dst[i] = nc_nvfp4_bf16_to_f32(raw[i]);
            return true;
        }
        if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            std::vector<uint8_t> wbuf(elems);
            if (!st.read_into(*loc, wbuf.data(), elems, err)) return false;
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }
            const size_t sbytes = (size_t)N * (size_t)(K / 32);
            std::vector<float> scales(sbytes, 1.0f);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                std::vector<uint8_t> e8(sbytes);
                if (!st.read_into(*sloc, e8.data(), sbytes, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t u = (e8[i] == 0) ? 0u : ((uint32_t)e8[i] << 23);
                    std::memcpy(&scales[i], &u, 4);
                }
            } else if (sloc->dtype == "F32") {
                if (!st.read_into(*sloc, scales.data(), sbytes * 4, err)) return false;
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            for (size_t i = 0; i < elems; ++i) {
                dst[i] = nc_nvfp4_fp8_e4m3_to_f32(wbuf[i]) * scales[i >> 5];
            }
            return true;
        }
        err = weight_name + ": unsupported dtype for NVFP4 conversion: " + loc->dtype;
        return false;
    }

    bool upload_nvfp4_from_f32(GpuCtx& g, const float* wf32, int N, int K, NcLinearWeight& out, std::string& err) {
        const float* d_signs = g.had_signs_for(K);
        if (!d_signs || (K % 128) != 0) {
            err = "RHT-128 NVFP4 requires K divisible by 128 and GPU signs";
            return false;
        }
        std::vector<uint8_t> packed, scales;
        float ts = 1.0f;
        if (!nc_quantize_f32_to_nvfp4_rht128(wf32, N, K, packed, scales, ts)) {
            err = "nc_quantize_f32_to_nvfp4_rht128 failed";
            return false;
        }
        out = NcLinearWeight{};
        out.qtype = NcQuantType::NVFP4_B16;
        out.N = N;
        out.K = K;
        out.is_fp8 = false;
        out.nvfp4_tensor_scale = ts;
        out.hadamard_block = 128;
        out.d_hadamard_signs = d_signs;
        out.had_scratch = g.d_had_scratch;
        out.had_scratch_pp = &g.d_had_scratch;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        g.max_fp8_elems    = std::max(g.max_fp8_elems, (size_t)N * (size_t)K);
        out.raw  = g.dev_alloc<uint8_t>(packed.size(), err);
        out.e8m0 = g.dev_alloc<uint8_t>(scales.size(), err);
        if (!out.raw || !out.e8m0) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw,  packed.data(), packed.size(), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(out.e8m0, scales.data(), scales.size(), cudaMemcpyHostToDevice));
        nvfp4_linear_count++;
        return true;
    }

    bool try_upload_st_nvfp4_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                     int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty() || (K % 128) != 0 || !g.had_signs_for(K)) return true;
        int total_N = 0;
        for (const auto& it : items) total_N += it.second;
        std::vector<float> wf((size_t)total_N * (size_t)K);
        size_t row_off = 0;
        for (const auto& it : items) {
            if (!st_read_linear_as_f32(it.first, it.second, K, wf.data() + row_off * (size_t)K, err)) return false;
            row_off += (size_t)it.second;
        }
        if (!upload_nvfp4_from_f32(g, wf.data(), total_N, K, out, err)) return false;
        stacked = true;
        return true;
    }

    bool try_upload_gguf_nvfp4_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                       int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty() || (K % 128) != 0 || !g.had_signs_for(K)) return true;
        int total_N = 0;
        for (const auto& it : items) total_N += it.second;
        std::vector<float> wf((size_t)total_N * (size_t)K);
        size_t row_off = 0;
        for (const auto& it : items) {
            std::vector<float> sub;
            if (!gguf.read_tensor_f32(it.first, sub, err)) return false;
            if (sub.size() != (size_t)it.second * (size_t)K) {
                err = "GGUF NVFP4 shape mismatch on " + it.first;
                return false;
            }
            std::memcpy(wf.data() + row_off * (size_t)K, sub.data(), sub.size() * sizeof(float));
            row_off += (size_t)it.second;
        }
        if (!upload_nvfp4_from_f32(g, wf.data(), total_N, K, out, err)) return false;
        stacked = true;
        return true;
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err,
                             int routed_inter_override = 0) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I_sh = cfg.expert_hidden_dim;
        const int I = (routed_inter_override > 0) ? routed_inter_override : cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.inter_dim = I;
        m.eb.w1_packed = (size_t)I * (size_t)(L / 2);
        m.eb.w1_scale  = (size_t)I * (size_t)(L / 32);
        m.eb.w2_packed = (size_t)L * (size_t)(I / 2);
        m.eb.w2_scale  = (size_t)L * (size_t)(I / 32);
        m.eb.raw_w1    = m.eb.w1_packed;
        m.eb.raw_w2    = m.eb.w2_packed;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err, true, false)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        // Shared expert always uses unpruned cfg.expert_hidden_dim even on ml5_mxfp4_pruned_v1 layers.
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I_sh, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I_sh, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = m.eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.eprof_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on Flash-422B Q148 and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 int keep_slots_for_borrow = INT_MAX,
                                 uint8_t* pre_pool = nullptr, size_t pre_stride = 0) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = (m.inter_dim > 0) ? m.inter_dim : cfg.expert_hidden_dim;
        const ExpertBytes& leb = (m.eb.total() > 0) ? m.eb : eb;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        sort_hot_expert_order(m.eprof_layer_idx, mxfp4_ids, E);

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.active_vram_slots = m.vram_slots;
        m.lent_experts.clear();
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled
        const bool skip_host_for_vram = (m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0);
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<int>  vram_slot_of((size_t)E, -1);
        std::vector<bool> in_peer((size_t)E, false);
        for (int s = 0; s < m.vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)s];
            in_vram[(size_t)e] = true;
            vram_slot_of[(size_t)e] = s;
            m.expert_to_slot[(size_t)e] = s;
            m.slot_to_expert[(size_t)s] = e;
            m.slot_last_use[(size_t)s] = 1;
            if (e < (int)m.expert_hits.size()) m.expert_hits[(size_t)e] = 2u;
        }
        for (int s = 0; s < m.peer_vram_slots; ++s) {
            int e = mxfp4_ids[(size_t)(m.vram_slots + s)];
            in_peer[(size_t)e] = true;
            m.peer_expert_to_slot[(size_t)e] = s;
            m.peer_slot_to_expert[(size_t)s] = e;
        }
        m.lru_clock = 1;

        if (m.vram_slots > 0) {
            if (pre_pool != nullptr) {
                m.d_expert_pool = pre_pool;
                m.gpu_slot_stride = pre_stride;
            } else {
                cudaSetDevice(g.dev_id);
                m.gpu_slot_stride = leb.total();
                m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * leb.total(), err);
                if (!m.d_expert_pool) return false;
            }
        }

        auto need_host = [&](int e) -> bool {
            if (in_peer[(size_t)e]) return false;
            if (!in_vram[(size_t)e]) return true;
            if (vram_slot_of[(size_t)e] >= keep_slots_for_borrow) return true;
            return !skip_host_for_vram;
        };
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * leb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (!need_host(e)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + leb.w1_packed;
                sl.w2_off = sl.s1_off + leb.w1_scale;
                sl.s2_off = sl.w2_off + leb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        const int target_numa = pick_host_numa_node(g.numa_node, cur_off);
        if (cur_off > 0 && !m.host_arena.alloc(cur_off, target_numa)) {
            err = "Failed to allocate host_arena (" + std::to_string(cur_off / (1024 * 1024)) + " MiB)";
            return false;
        }
        m.host_numa_node = m.host_arena.numa_bound_node;
        record_host_numa_alloc(m.host_arena.numa_bound_node, m.host_arena.numa_interleaved, cur_off);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (!need_host(e)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, leb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, leb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, leb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, leb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        m.host_arena.pin_cuda();

        // Upload VRAM-resident MXFP4 experts (from host_arena where present, else direct batched staging)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            std::vector<int> disk_slots;
            for (int s = 0; s < m.vram_slots; ++s) {
                int e = mxfp4_ids[(size_t)s];
                if (need_host(e)) {
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, leb), m.host_w1_p(e), leb.total(), cudaMemcpyHostToDevice));
                } else {
                    disk_slots.push_back(s);
                }
            }
            if (!disk_slots.empty()) {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * leb.total());
                for (size_t i0 = 0; i0 < disk_slots.size(); i0 += BATCH) {
                    int cnt = (int)std::min<size_t>(BATCH, disk_slots.size() - i0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int s = disk_slots[i0 + (size_t)j];
                            int e = mxfp4_ids[(size_t)s];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * leb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                             leb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + leb.w1_packed,                             leb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + leb.w1_packed + leb.w1_scale,              leb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + leb.w1_packed + leb.w1_scale + leb.w2_packed, leb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    for (int j = 0; j < cnt; ++j) {
                        int s = disk_slots[i0 + (size_t)j];
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, leb), stage.data() + (size_t)j * leb.total(),
                                                 leb.total(), cudaMemcpyHostToDevice));
                    }
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * leb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = mxfp4_ids[(size_t)(m.vram_slots + s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * leb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                             leb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + leb.w1_packed,                             leb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + leb.w1_packed + leb.w1_scale,              leb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + leb.w1_packed + leb.w1_scale + leb.w2_packed, leb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, leb), stage.data(),
                                         (size_t)cnt * leb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native Zero-GGML GGUF Loaders (Weights Kept Quantized in VRAM!) ----
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err, const NcGgufDir* gsrc = nullptr) {
        const NcGgufDir& G = gsrc ? *gsrc : gguf;
        std::vector<float> tmp;
        if (!G.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err, const NcGgufDir* gsrc = nullptr) {
        const NcGgufDir& G = gsrc ? *gsrc : gguf;
        std::vector<float> tmp;
        if (!G.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err, const NcConfig& cfg) {
        if (cfg.is_mistral_large5_gguf) {
            // raw logits / raw retention vector (same semantics as safetensors)
            if (!gguf_upload_f32(g, bpref + ".wres_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
            if (!gguf_upload_f32(g, bpref + ".wres_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
            if (!gguf_upload_f32(g, bpref + ".wres_" + kind + "_retain.weight", (size_t)R, w.d_ret_logit, err)) return false;
            return true;
        }
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool upload_u27_decoded(GpuCtx& g, const uint8_t* raw_host, size_t raw_bytes,
                            int N, int K, NcLinearWeight& out, std::string& err) {
        const size_t elems = (size_t)N * (size_t)K;
        const size_t nblk = elems / 128u;
        out.qtype = NcQuantType::U27_1;
        out.raw = nullptr;
        out.u27_q = g.dev_alloc<uint8_t>(nblk * 80u, err);
        if (!out.u27_q) return false;
        out.u27_d = g.dev_alloc<uint8_t>(nblk * 2u, err);
        if (!out.u27_d) return false;
        uint8_t* tmp = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&tmp, raw_bytes));
        NC_CUDA_CHECK(cudaMemcpyAsync(tmp, raw_host, raw_bytes, cudaMemcpyHostToDevice, g.stream));
        nc_u27_1_decode_to_i8(tmp, out.u27_q, out.u27_d, (int64_t)nblk, g.stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        NC_CUDA_CHECK(cudaFree(tmp));
        return true;
    }

    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true, const NcGgufDir* gsrc = nullptr) {
        const NcGgufDir& G = gsrc ? *gsrc : gguf;
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = G.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
            if ((K & 15) != 0) g.any_odd_k = true;
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!G.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!G.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!G.read_tensor(name, buf.data(), nb, err)) return false;
        if (qt == NcQuantType::U27_1 && (K & 255) == 0 && (nb % (size_t)((K / 128) * 80)) == 0) {
            if (!upload_u27_decoded(g, buf.data(), nb, N, K, out, err)) return false;
            kquant_linear_count++;
            if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
            return true;
        }
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }

    // Upload a GGUF linear weight and attach Prism Hadamard transform metadata when folded.
    bool gguf_upload_linear_named(GpuCtx& g, const NcConfig& cfg, const std::string& name,
                                  int N, int K, NcLinearWeight& out,
                                  std::string& err, bool track_prefill_deq = true) {
        if (!gguf_upload_linear(g, name, N, K, out, err, track_prefill_deq)) return false;
        const int block = cfg.hadamard_block_for_weight(name);
        if (block > 0) {
            out.hadamard_block = block;
            out.d_hadamard_signs = g.had_signs_for(K);
            out.had_scratch = g.d_had_scratch;
            out.had_scratch_pp = &g.d_had_scratch;
            if (!out.d_hadamard_signs) {
                err = "Prism Hadamard metadata present but no GPU signs for " + name;
                return false;
            }
        }
        return true;
    }

    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = gguf.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = gguf.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!gguf.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
        if ((K & 15) != 0) g.any_odd_k = true;

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else if (qt == NcQuantType::U27_1 && (K & 255) == 0) {
            if (!upload_u27_decoded(g, buf.data(), total_b, total_N, K, out, err)) return false;
            kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        if (gdp_nvfp4_mode > 0 && !cfg.hadamard_present && (H % 128) == 0 && g.had_signs_for(H) != nullptr) {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_v.weight", dv},
                {bpref + ".attn_gate.weight", dg},
            };
            if (!try_upload_gguf_nvfp4_stacked(g, items4, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 4;
                if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }
        if (!stacked && !cfg.hadamard_present) {
            std::vector<std::pair<std::string, int>> items6 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_v.weight", dv},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) w.fused_in_mode = 6;
        }
        if (stacked) {
            // w.fused_in_mode already set (4 for NVFP4 QKVG, 6 for stacked)
        } else {
            if (!cfg.hadamard_present) {
                std::vector<std::pair<std::string, int>> items5 = {
                    {bpref + ".attn_q.weight", dq},
                    {bpref + ".attn_k.weight", dk},
                    {bpref + ".attn_gate.weight", dg},
                    {bpref + ".ssm_alpha.weight", dd},
                    {bpref + ".ssm_beta.weight", db},
                };
                if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            }
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                if (cfg.hadamard_present) {
                    const int hb_q = cfg.hadamard_block_for_weight(bpref + ".attn_q.weight");
                    const int hb_k = cfg.hadamard_block_for_weight(bpref + ".attn_k.weight");
                    const int hb_v = cfg.hadamard_block_for_weight(bpref + ".attn_v.weight");
                    const int hb_g = cfg.hadamard_block_for_weight(bpref + ".attn_gate.weight");
                    if (hb_q > 0 && hb_q == hb_k && hb_q == hb_v && hb_q == hb_g) {
                        std::vector<std::pair<std::string, int>> items4 = {
                            {bpref + ".attn_q.weight", dq},
                            {bpref + ".attn_k.weight", dk},
                            {bpref + ".attn_v.weight", dv},
                            {bpref + ".attn_gate.weight", dg},
                        };
                        if (!gguf_try_upload_linear_stacked(g, items4, H, w.w_fused_in, stacked, err)) return false;
                        if (stacked) {
                            w.w_fused_in.hadamard_block = hb_q;
                            w.w_fused_in.d_hadamard_signs = g.had_signs_for(H);
                            w.w_fused_in.had_scratch_pp = &g.d_had_scratch;
                            if (!w.w_fused_in.d_hadamard_signs) {
                                err = "Prism Hadamard metadata present but no GPU signs for GDP stacked QKVG in " + bpref;
                                return false;
                            }
                            w.fused_in_mode = 4;
                            if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                            if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
                        }
                    }
                }
                if (!stacked) {
                    w.fused_in_mode = 0;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
                }
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        const std::string ssm_a_name = bpref + (cfg.is_mistral_large5_gguf ? ".ssm_a" : ".ssm_a.weight");
        if (!gguf_upload_f32(g, ssm_a_name, (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (gdp_nvfp4_mode >= 2 && !cfg.hadamard_present && (dg % 128) == 0 && g.had_signs_for(dg) != nullptr) {
            bool wo_ok = false;
            if (!try_upload_gguf_nvfp4_stacked(g, {{bpref + ".attn_output.weight", H}}, dg, w.wo, wo_ok, err)) return false;
            if (!wo_ok && !gguf_upload_linear_named(g, cfg, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        } else {
            if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        }
        return true;
    }

    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        if (!cfg.hadamard_present) {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".attn_v.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, d.w_fused_in, stacked, err)) return false;
        }
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            if (!cfg.hadamard_present) {
                std::vector<std::pair<std::string, int>> items4 = {
                    {bpref + ".attn_q.weight", q_dim},
                    {bpref + ".attn_k.weight", kv_dim},
                    {bpref + ".indexer.attn_k.weight", idx_k_dim},
                    {bpref + ".indexer.proj.weight", idx_w_dim},
                };
                if (!gguf_try_upload_linear_stacked(g, items4, H, d.w_fused_in, stacked, err)) return false;
            }
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                if (cfg.hadamard_present) {
                    const int hb_q = cfg.hadamard_block_for_weight(bpref + ".attn_q.weight");
                    const int hb_k = cfg.hadamard_block_for_weight(bpref + ".attn_k.weight");
                    const int hb_v = cfg.hadamard_block_for_weight(bpref + ".attn_v.weight");
                    if (hb_q > 0 && hb_q == hb_k && hb_q == hb_v) {
                        std::vector<std::pair<std::string, int>> items3 = {
                            {bpref + ".attn_q.weight", q_dim},
                            {bpref + ".attn_k.weight", kv_dim},
                            {bpref + ".attn_v.weight", kv_dim},
                        };
                        if (!gguf_try_upload_linear_stacked(g, items3, H, d.w_fused_in, stacked, err)) return false;
                        if (stacked) {
                            d.w_fused_in.hadamard_block = hb_q;
                            d.w_fused_in.d_hadamard_signs = g.had_signs_for(H);
                            d.w_fused_in.had_scratch_pp = &g.d_had_scratch;
                            if (!d.w_fused_in.d_hadamard_signs) {
                                err = "Prism Hadamard metadata present but no GPU signs for DSA stacked QKV in " + bpref;
                                return false;
                            }
                            d.fused_in_mode = 3;
                            if (!gguf_upload_linear_named(g, cfg, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                            if (!gguf_upload_linear_named(g, cfg, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
                        }
                    }
                }
                if (!stacked) {
                    d.fused_in_mode = 0;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                    if (!gguf_upload_linear_named(g, cfg, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
                }
            }
        }
        if (!gguf_upload_linear_named(g, cfg, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        m.inter_dim = (m.inter_dim > 0) ? m.inter_dim : cfg.expert_hidden_dim;
        const int I = m.inter_dim;
        const int E = cfg.num_experts;
        const bool ml5 = cfg.is_mistral_large5_gguf;

        const std::string shortcut_read = bpref + (ml5 ? ".wres_shortcut_read.weight" : ".hc_moe_read.weight");
        const std::string shortcut_norm = bpref + (ml5 ? ".ffn_shortcut_norm.weight" : ".ffn_pre_exp_norm.weight");
        const std::string routed_down = bpref + (ml5 ? ".ffn_routed_down.weight" : ".ffn_latent_down.weight");
        const std::string routed_up   = bpref + (ml5 ? ".ffn_routed_up.weight"   : ".ffn_latent_up.weight");

        if (!gguf_upload_f32(g, shortcut_read, (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        if (!gguf_upload_bf16(g, shortcut_norm, (size_t)H, m.shortcut_pre_norm, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, routed_down, L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, routed_up, H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear_named(g, cfg, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        m.tiered_experts = false;
        if (ml5 && gguf.has(bpref + ".ffn_up_exps_hi.weight")) {
            m.tiered_experts = true;
            m.gguf_up_exps_hi   = bpref + ".ffn_up_exps_hi.weight";
            m.gguf_down_exps_hi = bpref + ".ffn_down_exps_hi.weight";
            m.gguf_up_map_lo    = bpref + ".ffn_up_map_lo.weight";
            m.gguf_up_map_hi    = bpref + ".ffn_up_map_hi.weight";
            m.gguf_down_map_lo  = bpref + ".ffn_down_map_lo.weight";
            m.gguf_down_map_hi  = bpref + ".ffn_down_map_hi.weight";
            m.gguf_up_scale_lo    = bpref + ".ffn_up_exps.scale";
            m.gguf_up_scale_hi    = bpref + ".ffn_up_exps_hi.scale";
            m.gguf_down_scale_lo  = bpref + ".ffn_down_exps.scale";
            m.gguf_down_scale_hi  = bpref + ".ffn_down_exps_hi.scale";
            const GgufTensorInfo* tu0 = gguf.find(m.gguf_up_exps);
            const GgufTensorInfo* tu1 = gguf.find(m.gguf_up_exps_hi);
            const GgufTensorInfo* td0 = gguf.find(m.gguf_down_exps);
            const GgufTensorInfo* td1 = gguf.find(m.gguf_down_exps_hi);
            if (!tu0 || !tu1 || !td0 || !td1) { err = "missing tiered GGUF expert tensors for " + bpref; return false; }
            if (tu0->qtype == NcQuantType::UNKNOWN || tu1->qtype == NcQuantType::UNKNOWN ||
                td0->qtype == NcQuantType::UNKNOWN || td1->qtype == NcQuantType::UNKNOWN) {
                err = "unsupported tiered GGUF expert dtype in " + bpref;
                return false;
            }
            m.is_kquant = true;
            m.w1_qtype = tu0->qtype;
            m.w2_qtype = td0->qtype;
            m.up_exps_hadamard_block   = cfg.hadamard_block_for_weight(m.gguf_up_exps);
            m.down_exps_hadamard_block = cfg.hadamard_block_for_weight(m.gguf_down_exps);
            m.up_exps_hadamard_signs   = cfg.hadamard_signs_for(L);
            m.down_exps_hadamard_signs = cfg.hadamard_signs_for(I);
            if (cfg.hadamard_present) {
                if (m.up_exps_hadamard_block <= 0 || m.down_exps_hadamard_block <= 0 ||
                    !m.up_exps_hadamard_signs || !m.down_exps_hadamard_signs) {
                    err = "missing Prism Hadamard metadata for tiered experts in " + bpref;
                    return false;
                }
            }
            kquant_expert_count += E;
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) m.slices[(size_t)e].fmt = ExpertFmt::KQUANT;
            m.expert_to_slot.assign((size_t)E, -1);
            m.expert_hits.assign((size_t)E, 0);
            m.eprof_hits.assign((size_t)E, 0);
            auto hq = [](NcQuantType q) -> NcQuantType {
                if (q == NcQuantType::T3_2) return NcQuantType::T3_2_D;
                if (q == NcQuantType::U9_2) return NcQuantType::U9_2_D;
                return q;
            };
            const size_t r1a = (size_t)I * nc_qtype_row_bytes(hq(tu0->qtype), L);
            const size_t r1b = (size_t)I * nc_qtype_row_bytes(hq(tu1->qtype), L);
            const size_t r2a = (size_t)L * nc_qtype_row_bytes(hq(td0->qtype), I);
            const size_t r2b = (size_t)L * nc_qtype_row_bytes(hq(td1->qtype), I);
            if (!r1a || !r1b || !r2a || !r2b) {
                err = "unsupported tiered GGUF expert host geometry in " + bpref;
                return false;
            }
            const size_t r1 = std::max(r1a, r1b), r2 = std::max(r2a, r2b);
            const size_t s1 = std::min(r1a, r1b), s2 = std::min(r2a, r2b);
            m.tiered_n_hi = (tu1->dims.size() >= 3) ? (int)tu1->dims[2] : 0;
            m.eb = ExpertBytes{};
            m.eb.raw_w1 = r1;
            m.eb.raw_w2 = r2;
            m.eb.w1_packed = (r1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (r2 + 15u) & ~size_t(15);
            m.eb_u9 = m.eb;
            m.eb_t3 = ExpertBytes{};
            m.eb_t3.raw_w1 = s1;
            m.eb_t3.raw_w2 = s2;
            m.eb_t3.w1_packed = (s1 + 15u) & ~size_t(15);
            m.eb_t3.w2_packed = (s2 + 15u) & ~size_t(15);
            return true;
        }

        const GgufTensorInfo* tu = gguf.find(m.gguf_up_exps);
        const GgufTensorInfo* td = gguf.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
            m.slices[(size_t)e].q1 = m.w1_qtype;
            m.slices[(size_t)e].q2 = m.w2_qtype;
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.eprof_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_mtp_dsa(GpuCtx& g, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const std::string p = "mtp_layers.0.attention";
        d.fused_in_mode = 0;
        if (!gguf_upload_linear(g, p + ".wq.weight", q_dim, H, d.wq, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".wk.weight", kv_dim, H, d.wk, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".wv.weight", kv_dim, H, d.wv, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".wo.weight", H, q_dim, d.wo, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_bf16(g, p + ".indexer.q_input_norm.weight", (size_t)H, d.idx_q_norm_w, err, &mtp_gguf)) return false;
        if (!gguf_upload_bf16(g, p + ".indexer.q_input_norm.bias", (size_t)H, d.idx_q_norm_b, err, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_bf16(g, p + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err, &mtp_gguf)) return false;
        if (!gguf_upload_bf16(g, p + ".indexer.k_norm.bias", (size_t)idx_k_dim, d.idx_k_norm_b, err, &mtp_gguf)) return false;
        return true;
    }

    bool gguf_load_mtp_moe_dense_only(GpuCtx& g, const NcConfig& cfg, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.inter_dim = I;
        m.is_bf16 = false;
        m.is_kquant = false;
        m.tiered_experts = false;
        m.tiered_split_pools = false;
        m.gguf_up_exps = "mtp_layers.0.ffn_up_exps.weight";
        m.gguf_down_exps = "mtp_layers.0.ffn_down_exps.weight";
        const std::string p = "mtp_layers.0";
        if (mtp_gguf.find(p + ".shortcut_moe_pre_norm.weight")) {
            if (!gguf_upload_bf16(g, p + ".shortcut_moe_pre_norm.weight", (size_t)H, m.shortcut_pre_norm, err, &mtp_gguf)) return false;
        }
        if (!gguf_upload_linear(g, p + ".gate.weight", E, H, m.gate, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_f32(g, p + ".router_biases", (size_t)E, m.router_biases, err, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".routed_expert_down_proj.weight", L, H, m.down_proj, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_bf16(g, p + ".routed_expert_norm.weight", (size_t)L, m.latent_norm, err, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".routed_expert_up_proj.weight", H, L, m.up_proj, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".shared_experts.w1.weight", I, H, m.shared_w1, err, true, &mtp_gguf)) return false;
        if (!gguf_upload_linear(g, p + ".shared_experts.w2.weight", H, I, m.shared_w2, err, true, &mtp_gguf)) return false;

        const GgufTensorInfo* tu = mtp_gguf.find(m.gguf_up_exps);
        const GgufTensorInfo* td = mtp_gguf.find(m.gguf_down_exps);
        if (!tu || !td || tu->dims.size() < 3 || td->dims.size() < 3) {
            err = "MTP GGUF missing/invalid routed expert stack tensors";
            return false;
        }
        if ((int)tu->dims[0] != L || (int)tu->dims[1] != I || (int)tu->dims[2] != E ||
            (int)td->dims[0] != I || (int)td->dims[1] != L || (int)td->dims[2] != E) {
            err = "MTP GGUF routed expert stack dimensions mismatch";
            return false;
        }
        const NcQuantType q1 = tu->qtype;
        const NcQuantType q2 = td->qtype;
        auto align16 = [](size_t x) -> size_t { return (x + 15u) & ~size_t(15); };
        m.eb = ExpertBytes{};
        if (q1 == NcQuantType::BF16 && q2 == NcQuantType::BF16) {
            m.is_bf16 = true;
            m.w1_qtype = m.w2_qtype = NcQuantType::BF16;
            m.eb.raw_w1 = (size_t)I * (size_t)L * 2u;
            m.eb.raw_w2 = (size_t)L * (size_t)I * 2u;
            m.eb.w1_packed = align16(m.eb.raw_w1);
            m.eb.w2_packed = align16(m.eb.raw_w2);
        } else if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype = NcQuantType::MXFP4_OCP;
            m.w2_qtype = NcQuantType::MXFP4_OCP;
            m.eb.w1_packed = (size_t)I * (size_t)(L / 2);
            m.eb.w1_scale  = (size_t)I * (size_t)(L / 32);
            m.eb.w2_packed = (size_t)L * (size_t)(I / 2);
            m.eb.w2_scale  = (size_t)L * (size_t)(I / 32);
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype = q1;
            m.w2_qtype = q2;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
            if (!m.eb.raw_w1 || !m.eb.raw_w2) {
                err = "MTP GGUF unsupported K-quant geometry";
                return false;
            }
            m.eb.w1_packed = align16(m.eb.raw_w1);
            m.eb.w2_packed = align16(m.eb.raw_w2);
            kquant_expert_count += E;
        } else {
            err = std::string("MTP GGUF unsupported expert quant pair (") + nc_qtype_name(q1) + ", " + nc_qtype_name(q2) + ")";
            return false;
        }
        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            sl.fmt = m.is_bf16 ? ExpertFmt::BF16 : (m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4);
            sl.nbytes = m.eb.total();
            sl.q1 = m.w1_qtype;
            sl.q2 = m.w2_qtype;
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.eprof_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err, const NcGgufDir* gsrc = nullptr) const {
        const NcGgufDir& G = gsrc ? *gsrc : gguf;
        if (m.slices[(size_t)e].fmt == ExpertFmt::BF16) {
            if (!G.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!G.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        }
        if (m.is_kquant) {
            if (!G.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!G.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!G.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!G.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      int keep_slots_for_borrow = INT_MAX,
                                      uint8_t* pre_pool = nullptr, size_t pre_stride = 0,
                                      int u9_slots_req = 0, uint8_t* pre_u9_pool = nullptr,
                                      size_t pre_u9_stride = 0, bool split_tiered_pools = false,
                                      const NcGgufDir* gsrc = nullptr) {
        const NcGgufDir& G = gsrc ? *gsrc : gguf;
        const int E = cfg.num_experts;
        if (m.tiered_experts) {
            const int L = cfg.expert_latent_dim;
            const int I = (m.inter_dim > 0) ? m.inter_dim : cfg.expert_hidden_dim;
            const GgufTensorInfo* tu0 = G.find(m.gguf_up_exps);
            const GgufTensorInfo* tu1 = G.find(m.gguf_up_exps_hi);
            const GgufTensorInfo* td0 = G.find(m.gguf_down_exps);
            const GgufTensorInfo* td1 = G.find(m.gguf_down_exps_hi);
            if (!tu0 || !tu1 || !td0 || !td1 || tu0->dims.size() < 3 || tu1->dims.size() < 3 ||
                td0->dims.size() < 3 || td1->dims.size() < 3) {
                err = "invalid tiered GGUF expert tensor metadata";
                return false;
            }
            if ((int)tu0->dims[0] != L || (int)tu0->dims[1] != I ||
                (int)tu1->dims[0] != L || (int)tu1->dims[1] != I ||
                (int)td0->dims[0] != I || (int)td0->dims[1] != L ||
                (int)td1->dims[0] != I || (int)td1->dims[1] != L) {
                err = "tiered GGUF expert tensor dims do not match model geometry";
                return false;
            }
            const int n_lo = (int)tu0->dims[2];
            const int n_hi = (int)tu1->dims[2];
            if (n_lo <= 0 || n_hi <= 0 || n_lo + n_hi != E || (int)td0->dims[2] != n_lo || (int)td1->dims[2] != n_hi) {
                err = "tiered GGUF expert stack counts mismatch";
                return false;
            }
            const size_t rb_up_lo = nc_qtype_row_bytes(tu0->qtype, L);
            const size_t rb_up_hi = nc_qtype_row_bytes(tu1->qtype, L);
            const size_t rb_dn_lo = nc_qtype_row_bytes(td0->qtype, I);
            const size_t rb_dn_hi = nc_qtype_row_bytes(td1->qtype, I);
            if (!rb_up_lo || !rb_up_hi || !rb_dn_lo || !rb_dn_hi) {
                err = "unsupported tiered GGUF expert qtype";
                return false;
            }
            auto to_host_qtype = [](NcQuantType q) -> NcQuantType {
                if (q == NcQuantType::T3_2) return NcQuantType::T3_2_D;
                if (q == NcQuantType::U9_2) return NcQuantType::U9_2_D;
                return q;
            };
            const NcQuantType h_up_lo = to_host_qtype(tu0->qtype);
            const NcQuantType h_up_hi = to_host_qtype(tu1->qtype);
            const NcQuantType h_dn_lo = to_host_qtype(td0->qtype);
            const NcQuantType h_dn_hi = to_host_qtype(td1->qtype);
            const size_t hrb_up_lo = nc_qtype_row_bytes(h_up_lo, L);
            const size_t hrb_up_hi = nc_qtype_row_bytes(h_up_hi, L);
            const size_t hrb_dn_lo = nc_qtype_row_bytes(h_dn_lo, I);
            const size_t hrb_dn_hi = nc_qtype_row_bytes(h_dn_hi, I);
            if (!hrb_up_lo || !hrb_up_hi || !hrb_dn_lo || !hrb_dn_hi) {
                err = "unsupported tiered GGUF host expert qtype";
                return false;
            }
            std::vector<int> up_lo, up_hi, down_lo, down_hi;
            auto parse_pair = [&](const std::string& nm_lo, const std::string& nm_hi,
                                  std::vector<int>& lo, std::vector<int>& hi,
                                  const char* label) -> bool {
                std::vector<float> flo, fhi;
                if (!G.read_tensor_f32(nm_lo, flo, err)) return false;
                if (!G.read_tensor_f32(nm_hi, fhi, err)) return false;
                if ((int)flo.size() != E || (int)fhi.size() != E) {
                    err = std::string("tiered map size mismatch for ") + label;
                    return false;
                }
                lo.assign((size_t)E, -1);
                hi.assign((size_t)E, -1);
                std::vector<uint8_t> used_lo((size_t)n_lo, 0), used_hi((size_t)n_hi, 0);
                for (int e = 0; e < E; ++e) {
                    const float a = flo[(size_t)e], b = fhi[(size_t)e];
                    const bool in_lo = (a >= 0.0f);
                    const bool in_hi = (b >= 0.0f);
                    if (in_lo == in_hi) {
                        err = std::string("tiered map ") + label + ": expert " + std::to_string(e) +
                              " must be in exactly one stack";
                        return false;
                    }
                    if (in_lo) {
                        if (a >= (float)n_lo || a != std::floor(a)) {
                            err = std::string("tiered map ") + label + ": row out of range";
                            return false;
                        }
                        const int row = (int)a;
                        if (used_lo[(size_t)row]) {
                            err = std::string("tiered map ") + label + ": duplicate row";
                            return false;
                        }
                        used_lo[(size_t)row] = 1;
                        lo[(size_t)e] = row;
                    } else {
                        if (b >= (float)n_hi || b != std::floor(b)) {
                            err = std::string("tiered map ") + label + ": row out of range";
                            return false;
                        }
                        const int row = (int)b;
                        if (used_hi[(size_t)row]) {
                            err = std::string("tiered map ") + label + ": duplicate row";
                            return false;
                        }
                        used_hi[(size_t)row] = 1;
                        hi[(size_t)e] = row;
                    }
                }
                for (int r = 0; r < n_lo; ++r) if (!used_lo[(size_t)r]) { err = std::string("tiered map ") + label + ": unused lo row"; return false; }
                for (int r = 0; r < n_hi; ++r) if (!used_hi[(size_t)r]) { err = std::string("tiered map ") + label + ": unused hi row"; return false; }
                return true;
            };
            if (!parse_pair(m.gguf_up_map_lo, m.gguf_up_map_hi, up_lo, up_hi, "up")) return false;
            if (!parse_pair(m.gguf_down_map_lo, m.gguf_down_map_hi, down_lo, down_hi, "down")) return false;

            if (!G.read_tensor_f32(m.gguf_up_scale_lo, m.up_scale_lo, err)) return false;
            if (!G.read_tensor_f32(m.gguf_up_scale_hi, m.up_scale_hi, err)) return false;
            if (!G.read_tensor_f32(m.gguf_down_scale_lo, m.down_scale_lo, err)) return false;
            if (!G.read_tensor_f32(m.gguf_down_scale_hi, m.down_scale_hi, err)) return false;
            if (m.up_scale_lo.size() != (size_t)I * (size_t)n_lo ||
                m.up_scale_hi.size() != (size_t)I * (size_t)n_hi ||
                m.down_scale_lo.size() != (size_t)L * (size_t)n_lo ||
                m.down_scale_hi.size() != (size_t)L * (size_t)n_hi) {
                err = "tiered GGUF expert scale tensor shape mismatch";
                return false;
            }

            std::vector<uint8_t> up_in_lo((size_t)E, 0), down_in_lo((size_t)E, 0);
            size_t cur_off = 0, max_r1 = 0, max_r2 = 0;
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                auto& sl = m.slices[(size_t)e];
                sl.fmt = ExpertFmt::KQUANT;
                if (up_lo[(size_t)e] >= 0) {
                    up_in_lo[(size_t)e] = 1;
                    sl.q1 = h_up_lo;
                    sl.stack_row1 = up_lo[(size_t)e];
                    sl.raw1 = (size_t)I * rb_up_lo;
                    sl.dec1 = (size_t)I * hrb_up_lo;
                    sl.w1_row_scale = m.up_scale_lo.data() + (size_t)sl.stack_row1 * (size_t)I;
                } else {
                    sl.q1 = h_up_hi;
                    sl.stack_row1 = up_hi[(size_t)e];
                    sl.raw1 = (size_t)I * rb_up_hi;
                    sl.dec1 = (size_t)I * hrb_up_hi;
                    sl.w1_row_scale = m.up_scale_hi.data() + (size_t)sl.stack_row1 * (size_t)I;
                }
                if (down_lo[(size_t)e] >= 0) {
                    down_in_lo[(size_t)e] = 1;
                    sl.q2 = h_dn_lo;
                    sl.stack_row2 = down_lo[(size_t)e];
                    sl.raw2 = (size_t)L * rb_dn_lo;
                    sl.dec2 = (size_t)L * hrb_dn_lo;
                    sl.w2_row_scale = m.down_scale_lo.data() + (size_t)sl.stack_row2 * (size_t)L;
                } else {
                    sl.q2 = h_dn_hi;
                    sl.stack_row2 = down_hi[(size_t)e];
                    sl.raw2 = (size_t)L * rb_dn_hi;
                    sl.dec2 = (size_t)L * hrb_dn_hi;
                    sl.w2_row_scale = m.down_scale_hi.data() + (size_t)sl.stack_row2 * (size_t)L;
                }
                sl.w1_off = cur_off;
                cur_off = (cur_off + sl.dec1 + 63u) & ~size_t(63);
                sl.w2_off = cur_off;
                cur_off = (cur_off + sl.dec2 + 63u) & ~size_t(63);
                sl.nbytes = sl.dec1 + sl.dec2;
                max_r1 = std::max(max_r1, sl.dec1);
                max_r2 = std::max(max_r2, sl.dec2);
            }
            m.eb = ExpertBytes{};
            m.eb.raw_w1 = max_r1;
            m.eb.raw_w2 = max_r2;
            m.eb.w1_packed = (max_r1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (max_r2 + 15u) & ~size_t(15);
            m.expert_is_large.assign((size_t)E, 0u);
            int n_large_actual = 0, n_small_actual = 0;
            for (int e = 0; e < E; ++e) {
                const auto& sl = m.slices[(size_t)e];
                if (m.eb_t3.total() > 0 && sl.dec1 <= m.eb_t3.raw_w1 && sl.dec2 <= m.eb_t3.raw_w2) {
                    m.expert_is_large[(size_t)e] = 0u;
                    ++n_small_actual;
                } else {
                    m.expert_is_large[(size_t)e] = 1u;
                    ++n_large_actual;
                }
            }
            m.tiered_split_pools = split_tiered_pools && (m.eb_t3.total() < m.eb_u9.total()) && (n_small_actual > 0);
            if (m.tiered_split_pools) {
                m.u9_slots = std::min(std::max(0, u9_slots_req), n_large_actual);
                m.t3_slots = std::min(std::max(0, slots), n_small_actual);
                m.vram_slots = m.u9_slots + m.t3_slots;
            } else {
                m.u9_slots = 0;
                m.t3_slots = 0;
                m.vram_slots = std::min(std::max(0, slots), E);
            }
            m.active_vram_slots = m.vram_slots;
            m.peer_vram_slots = 0;
            m.lent_experts.clear();
            m.slot_to_expert.assign((size_t)m.vram_slots, -1);
            m.slot_last_use.assign((size_t)m.vram_slots, 0);
            m.peer_expert_to_slot.assign((size_t)E, -1);
            m.peer_slot_to_expert.clear();
            m.expert_to_slot.assign((size_t)E, -1);
            m.pinned_mxfp4_no_host = false;
            m.lru_clock = 1;

            m.host_arena_bytes = cur_off;
            const int target_numa = pick_host_numa_node(g.numa_node, cur_off);
            if (cur_off > 0 && !m.host_arena.alloc(cur_off, target_numa)) {
                err = "Failed to allocate host_arena (" + std::to_string(cur_off / (1024 * 1024)) + " MiB)";
                return false;
            }
            m.host_numa_node = m.host_arena.numa_bound_node;
            record_host_numa_alloc(m.host_arena.numa_bound_node, m.host_arena.numa_interleaved, cur_off);

            const int n_thr = std::min(28, std::max(1, (int)std::thread::hardware_concurrency()));
            const size_t max_raw1 = std::max((size_t)I * rb_up_lo, (size_t)I * rb_up_hi);
            const size_t max_raw2 = std::max((size_t)L * rb_dn_lo, (size_t)L * rb_dn_hi);
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    std::vector<uint8_t> raw_up, raw_dn;
                    for (int e = t; e < E; e += n_thr) {
                        const auto& sl = m.slices[(size_t)e];
                        const std::string& up_tn = up_in_lo[(size_t)e] ? m.gguf_up_exps : m.gguf_up_exps_hi;
                        const std::string& dn_tn = down_in_lo[(size_t)e] ? m.gguf_down_exps : m.gguf_down_exps_hi;
                        const NcQuantType rq1 = up_in_lo[(size_t)e] ? tu0->qtype : tu1->qtype;
                        const NcQuantType rq2 = down_in_lo[(size_t)e] ? td0->qtype : td1->qtype;
                        std::string lerr;
                        if (rq1 != sl.q1) {
                            if (raw_up.size() < max_raw1) raw_up.resize(max_raw1);
                            if (!G.read_slice(up_tn, (uint64_t)sl.stack_row1 * sl.raw1,
                                                 raw_up.data(), sl.raw1, lerr)) {
                                terrs[(size_t)t] = lerr;
                                return;
                            }
                            nc_ternary_convert_rows_cpu(rq1, raw_up.data(), sl.w1_row_scale,
                                                        m.host_arena.get() + sl.w1_off, I, L);
                        } else if (!G.read_slice(up_tn, (uint64_t)sl.stack_row1 * sl.raw1,
                                                    m.host_arena.get() + sl.w1_off, sl.raw1, lerr)) {
                            terrs[(size_t)t] = lerr;
                            return;
                        }
                        if (rq2 != sl.q2) {
                            if (raw_dn.size() < max_raw2) raw_dn.resize(max_raw2);
                            if (!G.read_slice(dn_tn, (uint64_t)sl.stack_row2 * sl.raw2,
                                                 raw_dn.data(), sl.raw2, lerr)) {
                                terrs[(size_t)t] = lerr;
                                return;
                            }
                            nc_ternary_convert_rows_cpu(rq2, raw_dn.data(), sl.w2_row_scale,
                                                        m.host_arena.get() + sl.w2_off, L, I);
                        } else if (!G.read_slice(dn_tn, (uint64_t)sl.stack_row2 * sl.raw2,
                                                    m.host_arena.get() + sl.w2_off, sl.raw2, lerr)) {
                            terrs[(size_t)t] = lerr;
                            return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
            // Row scales are folded into the decoded block scales during host conversion.
            for (auto& sl : m.slices) {
                if (sl.q1 == NcQuantType::T3_2_D || sl.q1 == NcQuantType::U9_2_D) sl.w1_row_scale = nullptr;
                if (sl.q2 == NcQuantType::T3_2_D || sl.q2 == NcQuantType::U9_2_D) sl.w2_row_scale = nullptr;
            }
            m.host_arena.pin_cuda();
            if (m.vram_slots > 0) {
                std::vector<int> ord((size_t)E);
                std::iota(ord.begin(), ord.end(), 0);
                sort_hot_expert_order(m.eprof_layer_idx, ord, E);
                if (m.tiered_split_pools) {
                    int su = 0, st = 0;
                    for (int e : ord) {
                        if (m.expert_is_large[(size_t)e]) {
                            if (su < m.u9_slots) {
                                const int s = su++;
                                m.expert_to_slot[(size_t)e] = s;
                                m.slot_to_expert[(size_t)s] = e;
                                m.slot_last_use[(size_t)s] = 1;
                                if (e < (int)m.expert_hits.size()) m.expert_hits[(size_t)e] = 2u;
                            }
                        } else {
                            if (st < m.t3_slots) {
                                const int s = m.u9_slots + st++;
                                m.expert_to_slot[(size_t)e] = s;
                                m.slot_to_expert[(size_t)s] = e;
                                m.slot_last_use[(size_t)s] = 1;
                                if (e < (int)m.expert_hits.size()) m.expert_hits[(size_t)e] = 2u;
                            }
                        }
                        if (su >= m.u9_slots && st >= m.t3_slots) break;
                    }
                    cudaSetDevice(g.dev_id);
                    if (m.u9_slots > 0) {
                        if (pre_u9_pool != nullptr) {
                            m.d_u9_pool = pre_u9_pool;
                            m.u9_slot_stride = pre_u9_stride;
                        } else {
                            m.u9_slot_stride = m.eb_u9.total();
                            m.d_u9_pool = g.dev_alloc<uint8_t>((size_t)m.u9_slots * m.u9_slot_stride, err);
                            if (!m.d_u9_pool) return false;
                        }
                    }
                    if (m.t3_slots > 0) {
                        if (pre_pool != nullptr) {
                            m.d_t3_pool = pre_pool;
                            m.t3_slot_stride = pre_stride;
                        } else {
                            m.t3_slot_stride = m.eb_t3.total();
                            m.d_t3_pool = g.dev_alloc<uint8_t>((size_t)m.t3_slots * m.t3_slot_stride, err);
                            if (!m.d_t3_pool) return false;
                        }
                    }
                    m.d_expert_pool = m.d_t3_pool;
                    m.gpu_slot_stride = m.t3_slot_stride;
                } else {
                    for (int s = 0; s < m.vram_slots; ++s) {
                        const int e = ord[(size_t)s];
                        m.expert_to_slot[(size_t)e] = s;
                        m.slot_to_expert[(size_t)s] = e;
                        m.slot_last_use[(size_t)s] = 1;
                        if (e < (int)m.expert_hits.size()) m.expert_hits[(size_t)e] = 2u;
                    }
                    cudaSetDevice(g.dev_id);
                    if (pre_pool != nullptr) {
                        m.d_expert_pool = pre_pool;
                        m.gpu_slot_stride = pre_stride;
                    } else {
                        m.gpu_slot_stride = m.eb.total();
                        m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.gpu_slot_stride, err);
                        if (!m.d_expert_pool) return false;
                    }
                }
                for (int s = 0; s < m.vram_slots; ++s) {
                    const int e = m.slot_to_expert[(size_t)s];
                    if (e < 0) continue;
                    const auto& sl = m.slices[(size_t)e];
                    uint8_t* dst = m.gpu_slot_base(s, m.eb);
                    const size_t w1_off = m.gpu_slot_w1_packed(s);
                    NC_CUDA_CHECK(cudaMemcpy(dst, m.host_arena.get() + sl.w1_off, sl.dec1, cudaMemcpyHostToDevice));
                    NC_CUDA_CHECK(cudaMemcpy(dst + w1_off, m.host_arena.get() + sl.w2_off,
                                             sl.dec2, cudaMemcpyHostToDevice));
                }
            }
            return true;
        }
        m.vram_slots = std::min(slots, E);
        m.active_vram_slots = m.vram_slots;
        m.lent_experts.clear();
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0);
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<int> ord((size_t)E);
        std::iota(ord.begin(), ord.end(), 0);
        sort_hot_expert_order(m.eprof_layer_idx, ord, E);

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<int>  vram_slot_of((size_t)E, -1);
        std::vector<bool> in_peer((size_t)E, false);
        for (int s = 0; s < m.vram_slots; ++s) {
            int e = ord[(size_t)s];
            in_vram[(size_t)e] = true;
            vram_slot_of[(size_t)e] = s;
            m.expert_to_slot[(size_t)e] = s;
            m.slot_to_expert[(size_t)s] = e;
            m.slot_last_use[(size_t)s] = 1;
            if (e < (int)m.expert_hits.size()) m.expert_hits[(size_t)e] = 2u;
        }
        for (int s = 0; s < m.peer_vram_slots; ++s) {
            int e = ord[(size_t)(m.vram_slots + s)];
            in_peer[(size_t)e] = true;
            m.peer_expert_to_slot[(size_t)e] = s;
            m.peer_slot_to_expert[(size_t)s] = e;
        }
        m.lru_clock = 1;

        if (m.vram_slots > 0) {
            if (pre_pool != nullptr) {
                m.d_expert_pool = pre_pool;
                m.gpu_slot_stride = pre_stride;
            } else {
                cudaSetDevice(g.dev_id);
                m.gpu_slot_stride = m.eb.total();
                m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
                if (!m.d_expert_pool) return false;
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        auto need_host = [&](int e) -> bool {
            if (in_peer[(size_t)e]) return false;
            if (!in_vram[(size_t)e]) return true;
            if (vram_slot_of[(size_t)e] >= keep_slots_for_borrow) return true;
            return !skip_host_for_vram;
        };

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (!need_host(e)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        const int target_numa = pick_host_numa_node(g.numa_node, cur_off);
        if (cur_off > 0 && !m.host_arena.alloc(cur_off, target_numa)) {
            err = "Failed to allocate host_arena (" + std::to_string(cur_off / (1024 * 1024)) + " MiB)";
            return false;
        }
        m.host_numa_node = m.host_arena.numa_bound_node;
        record_host_numa_alloc(m.host_arena.numa_bound_node, m.host_arena.numa_interleaved, cur_off);

        const int n_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (!need_host(e)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr, gsrc)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
            m.host_arena.pin_cuda();
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            std::vector<int> disk_slots;
            for (int s = 0; s < m.vram_slots; ++s) {
                int e = m.slot_to_expert[(size_t)s];
                if (need_host(e)) {
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                } else {
                    disk_slots.push_back(s);
                }
            }
            if (!disk_slots.empty()) {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (size_t i0 = 0; i0 < disk_slots.size(); i0 += BATCH) {
                    int cnt = (int)std::min<size_t>(BATCH, disk_slots.size() - i0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int s = disk_slots[i0 + (size_t)j];
                            int e = m.slot_to_expert[(size_t)s];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr, gsrc)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    for (int j = 0; j < cnt; ++j) {
                        int s = disk_slots[i0 + (size_t)j];
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), stage.data() + (size_t)j * m.eb.total(),
                                                 m.eb.total(), cudaMemcpyHostToDevice));
                    }
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr, gsrc)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    static void run_dsa_in_proj(GpuCtx& g, const DsaWeights& d, const NcConfig& cfg,
                                const __nv_bfloat16* x_in, int T, const uint8_t* x_q8_pre,
                                const __nv_bfloat16*& p_q, const __nv_bfloat16*& p_k,
                                const __nv_bfloat16*& p_v, const __nv_bfloat16*& p_ik,
                                const __nv_bfloat16*& p_iw, const uint8_t*& x_q8_out) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        p_q  = g.d_dsa_q;
        p_k  = g.d_dsa_k;
        p_v  = g.d_dsa_v;
        p_ik = g.d_idx_k;
        p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        const bool dsa_folded = (d.w_fused_in.hadamard_block > 0 || d.wq.hadamard_block > 0);
        if (!x_q8 && !dsa_folded && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }
        x_q8_out = x_q8;

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 3) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
            if (T == 1) {
                p_q = g.d_dsa_fused;
                p_k = p_q + q_dim;
                p_v = p_k + kv_dim;
            } else {
                nc_split_3_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
        }
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr, const int32_t* d_bt = nullptr) {
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;
        const __nv_bfloat16 *p_q = nullptr, *p_k = nullptr, *p_v = nullptr, *p_ik = nullptr, *p_iw = nullptr;
        const uint8_t* x_q8 = nullptr;
        run_dsa_in_proj(g, d, cfg, x_in, T, x_q8_pre, p_q, p_k, p_v, p_ik, p_iw, x_q8);

        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        if (c.kv_wht4) {
            nc_kv_cache_append_wht4(p_k, p_v, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale, pos_start, T, cfg.head_dim, g.stream, d_bt);
            nc_idx_k_cache_append_fp8(g.d_idx_kn, c.idx_k_cache_fp8, c.idx_k_scale, pos_start, T, idx_k_dim, g.stream, d_bt);
        } else if (c.kv_fp8) {
            nc_kv_cache_append_fp8(p_k, p_v, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale, pos_start, T, cfg.head_dim, g.stream, d_bt);
            nc_idx_k_cache_append_fp8(g.d_idx_kn, c.idx_k_cache_fp8, c.idx_k_scale, pos_start, T, idx_k_dim, g.stream, d_bt);
        } else {
            nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, d_bt);
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream, d_bt);
        }

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 3) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            }
            uint8_t* idxq_q8 = (T == 1 && nc_qtype_is_kquant(d.idx_wq_b.qtype) && d.idx_wq_b.hadamard_block == 0) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += g.idx_tile) {
                const int tc = std::min(g.idx_tile, T - t0);
                if (c.kv_fp8) {
                    nc_dsa_indexer_topk_fp8(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                            p_iw + (size_t)t0 * idx_w_dim,
                                            c.idx_k_cache_fp8, c.idx_k_scale,
                                            g.d_idx_scores,
                                            g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                            pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                            g.stream, g.d_idx_topk_scratch, d_bt);
                } else {
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                        p_iw + (size_t)t0 * idx_w_dim,
                                        c.idx_k_cache,
                                        g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                        pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch, d_bt);
                }
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype) && d.wo.hadamard_block == 0) ? g.d_act_q8 : nullptr;
        if (c.kv_wht4) {
            nc_mqa_attention_wht4(p_q, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                  sparse_ptr, cfg.dsa_topk,
                                  g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                                  pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8,
                                  d_bt, nullptr, 0);
        } else if (c.kv_fp8) {
            nc_mqa_attention_fp8(p_q, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                 sparse_ptr, cfg.dsa_topk,
                                 g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                                 pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8,
                                 d_bt, nullptr, 0);
        } else {
            nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                             g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                             pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8,
                             d_bt, nullptr, 0);
        }
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8);
    }

    void run_dsa_mixer_batch_paged(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                                   const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                                   int B, int max_kv_all, const uint8_t* x_q8_pre = nullptr,
                                   const int32_t* h_pos_host = nullptr) {
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;
        const int idx_q_stride = cfg.dsa_n_heads * idx_k_dim;
        const __nv_bfloat16 *p_q = nullptr, *p_k = nullptr, *p_v = nullptr, *p_ik = nullptr, *p_iw = nullptr;
        const uint8_t* x_q8 = nullptr;
        run_dsa_in_proj(g, d, cfg, x_in, B, x_q8_pre, p_q, p_k, p_v, p_ik, p_iw, x_q8);

        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, B, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        if (c.kv_wht4) {
            nc_kv_cache_append_wht4(p_k, p_v, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                    0, B, cfg.head_dim, g.stream, nullptr, g.batch_phys_dev());
            nc_idx_k_cache_append_fp8(g.d_idx_kn, c.idx_k_cache_fp8, c.idx_k_scale,
                                      0, B, idx_k_dim, g.stream, nullptr, g.batch_phys_dev());
        } else if (c.kv_fp8) {
            nc_kv_cache_append_fp8(p_k, p_v, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                   0, B, cfg.head_dim, g.stream, nullptr, g.batch_phys_dev());
            nc_idx_k_cache_append_fp8(g.d_idx_kn, c.idx_k_cache_fp8, c.idx_k_scale,
                                      0, B, idx_k_dim, g.stream, nullptr, g.batch_phys_dev());
        } else {
            nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache,
                               0, B, cfg.head_dim, g.stream, nullptr, g.batch_phys_dev());
            nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache,
                                  0, B, idx_k_dim, g.stream, nullptr, g.batch_phys_dev());
        }

        if (max_kv_all > cfg.dsa_topk) {
            if (d.fused_in_mode == 0 || d.fused_in_mode == 3) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, B, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            }
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, B, cfg.dim, cfg.dsa_norm_eps, g.stream);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
        }

        const int tile_cap = std::max(1, g.idx_tile);
        for (int t0 = 0; t0 < B; t0 += tile_cap) {
            const int tc = std::min(tile_cap, B - t0);
            int max_kv_tc = max_kv_all;
            if (h_pos_host != nullptr) {
                max_kv_tc = 0;
                for (int i = 0; i < tc; ++i) {
                    max_kv_tc = std::max(max_kv_tc, h_pos_host[t0 + i] + 1);
                }
            }
            if (c.kv_fp8) {
                nc_dsa_indexer_topk_batch_paged_fp8(
                    g.d_idx_q + (size_t)t0 * (size_t)idx_q_stride,
                    p_iw + (size_t)t0 * (size_t)idx_w_dim,
                    c.idx_k_cache_fp8, c.idx_k_scale,
                    g.d_block_tables, g.max_pages_per_slot,
                    g.batch_slots_dev() + t0, g.batch_pos_dev() + t0, max_kv_tc, g.batch_eff_dev() + t0,
                    g.d_idx_scores, g.d_idx_topk + (size_t)t0 * (size_t)cfg.dsa_topk,
                    tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                    g.stream, g.d_idx_topk_scratch);
            } else {
                nc_dsa_indexer_topk_batch_paged(
                    g.d_idx_q + (size_t)t0 * (size_t)idx_q_stride,
                    p_iw + (size_t)t0 * (size_t)idx_w_dim,
                    c.idx_k_cache,
                    g.d_block_tables, g.max_pages_per_slot,
                    g.batch_slots_dev() + t0, g.batch_pos_dev() + t0, max_kv_tc, g.batch_eff_dev() + t0,
                    g.d_idx_scores, g.d_idx_topk + (size_t)t0 * (size_t)cfg.dsa_topk,
                    tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                    g.stream, g.d_idx_topk_scratch);
            }
        }

        if (c.kv_wht4) {
            nc_mqa_attention_wht4(p_q, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                  g.d_idx_topk, cfg.dsa_topk,
                                  g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                                  0, B, cfg.n_heads, cfg.head_dim, g.stream, nullptr,
                                  nullptr, g.batch_eff_dev(), std::min(cfg.dsa_topk, max_kv_all));
        } else if (c.kv_fp8) {
            nc_mqa_attention_fp8(p_q, c.k_cache_fp8, c.k_scale, c.v_cache_fp8, c.v_scale,
                                 g.d_idx_topk, cfg.dsa_topk,
                                 g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                                 0, B, cfg.n_heads, cfg.head_dim, g.stream, nullptr,
                                 nullptr, g.batch_eff_dev(), std::min(cfg.dsa_topk, max_kv_all));
        } else {
            nc_mqa_attention(p_q, c.k_cache, c.v_cache, g.d_idx_topk, cfg.dsa_topk,
                             g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                             0, B, cfg.n_heads, cfg.head_dim, g.stream, nullptr,
                             nullptr, g.batch_eff_dev(), std::min(cfg.dsa_topk, max_kv_all));
        }
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
    }

    static void run_gdp_in_proj(GpuCtx& g, const GdpWeights& w, const NcConfig& cfg,
                                const __nv_bfloat16* x_in, int T, const uint8_t* x_q8_pre,
                                const __nv_bfloat16*& p_q, const __nv_bfloat16*& p_k,
                                const __nv_bfloat16*& p_v, const __nv_bfloat16*& p_g,
                                const __nv_bfloat16*& p_d, const __nv_bfloat16*& p_b) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        p_q = g.d_gdp_q;
        p_k = g.d_gdp_k;
        p_v = g.d_gdp_v;
        p_g = g.d_gdp_gate;
        p_d = g.d_gdp_decay;
        p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        const bool gdp_folded = (w.w_fused_in.hadamard_block > 0 || w.wq.hadamard_block > 0);
        if (!x_q8 && !gdp_folded && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
            } else {
                nc_split_4_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv, g.d_gdp_gate, dg, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8);
        }
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr, int slot_id = 0) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const size_t s_elems = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        const __nv_bfloat16 *p_q = nullptr, *p_k = nullptr, *p_v = nullptr, *p_g = nullptr, *p_d = nullptr, *p_b = nullptr;
        run_gdp_in_proj(g, w, cfg, x_in, T, x_q8_pre, p_q, p_k, p_v, p_g, p_d, p_b);

        const bool rec = record_gdp_hist && (T <= perm_T) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv_slot(slot_id, dq), w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv_slot(slot_id, dk), w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv_slot(slot_id, dv), w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const bool use_gdp_prep = []() {
            const char* e = std::getenv("STRATA_NC_GDP_PREP");
            return e == nullptr || std::atoi(e) != 0;
        }();
        nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                          p_d, p_b,
                          w.A_log, w.dt_bias, st.ssm_slot(slot_id, s_elems), g.d_gdp_o,
                          T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                          cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                          rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer,
                          (use_gdp_prep && !rec) ? g.d_gdp_prep : nullptr);

        uint8_t* onorm_q8 = (T == 1 && nc_qtype_is_kquant(w.wo.qtype) && w.wo.hadamard_block == 0) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8);
    }

    void run_gdp_mixer_batch(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                             const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int B,
                             const uint8_t* x_q8_pre = nullptr,
                             int prefill_count = 0, int prefill_slot = -1) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;
        const int do_dim = cfg.gdp_o_dim();
        const int64_t s_elems = (int64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        const int D = B - prefill_count;

        const __nv_bfloat16 *p_q = nullptr, *p_k = nullptr, *p_v = nullptr, *p_g = nullptr, *p_d = nullptr, *p_b = nullptr;
        run_gdp_in_proj(g, w, cfg, x_in, B, x_q8_pre, p_q, p_k, p_v, p_g, p_d, p_b);

        if (D > 0) {
            nc_gdp_conv1d_silu_qkv_batch(p_q, g.d_gdp_q_c, st.q_conv_all, w.q_conv1d, dq,
                                         p_k, g.d_gdp_k_c, st.k_conv_all, w.k_conv1d, dk,
                                         p_v, g.d_gdp_v_c, st.v_conv_all, w.v_conv1d, dv,
                                         g.batch_slots_dev(), D, g.stream);

            nc_gdp_recurrence_batch(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                    p_d, p_b,
                                    w.A_log, w.dt_bias, st.ssm_all, s_elems, g.d_gdp_o,
                                    g.batch_slots_dev(), D, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                    cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                    cfg.is_gguf, cfg.gdp_hh_outer);
        }
        if (prefill_count > 0 && prefill_slot >= 0) {
            nc_gdp_conv1d_silu_qkv(p_q + (size_t)D * dq, g.d_gdp_q_c + (size_t)D * dq,
                                   st.q_conv_all + (size_t)prefill_slot * (size_t)dq * 3u, w.q_conv1d, dq,
                                   p_k + (size_t)D * dk, g.d_gdp_k_c + (size_t)D * dk,
                                   st.k_conv_all + (size_t)prefill_slot * (size_t)dk * 3u, w.k_conv1d, dk,
                                   p_v + (size_t)D * dv, g.d_gdp_v_c + (size_t)D * dv,
                                   st.v_conv_all + (size_t)prefill_slot * (size_t)dv * 3u, w.v_conv1d, dv,
                                   prefill_count, g.stream, nullptr, nullptr, nullptr);

            static const bool use_gdp_prep_mix = []() {
                const char* e = std::getenv("STRATA_NC_GDP_PREP");
                return e == nullptr || std::atoi(e) != 0;
            }();
            nc_gdp_recurrence(g.d_gdp_q_c + (size_t)D * dq, g.d_gdp_k_c + (size_t)D * dk, g.d_gdp_v_c + (size_t)D * dv,
                              p_d + (size_t)D * dd, p_b + (size_t)D * db,
                              w.A_log, w.dt_bias, st.ssm_all + (size_t)prefill_slot * s_elems,
                              g.d_gdp_o + (size_t)D * do_dim,
                              prefill_count, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream, nullptr,
                              cfg.is_gguf, cfg.gdp_hh_outer,
                              use_gdp_prep_mix ? g.d_gdp_prep : nullptr);
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            B, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
    }

    // Multi-step batched GDP for speculative verify across N slots (rows k-major: row = k*N + slot_i).
    // Processes k=0..steps-1 sequentially over distinct-slot batches (so duplicate slot rows never race),
    // and optionally writes per-slot history after k=0 for rollback when the draft is rejected.
    void run_gdp_mixer_batch_multi(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                                   const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                                   int B, int N, int steps, int hist_steps, int hist_stride_slots) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;
        const int do_dim = cfg.gdp_o_dim();
        const int64_t s_elems = (int64_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        const __nv_bfloat16 *p_q = nullptr, *p_k = nullptr, *p_v = nullptr, *p_g = nullptr, *p_d = nullptr, *p_b = nullptr;
        run_gdp_in_proj(g, w, cfg, x_in, B, nullptr, p_q, p_k, p_v, p_g, p_d, p_b);

        for (int k = 0; k < steps; ++k) {
            const int off = k * N;
            const int32_t* dslots = g.batch_slots_dev() + off;
            const bool hist = (k < hist_steps);
            const size_t hrow = hist ? ((size_t)k * (size_t)hist_stride_slots) : 0u;
            nc_gdp_conv1d_silu_qkv_batch(
                p_q + (size_t)off * dq, g.d_gdp_q_c + (size_t)off * dq, st.q_conv_all, w.q_conv1d, dq,
                p_k + (size_t)off * dk, g.d_gdp_k_c + (size_t)off * dk, st.k_conv_all, w.k_conv1d, dk,
                p_v + (size_t)off * dv, g.d_gdp_v_c + (size_t)off * dv, st.v_conv_all, w.v_conv1d, dv,
                dslots, N, g.stream,
                hist ? st.q_conv_hist + hrow * (size_t)dq * 3u : nullptr,
                hist ? st.k_conv_hist + hrow * (size_t)dk * 3u : nullptr,
                hist ? st.v_conv_hist + hrow * (size_t)dv * 3u : nullptr);
            nc_gdp_recurrence_batch(
                g.d_gdp_q_c + (size_t)off * dq, g.d_gdp_k_c + (size_t)off * dk, g.d_gdp_v_c + (size_t)off * dv,
                p_d + (size_t)off * dd, p_b + (size_t)off * db,
                w.A_log, w.dt_bias, st.ssm_all, s_elems,
                g.d_gdp_o + (size_t)off * do_dim,
                dslots, N, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                cfg.is_gguf, cfg.gdp_hh_outer, hist ? st.ssm_hist + hrow * (size_t)s_elems : nullptr);
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            B, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
    }

    struct MoeDispatchPlan {
        struct StreamBatchPlan {
            std::vector<GpuTcExpertDesc> tc_descs;
            int tc_tok0 = 0;
            int tc_tasks = 0;
            int tc_ptr_off = 0;
            int grp_tok0 = 0;
            int grp_off = 0;
            int grp_cnt = 0;
            int max_grp_cnt = 0;
            std::vector<int> exp_ids;
        };
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  max_gpu_group_cnt = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  max_peer_group_cnt = 0;
        int  pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_grp_pkt = false;
        bool use_tc_prefill = false;
        bool owns_cpu_pool_lock = false;
        bool cpu_async_started = false;
        NodeCpuPool* cpu_pool_ptr = nullptr;
        CpuMxfp4Pool* active_cpu_pool = nullptr;
        std::atomic<bool>* active_cpu_busy = nullptr;
        std::mutex* active_cpu_mu = nullptr;
        int  d2d_promo_thresh = 0;
        std::vector<GpuTcExpertDesc> vram_tc_descs;
        int  vram_tc_tok0 = 0;
        int  vram_tc_tasks = 0;
        int  vram_tc_ptr_off = 0;
        int  vram_grp_tok0 = 0;
        int  vram_grp_off = 0;
        int  vram_grp_cnt = 0;
        int  vram_max_grp_cnt = 0;
        std::vector<StreamBatchPlan> stream_batches;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static void fill_cpu_expert_group(CpuExpertGroup& cg, const MoeLayerWeights& m, int e) {
        const auto& sl = m.slices[(size_t)e];
        cg.fmt = sl.fmt;
        cg.w1_qtype = m.host_w1_qtype(e);
        cg.w2_qtype = m.host_w2_qtype(e);
        cg.w1_packed = m.host_w1_p(e);
        cg.w1_scale = m.host_w1_s(e);
        cg.w2_packed = m.host_w2_p(e);
        cg.w2_scale = m.host_w2_s(e);
        const bool dec_w1 = (cg.w1_qtype == NcQuantType::T3_2_D || cg.w1_qtype == NcQuantType::U9_2_D);
        const bool dec_w2 = (cg.w2_qtype == NcQuantType::T3_2_D || cg.w2_qtype == NcQuantType::U9_2_D);
        cg.w1_row_scale = dec_w1 ? nullptr : m.host_w1_rowscale(e);
        cg.w2_row_scale = dec_w2 ? nullptr : m.host_w2_rowscale(e);
        const bool ternary_w2 = (cg.fmt == ExpertFmt::KQUANT) &&
            (cg.w2_qtype == NcQuantType::T3_2 || cg.w2_qtype == NcQuantType::U9_2 ||
             cg.w2_qtype == NcQuantType::T3_2_D || cg.w2_qtype == NcQuantType::U9_2_D);
        if (ternary_w2 && m.down_exps_hadamard_block > 0 && m.down_exps_hadamard_signs != nullptr) {
            cg.w2_hadamard_block = m.down_exps_hadamard_block;
            cg.w2_hadamard_signs = m.down_exps_hadamard_signs;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr,
                          bool capture_kernels_only = false) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
        if (!capture_kernels_only && m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }

        const bool single_d2h = (T <= 4 && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 256) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 512) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8);
        const bool tiered_fold_lat = (m.tiered_experts && m.up_exps_hadamard_block > 0);
        const float* d_up_signs = (m.up_exps_hadamard_block > 0) ? g.had_signs_for(L) : nullptr;
        if (m.up_exps_hadamard_block >= 32 && m.up_exps_hadamard_block <= 1024 &&
            (m.up_exps_hadamard_block & 31) == 0 && (L % m.up_exps_hadamard_block) == 0 && d_up_signs != nullptr) {
            nc_hadamard_bf16_to_f32_and_act_img(
                g.d_latent_in, d_latf, tiered_fold_lat ? g.d_moe_lat_q8 : nullptr,
                T, L, m.up_exps_hadamard_block, d_up_signs, g.stream);
        } else {
            uint8_t* lat_q8_out = ((T == 1 || m.tiered_experts) && m.is_kquant && !tiered_fold_lat)
                                  ? g.d_moe_lat_q8 : nullptr;
            nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out);
            if (m.up_exps_hadamard_block > 0) {
                if (d_up_signs) {
                    nc_hadamard_transform_f32_inplace(d_latf, T, L, m.up_exps_hadamard_block, d_up_signs, g.stream);
                }
                if (tiered_fold_lat) {
                    nc_quant_f32_to_act_img(d_latf, g.d_moe_lat_q8, T, L, g.stream);
                }
            }
        }

        if (!capture_kernels_only) {
            if (single_d2h) {
                cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, 512u + (size_t)T * (size_t)L * sizeof(float),
                                cudaMemcpyDeviceToHost, g.stream);
            } else {
                cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            }
            cudaEventRecord(g.ev_router, g.stream);
        }
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8);
        uint8_t* sh_q8 = (T == 1 && nc_qtype_is_kquant(m.shared_w2.qtype) && m.shared_w2.hadamard_block == 0) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + H2D descriptors
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan, bool lock_cpu_pool = false) {
        const int L = cfg.expert_latent_dim;
        const int I = (m.inter_dim > 0) ? m.inter_dim : cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        cudaEventSynchronize(g.ev_router);

        plan.cpu_groups.clear();
        plan.promote_candidates.clear();
        plan.vram_tc_descs.clear();
        plan.stream_batches.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_grp_pkt = false;
        plan.use_tc_prefill = (T >= 64 && g.has_bf16_tc && !m.is_kquant && !m.is_bf16 &&
                               g.d_moe_gather != nullptr && g.cur_deq_elems >= (size_t)I * (size_t)L);
        plan.cpu_pool_ptr = get_node_cpu_pool(m.host_numa_node);
        plan.active_cpu_pool = plan.cpu_pool_ptr ? plan.cpu_pool_ptr->pool.get() : cpu_pool.get();
        plan.active_cpu_busy = plan.cpu_pool_ptr ? &plan.cpu_pool_ptr->busy : &cpu_pool_busy;
        plan.active_cpu_mu   = plan.cpu_pool_ptr ? &plan.cpu_pool_ptr->mu : &cpu_pool_mu;
        if (T >= 256 && plan.cpu_pool_ptr && g.numa_part_count > 1 &&
            g.numa_part_idx >= 0 && g.numa_part_idx < (int)plan.cpu_pool_ptr->prefill_pools.size() &&
            plan.cpu_pool_ptr->prefill_pools[(size_t)g.numa_part_idx] &&
            plan.cpu_pool_ptr->prefill_pools[(size_t)g.numa_part_idx]->pool) {
            auto* sp = plan.cpu_pool_ptr->prefill_pools[(size_t)g.numa_part_idx].get();
            plan.active_cpu_pool = sp->pool.get();
            plan.active_cpu_busy = &sp->busy;
            plan.active_cpu_mu   = &sp->mu;
        } else if (T >= 256 && lock_cpu_pool && !plan.cpu_pool_ptr &&
                   g.gpu_slot_idx >= 0 && g.gpu_slot_idx < (int)global_prefill_pools.size() &&
                   global_prefill_pools[(size_t)g.gpu_slot_idx] &&
                   global_prefill_pools[(size_t)g.gpu_slot_idx]->pool) {
            auto* sp = global_prefill_pools[(size_t)g.gpu_slot_idx].get();
            plan.active_cpu_pool = sp->pool.get();
            plan.active_cpu_busy = &sp->busy;
            plan.active_cpu_mu   = &sp->mu;
        }
        plan.owns_cpu_pool_lock = false;
        plan.cpu_async_started = false;
        plan.d2d_promo_thresh = promote_thresh;
        plan.vram_tc_tok0 = 0;
        plan.vram_tc_tasks = 0;
        plan.vram_tc_ptr_off = 0;
        plan.vram_grp_tok0 = 0;
        plan.vram_grp_off = 0;
        plan.vram_grp_cnt = 0;

        const bool single_d2h = (T <= 4 && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 256) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 512) : g.h_latent_in;

        // Aged-LFU epoch decay (~every 256 tokens) keeps working set fresh without thrashing hot experts
        const uint32_t prev_epoch = m.token_tick >> 8;
        m.token_tick += (uint32_t)T;
        if ((m.token_tick >> 8) != prev_epoch) {
            for (int ei = 0; ei < E; ++ei) m.expert_hits[(size_t)ei] >>= 1;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.eprof_hits.size()) m.eprof_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                        hp->q1[gcnt] = (m.host_w1_qtype(e) == NcQuantType::U9_2_D) ? 1u : 0u;
                        hp->q2[gcnt] = (m.host_w2_qtype(e) == NcQuantType::U9_2_D) ? 1u : 0u;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    fill_cpu_expert_group(cg, m, e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::BF16) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            // STRATA_NC_ROUTE_PRED: host-only cross-layer expert prefetch hint for next MoE ordinal (100% lossless)
            if (route_pred_on && m.moe_ord >= 0 && m.moe_ord < (int)moe_ord_to_block.size()) {
                route_pred.note(m.moe_ord, h_tids, K, 0);
                if (m.moe_ord + 1 < (int)moe_ord_to_block.size()) {
                    route_pred.predict_next(m.moe_ord, nullptr, 0);
                    int pred_ids[8];
                    const int np = route_pred.top_m(std::min(K, 8), pred_ids, 0);
                    const auto& nx = blocks[(size_t)moe_ord_to_block[(size_t)(m.moe_ord + 1)]].moe;
                    const uint8_t* hbase = nx.host_arena.ptr;
                    if (hbase) {
                        for (int pi = 0; pi < np; ++pi) {
                            const int pe = pred_ids[pi];
                            if (pe < 0 || pe >= E || nx.expert_to_slot[(size_t)pe] >= 0) continue;
                            const auto& sl = nx.slices[(size_t)pe];
                            if (sl.nbytes == 0) continue;
                            const uint8_t* p1 = hbase + sl.w1_off;
                            const uint8_t* p2 = hbase + sl.w2_off;
#if defined(__GNUC__) || defined(__clang__)
                            __builtin_prefetch(p1, 0, 1);
                            __builtin_prefetch(p1 + 4096, 0, 1);
                            __builtin_prefetch(p2, 0, 1);
#else
                            (void)p1; (void)p2;
#endif
                        }
                    }
                }
            }
            // STRATA_NC_TOPICS_FILE: async EMA+IDF topic prior during early decode tokens (placement only)
            if (topic_worker && m.moe_ord >= 0 && m.moe_ord < (int)moe_ord_to_block.size() &&
                !slots.empty() && slots[0].pos < (int)maya::opt::topics::kLongPrompt) {
                const size_t tbase = (size_t)m.moe_ord * (size_t)E;
                for (int k = 0; k < K; ++k) {
                    const int e = h_tids[k];
                    if (e >= 0 && e < E && tbase + (size_t)e < topic_counts.size()) ++topic_counts[tbase + (size_t)e];
                }
                if (m.moe_ord + 1 == (int)moe_ord_to_block.size()) {
                    ++topic_toks;
                    if (topic_upd_idx < maya::opt::topics::kNumUpdates &&
                        topic_toks >= maya::opt::topics::kUpdateAt[topic_upd_idx]) {
                        ++topic_upd_idx;
                        topic_worker->post(topic_counts, topic_hist);
                    }
                    std::vector<float> tp;
                    if (topic_worker->take(tp) && tp.size() == moe_ord_to_block.size() * (size_t)E) {
                        for (size_t mo = 0; mo < moe_ord_to_block.size(); ++mo) {
                            auto& tm = blocks[(size_t)moe_ord_to_block[mo]].moe;
                            const size_t mb = mo * (size_t)E;
                            for (int e = 0; e < E; ++e) {
                                if (tp[mb + (size_t)e] > 0.35f && tm.expert_hits[(size_t)e] < 2u) {
                                    tm.expert_hits[(size_t)e] += 1u;
                                }
                            }
                        }
                    }
                }
            }
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            if (g.h2d_groups_pending) {
                cudaEventSynchronize(g.ev_h2d_groups);
                g.h2d_groups_pending = false;
            }
            if (peer.active() && peer.h2d_groups_pending) {
                cudaSetDevice(peer.dev_id);
                cudaEventSynchronize(peer.ev_h2d_groups);
                peer.h2d_groups_pending = false;
                cudaSetDevice(g.dev_id);
            }
            g.touched_experts.clear();
            int tier_gpu_tasks = 0;
            const int tier_cap = (m.tiered_experts && T > 1) ? (int)NC_TIER_GPU_TASK_CAP : INT_MAX;
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    m.expert_hits[(size_t)e]++;
                    if ((size_t)e < m.eprof_hits.size()) m.eprof_hits[(size_t)e]++;
                    const bool was_empty = g.gpu_buckets[(size_t)e].empty() &&
                                           g.cpu_buckets[(size_t)e].empty() &&
                                           (!peer.active() || g.peer_buckets[(size_t)e].empty());
                    if (was_empty) g.touched_experts.push_back(e);
                    const int actual_slot = m.expert_to_slot[(size_t)e];
                    int slot = actual_slot;
                    if (m.tiered_experts && T > 1) {
                        if (actual_slot >= 0 && tier_gpu_tasks < tier_cap) {
                            ++tier_gpu_tasks;
                        } else {
                            slot = -1;
                            if (actual_slot >= 0) m.slot_last_use[(size_t)actual_slot] = ++m.lru_clock;
                        }
                    }
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        g.gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        g.peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        g.cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::BF16)) {
                            // Frequency already incremented above for Aged-LFU parity across VRAM & host
                        }
                    }
                }
            }
            if ((int)g.touched_experts.size() <= 64) {
                std::sort(g.touched_experts.begin(), g.touched_experts.end());
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                !(m.tiered_experts && (T >= 32 || g.ws_on_tail))) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e : g.touched_experts) {
                    if (!g.cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT || m.slices[(size_t)e].fmt == ExpertFmt::BF16) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const size_t max_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            int tok_off = 0, grp_cnt = 0, ptr_off = 0, max_grp_c = 0;
            int p_tok_off = 0, p_grp_cnt = 0, p_max_grp_c = 0;

            if (plan.use_tc_prefill) {
                constexpr int TC_THRESH = 8;
                plan.vram_tc_tok0 = tok_off;
                plan.vram_tc_ptr_off = ptr_off;
                int vtc_local = 0;
                for (int e = 0; e < E; ++e) {
                    const auto& gb = g.gpu_buckets[(size_t)e];
                    if ((int)gb.size() >= TC_THRESH) {
                        int slot = m.expert_to_slot[(size_t)e];
                        int c = (int)gb.size();
                        GpuTcExpertDesc desc;
                        desc.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        desc.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        desc.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        desc.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        desc.tok_offset = vtc_local;
                        desc.count      = c;
                        plan.vram_tc_descs.push_back(desc);
                        for (int j = 0; j < c; ++j) {
                            g.h_task_tok[tok_off + j] = gb[j].first;
                            g.h_task_wt[tok_off + j]  = gb[j].second;
                        }
                        tok_off += c;
                        vtc_local += c;
                    }
                }
                plan.vram_tc_tasks = vtc_local;
                ptr_off += (int)plan.vram_tc_descs.size();

                plan.vram_grp_off = grp_cnt;
                plan.vram_grp_tok0 = tok_off;
                int vgrp_local = 0;
                int vgrp_max_c = 0;
                for (int e = 0; e < E; ++e) {
                    const auto& gb = g.gpu_buckets[(size_t)e];
                    if (!gb.empty() && (int)gb.size() < TC_THRESH) {
                        int slot = m.expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                            grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                            grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                            grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                            grp.tok_offset = vgrp_local;
                            grp.count      = c;
                            g.h_groups[grp_cnt++] = grp;
                            if (c > vgrp_max_c) vgrp_max_c = c;
                            if (c > max_grp_c) max_grp_c = c;
                            for (int j = 0; j < c; ++j) {
                                g.h_task_tok[tok_off + j] = gb[i + j].first;
                                g.h_task_wt[tok_off + j]  = gb[i + j].second;
                            }
                            tok_off += c;
                            vgrp_local += c;
                        }
                    }
                }
                plan.vram_grp_cnt = grp_cnt - plan.vram_grp_off;
                plan.vram_max_grp_cnt = vgrp_max_c;

                if (peer.active()) {
                    for (int e = 0; e < E; ++e) {
                        const auto& pb = g.peer_buckets[(size_t)e];
                        if (!pb.empty()) {
                            int pslot = m.peer_expert_to_slot[(size_t)e];
                            for (size_t i = 0; i < pb.size(); i += max_gpu_g) {
                                int c = (int)std::min<size_t>(max_gpu_g, pb.size() - i);
                                GpuExpertGroup grp;
                                grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                                grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                                grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                                grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                                grp.tok_offset = p_tok_off;
                                grp.count      = c;
                                peer.h_groups[p_grp_cnt++] = grp;
                                if (c > p_max_grp_c) p_max_grp_c = c;
                                for (int j = 0; j < c; ++j) {
                                    peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                    peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                                }
                                p_tok_off += c;
                            }
                        }
                    }
                }

                std::vector<std::pair<int, int>> cold_list;
                cold_list.reserve((size_t)E);
                int total_cold_tasks = 0;
                for (int e = 0; e < E; ++e) {
                    if (!g.cpu_buckets[(size_t)e].empty()) {
                        int c = (int)g.cpu_buckets[(size_t)e].size();
                        cold_list.push_back({c, e});
                        total_cold_tasks += c;
                    }
                }
                const bool can_stream_cold = (g.d_exp_stream != nullptr && m.eb.total() > 0 &&
                                              m.host_arena.get() != nullptr &&
                                              m.eb.total() <= g.exp_stream_slot_stride &&
                                              (m.host_arena.cuda_pinned || (g.h_exp_stream[0] != nullptr && g.h_exp_stream[1] != nullptr)));
                if (!can_stream_cold) {
                    for (const auto& kv : cold_list) {
                        int e = kv.second;
                        const auto& cb = g.cpu_buckets[(size_t)e];
                        for (size_t i = 0; i < cb.size(); i += NC_CPU_MAX_GROUP_TOKS) {
                            int c = (int)std::min<size_t>(NC_CPU_MAX_GROUP_TOKS, cb.size() - i);
                            CpuExpertGroup cg;
                            fill_cpu_expert_group(cg, m, e);
                            cg.count = c;
                            for (int j = 0; j < c; ++j) { cg.token_idx[j] = cb[i + j].first; cg.weight[j] = cb[i + j].second; }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                } else if (!cold_list.empty()) {
                    CpuMxfp4Pool* active_pool = plan.active_cpu_pool;
                    std::atomic<bool>& active_busy = *plan.active_cpu_busy;
                    static const int cpu_prefill_tmax = []() {
                        const char* e = std::getenv("STRATA_NC_CPU_PREFILL_T");
                        return e ? std::atoi(e) : 4096;
                    }();
                    static const int cpu_budget_div = []() {
                        const char* e = std::getenv("STRATA_NC_CPU_BUDGET_DIV");
                        int v = e ? std::atoi(e) : 6;
                        return std::max(1, v);
                    }();
                    static const int cpu_budget_max = []() {
                        const char* e = std::getenv("STRATA_NC_CPU_BUDGET_MAX");
                        int v = e ? std::atoi(e) : 900;
                        return std::max(1, v);
                    }();
                    static const int cpu_group_max = []() {
                        const char* e = std::getenv("STRATA_NC_CPU_GROUP_MAX");
                        int v = e ? std::atoi(e) : 64;
                        return std::max(1, v);
                    }();
                    bool take_cpu = (active_pool != nullptr) && (cpu_prefill_tmax > 0) && (T <= cpu_prefill_tmax);
                    if (take_cpu && lock_cpu_pool) {
                        take_cpu = !active_busy.exchange(true, std::memory_order_acquire);
                        if (take_cpu) plan.owns_cpu_pool_lock = true;
                    } else if (take_cpu && !overlap_cpu) {
                        take_cpu = false;
                    }

                    size_t stream_start_idx = 0;
                    if (take_cpu) {
                        std::sort(cold_list.begin(), cold_list.end(),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
                        const int cpu_budget = std::max(128, std::min(cpu_budget_max, total_cold_tasks / cpu_budget_div));
                        int cpu_taken = 0;
                        while (stream_start_idx < cold_list.size()) {
                            int c = cold_list[stream_start_idx].first;
                            int e = cold_list[stream_start_idx].second;
                            if (cpu_taken + c > cpu_budget && cpu_taken > 0) break;
                            if (c > cpu_group_max && cpu_taken == 0) break;
                            const auto& cb = g.cpu_buckets[(size_t)e];
                            for (size_t i = 0; i < cb.size(); i += NC_CPU_MAX_GROUP_TOKS) {
                                int ch = (int)std::min<size_t>(NC_CPU_MAX_GROUP_TOKS, cb.size() - i);
                                CpuExpertGroup cg;
                                fill_cpu_expert_group(cg, m, e);
                                cg.count = ch;
                                for (int j = 0; j < ch; ++j) { cg.token_idx[j] = cb[i + j].first; cg.weight[j] = cb[i + j].second; }
                                plan.cpu_groups.push_back(cg);
                            }
                            cpu_taken += c;
                            ++stream_start_idx;
                        }
                        if (plan.cpu_groups.empty() && plan.owns_cpu_pool_lock) {
                            active_busy.store(false, std::memory_order_release);
                            plan.owns_cpu_pool_lock = false;
                        }
                    }

                    if (stream_start_idx < cold_list.size()) {
                        std::sort(cold_list.begin() + (ptrdiff_t)stream_start_idx, cold_list.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                        for (size_t b0 = stream_start_idx; b0 < cold_list.size(); b0 += GpuCtx::STREAM_BATCH) {
                            size_t b1 = std::min<size_t>(cold_list.size(), b0 + GpuCtx::STREAM_BATCH);
                            int bi = (int)plan.stream_batches.size();
                            int rs = bi & 1;
                            const uint8_t* slot_base = g.d_exp_stream + (size_t)(rs * GpuCtx::STREAM_BATCH) * m.eb.total();

                            MoeDispatchPlan::StreamBatchPlan sb;
                            sb.exp_ids.reserve(b1 - b0);
                            for (size_t k = b0; k < b1; ++k) sb.exp_ids.push_back(cold_list[k].second);

                            sb.tc_tok0 = tok_off;
                            sb.tc_ptr_off = ptr_off;
                            int sb_tc_local = 0;
                            for (size_t j = 0; j < sb.exp_ids.size(); ++j) {
                                int e = sb.exp_ids[j];
                                const auto& cb = g.cpu_buckets[(size_t)e];
                                if ((int)cb.size() >= TC_THRESH) {
                                    const uint8_t* ep = slot_base + j * m.eb.total();
                                    GpuTcExpertDesc desc;
                                    desc.w1_packed  = ep;
                                    desc.w1_scale   = ep + m.eb.w1_packed;
                                    desc.w2_packed  = desc.w1_scale + m.eb.w1_scale;
                                    desc.w2_scale   = desc.w2_packed + m.eb.w2_packed;
                                    desc.tok_offset = sb_tc_local;
                                    desc.count      = (int)cb.size();
                                    sb.tc_descs.push_back(desc);
                                    for (size_t m_i = 0; m_i < cb.size(); ++m_i) {
                                        g.h_task_tok[tok_off + (int)m_i] = cb[m_i].first;
                                        g.h_task_wt[tok_off + (int)m_i]  = cb[m_i].second;
                                    }
                                    tok_off += (int)cb.size();
                                    sb_tc_local += (int)cb.size();
                                }
                            }
                            sb.tc_tasks = sb_tc_local;
                            ptr_off += (int)sb.tc_descs.size();

                            sb.grp_off = grp_cnt;
                            sb.grp_tok0 = tok_off;
                            int sb_grp_local = 0;
                            int sb_max_c = 0;
                            for (size_t j = 0; j < sb.exp_ids.size(); ++j) {
                                int e = sb.exp_ids[j];
                                const auto& cb = g.cpu_buckets[(size_t)e];
                                if ((int)cb.size() < TC_THRESH) {
                                    const uint8_t* ep = slot_base + j * m.eb.total();
                                    const uint8_t* w1p = ep;
                                    const uint8_t* w1s = ep + m.eb.w1_packed;
                                    const uint8_t* w2p = w1s + m.eb.w1_scale;
                                    const uint8_t* w2s = w2p + m.eb.w2_packed;
                                    for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                                        int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                                        GpuExpertGroup grp;
                                        grp.w1_packed = w1p; grp.w1_scale = w1s;
                                        grp.w2_packed = w2p; grp.w2_scale = w2s;
                                        grp.tok_offset = sb_grp_local;
                                        grp.count = c;
                                        g.h_groups[grp_cnt++] = grp;
                                        if (c > sb_max_c) sb_max_c = c;
                                        if (c > max_grp_c) max_grp_c = c;
                                        for (int m_i = 0; m_i < c; ++m_i) {
                                            g.h_task_tok[tok_off + m_i] = cb[i + (size_t)m_i].first;
                                            g.h_task_wt[tok_off + m_i]  = cb[i + (size_t)m_i].second;
                                        }
                                        tok_off += c;
                                        sb_grp_local += c;
                                    }
                                }
                            }
                            sb.grp_cnt = grp_cnt - sb.grp_off;
                            sb.max_grp_cnt = sb_max_c;
                            plan.stream_batches.push_back(std::move(sb));
                        }
                    }
                }
            } else {
                for (int e : g.touched_experts) {
                    const auto& gb = g.gpu_buckets[(size_t)e];
                    if (!gb.empty()) {
                        int slot = m.expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                            int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                            grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                            grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                            grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                            grp.tok_offset = tok_off;
                            grp.count      = c;
                            grp.q1 = (m.host_w1_qtype(e) == NcQuantType::U9_2_D) ? 1u : 0u;
                            grp.q2 = (m.host_w2_qtype(e) == NcQuantType::U9_2_D) ? 1u : 0u;
                            g.h_groups[grp_cnt++] = grp;
                            if (c > max_grp_c) max_grp_c = c;
                            for (int j = 0; j < c; ++j) {
                                g.h_task_tok[tok_off + j] = gb[i + j].first;
                                g.h_task_wt[tok_off + j]  = gb[i + j].second;
                            }
                            tok_off += c;
                        }
                    }
                    if (peer.active()) {
                        const auto& pb = g.peer_buckets[(size_t)e];
                        if (!pb.empty()) {
                            int pslot = m.peer_expert_to_slot[(size_t)e];
                            for (size_t i = 0; i < pb.size(); i += max_gpu_g) {
                                int c = (int)std::min<size_t>(max_gpu_g, pb.size() - i);
                                GpuExpertGroup grp;
                                grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                                grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                                grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                                grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                                grp.tok_offset = p_tok_off;
                                grp.count      = c;
                                peer.h_groups[p_grp_cnt++] = grp;
                                if (c > p_max_grp_c) p_max_grp_c = c;
                                for (int j = 0; j < c; ++j) {
                                    peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                    peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                                }
                                p_tok_off += c;
                            }
                        }
                    }
                    const auto& cb = g.cpu_buckets[(size_t)e];
                    if (!cb.empty()) {
                        for (size_t i = 0; i < cb.size(); i += NC_CPU_MAX_GROUP_TOKS) {
                            int c = (int)std::min<size_t>(NC_CPU_MAX_GROUP_TOKS, cb.size() - i);
                            CpuExpertGroup cg;
                            fill_cpu_expert_group(cg, m, e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            for (int e : g.touched_experts) {
                g.gpu_buckets[(size_t)e].clear();
                if (peer.active()) g.peer_buckets[(size_t)e].clear();
                g.cpu_buckets[(size_t)e].clear();
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.max_gpu_group_cnt = (max_grp_c > 0) ? max_grp_c : 8;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            plan.max_peer_group_cnt = (p_max_grp_c > 0) ? p_max_grp_c : 8;
            if (!plan.use_tc_prefill && grp_cnt > 0 && grp_cnt <= GpuGroupPacket::MAX_G &&
                tok_off > 0 && tok_off <= GpuGroupPacket::MAX_T &&
                g.d_grp_pkt != nullptr && g.h_grp_pkt != nullptr) {
                const int gp_slot = g.grp_pkt_cur;
                g.grp_pkt_cur = (gp_slot + 1) % GpuCtx::GRP_PKT_RING;
                GpuGroupPacket* hp = g.h_grp_pkt + gp_slot;
                std::memcpy(hp->tok_idx, g.h_task_tok, (size_t)tok_off * sizeof(int32_t));
                std::memcpy(hp->weights, g.h_task_wt, (size_t)tok_off * sizeof(float));
                std::memcpy(hp->groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup));
                const size_t pkt_bytes = offsetof(GpuGroupPacket, groups) + (size_t)grp_cnt * sizeof(GpuExpertGroup);
                cudaMemcpyAsync(g.d_grp_pkt + gp_slot, hp, pkt_bytes, cudaMemcpyHostToDevice, g.stream);
                plan.use_grp_pkt = true;
                plan.grp_pkt_slot = gp_slot;
            } else {
                if (grp_cnt > 0) {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                }
                if (tok_off > 0) {
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
                if (grp_cnt > 0 || tok_off > 0) {
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            for (int i = 0; i < n_lat; ++i) dst_bf16[i] = host_f32_to_bf16(h_latf[i]);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, I, cfg.clamp_scale, peer.stream);
                } else if (m.is_bf16) {
                    nc_bf16_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, I, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, I, cfg.clamp_scale, peer.stream);
                }
            } else {
                cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                peer.h2d_groups_pending = true;
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        peer.d_groups, plan.n_peer_groups, plan.n_peer_tasks,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, I, cfg.clamp_scale, peer.stream);
                } else if (m.is_bf16) {
                    nc_bf16_experts_gpu_grouped(
                        peer.d_latent_in, peer.d_groups, plan.n_peer_groups, plan.n_peer_tasks,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                        L, I, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, peer.d_groups, plan.n_peer_groups,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                        L, I, cfg.clamp_scale, peer.stream,
                        plan.max_peer_group_cnt);
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty()) {
            CpuMxfp4Pool* active_pool = plan.active_cpu_pool;
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (active_pool && (overlap_cpu || plan.owns_cpu_pool_lock)) {
                active_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                                h_latf, h_cpu, T, L,
                                                I, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts (TensorCore + zero-bubble H2D streaming in prefill), merge CPU cold experts, latent RMSNorm -> up_proj
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan,
                           bool lock_cpu_pool = false, bool defer_up_proj = false) {
        const int L = cfg.expert_latent_dim;
        const int I = (m.inter_dim > 0) ? m.inter_dim : cfg.expert_hidden_dim;

        if (plan.use_tc_prefill) {
            auto tg0 = prof_detail ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof_detail) cudaStreamSynchronize(g.stream);

            const int gi_idx = [&]() {
                for (int k = 0; k < (int)gpus.size(); ++k) if (&gpus[(size_t)k] == &g) return k;
                return 0;
            }();
            double memcpy_acc_ms = 0.0;

            auto stage_batch = [&](int bi) {
                const auto& sb = plan.stream_batches[(size_t)bi];
                const int rs = bi & 1;
                cudaEventSynchronize(g.ev_exp_used[rs]);
                const size_t ebytes = m.eb.total();
                uint8_t* d_slot = g.d_exp_stream + (size_t)(rs * GpuCtx::STREAM_BATCH) * ebytes;
                if (m.host_arena.cuda_pinned) {
                    if (prof_detail) {
                        prof_pp_cold_bytes[(size_t)gi_idx].fetch_add(sb.exp_ids.size() * ebytes, std::memory_order_relaxed);
                    }
                    for (size_t j = 0; j < sb.exp_ids.size(); ++j) {
                        cudaMemcpyAsync(d_slot + j * ebytes, m.host_w1_p(sb.exp_ids[j]), ebytes,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    }
                } else {
                    auto tm0 = prof_detail ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    for (size_t j = 0; j < sb.exp_ids.size(); ++j) {
                        std::memcpy(g.h_exp_stream[rs] + j * ebytes, m.host_w1_p(sb.exp_ids[j]), ebytes);
                    }
                    if (prof_detail) {
                        memcpy_acc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                        prof_pp_cold_bytes[(size_t)gi_idx].fetch_add(sb.exp_ids.size() * ebytes, std::memory_order_relaxed);
                    }
                    cudaMemcpyAsync(d_slot, g.h_exp_stream[rs], sb.exp_ids.size() * ebytes,
                                    cudaMemcpyHostToDevice, g.copy_stream);
                }
                cudaEventRecord(g.ev_exp_h2d[rs], g.copy_stream);
            };

            const int task_cap = (int)(g.cur_moe_task_cap > 0 ? g.cur_moe_task_cap : (size_t)T * (size_t)cfg.num_experts_per_tok);
            auto run_tc_sliced = [&](const std::vector<GpuTcExpertDesc>& descs, int tok0, int ptr0) {
                size_t i0 = 0;
                std::vector<GpuTcExpertDesc> sub;
                while (i0 < descs.size()) {
                    sub.clear();
                    int base_tok = descs[i0].tok_offset;
                    int sum_t = 0;
                    size_t i1 = i0;
                    while (i1 < descs.size()) {
                        int c = descs[i1].count;
                        if (!sub.empty() && sum_t + c > task_cap) break;
                        GpuTcExpertDesc d = descs[i1];
                        d.tok_offset -= base_tok;
                        sub.push_back(d);
                        sum_t += c;
                        ++i1;
                    }
                    const int p0 = ptr0 + (int)i0;
                    nc_mxfp4_experts_gpu_tc(
                        g.cublas, g.d_latent_in,
                        sub.data(), (int)sub.size(),
                        g.d_task_tok + tok0 + base_tok, g.d_task_wt + tok0 + base_tok, sum_t,
                        g.d_moe_gather, g.d_moe_inter, g.d_fp8_deq, g.cur_deq_elems,
                        g.h_w1_ptrs + p0, g.h_s1_ptrs + p0,
                        g.h_w2_ptrs + p0, g.h_s2_ptrs + p0,
                        g.d_w1_ptrs + p0, g.d_s1_ptrs + p0,
                        g.d_w2_ptrs + p0, g.d_s2_ptrs + p0,
                        g.d_latent_accum, L, I, cfg.clamp_scale, g.stream);
                    i0 = i1;
                }
            };

            const int n_sb = (int)plan.stream_batches.size();
            int d2d_promoted = 0;
            static const int d2d_promo_env = []() {
                const char* e = std::getenv("STRATA_NC_D2D_PROMO_MAX");
                int v = e ? std::atoi(e) : 16;
                return std::max(0, v);
            }();
            const int d2d_max_promo = (!m.pinned_mxfp4_no_host && !m.promo_in_flight && m.active_vram_slots > 0 &&
                                       T >= 256 && plan.d2d_promo_thresh > 0) ? d2d_promo_env : 0;

            auto launch_stream_batch = [&](int bi) {
                const auto& sb = plan.stream_batches[(size_t)bi];
                const int rs = bi & 1;
                cudaStreamWaitEvent(g.stream, g.ev_exp_h2d[rs], 0);
                if (!sb.tc_descs.empty()) {
                    run_tc_sliced(sb.tc_descs, sb.tc_tok0, sb.tc_ptr_off);
                }
                if (sb.grp_cnt > 0) {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_groups + sb.grp_off, sb.grp_cnt,
                        g.d_task_tok + sb.grp_tok0, g.d_task_wt + sb.grp_tok0, g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, sb.max_grp_cnt > 0 ? sb.max_grp_cnt : 8);
                }
                if (d2d_promoted < d2d_max_promo) {
                    const size_t ebytes = m.eb.total();
                    const uint8_t* d_slot = g.d_exp_stream + (size_t)(rs * GpuCtx::STREAM_BATCH) * ebytes;
                    for (size_t j = 0; j < sb.exp_ids.size() && d2d_promoted < d2d_max_promo; ++j) {
                        int cand = sb.exp_ids[j];
                        if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                        if ((int)m.expert_hits[(size_t)cand] < plan.d2d_promo_thresh) continue;
                        int victim_slot = -1;
                        uint32_t best_freq = UINT32_MAX;
                        uint64_t best_ts = UINT64_MAX;
                        for (int sl = 0; sl < m.active_vram_slots; ++sl) {
                            int old_cand = m.slot_to_expert[(size_t)sl];
                            if (old_cand >= 0 && m.slot_last_use[(size_t)sl] <= plan.pre_chunk_lru) {
                                uint32_t f = m.expert_hits[(size_t)old_cand];
                                uint64_t ts = m.slot_last_use[(size_t)sl];
                                if (f < best_freq || (f == best_freq && ts < best_ts)) {
                                    best_freq = f;
                                    best_ts = ts;
                                    victim_slot = sl;
                                }
                            }
                        }
                        if (victim_slot < 0 || m.expert_hits[(size_t)cand] < best_freq + 1u) continue;
                        int old_e = m.slot_to_expert[(size_t)victim_slot];
                        if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                        m.slot_to_expert[(size_t)victim_slot] = cand;
                        m.expert_to_slot[(size_t)cand] = victim_slot;
                        m.slot_last_use[(size_t)victim_slot] = ++m.lru_clock;
                        cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb), d_slot + j * ebytes,
                                        ebytes, cudaMemcpyDeviceToDevice, g.stream);
                        stats.lru_promotions++;
                        d2d_promoted++;
                    }
                }
                cudaEventRecord(g.ev_exp_used[rs], g.stream);
            };
            if (n_sb > 0) {
                if (g.ev_mixer_done && g.copy_stream) cudaStreamWaitEvent(g.copy_stream, g.ev_mixer_done, 0);
                stage_batch(0);
            }

            auto tv0 = prof_detail ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!plan.vram_tc_descs.empty()) {
                run_tc_sliced(plan.vram_tc_descs, plan.vram_tc_tok0, plan.vram_tc_ptr_off);
            }
            if (plan.vram_grp_cnt > 0) {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_groups + plan.vram_grp_off, plan.vram_grp_cnt,
                    g.d_task_tok + plan.vram_grp_tok0, g.d_task_wt + plan.vram_grp_tok0, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream, plan.vram_max_grp_cnt > 0 ? plan.vram_max_grp_cnt : 8);
            }
            if (prof_detail) {
                cudaStreamSynchronize(g.stream);
                double vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                prof_pp_vram_tc_ms[(size_t)gi_idx].store(prof_pp_vram_tc_ms[(size_t)gi_idx].load(std::memory_order_relaxed) + vms, std::memory_order_relaxed);
            }

            auto ts0 = prof_detail ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (n_sb > 0) {
                launch_stream_batch(0);
                if (n_sb > 1) {
                    stage_batch(1);
                    launch_stream_batch(1);
                }
                for (int bi = 2; bi < n_sb; ++bi) {
                    stage_batch(bi);
                    launch_stream_batch(bi);
                }
            }

            if (d2d_promoted > 0) plan.promote_candidates.clear();
            if (plan.n_gpu_groups > 0 || !plan.vram_tc_descs.empty() || n_sb > 0) {
                cudaEventRecord(g.ev_h2d_groups, g.stream);
                g.h2d_groups_pending = true;
            }
            if (prof_detail) {
                cudaStreamSynchronize(g.stream);
                double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                prof_pp_stream_ms[(size_t)gi_idx].store(prof_pp_stream_ms[(size_t)gi_idx].load(std::memory_order_relaxed) + sms, std::memory_order_relaxed);
                prof_pp_memcpy_ms[(size_t)gi_idx].store(prof_pp_memcpy_ms[(size_t)gi_idx].load(std::memory_order_relaxed) + memcpy_acc_ms, std::memory_order_relaxed);
                prof_pp_gmoe_ms.store(prof_pp_gmoe_ms.load(std::memory_order_relaxed) + gms, std::memory_order_relaxed);
            }
        } else if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dp_grps = plan.use_grp_pkt ? g.d_grp_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dp_gtk  = plan.use_grp_pkt ? g.d_grp_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_gwt  = plan.use_grp_pkt ? g.d_grp_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.tiered_experts) {
                const float* d_down_signs = (m.down_exps_hadamard_block > 1)
                    ? g.had_signs_for(I) : nullptr;
                if (!plan.use_grouped_gpu) {
                    const uint8_t* dq1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].q1 : nullptr;
                    const uint8_t* dq2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].q2 : nullptr;
                    nc_tier_experts_gpu_batched(
                        g.d_latent_in, T, dp_w1, dp_w2, dq1, dq2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        m.down_exps_hadamard_block, d_down_signs,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    if (prof_enabled && T > 1) {
                        cudaStreamSynchronize(g.stream);
                        auto tg0 = std::chrono::steady_clock::now();
                        nc_tier_experts_gpu_grouped(
                            g.d_moe_lat_q8, dp_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                            dp_gtk, dp_gwt, g.d_moe_inter,
                            g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale,
                            m.down_exps_hadamard_block, d_down_signs, g.stream, plan.max_gpu_group_cnt);
                        cudaStreamSynchronize(g.stream);
                        double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                        prof_pp_gmoe_ms.store(prof_pp_gmoe_ms.load(std::memory_order_relaxed) + gms, std::memory_order_relaxed);
                    } else {
                        nc_tier_experts_gpu_grouped(
                            g.d_moe_lat_q8, dp_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                            dp_gtk, dp_gwt, g.d_moe_inter,
                            g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                            L, I, cfg.clamp_scale,
                            m.down_exps_hadamard_block, d_down_signs, g.stream, plan.max_gpu_group_cnt);
                    }
                }
            } else if (m.is_bf16) {
                if (!plan.use_grouped_gpu) {
                    nc_bf16_experts_gpu_batched(
                        g.d_latent_in, dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_bf16_experts_gpu_grouped(
                        g.d_latent_in, dp_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dp_gtk, dp_gwt, g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dp_gtk, dp_gwt, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream, (T == 1));
            } else {
                if (prof_enabled && T > 1) {
                    cudaStreamSynchronize(g.stream);
                    auto tg0 = std::chrono::steady_clock::now();
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, dp_grps, plan.n_gpu_groups,
                        dp_gtk, dp_gwt, g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, plan.max_gpu_group_cnt);
                    cudaStreamSynchronize(g.stream);
                    double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                    prof_pp_gmoe_ms.store(prof_pp_gmoe_ms.load(std::memory_order_relaxed) + gms, std::memory_order_relaxed);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, dp_grps, plan.n_gpu_groups,
                        dp_gtk, dp_gwt, g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, plan.max_gpu_group_cnt);
                }
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            CpuMxfp4Pool* active_pool = plan.active_cpu_pool;
            std::mutex& active_mu = *plan.active_cpu_mu;
            std::atomic<bool>& active_busy = *plan.active_cpu_busy;
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            auto tc0 = prof_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (plan.cpu_async_started) {
                // Kick the CUDA pushbuffer immediately so GPU MoE kernels execute concurrently while host waits on CPU pool.
                (void)cudaStreamQuery(g.stream);
                active_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else if (active_pool) {
                const float* h_lat_sync = (T <= 4 && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr)
                                        ? reinterpret_cast<const float*>(g.h_router_d2h + 512) : g.h_latent_in;
                auto run_local = [&]() {
                    // Always run via pinned async_thread_ so tid=0 uses its dedicated physical core
                    // and never collides with 1-to-1 pinned worker threads during prefill or sync fallback.
                    active_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                                    h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
                    active_pool->wait_groups_async();
                };
                if (lock_cpu_pool) {
                    std::lock_guard<std::mutex> lk(active_mu);
                    run_local();
                } else {
                    run_local();
                }
            }
            if (plan.owns_cpu_pool_lock) {
                active_busy.store(false, std::memory_order_release);
                plan.owns_cpu_pool_lock = false;
            }
            if (prof_enabled) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                if (T == 1) prof_cpu_wait_ms += ms;
                else prof_pp_cpu_ms.store(prof_pp_cpu_ms.load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        if (!defer_up_proj) {
            uint8_t* lat_q8 = (T == 1 && nc_qtype_is_kquant(m.up_proj.qtype) && m.up_proj.hadamard_block == 0) ? g.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8);
        }

        // Async non-blocking Aged-LFU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 24 ? (m.lru_clock - 24) : 0);
            const uint32_t min_beat = (T >= 32) ? 1u : 2u;
            static const int promo_budget_env = []() {
                const char* e = std::getenv("STRATA_NC_PROMO_BUDGET");
                return e ? std::max(0, std::atoi(e)) : -1;
            }();
            static const int promo_per_layer_env = []() {
                const char* e = std::getenv("STRATA_NC_PROMO_PER_LAYER");
                return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
            }();
            // Non-tiered (e.g. Nano-95B): 1/layer/step (high VRAM hit, rare misses).
            // Tiered (e.g. Flash-422B): per-GPU step budget + 4-step per-layer cooldown keeps
            // promotions fair across all 36 layers & 4 independent PCIe links without thrashing.
            const bool promo_per_layer = (promo_per_layer_env >= 0) ? (promo_per_layer_env != 0) : !m.tiered_experts;
            const int promo_budget_t1 = (promo_budget_env >= 0)
                ? promo_budget_env
                : (m.tiered_experts ? (m.host_arena.cuda_pinned ? 2 : 1) : 1);
            const uint64_t cur_step = decode_step_seq.load(std::memory_order_relaxed);
            const bool cooldown_ok = !m.tiered_experts || T >= 32 || promo_per_layer ||
                                     (m.last_promo_step == 0) || (cur_step >= m.last_promo_step + 4u);
            int launched = 0;
            for (int ci = 0; ci < max_b && cooldown_ok; ++ci) {
                const int promo_used = promo_per_layer
                    ? launched
                    : (m.tiered_experts ? g.decode_promos_this_step
                                        : decode_promos_this_step.load(std::memory_order_relaxed));
                if (T < 32 && promo_budget_t1 >= 0 && promo_used >= promo_budget_t1) {
                    break;
                }
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (!m.host_arena.cuda_pinned &&
                    (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess)) {
                    break;
                }
                int victim_slot = -1;
                uint32_t best_freq = UINT32_MAX;
                uint64_t best_ts = UINT64_MAX;
                int sl_beg = 0, sl_end = m.active_vram_slots;
                if (m.tiered_split_pools) {
                    const bool cand_large = (cand < (int)m.expert_is_large.size() && m.expert_is_large[(size_t)cand] != 0);
                    sl_beg = cand_large ? 0 : m.u9_slots;
                    sl_end = cand_large ? m.u9_slots : m.active_vram_slots;
                }
                for (int sl = sl_beg; sl < sl_end; ++sl) {
                    int old_cand = m.slot_to_expert[(size_t)sl];
                    if (old_cand >= 0 && m.slot_last_use[(size_t)sl] <= safe_ts_cap) {
                        uint32_t f = m.expert_hits[(size_t)old_cand];
                        uint64_t ts = m.slot_last_use[(size_t)sl];
                        if (f < best_freq || (f == best_freq && ts < best_ts)) {
                            best_freq = f;
                            best_ts = ts;
                            victim_slot = sl;
                        }
                    }
                }
                if (victim_slot < 0 || m.expert_hits[(size_t)cand] < best_freq + min_beat) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                uint8_t* slot_dst = m.gpu_slot_base(victim_slot, m.eb);
                const size_t slot_w1_off = m.gpu_slot_w1_packed(victim_slot);
                const size_t slot_tot_b  = m.gpu_slot_total(victim_slot);
                if (m.host_arena.cuda_pinned) {
                    if (m.tiered_experts) {
                        const auto& sl = m.slices[(size_t)cand];
                        cudaMemcpyAsync(slot_dst, m.host_arena.get() + sl.w1_off, sl.dec1,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                        cudaMemcpyAsync(slot_dst + slot_w1_off, m.host_arena.get() + sl.w2_off, sl.dec2,
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    } else {
                        cudaMemcpyAsync(slot_dst, m.host_w1_p(cand), m.eb.total(),
                                        cudaMemcpyHostToDevice, g.copy_stream);
                    }
                } else {
                    if (m.tiered_experts) {
                        const auto& sl = m.slices[(size_t)cand];
                        std::memcpy(g.h_promo_ring[ri], m.host_arena.get() + sl.w1_off, sl.dec1);
                        std::memcpy(g.h_promo_ring[ri] + slot_w1_off, m.host_arena.get() + sl.w2_off, sl.dec2);
                    } else {
                        std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                    }
                    cudaMemcpyAsync(slot_dst, g.h_promo_ring[ri], slot_tot_b,
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                    g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                }
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                ++launched;
                if (T < 32) {
                    decode_promos_this_step.fetch_add(1, std::memory_order_relaxed);
                    g.decode_promos_this_step++;
                    m.last_promo_step = cur_step;
                }
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       const uint16_t* const* emb_overrides = nullptr,
                       int* slot_mtp_pos_ptr = nullptr,
                       const int32_t* d_bt = nullptr) {
        if (T <= 0) return;
        int& mpos = slot_mtp_pos_ptr ? *slot_mtp_pos_ptr : mtp.pos;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage, emb_overrides);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        // Prefill / suffix-verify KV catch-up passes out_h=nullptr: only the MTP DSA KV cache is
        // needed, so skip the MTP router/MoE/shared FFN + residual/norm work entirely (saves ~6.8 GiB
        // cold-expert streaming per prefill chunk and all MTP FFN compute).
        const bool kv_only = (out_h == nullptr);
        if (has_sc && !kv_only) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, mpos, T, nullptr, d_bt);
        if (kv_only) {
            mpos += T;
            m.pos = mpos;
            return;
        }
        // MTP shortcut MoE queues its router before the DSA mixer, so ev_router can complete
        // while DSA kernels are still pending. Record ev_mixer_done here so finish_moe_routed's
        // copy_stream expert staging (which aliases the mixer phase arena) waits for DSA to finish.
        if (gl.ev_mixer_done && gl.copy_stream) cudaEventRecord(gl.ev_mixer_done, gl.stream);
        mpos += T;
        m.pos = mpos;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    // Batched MTP layer forward across N distinct slots (one row per slot) using paged per-slot
    // DSA cache positions and per-row previous hidden states. Used for concurrent-slot MTP sync/drafting.
    void run_mtp_forward_multi(GpuCtx& gl, const NcConfig& cfg,
                               const int* tok_ids,
                               const __nv_bfloat16* const* prev_h_ptrs,
                               const int32_t* h_slots, const int32_t* h_pos, const int32_t* h_phys,
                               int N, __nv_bfloat16* out_h,
                               bool overlap_cpu, int promote_thresh, NcStats& stats) {
        if (N <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, N, H, cfg.vocab_size, h_emb_stage, nullptr);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)N * H * 2, cudaMemcpyHostToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, N, H, cfg.norm_eps, gl.stream);
        for (int i = 0; i < N; ++i) {
            nc_rmsnorm_bf16(prev_h_ptrs[i], m.norm_h, gl.d_ffn_in + (size_t)i * (size_t)H,
                            1, H, cfg.norm_eps, gl.stream);
        }
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, N, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, N, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)N * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, N, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, N, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, N);
        }
        upload_batch_meta(gl, N, h_slots, h_pos, h_phys);
        int max_kv_all = 0;
        for (int i = 0; i < N; ++i) max_kv_all = std::max(max_kv_all, h_pos[i] + 1);
        run_dsa_mixer_batch_paged(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out,
                                  N, max_kv_all, nullptr, h_pos);
        if (gl.ev_mixer_done && gl.copy_stream) cudaEventRecord(gl.ev_mixer_done, gl.stream);

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)N * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, N, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, N);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, N);
        sync_and_dispatch_moe(gl, m.moe, cfg, N, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, N, stats, plan);
        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)N * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)N * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, N, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      const uint16_t* emb_override = nullptr,
                      int* slot_mtp_pos = nullptr, const int32_t* d_bt = nullptr) {
        const uint16_t* ov[1] = { emb_override };
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats,
                      emb_override ? ov : nullptr, slot_mtp_pos, d_bt);
    }

    bool extract_and_build_dists(GpuCtx& gl, const NcConfig& cfg, int rows,
                                 float temp, float top_p, float min_p, int top_k,
                                 std::vector<NcProbDist>& out, std::string& err,
                                 int vocab_override = 0) {
        out.assign((size_t)rows, NcProbDist{});
        if (rows <= 0) return true;
        const int V = (vocab_override > 0 && vocab_override <= cfg.vocab_size) ? vocab_override : cfg.vocab_size;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (temp <= 0.0f) {
            for (int r = 0; r < rows; ++r) {
                nc_argmax_f32(gl.d_logits + (size_t)r * (size_t)V, V,
                              gl.d_argmax_id + r, gl.d_argmax_val + r, gl.stream);
            }
            std::vector<int32_t> ids((size_t)rows);
            NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_argmax_id, (size_t)rows * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            for (int r = 0; r < rows; ++r) {
                out[(size_t)r].ids.assign(1, ids[(size_t)r]);
                out[(size_t)r].probs.assign(1, 1.0);
                out[(size_t)r].greedy_id = ids[(size_t)r];
                out[(size_t)r].top_prob = 1.0f;
            }
            return true;
        }

        const float cut_delta = (min_p > 0.0f && min_p < 1.0f) ? (temp * std::log(min_p)) : -1e30f;
        const int mc = GpuCtx::MAX_VERIFY_CANDS;
        nc_extract_candidates_f32(gl.d_logits, rows, V, cut_delta, mc,
                                  gl.d_cand_ids, gl.d_cand_vals, gl.d_cand_cnt, gl.d_cand_max_l, gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_cnt,   gl.d_cand_cnt,   (size_t)rows * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_max_l, gl.d_cand_max_l, (size_t)rows * sizeof(float),   cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_ids,   gl.d_cand_ids,   (size_t)rows * mc * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_vals,  gl.d_cand_vals,  (size_t)rows * mc * sizeof(float),   cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        std::vector<NcCand> cands;
        for (int r = 0; r < rows; ++r) {
            const int cnt = gl.h_cand_cnt[r];
            if (cnt > 0 && cnt <= mc) {
                cands.resize((size_t)cnt);
                const int32_t* ri = gl.h_cand_ids  + (size_t)r * mc;
                const float*   rv = gl.h_cand_vals + (size_t)r * mc;
                for (int i = 0; i < cnt; ++i) cands[(size_t)i] = {ri[i], rv[i]};
                nc_build_dist_from_cands(cands, gl.h_cand_max_l[r], temp, top_p, top_k, out[(size_t)r]);
            } else {
                const size_t vbytes = (size_t)V * sizeof(float);
                if (gl.h_logits_pinned) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_logits_pinned, gl.d_logits + (size_t)r * (size_t)V,
                                                  vbytes, cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    nc_build_dist_from_logits(gl.h_logits_pinned, V, temp, top_p, min_p, top_k, out[(size_t)r]);
                } else {
                    std::vector<float> tmp((size_t)V);
                    NC_CUDA_CHECK(cudaMemcpy(tmp.data(), gl.d_logits + (size_t)r * (size_t)V,
                                             vbytes, cudaMemcpyDeviceToHost));
                    nc_build_dist_from_logits(tmp.data(), V, temp, top_p, min_p, top_k, out[(size_t)r]);
                }
            }
        }
        return true;
    }

    bool extract_dists_for_rows(GpuCtx& gl, const NcConfig& cfg,
                                const int* item_idx, int rows,
                                const std::vector<NcBatchStepItem>& items,
                                std::vector<NcProbDist>& out, std::string& err,
                                int vocab_override = 0) {
        out.assign((size_t)std::max(0, rows), NcProbDist{});
        if (rows <= 0) return true;
        const int V = (vocab_override > 0 && vocab_override <= cfg.vocab_size) ? vocab_override : cfg.vocab_size;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

        bool all_greedy = true;
        bool all_same_stoch = true;
        const auto& it0 = items[(size_t)item_idx[0]];
        for (int r = 0; r < rows; ++r) {
            const auto& it = items[(size_t)item_idx[r]];
            if (it.temp > 0.0f) all_greedy = false;
            else all_same_stoch = false;
            if (it.temp != it0.temp || it.top_p != it0.top_p ||
                it.min_p != it0.min_p || it.top_k != it0.top_k) {
                all_same_stoch = false;
            }
        }
        if (all_greedy) {
            return extract_and_build_dists(gl, cfg, rows, 0.0f, 1.0f, 0.0f, 0, out, err, V);
        }
        if (all_same_stoch) {
            return extract_and_build_dists(gl, cfg, rows, it0.temp, it0.top_p, it0.min_p, it0.top_k, out, err, V);
        }

        const int mc = GpuCtx::MAX_VERIFY_CANDS;
        for (int r = 0; r < rows; ++r) {
            const auto& it = items[(size_t)item_idx[r]];
            const float* row_logits = gl.d_logits + (size_t)r * (size_t)V;
            if (it.temp <= 0.0f) {
                nc_argmax_f32(row_logits, V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                int32_t gid = 0;
                NC_CUDA_CHECK(cudaMemcpyAsync(&gid, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                out[(size_t)r].ids.assign(1, gid);
                out[(size_t)r].probs.assign(1, 1.0);
                out[(size_t)r].greedy_id = gid;
                out[(size_t)r].top_prob = 1.0f;
                continue;
            }
            const float cut_delta = (it.min_p > 0.0f && it.min_p < 1.0f) ? (it.temp * std::log(it.min_p)) : -1e30f;
            nc_extract_candidates_f32(row_logits, 1, V, cut_delta, mc,
                                      gl.d_cand_ids, gl.d_cand_vals, gl.d_cand_cnt, gl.d_cand_max_l, gl.stream);
            int32_t cnt = 0;
            float max_l = 0.0f;
            NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(&max_l, gl.d_cand_max_l, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            if (cnt > 0 && cnt <= mc) {
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_ids, gl.d_cand_ids, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_cand_vals, gl.d_cand_vals, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                std::vector<NcCand> cands((size_t)cnt);
                for (int i = 0; i < cnt; ++i) cands[(size_t)i] = {gl.h_cand_ids[i], gl.h_cand_vals[i]};
                nc_build_dist_from_cands(cands, max_l, it.temp, it.top_p, it.top_k, out[(size_t)r]);
            } else {
                const size_t vbytes = (size_t)V * sizeof(float);
                if (gl.h_logits_pinned) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_logits_pinned, row_logits, vbytes, cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    nc_build_dist_from_logits(gl.h_logits_pinned, V, it.temp, it.top_p, it.min_p, it.top_k, out[(size_t)r]);
                } else {
                    std::vector<float> tmp((size_t)V);
                    NC_CUDA_CHECK(cudaMemcpy(tmp.data(), row_logits, vbytes, cudaMemcpyDeviceToHost));
                    nc_build_dist_from_logits(tmp.data(), V, it.temp, it.top_p, it.min_p, it.top_k, out[(size_t)r]);
                }
            }
        }
        return true;
    }

    bool sample_batch_logits(GpuCtx& gl, const NcConfig& cfg, const std::vector<NcBatchStepItem>& items,
                             std::vector<int>& out_tokens, std::string& err) {
        const int B = (int)items.size();
        out_tokens.assign((size_t)B, 0);
        if (B <= 0) return true;
        std::vector<int> idxs((size_t)B);
        for (int i = 0; i < B; ++i) idxs[(size_t)i] = i;
        std::vector<NcProbDist> dists;
        if (!extract_dists_for_rows(gl, cfg, idxs.data(), B, items, dists, err)) return false;
        for (int i = 0; i < B; ++i) {
            out_tokens[(size_t)i] = (items[(size_t)i].temp > 0.0f && items[(size_t)i].rng)
                ? nc_sample_from_dist(dists[(size_t)i], *items[(size_t)i].rng)
                : dists[(size_t)i].greedy_id;
        }
        return true;
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    impl_->save_expert_profile_if_ready(opts_, cfg_.num_blocks(), cfg_.num_experts, true, false);
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
        auto destroy_ge = [&](cudaGraphExec_t& ge) {
            if (ge) {
                cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
                cudaGraphExecDestroy(ge);
                ge = nullptr;
            }
        };
        destroy_ge(bw.graph_router_t1);
        for (auto& ge : bw.graph_gdp_shared_t1) destroy_ge(ge);
        bw.graph_gdp_shared_t1.clear();
        for (auto& ge : bw.graph_dense_t1) destroy_ge(ge);
        bw.graph_dense_t1.clear();
        for (auto& ge : bw.graph_gdp_none_t1) destroy_ge(ge);
        bw.graph_gdp_none_t1.clear();
        destroy_ge(bw.graph_dsa_shared_t1);
        destroy_ge(bw.graph_moe_up_t1);
        for (int vi = 0; vi < BlockWeights::VERIFY_GRAPH_N; ++vi) {
            destroy_ge(bw.graph_router_tv[vi]);
            for (auto& ge : bw.graph_gdp_shared_tv[vi]) destroy_ge(ge);
            bw.graph_gdp_shared_tv[vi].clear();
            for (auto& ge : bw.graph_dense_tv[vi]) destroy_ge(ge);
            bw.graph_dense_tv[vi].clear();
            for (auto& ge : bw.graph_gdp_none_tv[vi]) destroy_ge(ge);
            bw.graph_gdp_none_tv[vi].clear();
            destroy_ge(bw.graph_dsa_shared_tv[vi]);
            destroy_ge(bw.graph_moe_up_tv[vi]);
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (size_t ti = 0; ti < impl_->df2_read_logits.size(); ++ti) {
        if (!impl_->df2_read_logits[ti]) continue;
        const int bidx = (ti < impl_->dflash2.cfg().target_layer_ids.size())
            ? impl_->dflash2.cfg().target_layer_ids[ti] : -1;
        if (bidx >= 0 && bidx < (int)impl_->blocks.size()) {
            const int gslot = impl_->blocks[(size_t)bidx].gpu_slot;
            if (gslot >= 0 && gslot < (int)impl_->gpus.size()) cudaSetDevice(impl_->gpus[(size_t)gslot].dev_id);
        }
        cudaFree(impl_->df2_read_logits[ti]);
    }
    impl_->df2_read_logits.clear();
    for (size_t ti = 0; ti < impl_->df2_norm_w_gpu.size(); ++ti) {
        if (!impl_->df2_norm_w_gpu[ti]) continue;
        const int bidx = (ti < impl_->dflash2.cfg().target_layer_ids.size())
            ? impl_->dflash2.cfg().target_layer_ids[ti] : -1;
        if (bidx >= 0 && bidx < (int)impl_->blocks.size()) {
            const int gslot = impl_->blocks[(size_t)bidx].gpu_slot;
            if (gslot >= 0 && gslot < (int)impl_->gpus.size()) cudaSetDevice(impl_->gpus[(size_t)gslot].dev_id);
        }
        cudaFree(impl_->df2_norm_w_gpu[ti]);
    }
    impl_->df2_norm_w_gpu.clear();
    impl_->dflash2.unload();
    impl_->df2_capture_taps = false;
    impl_->df2_pending_slot = -1;
    impl_->df2_pending_pos = -1;
    impl_->df2_pending_rows = 0;
    for (auto& a : impl_->bdf2_adapt) a = NcEngine::Impl::Bdf2AdaptState{};
    impl_->engram.reset();
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->vision.unload();
    impl_->slots.clear();
    impl_->free_kv_pages.clear();
    impl_->kv_page_ref.clear();
    impl_->swapped_slots.clear();
    impl_->kv_ckpts.clear();
    impl_->clear_prefix_checkpoints();
    impl_->num_slots = 1;
    impl_->kv_pool_tokens = 0;
    impl_->kv_pool_pages = 0;
    impl_->max_pages_per_slot = 0;
    impl_->spec_verify_limit = 0;
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->node_cpu_pools.clear();
    impl_->global_prefill_pools.clear();
    impl_->cpu_pool.reset();
    impl_->numa_ram_bytes.assign(impl_->numa_ram_bytes.size(), 0);
    impl_->numa_interleaved_bytes = 0;
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mtp_is_gguf = false;
    impl_->is_gguf = false;
    cur_pos_ = 0;
    cur_slot_ = 0;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
        if (opts.load_mtp && !opts.mtp_dir.empty()) {
            if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
                if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
                impl_->mtp_is_gguf = true;
                cfg_.has_mtp = (impl_->mtp_gguf.find("mtp_linear.weight") != nullptr ||
                                impl_->mtp_gguf.find("mtp_layers.0.ffn_up_exps.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
                if (!cfg_.has_mtp) {
                    err = "MTP GGUF is missing mtp_linear.weight: " + opts.mtp_dir;
                    return false;
                }
            } else {
                if (!impl_->st.open(opts.mtp_dir, err)) return false;
                impl_->mtp_is_gguf = false;
                NcConfig mtp_cfg;
                std::string mtp_cfg_err;
                if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                    cfg_.has_mtp = mtp_cfg.has_mtp;
                    cfg_.mtp_depth = mtp_cfg.mtp_depth;
                    cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                    cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                    cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
                } else {
                    cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                    cfg_.mtp_depth = 3;
                    cfg_.mtp_n_layers = 1;
                    cfg_.mtp_is_moe = true;
                    cfg_.mtp_shortcut_moe = true;
                }
            }
        }
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    impl_->init_and_load_expert_profile(opts, cfg_.num_blocks(), cfg_.num_experts);

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->init_numa_topology();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        g.gpu_slot_idx = i;
        g.numa_node = detect_gpu_numa_node(g.dev_id);
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_bridge, cudaEventDisableTiming));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    bool want_wht4 = opts.kv_wht4;
    if (const char* we = std::getenv("STRATA_NC_KV_WHT4"); we && *we && std::atoi(we) != 0) want_wht4 = true;
    impl_->kv_wht4_active = want_wht4 && (cfg_.head_dim == 256) && ((cfg_.n_heads & 15) == 0);
    impl_->kv_fp8_active = opts.kv_fp8 || impl_->kv_wht4_active;
    if (want_wht4 && !impl_->kv_wht4_active && !opts.quiet) {
        std::fprintf(stderr, "[nc] warning: --kv-wht4 requires head_dim==256 and n_heads%%16==0 (got %d, %d); falling back\n",
                     cfg_.head_dim, cfg_.n_heads);
    }
    impl_->dense_fp8_active = opts.dense_fp8;
    if (const char* ge = std::getenv("STRATA_NC_GRAPHS")) {
        impl_->use_t1_graphs = (std::atoi(ge) != 0);
    } else {
        impl_->use_t1_graphs = true;
    }
    const bool want_spec = (opts.spec_mode != "none");
    int verify_depth = 0;
    if (want_spec && opts.spec_mode != "mtp") {
        if (opts.lookup_max_t > 1) {
            verify_depth = std::max(verify_depth, std::min(15, opts.lookup_max_t - 1));
        }
        if (opts.spec_max_draft > 0) {
            verify_depth = std::max(verify_depth, std::min(15, opts.spec_max_draft));
        }
    }
    if (opts.load_mtp && cfg_.has_mtp && opts.mtp_depth > 0) {
        verify_depth = std::max(verify_depth, std::min(5, opts.mtp_depth));
    }
    NcDflash2Config df2_plan_cfg;
    const bool df2_plan_active = opts.load_dflash2 && !opts.dflash2_dir.empty();
    if (df2_plan_active) {
        const std::string df2_cfg_path = (std::filesystem::path(opts.dflash2_dir) / "config.json").string();
        if (!df2_plan_cfg.load_json(df2_cfg_path, err)) return false;
        const int df2_d = std::clamp(opts.dflash2_depth, 1, std::max(1, df2_plan_cfg.block_size - 1));
        verify_depth = std::max(verify_depth, df2_d);
    }
    const int eff_par = (opts.parallel_slots > 0) ? std::clamp(opts.parallel_slots, 1, 16) : 1;
    const int pool_toks_req = (opts.kv_pool_tokens > 0) ? opts.kv_pool_tokens : opts.max_ctx;
    const int kv_pool_pages = std::max(1, (pool_toks_req + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE);
    const int kv_pool_toks  = kv_pool_pages * Impl::KV_PAGE_SIZE;
    const int max_slot_pages = std::max(1, (opts.max_ctx + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE);

    impl_->num_slots = eff_par;
    impl_->kv_pool_tokens = kv_pool_toks;
    impl_->kv_pool_pages = kv_pool_pages;
    impl_->max_pages_per_slot = max_slot_pages;
    impl_->spec_verify_limit = (want_spec && verify_depth > 0) ? verify_depth : 0;
    impl_->perm_T = std::max((verify_depth > 0) ? (1 + verify_depth) : 1, eff_par);
    // Concurrent-slot greedy MTP verify records per-k GDP history for rollback up to 2 draft steps.
    // Opt-in only (STRATA_NC_BATCH_MTP=1) so default runs keep the smaller GDP history footprint.
    const bool batch_mtp_optin = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_MTP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool batch_df2_optin = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    const int batch_df2_depth_opt = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_DEPTH");
        int v = e ? std::atoi(e) : 3;
        return std::clamp(v, 1, 4);
    }();
    const int batch_df2_max_n_opt = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_MAX_N");
        int v = e ? std::atoi(e) : 3;
        return std::clamp(v, 1, 8);
    }();
    const int batch_df2_l4_opt = []() {
        const char* e = std::getenv("STRATA_NC_DF2_BATCH_L4_CTX");
        int v = e ? std::atoi(e) : 8192;
        return std::max(4096, v);
    }();
    impl_->gdp_hist_slots = impl_->perm_T;
    if (batch_mtp_optin && opts.load_mtp && cfg_.has_mtp && opts.mtp_depth >= 2) {
        impl_->gdp_hist_slots = std::max(impl_->gdp_hist_slots, 2 * eff_par);
    }
    if (df2_plan_active && batch_df2_optin && eff_par >= 2) {
        const int bd = std::min(batch_df2_depth_opt, std::max(1, df2_plan_cfg.block_size - 1));
        impl_->gdp_hist_slots = std::max(impl_->gdp_hist_slots, bd * eff_par);
    }
    impl_->borrow_enabled = opts.borrow;
    if (const char* pe = std::getenv("STRATA_NC_PROF")) {
        int pv = std::atoi(pe);
        impl_->prof_enabled = (pv != 0);
        impl_->prof_detail  = (pv >= 2);
    }
    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.drafter_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.act_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.free_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);
    placement_.vram_slots_total.assign((size_t)n_gpus, 0);
    placement_.borrow_gib.assign((size_t)n_gpus, 0.0);
    placement_.borrow_tail_slots.assign((size_t)n_gpus, 0);
    placement_.trained_ctx = cfg_.max_position_embeddings;
    placement_.max_parallel_slots = eff_par;
    placement_.kv_pool_tokens = kv_pool_toks;
    placement_.kv_page_size = Impl::KV_PAGE_SIZE;
    placement_.kv_fp8 = impl_->kv_fp8_active;
    placement_.kv_wht4 = impl_->kv_wht4_active;
    placement_.dense_fp8 = impl_->dense_fp8_active;
    placement_.borrow_enabled = opts.borrow;

    const bool draft_head_q4_opt = []() {
        const char* e = std::getenv("STRATA_NC_DRAFT_HEAD_Q4");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool mtp_plan_active = opts.load_mtp && (cfg_.has_mtp || !opts.mtp_dir.empty());
    const bool df2_fp8_plan = df2_plan_active && ((opts.dflash2_fp8 < 0) ? opts.dense_fp8 : (opts.dflash2_fp8 != 0));
    const bool df2_cb_q4_plan = df2_plan_active && ((opts.dflash2_cb_q4 < 0) ? df2_fp8_plan : (opts.dflash2_cb_q4 != 0));
    static const bool df2_w_q4_env = []() {
        const char* e = std::getenv("STRATA_NC_DF2_W_Q4");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool df2_w_q4_plan = df2_plan_active && df2_w_q4_env;
    const int df2_l4_plan = df2_plan_active
        ? std::min(opts.max_ctx, (opts.dflash2_l4_ctx > 0) ? std::max(df2_plan_cfg.sliding_window, opts.dflash2_l4_ctx)
                                                           : std::min(opts.max_ctx, 65536))
        : 0;
    const int df2_kv_slots_plan = df2_plan_active
        ? ((eff_par > 1 && batch_df2_optin) ? std::min(eff_par, batch_df2_max_n_opt) : 1)
        : 0;
    const double df2_fixed_res = df2_plan_active
        ? (double)nc_df2_estimate_vram_bytes(df2_plan_cfg, df2_fp8_plan, df2_cb_q4_plan, df2_l4_plan,
                                             df2_kv_slots_plan, batch_df2_l4_opt, df2_w_q4_plan)
        : 0.0;
    const int df2_shortlist_plan = [&]() {
        if (!df2_plan_active) return cfg_.vocab_size;
        const char* e = std::getenv("STRATA_NC_DF2_SHORTLIST_K");
        int k = (e != nullptr && *e != '\0') ? std::atoi(e) : 65536;
        if (k <= 0 || k >= cfg_.vocab_size) return cfg_.vocab_size;
        return std::min(cfg_.vocab_size, ((std::max(1024, k) + 255) / 256) * 256);
    }();
    const int mtp_shortlist_plan = [&]() {
        if (!mtp_plan_active) return cfg_.vocab_size;
        const char* e = std::getenv("STRATA_NC_MTP_SHORTLIST_K");
        int k = (e != nullptr && *e != '\0') ? std::atoi(e) : 0;
        if (k <= 0 || k >= cfg_.vocab_size) return cfg_.vocab_size;
        return std::min(cfg_.vocab_size, ((std::max(1024, k) + 255) / 256) * 256);
    }();
    const int draft_head_rows_plan = (!mtp_plan_active && df2_plan_active)
        ? df2_shortlist_plan
        : (mtp_plan_active ? mtp_shortlist_plan : cfg_.vocab_size);
    const double draft_head_res = ((mtp_plan_active || df2_plan_active) && draft_head_q4_opt && (cfg_.dim & 31) == 0)
        ? ((double)draft_head_rows_plan * (double)cfg_.dim * 0.53125)
        : 0.0;
    const double mtp_fixed_res = (mtp_plan_active
        ? (180e6 + (double)kv_pool_toks * (impl_->kv_wht4_active ? 416.0 : (impl_->kv_fp8_active ? 680.0 : 1280.0)))
        : 0.0) + draft_head_res + df2_fixed_res;
    const bool eff_head_fp8 = (!impl_->is_gguf) && ((opts.head_fp8 < 0) ? opts.dense_fp8 : (opts.head_fp8 != 0));
    const double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim *
        (eff_head_fp8 ? 1.03125 : 2.0) + mtp_fixed_res;
    const double reserve_bytes = opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0;
    const char* split_mode_env = std::getenv("STRATA_NC_SPLIT_MODE");
    const std::string split_mode = split_mode_env ? std::string(split_mode_env) : std::string("cost");
    const bool force_het4 = (split_mode == "het4") &&
                            (n_gpus == 4 && n_blocks == 40 &&
                             free_vram[0] < (10ULL << 30) && free_vram[1] < (10ULL << 30) &&
                             free_vram[2] > (10ULL << 30) && free_vram[3] > (10ULL << 30));
    if (!opts.split_blocks.empty() || n_gpus <= 2 || force_het4) {
        if (!compute_block_splits(n_blocks, free_vram, reserve_bytes, lm_head_reserve,
                                  opts.split_block, opts.split_blocks,
                                  impl_->is_gguf, opts.load_mtp && cfg_.has_mtp,
                                  placement_.block_start, placement_.block_end, err)) {
            return false;
        }
    } else if (split_mode != "exp") {
        const double w_bytes = (!impl_->is_gguf && impl_->dense_fp8_active) ? 1.03125 : (impl_->is_gguf ? 0.85 : 2.0);
        const double dsa_kv_bytes = (double)kv_pool_toks *
            (impl_->kv_wht4_active ? ((double)(cfg_.head_dim + cfg_.dsa_head_dim) + 12.0)
                                   : (impl_->kv_fp8_active ? ((double)(2 * cfg_.head_dim + cfg_.dsa_head_dim) + 12.0)
                                                           : ((double)(2 * cfg_.head_dim + cfg_.dsa_head_dim) * 2.0)));
        const double gdp_slot_bytes = (double)eff_par * (
            2.0 * (double)(cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3.0 +
            4.0 * (double)cfg_.gdp_n_v_heads * (double)cfg_.gdp_v_head_dim * (double)cfg_.gdp_qk_head_dim);
        const size_t deq_est_elems = (!impl_->is_gguf && opts.max_chunk >= 64)
            ? std::max((size_t)GpuCtx::STREAM_BATCH * (size_t)cfg_.expert_hidden_dim * (size_t)cfg_.expert_latent_dim,
                       (size_t)cfg_.hidden_dim * (size_t)cfg_.dim)
            : 0u;
        const size_t stream_est_bytes = (!impl_->is_gguf && opts.max_chunk >= 64 && impl_->max_eb_total > 0)
            ? ((size_t)(2 * GpuCtx::STREAM_BATCH) * impl_->max_eb_total)
            : 0u;
        const double perm_ws_est = (double)compute_nc_workspace_layout(
            cfg_, impl_->perm_T, opts.max_ctx, impl_->is_gguf, false, mtp_plan_active, 0u, 0u).total_bytes;
        const double prefill_ws_est = (double)compute_nc_workspace_layout(
            cfg_, opts.max_chunk, opts.max_ctx, impl_->is_gguf, false, mtp_plan_active,
            deq_est_elems, stream_est_bytes).total_bytes;
        const double perm_ws_last_est = (double)compute_nc_workspace_layout(
            cfg_, impl_->perm_T, opts.max_ctx, impl_->is_gguf, true, mtp_plan_active, 0u, 0u).total_bytes;
        const double prefill_ws_last_est = (double)compute_nc_workspace_layout(
            cfg_, opts.max_chunk, opts.max_ctx, impl_->is_gguf, true, mtp_plan_active,
            deq_est_elems, stream_est_bytes).total_bytes;
        const double scratch_est = opts.borrow ? perm_ws_est : prefill_ws_est;
        const double scratch_last_est = opts.borrow ? perm_ws_last_est : prefill_ws_last_est;
        const double exp_bytes = (double)impl_->eb.total();

        std::vector<double> pcie_bw((size_t)n_gpus, 12.0);
        std::vector<double> comp_sc((size_t)n_gpus, 1.0);
        for (int gi = 0; gi < n_gpus; ++gi) {
            pcie_bw[(size_t)gi] = detect_gpu_pcie_bw_gbs(opts.gpu_ids[(size_t)gi], free_vram[(size_t)gi]);
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, opts.gpu_ids[(size_t)gi]) == cudaSuccess) {
                // Mild relative compute weight (anchored to ~28 SMs RTX 3060 = 1.0).
                const double sm_f = std::max(0.5, (double)prop.multiProcessorCount / 28.0);
                const double arch_f = (prop.major >= 12) ? 1.15 : ((prop.major >= 9) ? 1.10 : 1.0);
                comp_sc[(size_t)gi] = sm_f * arch_f;
            }
        }
        std::vector<int> est_slots;
        std::vector<double> est_stage_s;
        if (compute_block_splits_cost_aware(cfg_, free_vram, pcie_bw, comp_sc, reserve_bytes,
                                            lm_head_reserve, scratch_est, dsa_kv_bytes,
                                            gdp_slot_bytes, w_bytes, exp_bytes,
                                            placement_.block_start, placement_.block_end,
                                            est_slots, est_stage_s, err, mtp_plan_active,
                                            prefill_ws_est, prefill_ws_last_est, scratch_last_est)) {
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Cost-aware DP split:");
                for (int gi = 0; gi < n_gpus; ++gi) {
                    int cnt = placement_.block_end[(size_t)gi] - placement_.block_start[(size_t)gi];
                    std::fprintf(stderr, " GPU%d=%d(%.1fGB/s,est=%.2fs,sl~%d)",
                                 opts.gpu_ids[(size_t)gi], cnt, pcie_bw[(size_t)gi],
                                 est_stage_s[(size_t)gi], est_slots[(size_t)gi]);
                }
                std::fprintf(stderr, "\n");
            }
        } else if (!compute_block_splits(n_blocks, free_vram, reserve_bytes, lm_head_reserve,
                                         opts.split_block, opts.split_blocks,
                                         impl_->is_gguf, opts.load_mtp && cfg_.has_mtp,
                                         placement_.block_start, placement_.block_end, err)) {
            return false;
        }
    } else {
        // Exact per-block DP balancer for heterogeneous 3..8 GPU setups (1M KV + dense FP8 + mixed VRAM)
        const double w_bytes = (!impl_->is_gguf && impl_->dense_fp8_active) ? 1.03125 : (impl_->is_gguf ? 0.85 : 2.0);
        const double dsa_kv_bytes = (double)kv_pool_toks *
            (impl_->kv_wht4_active ? ((double)(cfg_.head_dim + cfg_.dsa_head_dim) + 12.0)
                                   : (impl_->kv_fp8_active ? ((double)(2 * cfg_.head_dim + cfg_.dsa_head_dim) + 12.0)
                                                           : ((double)(2 * cfg_.head_dim + cfg_.dsa_head_dim) * 2.0)));
        const double gdp_slot_bytes = (double)eff_par * (
            2.0 * (double)(cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim()) * 3.0 +
            4.0 * (double)cfg_.gdp_n_v_heads * (double)cfg_.gdp_v_head_dim * (double)cfg_.gdp_qk_head_dim);
        const int idx_t = std::min(opts.max_chunk, GpuCtx::IDX_TILE);
        const double scratch_est = opts.borrow
            ? (40e6 + (double)impl_->perm_T * (double)opts.max_ctx * 4.0 + (double)(opts.max_ctx + 2052) * 4.0)
            : (160e6 + (double)idx_t * (double)opts.max_ctx * 4.0 + (double)(opts.max_ctx + 2052) * 4.0);
        const double exp_bytes = (double)impl_->eb.total();

        std::vector<double> blk_fixed((size_t)n_blocks, 0.0);
        std::vector<int> blk_moe((size_t)n_blocks, 0);
        for (int b = 0; b < n_blocks; ++b) {
            const auto& sp = cfg_.blocks[(size_t)b];
            double mx_elems = (sp.mixer == MixerKind::GDP)
                ? (double)(cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + 2 * cfg_.gdp_o_dim()
                           + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder) * cfg_.dim
                : (double)(cfg_.n_heads * cfg_.head_dim * 2 + 2 * cfg_.n_kv_heads * cfg_.head_dim
                           + cfg_.dsa_head_dim * (1 + cfg_.dsa_n_heads)) * cfg_.dim;
            double ffn_elems = (sp.ffn == FfnKind::DENSE)
                ? (double)(2 * cfg_.hidden_dim) * cfg_.dim
                : ((sp.ffn == FfnKind::MOE)
                    ? (double)(2 * (cfg_.expert_latent_dim + cfg_.expert_hidden_dim) + cfg_.num_experts) * cfg_.dim
                    : 0.0);
            blk_fixed[(size_t)b] = (mx_elems + ffn_elems) * w_bytes +
                (sp.mixer == MixerKind::DSA_MQA ? dsa_kv_bytes : gdp_slot_bytes);
            blk_moe[(size_t)b]   = (sp.ffn == FfnKind::MOE) ? 1 : 0;
        }
        std::vector<double> pf_fix((size_t)n_blocks + 1, 0.0);
        std::vector<int> pf_moe((size_t)n_blocks + 1, 0);
        for (int b = 0; b < n_blocks; ++b) {
            pf_fix[(size_t)b + 1] = pf_fix[(size_t)b] + blk_fixed[(size_t)b];
            pf_moe[(size_t)b + 1] = pf_moe[(size_t)b] + blk_moe[(size_t)b];
        }

        auto eval_gpu = [&](int gi, int a, int b, int& out_slots, int& out_tot_exp) -> bool {
            double avail = (double)free_vram[(size_t)gi] - reserve_bytes - scratch_est -
                           (gi == n_gpus - 1 ? lm_head_reserve : 0.0) - (pf_fix[(size_t)b] - pf_fix[(size_t)a]);
            if (avail < 0.0) return false;
            int nm = pf_moe[(size_t)b] - pf_moe[(size_t)a];
            if (nm == 0) {
                out_slots = cfg_.num_experts;
                out_tot_exp = 0;
            } else {
                out_slots = std::min(cfg_.num_experts, (int)std::floor(avail / ((double)nm * exp_bytes)));
                out_tot_exp = nm * out_slots;
            }
            return true;
        };

        std::vector<std::vector<int>> dp_exp((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, -1));
        std::vector<std::vector<double>> dp_obj((size_t)n_gpus + 1, std::vector<double>((size_t)n_blocks + 1, -1e18));
        std::vector<std::vector<int>> dp_prv((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, -1));
        std::vector<std::vector<int>> dp_msl((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, cfg_.num_experts));
        dp_exp[0][0] = 0;
        dp_obj[0][0] = 0.0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            for (int b1 = gi + 1; b1 <= n_blocks - (n_gpus - 1 - gi); ++b1) {
                if (gi == n_gpus - 1 && b1 != n_blocks) continue;
                for (int b0 = gi; b0 < b1; ++b0) {
                    if (dp_exp[gi][b0] < 0) continue;
                    int sl = 0, tex = 0;
                    if (!eval_gpu(gi, b0, b1, sl, tex)) continue;
                    int nm = pf_moe[(size_t)b1] - pf_moe[(size_t)b0];
                    int new_exp = dp_exp[gi][b0] + tex;
                    int new_min = (nm > 0) ? std::min(dp_msl[gi][b0], sl) : dp_msl[gi][b0];
                    double new_obj = (double)new_exp + 2.0 * (double)new_min;
                    if (new_obj > dp_obj[gi + 1][b1]) {
                        dp_obj[gi + 1][b1] = new_obj;
                        dp_exp[gi + 1][b1] = new_exp;
                        dp_prv[gi + 1][b1] = b0;
                        dp_msl[gi + 1][b1] = new_min;
                    }
                }
            }
        }
        if (dp_exp[n_gpus][n_blocks] >= 0) {
            placement_.block_start.resize((size_t)n_gpus);
            placement_.block_end.resize((size_t)n_gpus);
            int cur = n_blocks;
            for (int gi = n_gpus - 1; gi >= 0; --gi) {
                int prv = dp_prv[gi + 1][cur];
                placement_.block_start[(size_t)gi] = prv;
                placement_.block_end[(size_t)gi]   = cur;
                cur = prv;
            }
        } else if (!compute_block_splits(n_blocks, free_vram, reserve_bytes, lm_head_reserve,
                                         opts.split_block, opts.split_blocks,
                                         impl_->is_gguf, opts.load_mtp && cfg_.has_mtp,
                                         placement_.block_start, placement_.block_end, err)) {
            return false;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    const int Tmax = opts.max_chunk;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    {
        ScopedNumaBind bind_emb(impl_->gpus[0].numa_node);
        NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    }
    {
        ScopedNumaBind bind_br(impl_->gpus.back().numa_node);
        NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));
    }

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        ScopedNumaBind bind_gpu(g.numa_node);
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        g.perm_T = impl_->perm_T;
        g.idx_tile = GpuCtx::IDX_TILE;
        g.num_slots_alloc = eff_par;
        g.batch_meta_stride = std::max({eff_par, impl_->perm_T, Tmax});
        const size_t scratch_u32 = std::max((size_t)g.batch_meta_stride * 260u, (size_t)2052 + (size_t)opts.max_ctx);
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>(scratch_u32, err))) return false;
        g.max_pages_per_slot = max_slot_pages;
        bool gpu_has_dsa = (gi == n_gpus - 1 && opts.load_mtp && cfg_.has_mtp);
        for (int bi = placement_.block_start[(size_t)gi]; bi < placement_.block_end[(size_t)gi]; ++bi) {
            if (cfg_.blocks[(size_t)bi].mixer == MixerKind::DSA_MQA) { gpu_has_dsa = true; break; }
        }
        if (gpu_has_dsa) {
            if (!(g.d_block_tables = g.dev_alloc<int32_t>((size_t)eff_par * (size_t)max_slot_pages, err))) return false;
            g.synced_slot_pages.assign((size_t)eff_par, 0);
        }
        if (!(g.d_batch_meta = g.dev_alloc<int32_t>((size_t)(4 * g.batch_meta_stride), err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_batch_meta, (size_t)(3 * g.batch_meta_stride) * sizeof(int32_t)));
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            const int max_act_rows = std::max({6, impl_->perm_T, eff_par + 1, 16});
            if (!(g.d_act_q8 = g.dev_alloc<uint8_t>((size_t)max_act_rows * nc_act_img_col_bytes(max_act_k), err))) return false;
        }
        if (const char* nv_env = std::getenv("STRATA_NC_GDP_NVFP4")) {
            impl_->gdp_nvfp4_mode = std::max(0, std::atoi(nv_env));
        }
        if (const char* vc_env = std::getenv("STRATA_NC_VISION_CPU")) {
            impl_->vision_cpu_only = (std::atoi(vc_env) != 0);
        }
        if (cfg_.hadamard_present) {
            for (const auto& kv : cfg_.hadamard_signs) {
                if (kv.second.empty()) continue;
                float* dp = g.dev_alloc<float>(kv.second.size(), err);
                if (!dp) return false;
                NC_CUDA_CHECK(cudaMemcpy(dp, kv.second.data(), kv.second.size() * sizeof(float), cudaMemcpyHostToDevice));
                g.had_signs[kv.first] = dp;
            }
        }
        if (impl_->gdp_nvfp4_mode > 0 && !cfg_.hadamard_present) {
            auto ensure_rht128 = [&](int width) -> bool {
                if (width <= 0 || (width % 128) != 0 || g.had_signs.find(width) != g.had_signs.end()) return true;
                std::vector<float> s = nc_nvfp4_rht128_signs(width);
                float* dp = g.dev_alloc<float>(s.size(), err);
                if (!dp) return false;
                NC_CUDA_CHECK(cudaMemcpy(dp, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
                g.had_signs[width] = dp;
                return true;
            };
            if (!ensure_rht128(H)) return false;
            if (impl_->gdp_nvfp4_mode >= 2 && !ensure_rht128(cfg_.gdp_o_dim())) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(512u + (size_t)4 * (size_t)L * sizeof(float), err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, 512u + (size_t)4 * (size_t)L * sizeof(float)));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_grp_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GRP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_grp_pkt, (size_t)GpuCtx::GRP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_mixer_done, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_batch_meta, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }
        for (int ri = 0; ri < 2; ++ri) {
            if (gi == 0) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_emb_ring[ri], (size_t)Tmax * H * sizeof(uint16_t)));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_emb_done[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_emb_done[ri], g.stream));
            }
            if (gi + 1 < n_gpus) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_bridge_out[ri], (size_t)Tmax * R * H * sizeof(float)));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_bridge_ready[ri], cudaEventDisableTiming));
            }
            if (gi > 0) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_bridge_consumed[ri], cudaEventDisableTiming));
            }
        }
        g.gpu_buckets.resize((size_t)cfg_.num_experts);
        if (opts.peer_device >= 0) g.peer_buckets.resize((size_t)cfg_.num_experts);
        g.cpu_buckets.resize((size_t)cfg_.num_experts);
        g.touched_experts.reserve((size_t)cfg_.num_experts);

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.act_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);
        size_t gdp_alloc_bytes = 0;
        size_t kv_alloc_bytes = 0;

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err, cfg_)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                size_t sb0 = 0, sb1 = 0;
                cudaMemGetInfo(&sb0, &tb);
                if (!impl_->alloc_gdp_state(g, gs, cfg_, eff_par, impl_->gdp_hist_slots, err)) return false;
                cudaMemGetInfo(&sb1, &tb);
                gdp_alloc_bytes = (sb0 > sb1) ? (sb0 - sb1) : 0;
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                size_t kb0 = 0, kb1 = 0;
                cudaMemGetInfo(&kb0, &tb);
                if (!impl_->alloc_dsa_cache(g, dc, kv_pool_toks, cfg_, impl_->kv_fp8_active, err, impl_->kv_wht4_active)) return false;
                cudaMemGetInfo(&kb1, &tb);
                kv_alloc_bytes = (kb0 > kb1) ? (kb0 - kb1) : 0;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err, cfg_)) return false;
                if (!impl_->gguf_upload_linear_named(g, cfg_, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear_named(g, cfg_, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err, cfg_)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err)) return false;
                bw.moe.eprof_layer_idx = b;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                bool stacked = false;
                if (impl_->gdp_nvfp4_mode > 0 && !cfg_.hadamard_present && (H % 128) == 0 && g.had_signs_for(H) != nullptr) {
                    std::vector<std::pair<std::string, int>> gdp_items4 = {
                        {ap + ".wq.weight", cfg_.gdp_q_dim()},
                        {ap + ".wk.weight", cfg_.gdp_k_dim()},
                        {ap + ".wv.weight", cfg_.gdp_v_dim()},
                        {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    };
                    if (!impl_->try_upload_st_nvfp4_stacked(g, gdp_items4, H, bw.gdp.w_fused_in, stacked, err)) return false;
                    if (stacked) {
                        bw.gdp.fused_in_mode = 4;
                        if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                    }
                }
                if (!stacked) {
                    std::vector<std::pair<std::string, int>> gdp_items = {
                        {ap + ".wq.weight", cfg_.gdp_q_dim()},
                        {ap + ".wk.weight", cfg_.gdp_k_dim()},
                        {ap + ".wv.weight", cfg_.gdp_v_dim()},
                        {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                        {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                        {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                    };
                    if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                    bw.gdp.fused_in_mode = stacked ? 6 : 0;
                    if (!stacked) {
                        if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                        if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                    }
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (impl_->gdp_nvfp4_mode >= 2 && !cfg_.hadamard_present && (cfg_.gdp_o_dim() % 128) == 0 &&
                    g.had_signs_for(cfg_.gdp_o_dim()) != nullptr) {
                    bool wo_ok = false;
                    if (!impl_->try_upload_st_nvfp4_stacked(g, {{ap + ".wo.weight", H}}, cfg_.gdp_o_dim(), bw.gdp.wo, wo_ok, err)) return false;
                    if (!wo_ok && !impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;
                } else {
                    if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;
                }

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                size_t sb0 = 0, sb1 = 0;
                cudaMemGetInfo(&sb0, &tb);
                if (!impl_->alloc_gdp_state(g, gs, cfg_, eff_par, impl_->gdp_hist_slots, err)) return false;
                cudaMemGetInfo(&sb1, &tb);
                gdp_alloc_bytes = (sb0 > sb1) ? (sb0 - sb1) : 0;
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                size_t kb0 = 0, kb1 = 0;
                cudaMemGetInfo(&kb0, &tb);
                if (!impl_->alloc_dsa_cache(g, dc, kv_pool_toks, cfg_, impl_->kv_fp8_active, err, impl_->kv_wht4_active)) return false;
                cudaMemGetInfo(&kb1, &tb);
                kv_alloc_bytes = (kb0 > kb1) ? (kb0 - kb1) : 0;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err, cfg_.block_moe_inter(b))) return false;
                bw.moe.eprof_layer_idx = b;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t tot_blk_bytes = (fb0 > fb1) ? (fb0 - fb1) : 0;
        const size_t non_w_bytes = gdp_alloc_bytes + kv_alloc_bytes;
        const size_t weight_bytes = (tot_blk_bytes > non_w_bytes) ? (tot_blk_bytes - non_w_bytes) : 0;
        placement_.dense_gib[(size_t)gi]    += (double)weight_bytes    / (1024.0 * 1024.0 * 1024.0);
        placement_.act_gib[(size_t)gi]      += (double)gdp_alloc_bytes / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_state_gib[(size_t)gi] += (double)kv_alloc_bytes  / (1024.0 * 1024.0 * 1024.0);
    }

    // Upload per-GPU batched GDP rollback pointer tables (single launch per GPU on rejected drafts).
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        std::vector<NcGdpRollbackLayer> tbl;
        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int b = b0; b < b1; ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            if (!gs.q_conv_all || !gs.q_conv_hist || !gs.ssm_all || !gs.ssm_hist) continue;
            tbl.push_back(NcGdpRollbackLayer{
                gs.q_conv_all, gs.q_conv_hist,
                gs.k_conv_all, gs.k_conv_hist,
                gs.v_conv_all, gs.v_conv_hist,
                gs.ssm_all,    gs.ssm_hist
            });
        }
        if (!tbl.empty()) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (!(g.d_gdp_rollback = g.dev_alloc<NcGdpRollbackLayer>(tbl.size(), err))) return false;
            NC_CUDA_CHECK(cudaMemcpy(g.d_gdp_rollback, tbl.data(), tbl.size() * sizeof(NcGdpRollbackLayer),
                                     cudaMemcpyHostToDevice));
            g.n_gdp_rollback = (int)tbl.size();
        }
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);
        size_t last_act_bytes = 0;
        size_t last_kv_bytes = 0;

        std::vector<uint16_t> head2_raw_bf16;
        if (impl_->is_gguf) {
            const std::string head_read = cfg_.is_mistral_large5_gguf ? "output_wres_read.weight" : "hc_head_read.weight";
            if (!impl_->gguf_upload_f32(gl, head_read, (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            const bool eff_head_fp8 = (opts.head_fp8 < 0) ? opts.dense_fp8 : (opts.head_fp8 != 0);
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            const char* h2_env = std::getenv("STRATA_NC_HEAD2");
            const bool want_head2 = (h2_env != nullptr && std::atoi(h2_env) != 0) && !eff_head_fp8 && (H % 32) == 0;
            if (want_head2) {
                const TensorLoc* ti_out = impl_->st.find("output.weight");
                if (ti_out && ti_out->dtype == "BF16") {
                    head2_raw_bf16.resize((size_t)cfg_.vocab_size * (size_t)H);
                    if (impl_->st.read_into(*ti_out, head2_raw_bf16.data(), head2_raw_bf16.size() * 2u, err)) {
                        std::string h2err;
                        if (maya::head2::upload_bf16_device(head2_raw_bf16.data(), cfg_.vocab_size, H, gl.dev_id, gl.output_head2, &h2err)) {
                            gl.output_w.qtype = NcQuantType::BF16;
                            gl.output_w.N = cfg_.vocab_size;
                            gl.output_w.K = H;
                            gl.output_w.is_fp8 = false;
                            gl.output_w.bf16 = nullptr;
                            gl.output_w.head2 = &gl.output_head2;
                            if (!opts.quiet) {
                                const double raw_mb = (double)cfg_.vocab_size * (double)H * 2.0 / (1024.0 * 1024.0);
                                const double h2_mb = (double)gl.output_head2.vram_bytes / (1024.0 * 1024.0);
                                std::fprintf(stderr, "[nc] STRATA_NC_HEAD2=1: certified 12.25 bpw two-plane BF16 output head "
                                                     "(%.1f MiB vs %.1f MiB raw BF16, saved %.1f MiB, %zu exceptions, 0 ULP)\n",
                                             h2_mb, raw_mb, raw_mb - h2_mb, gl.output_head2.n_exc);
                            }
                        } else {
                            head2_raw_bf16.clear();
                            head2_raw_bf16.shrink_to_fit();
                            if (!opts.quiet) {
                                std::fprintf(stderr, "[nc] STRATA_NC_HEAD2 skipped (%s); using raw BF16 head\n", h2err.c_str());
                            }
                        }
                    } else {
                        head2_raw_bf16.clear();
                        head2_raw_bf16.shrink_to_fit();
                    }
                }
            }
            if (gl.output_w.head2 == nullptr) {
                if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false, eff_head_fp8, eff_head_fp8)) return false;
            }
        }
        {
            size_t ab0 = 0, ab1 = 0;
            cudaMemGetInfo(&ab0, &tb);
            const size_t pt = (size_t)std::max({6, impl_->perm_T, eff_par + 1});
            impl_->logits_rows_cap = (int)pt;
            if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>((size_t)eff_par * (size_t)H, err))) return false;
            if (!(gl.d_logits       = gl.dev_alloc<float>(pt * cfg_.vocab_size, err))) return false;
            if (!(gl.d_cand_ids     = gl.dev_alloc<int32_t>(pt * GpuCtx::MAX_VERIFY_CANDS, err))) return false;
            if (!(gl.d_cand_vals    = gl.dev_alloc<float>(pt * GpuCtx::MAX_VERIFY_CANDS, err))) return false;
            if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(pt, err))) return false;
            if (!(gl.d_cand_max_l   = gl.dev_alloc<float>(pt, err))) return false;
            {
                ScopedNumaBind bind_gl(gl.numa_node);
                NC_CUDA_CHECK(cudaMallocHost(&gl.h_logits_pinned, (size_t)cfg_.vocab_size * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_ids,   pt * GpuCtx::MAX_VERIFY_CANDS * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_vals,  pt * GpuCtx::MAX_VERIFY_CANDS * sizeof(float)));
                NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_cnt,   pt * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&gl.h_cand_max_l, pt * sizeof(float)));
            }
            if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
            if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
            cudaMemGetInfo(&ab1, &tb);
            last_act_bytes = (ab0 > ab1) ? (ab0 - ab1) : 0;
        }

        const bool have_mtp_head = cfg_.has_mtp &&
            (impl_->mtp_is_gguf ? (impl_->mtp_gguf.find("mtp_linear.weight") != nullptr)
                                : (impl_->st.find("mtp_linear.weight") != nullptr));
        if (opts.load_mtp && have_mtp_head) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (impl_->mtp_is_gguf) {
                if (!impl_->gguf_upload_bf16(gl, "mtp_norm_e.weight", (size_t)H, m.norm_e, err, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_upload_bf16(gl, "mtp_norm_h.weight", (size_t)H, m.norm_h, err, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err, true, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_upload_bf16(gl, "mtp_norm.weight", (size_t)H, m.final_norm, err, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_upload_bf16(gl, "mtp_layers.0.attention_norm.weight", (size_t)H, m.attn_norm, err, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_load_mtp_dsa(gl, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", (size_t)H, m.ffn_norm, err, &impl_->mtp_gguf)) return false;
                if (!impl_->gguf_load_mtp_moe_dense_only(gl, cfg_, m.moe, err)) return false;
            } else {
                // Quantize BF16 safetensors MTP dense weights to FP8-E4M3 block-32 on GGUF models
                // (e.g. TernaryNet Flash-422B MTP): halves MTP dense VRAM (+265 MiB free on last GPU)
                // and doubles RTX 3060/5060 MTP dense GEMV speed; target verify stays 100% lossless!
                const bool prev_dense_fp8 = impl_->dense_fp8_active;
                const bool mtp_dense_fp8 = impl_->is_gguf && []() {
                    const char* e = std::getenv("STRATA_NC_MTP_DENSE_FP8");
                    return (e == nullptr) || (std::atoi(e) != 0);
                }();
                if (mtp_dense_fp8) impl_->dense_fp8_active = true;
                bool mtp_ok =
                    impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err) &&
                    impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err) &&
                    impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err) &&
                    impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err) &&
                    impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err) &&
                    impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err) &&
                    impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err) &&
                    impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err);
                impl_->dense_fp8_active = prev_dense_fp8;
                if (!mtp_ok) return false;
            }
            m.moe.eprof_layer_idx = cfg_.num_blocks();
            size_t mk0 = 0, mk1 = 0;
            cudaMemGetInfo(&mk0, &tb);
            if (!impl_->alloc_dsa_cache(gl, m.cache, kv_pool_toks, cfg_, impl_->kv_fp8_active, err, impl_->kv_wht4_active)) return false;
            cudaMemGetInfo(&mk1, &tb);
            last_kv_bytes = (mk0 > mk1) ? (mk0 - mk1) : 0;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }
        if (df2_plan_active) {
            NcDflash2LoadOpts dopts;
            dopts.model_dir = opts.dflash2_dir;
            dopts.dev_id = gl.dev_id;
            dopts.max_ctx = opts.max_ctx;
            dopts.max_chunk = opts.max_chunk;
            dopts.l4_ctx_cap = opts.dflash2_l4_ctx;
            dopts.l4_batch_ctx_cap = batch_df2_l4_opt;
            dopts.max_kv_slots = df2_kv_slots_plan;
            dopts.fp8_mode = opts.dflash2_fp8;
            dopts.cb_q4_mode = opts.dflash2_cb_q4;
            dopts.target_dense_fp8 = impl_->dense_fp8_active;
            dopts.quiet = opts.quiet;
            if (!impl_->dflash2.load(dopts, gl.cublas, gl.stream, n_gpus, err)) return false;
            {
                const int mask_id = impl_->dflash2.cfg().mask_token_id;
                std::vector<uint16_t> mask_bf((size_t)H);
                impl_->stage_token_embeddings(&mask_id, 1, H, cfg_.vocab_size, mask_bf.data(), nullptr);
                if (!impl_->dflash2.set_mask_embedding(mask_bf.data(), gl.stream, err)) return false;
            }
            placement_.dflash2_loaded = true;
            placement_.dflash2_depth = std::clamp(opts.dflash2_depth, 1, impl_->dflash2.max_draft());
            placement_.dflash2_l4_ctx = impl_->dflash2.l4_ctx_cap();
            placement_.dflash2_vram_gib = (double)impl_->dflash2.vram_bytes() / (1024.0 * 1024.0 * 1024.0);

            // Upload per-tap 3-float readout logits (+ optional norm.weight) to the GPU owning each tap block.
            const auto& tids = impl_->dflash2.cfg().target_layer_ids;
            const auto tmode = impl_->dflash2.tap_mode();
            impl_->df2_read_logits.assign(tids.size(), nullptr);
            impl_->df2_norm_w_gpu.assign(tids.size(), nullptr);
            for (size_t ti = 0; ti < tids.size(); ++ti) {
                const int bidx = tids[ti];
                if (bidx < 0 || bidx >= (int)impl_->blocks.size()) {
                    err = "DFlash2 target_layer_id out of range: " + std::to_string(bidx);
                    return false;
                }
                auto& tg = impl_->gpus[(size_t)impl_->blocks[(size_t)bidx].gpu_slot];
                const bool has_next = (bidx + 1 < (int)impl_->blocks.size());
                const bool use_next = has_next && (tmode == NcDf2TapMode::NEXT_READ ||
                                                   tmode == NcDf2TapMode::NEXT_READ_NORM ||
                                                   tmode == NcDf2TapMode::NEXT_READ_ATTN_NORM ||
                                                   tmode == NcDf2TapMode::NEXT_READ_RMS);
                float host_r[8] = {};
                if (use_next) {
                    const auto& nbw = impl_->blocks[(size_t)(bidx + 1)];
                    auto& ng = impl_->gpus[(size_t)nbw.gpu_slot];
                    NC_CUDA_CHECK(cudaSetDevice(ng.dev_id));
                    NC_CUDA_CHECK(cudaMemcpy(host_r, nbw.attn_conn.d_read_logit, (size_t)R * sizeof(float), cudaMemcpyDeviceToHost));
                } else {
                    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                    NC_CUDA_CHECK(cudaMemcpy(host_r, gl.d_readout_logit, (size_t)R * sizeof(float), cudaMemcpyDeviceToHost));
                }
                NC_CUDA_CHECK(cudaSetDevice(tg.dev_id));
                if (!(impl_->df2_read_logits[ti] = tg.dev_alloc<float>((size_t)R, err))) return false;
                NC_CUDA_CHECK(cudaMemcpy(impl_->df2_read_logits[ti], host_r, (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
                if (!impl_->dflash2.init_tap_events((int)ti, tg.dev_id, err)) return false;
                if (tmode == NcDf2TapMode::READOUT_NORM || tmode == NcDf2TapMode::NEXT_READ_NORM ||
                    tmode == NcDf2TapMode::NEXT_READ_ATTN_NORM) {
                    std::vector<uint16_t> nw((size_t)H);
                    if (tmode == NcDf2TapMode::NEXT_READ_ATTN_NORM && has_next) {
                        const auto& nbw = impl_->blocks[(size_t)(bidx + 1)];
                        auto& ng = impl_->gpus[(size_t)nbw.gpu_slot];
                        NC_CUDA_CHECK(cudaSetDevice(ng.dev_id));
                        NC_CUDA_CHECK(cudaMemcpy(nw.data(), nbw.attn_norm, (size_t)H * 2u, cudaMemcpyDeviceToHost));
                    } else {
                        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                        NC_CUDA_CHECK(cudaMemcpy(nw.data(), gl.d_final_norm_w, (size_t)H * 2u, cudaMemcpyDeviceToHost));
                    }
                    NC_CUDA_CHECK(cudaSetDevice(tg.dev_id));
                    __nv_bfloat16* dn = tg.dev_alloc<__nv_bfloat16>((size_t)H, err);
                    if (!dn) return false;
                    NC_CUDA_CHECK(cudaMemcpy(dn, nw.data(), (size_t)H * 2u, cudaMemcpyHostToDevice));
                    impl_->df2_norm_w_gpu[ti] = dn;
                }
            }
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        }
        const bool output_kquant_ok = (!gl.output_w.is_fp8 && gl.output_w.raw != nullptr &&
                                       nc_qtype_is_kquant(gl.output_w.qtype));
        const bool output_head2_ok  = (gl.output_w.head2 != nullptr && !head2_raw_bf16.empty());
        if ((impl_->mtp.loaded || impl_->dflash2.loaded()) && draft_head_q4_opt && (H & 31) == 0 &&
            ((gl.output_w.is_fp8 && gl.output_w.fp8 && gl.output_w.e8m0) ||
             (!gl.output_w.is_fp8 && gl.output_w.qtype == NcQuantType::BF16 && gl.output_w.bf16) ||
             output_head2_ok || output_kquant_ok)) {
            const int q_rows = (!impl_->mtp.loaded && impl_->dflash2.loaded() &&
                                impl_->dflash2.shortlist_k() > 0 && impl_->dflash2.shortlist_k() < cfg_.vocab_size)
                ? impl_->dflash2.shortlist_k()
                : (impl_->mtp.loaded ? mtp_shortlist_plan : cfg_.vocab_size);
            const size_t pk_bytes = (size_t)q_rows * (size_t)(H >> 1);
            const size_t sc_bytes = (size_t)q_rows * (size_t)(H >> 5);
            gl.d_draft_head_packed = gl.dev_alloc<uint8_t>(pk_bytes, err);
            gl.d_draft_head_scale  = gl.dev_alloc<uint8_t>(sc_bytes, err);
            if (!gl.d_draft_head_packed || !gl.d_draft_head_scale) return false;
            if (output_head2_ok) {
                // Quantize first q_rows of host BF16 head in 16K strips so GPU never allocates full BF16 head.
                constexpr int STRIP = 16384;
                const int strip_rows = std::min(STRIP, q_rows);
                __nv_bfloat16* tmp_bf = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&tmp_bf, (size_t)strip_rows * (size_t)H * 2u));
                for (int r0 = 0; r0 < q_rows; r0 += strip_rows) {
                    const int nr = std::min(strip_rows, q_rows - r0);
                    NC_CUDA_CHECK(cudaMemcpyAsync(tmp_bf, head2_raw_bf16.data() + (size_t)r0 * (size_t)H,
                                                  (size_t)nr * (size_t)H * 2u, cudaMemcpyHostToDevice, gl.stream));
                    NcLinearWeight w_sub{};
                    w_sub.qtype = NcQuantType::BF16;
                    w_sub.bf16 = tmp_bf;
                    w_sub.N = nr;
                    w_sub.K = H;
                    nc_quant_to_mxfp4_blk32(w_sub,
                                            gl.d_draft_head_packed + (size_t)r0 * (size_t)(H >> 1),
                                            gl.d_draft_head_scale  + (size_t)r0 * (size_t)(H >> 5),
                                            gl.stream);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                NC_CUDA_CHECK(cudaFree(tmp_bf));
            } else if (output_kquant_ok) {
                // Dequantize K-quant LM head rows in small BF16 strips (<=16K rows) and quantize to MXFP4-B32.
                constexpr int STRIP = 16384;
                const int strip_rows = std::min(STRIP, q_rows);
                __nv_bfloat16* tmp_bf = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&tmp_bf, (size_t)strip_rows * (size_t)H * sizeof(__nv_bfloat16)));
                const size_t row_b = nc_qtype_row_bytes(gl.output_w.qtype, H);
                for (int r0 = 0; r0 < q_rows; r0 += STRIP) {
                    const int rc = std::min(STRIP, q_rows - r0);
                    nc_dequant_to_bf16(gl.output_w.qtype, gl.output_w.raw + (size_t)r0 * row_b,
                                       tmp_bf, (int64_t)rc * (int64_t)H, gl.stream);
                    NcLinearWeight w_strip{};
                    w_strip.N = rc;
                    w_strip.K = H;
                    w_strip.qtype = NcQuantType::BF16;
                    w_strip.bf16 = tmp_bf;
                    nc_quant_to_mxfp4_blk32(w_strip,
                                            gl.d_draft_head_packed + (size_t)r0 * (size_t)(H >> 1),
                                            gl.d_draft_head_scale  + (size_t)r0 * (size_t)(H >> 5),
                                            gl.stream);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                NC_CUDA_CHECK(cudaFree(tmp_bf));
            } else {
                NcLinearWeight w_sub = gl.output_w;
                w_sub.N = q_rows;
                nc_quant_to_mxfp4_blk32(w_sub, gl.d_draft_head_packed, gl.d_draft_head_scale, gl.stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            gl.draft_head_n = q_rows;
            gl.draft_head_k = H;
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Draft-only head quantized to MXFP4-B32 on GPU %d (rows=%d, %.1f MiB; trunk verify stays exact %s)\n",
                             gl.dev_id, q_rows, (double)(pk_bytes + sc_bytes) / (1024.0 * 1024.0),
                             output_head2_ok ? "BF16-head2" : (output_kquant_ok ? "KQuant" : (gl.output_w.is_fp8 ? "FP8" : "BF16")));
            }
        }
        head2_raw_bf16.clear();
        head2_raw_bf16.shrink_to_fit();

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t tot_last = (fb0 > fb1) ? (fb0 - fb1) : 0;
        const size_t df2_b = placement_.dflash2_loaded ? impl_->dflash2.vram_bytes() : 0;
        const size_t dh_b = (gl.draft_head_n > 0 && gl.draft_head_k > 0)
            ? ((size_t)gl.draft_head_n * (size_t)(gl.draft_head_k >> 1) +
               (size_t)gl.draft_head_n * (size_t)(gl.draft_head_k >> 5))
            : 0;
        const size_t drafter_last = std::min(tot_last, df2_b + dh_b);
        const size_t non_w = last_act_bytes + last_kv_bytes + drafter_last;
        const size_t w_last = (tot_last > non_w) ? (tot_last - non_w) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)]    += (double)w_last         / (1024.0 * 1024.0 * 1024.0);
        placement_.drafter_gib[(size_t)(n_gpus - 1)]  += (double)drafter_last   / (1024.0 * 1024.0 * 1024.0);
        placement_.act_gib[(size_t)(n_gpus - 1)]      += (double)last_act_bytes / (1024.0 * 1024.0 * 1024.0);
        placement_.kv_state_gib[(size_t)(n_gpus - 1)] += (double)last_kv_bytes  / (1024.0 * 1024.0 * 1024.0);
    }
    impl_->ltd_cap.init_from_env(cfg_.dim, cfg_.vocab_size, cfg_.num_blocks(),
                                 placement_.dflash2_loaded ? &impl_->dflash2.cfg().target_layer_ids : nullptr);

    // Allocate LRU promo ring (workspaces allocated right alongside expert pools below for exact Lend & Borrow sizing)
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        ScopedNumaBind bind_promo(g.numa_node);
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        auto gpu_moes = impl_->gpu_moes_for(gi, placement_);
        size_t sum_eb = 0;
        const bool is_tiered_gpu = !gpu_moes.empty() && gpu_moes[0]->tiered_experts &&
            gpu_moes[0]->eb_t3.total() > 0 && gpu_moes[0]->eb_t3.total() < gpu_moes[0]->eb_u9.total();
        size_t sum_u9 = 0, sum_t3 = 0;
        int max_u9_layer = cfg_.num_experts;
        for (auto* mp : gpu_moes) {
            sum_eb += mp->eb.total();
            if (is_tiered_gpu) {
                sum_u9 += mp->eb_u9.total();
                sum_t3 += mp->eb_t3.total();
                if (mp->tiered_n_hi > 0) max_u9_layer = std::min(max_u9_layer, mp->tiered_n_hi);
            }
        }
        const int max_t3_layer = is_tiered_gpu ? std::max(0, cfg_.num_experts - max_u9_layer) : 0;
        // External MTP head uses standard MXFP4 experts: share the tiered T3 slot-major borrow arena
        // as one extra per-slot layer, extending the stride and workspace borrow math by its bytes.
        const bool gpu_has_mtp_layer = is_tiered_gpu && impl_->mtp.loaded && impl_->mtp.gpu_slot == gi &&
                                       impl_->mtp.moe.eb.total() > 0;
        const size_t mtp_eb_bytes = gpu_has_mtp_layer ? impl_->mtp.moe.eb.total() : 0u;
        const size_t sum_t3_ext = sum_t3 + mtp_eb_bytes;

        size_t deq_need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        if (!g.has_bf16_tc) {
            deq_need = std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io;
        } else if (max_q > 0) {
            deq_need = max_q;
        }
        if (g.has_bf16_tc && !impl_->is_gguf && !gpu_moes.empty() && Tmax >= 64) {
            deq_need = std::max(deq_need, (size_t)GpuCtx::STREAM_BATCH * (size_t)cfg_.expert_hidden_dim * (size_t)cfg_.expert_latent_dim);
        }
        const size_t stream_bytes = (g.has_bf16_tc && !impl_->is_gguf && !gpu_moes.empty() &&
                                     Tmax >= 64 && impl_->max_eb_total > 0)
            ? ((size_t)(2 * GpuCtx::STREAM_BATCH) * impl_->max_eb_total)
            : 0u;
        const bool is_last_gpu = (gi == n_gpus - 1);
        const bool with_mtp = impl_->mtp.loaded;
        const bool tiered_gemv16 = cfg_.tiered_experts_cpu_only;
        const bool borrow_deq = (deq_need > 0) && g.has_bf16_tc && !g.any_odd_k &&
                                ((g.perm_T <= 16 && (!impl_->is_gguf || tiered_gemv16)) ||
                                 (g.perm_T <= 6 && impl_->is_gguf)) && (Tmax > g.perm_T);
        const size_t perm_deq = borrow_deq ? 0 : deq_need;
        const int eff_had_k = std::max(
            cfg_.hadamard_present ? cfg_.hadamard_max_k : 0,
            impl_->gdp_nvfp4_mode > 0 ? (impl_->gdp_nvfp4_mode >= 2 ? std::max(H, cfg_.gdp_o_dim()) : H) : 0);
        const size_t had_k = (size_t)std::max(0, eff_had_k);
        const size_t prefill_had = had_k * (size_t)std::max({Tmax, g.perm_T, eff_par, 16});
        const size_t perm_had = had_k * (size_t)std::max({g.perm_T, eff_par, 16});
        g.perm_deq_elems = perm_deq;
        g.prefill_deq_elems = deq_need;
        g.perm_had_elems = perm_had;
        g.prefill_had_elems = prefill_had;
        g.perm_layout    = compute_nc_workspace_layout(cfg_, g.perm_T, opts.max_ctx, impl_->is_gguf, is_last_gpu, with_mtp, perm_deq, 0, perm_had);
        g.prefill_layout = compute_nc_workspace_layout(cfg_, Tmax,     opts.max_ctx, impl_->is_gguf, is_last_gpu, with_mtp, deq_need, stream_bytes, prefill_had);

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t cap_b = (opts.vram_experts_cap_gib >= 0.0)
            ? (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0) : SIZE_MAX;

        size_t avail_after_perm = (free_b > reserve_b + g.perm_layout.total_bytes)
            ? std::min(free_b - reserve_b - g.perm_layout.total_bytes, cap_b) : 0;
        size_t avail_no_borrow  = (free_b > reserve_b + g.prefill_layout.total_bytes)
            ? std::min(free_b - reserve_b - g.prefill_layout.total_bytes, cap_b) : 0;
        int cand_tail_k = 0;
        if (is_tiered_gpu) {
            const size_t full_need = (size_t)max_u9_layer * sum_u9 + (size_t)max_t3_layer * sum_t3_ext;
            const int t3_max_borrow = (sum_t3_ext > 0) ? std::min(max_t3_layer, (int)(avail_after_perm / sum_t3_ext)) : 0;
            cand_tail_k = (opts.borrow && Tmax > g.perm_T && sum_t3_ext > 0 && avail_no_borrow < full_need)
                ? compute_borrow_tail_k(g.prefill_layout.total_bytes, sum_t3_ext, t3_max_borrow) : 0;
        } else {
            int slots_if_borrow = (sum_eb > 0) ? std::min(cfg_.num_experts, (int)(avail_after_perm / sum_eb)) : 0;
            int slots_no_borrow = (sum_eb > 0) ? std::min(cfg_.num_experts, (int)(avail_no_borrow / sum_eb))  : 0;
            cand_tail_k = (opts.borrow && Tmax > g.perm_T && !gpu_moes.empty() && sum_eb > 0 && slots_no_borrow < cfg_.num_experts)
                ? compute_borrow_tail_k(g.prefill_layout.total_bytes, sum_eb, slots_if_borrow) : 0;
        }

        if (stream_bytes > 0) {
            ScopedNumaBind bind_exp(g.numa_node);
            const size_t half_b = (size_t)GpuCtx::STREAM_BATCH * impl_->max_eb_total;
            g.exp_stream_slot_stride = impl_->max_eb_total;
            for (int ri = 0; ri < 2; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_exp_stream[ri], half_b));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_exp_h2d[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_exp_used[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_exp_h2d[ri], g.copy_stream));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_exp_used[ri], g.stream));
            }
        }

        size_t fb_ws0 = 0;
        cudaMemGetInfo(&fb_ws0, &tot_b);
        if (cand_tail_k > 0) {
            if (!(g.d_perm_ws = g.dev_alloc<uint8_t>(g.perm_layout.total_bytes, err))) return false;
            g.apply_workspace(g.d_perm_ws, g.perm_layout, impl_->is_gguf, is_last_gpu, with_mtp, perm_deq);
        } else {
            if (!(g.d_prefill_ws = g.dev_alloc<uint8_t>(g.prefill_layout.total_bytes, err))) return false;
            g.d_perm_ws = g.d_prefill_ws;
            g.perm_layout = g.prefill_layout;
            g.apply_workspace(g.d_prefill_ws, g.prefill_layout, impl_->is_gguf, is_last_gpu, with_mtp, deq_need);
        }
        size_t fb_ws1 = 0;
        cudaMemGetInfo(&fb_ws1, &tot_b);
        placement_.act_gib[(size_t)gi] += (double)(fb_ws0 - fb_ws1) / (1024.0 * 1024.0 * 1024.0);

        size_t avail_b = (fb_ws1 > reserve_b) ? (fb_ws1 - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) avail_b = std::min(avail_b, cap_b);

        int slots_per_layer = 0;
        int u9_per_layer = 0;
        int t3_per_layer = 0;
        if (is_tiered_gpu && sum_u9 > 0 && sum_t3 > 0) {
            static const double u9_frac = []() {
                const char* e = std::getenv("STRATA_NC_TIER_U9_FRAC");
                if (!e) return 0.30;
                double v = std::atof(e);
                return std::clamp(v, 0.0, 0.90);
            }();
            size_t min_t3_bytes = 0;
            if (cand_tail_k > 0) {
                const size_t need_tail = (g.prefill_layout.total_bytes + 256u + sum_t3_ext - 1u) / sum_t3_ext;
                const size_t keep_min = (avail_b >= (need_tail + 2u) * sum_t3_ext) ? 2u : 1u;
                min_t3_bytes = (need_tail + keep_min) * sum_t3_ext;
            }
            const size_t max_u9_bytes = (avail_b > min_t3_bytes) ? (avail_b - min_t3_bytes) : 0u;
            const size_t target_u9_bytes = std::min(max_u9_bytes, (size_t)((double)avail_b * u9_frac));
            u9_per_layer = std::min(max_u9_layer, (int)(target_u9_bytes / sum_u9));
            const size_t rem_t3 = (avail_b > (size_t)u9_per_layer * sum_u9)
                ? (avail_b - (size_t)u9_per_layer * sum_u9) : 0u;
            t3_per_layer = std::min(max_t3_layer, (int)(rem_t3 / sum_t3_ext));
            const size_t leftover = rem_t3 - (size_t)t3_per_layer * sum_t3_ext;
            if (leftover >= sum_u9 && u9_per_layer < max_u9_layer) {
                u9_per_layer = std::min(max_u9_layer, u9_per_layer + (int)(leftover / sum_u9));
            }
            slots_per_layer = u9_per_layer + t3_per_layer;
            if (u9_per_layer > 0) {
                if (!(g.d_u9_arena = g.dev_alloc<uint8_t>((size_t)u9_per_layer * sum_u9, err))) return false;
            }
            if (cand_tail_k > 0 && t3_per_layer >= 2) {
                int real_tail_k = compute_borrow_tail_k(g.prefill_layout.total_bytes, sum_t3_ext, t3_per_layer);
                if (real_tail_k > 0) {
                    g.borrow_active = true;
                    g.borrow_is_tiered_t3 = true;
                    g.borrow_tail_k = real_tail_k;
                    g.keep_slots = t3_per_layer - real_tail_k;
                    g.expert_slot_stride = sum_t3_ext;
                    g.borrow_bytes = (size_t)real_tail_k * sum_t3_ext;
                    if (!(g.d_expert_arena = g.dev_alloc<uint8_t>((size_t)t3_per_layer * sum_t3_ext, err))) return false;
                    placement_.borrow_tail_slots[(size_t)gi] = real_tail_k;
                    placement_.borrow_gib[(size_t)gi] = (double)g.borrow_bytes / (1024.0 * 1024.0 * 1024.0);
                }
            }
            if (!g.borrow_active && t3_per_layer > 0) {
                if (!(g.d_expert_arena = g.dev_alloc<uint8_t>((size_t)t3_per_layer * sum_t3_ext, err))) return false;
            }
        } else {
            if (!gpu_moes.empty() && sum_eb > 0) {
                slots_per_layer = std::min(cfg_.num_experts, (int)(avail_b / sum_eb));
            }
            if (cand_tail_k > 0 && slots_per_layer >= 2) {
                int real_tail_k = compute_borrow_tail_k(g.prefill_layout.total_bytes, sum_eb, slots_per_layer);
                if (real_tail_k > 0) {
                    g.borrow_active = true;
                    g.borrow_tail_k = real_tail_k;
                    g.keep_slots = slots_per_layer - real_tail_k;
                    g.expert_slot_stride = sum_eb;
                    g.borrow_bytes = (size_t)real_tail_k * sum_eb;
                    if (!(g.d_expert_arena = g.dev_alloc<uint8_t>((size_t)slots_per_layer * sum_eb, err))) return false;
                    placement_.borrow_tail_slots[(size_t)gi] = real_tail_k;
                    placement_.borrow_gib[(size_t)gi] = (double)g.borrow_bytes / (1024.0 * 1024.0 * 1024.0);
                }
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;

        size_t layer_off = 0;
        size_t layer_u9_off = 0;
        size_t layer_t3_off = 0;
        for (auto* mp : gpu_moes) {
            const bool mtp_gguf_src = impl_->mtp_is_gguf && (mp == &impl_->mtp.moe);
            const bool use_gguf_exp = (impl_->is_gguf && (mp != &impl_->mtp.moe)) || mtp_gguf_src;
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            uint8_t* pre_pool = nullptr;
            size_t pre_stride = 0;
            uint8_t* pre_u9_pool = nullptr;
            size_t pre_u9_stride = 0;
            int keep_arg = g.borrow_active ? g.keep_slots : INT_MAX;
            int req_slots = slots_per_layer;
            const bool mtp_non_tiered = (mp == &impl_->mtp.moe);
            const bool tiered_mp = is_tiered_gpu && !mtp_non_tiered;
            if (tiered_mp) {
                req_slots = t3_per_layer;
                pre_pool = (g.d_expert_arena && t3_per_layer > 0) ? (g.d_expert_arena + layer_t3_off) : nullptr;
                pre_stride = (pre_pool != nullptr) ? sum_t3_ext : 0;
                pre_u9_pool = (g.d_u9_arena && u9_per_layer > 0) ? (g.d_u9_arena + layer_u9_off) : nullptr;
                pre_u9_stride = (pre_u9_pool != nullptr) ? sum_u9 : 0;
                layer_u9_off += mp->eb_u9.total();
                layer_t3_off += mp->eb_t3.total();
            } else if (mtp_non_tiered && is_tiered_gpu) {
                // External MTP MXFP4 experts share the tiered T3 slot-major borrow arena as an
                // extra per-slot layer. Lending the arena tail therefore lends both T3 and MTP
                // slots for prefill workspace; borrow_end_all restores them for decode.
                req_slots = t3_per_layer;
                pre_pool = (g.d_expert_arena && t3_per_layer > 0) ? (g.d_expert_arena + layer_t3_off) : nullptr;
                pre_stride = (pre_pool != nullptr) ? sum_t3_ext : 0;
                layer_t3_off += mp->eb.total();
            } else {
                pre_pool = (g.borrow_active && slots_per_layer > 0) ? (g.d_expert_arena + layer_off) : nullptr;
                pre_stride = g.borrow_active ? sum_eb : 0;
                layer_off += mp->eb.total();
            }
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, req_slots, opts.promote_thresh, err,
                                                      peer_arg, peer_sl_arg, keep_arg, pre_pool, pre_stride,
                                                      tiered_mp ? u9_per_layer : 0, pre_u9_pool, pre_u9_stride,
                                                      tiered_mp, mtp_gguf_src ? &impl_->mtp_gguf : nullptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, req_slots, opts.promote_thresh, err,
                                                 peer_arg, peer_sl_arg, keep_arg, pre_pool, pre_stride);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            placement_.vram_slots_total[(size_t)gi] += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.numa_interleaved = placement_.numa_interleaved || mp->host_arena.numa_interleaved;
            placement_.numa_bound = placement_.numa_bound || (mp->host_numa_node >= 0);
            const size_t mp_vram_b = mp->tiered_split_pools
                ? ((size_t)mp->u9_slots * mp->eb_u9.total() + (size_t)mp->t3_slots * mp->eb_t3.total())
                : ((size_t)mp->vram_slots * mp->eb.total());
            placement_.expert_vram_gib[(size_t)gi] += (double)mp_vram_b / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        size_t fb_end = 0, tb_end = 0;
        cudaMemGetInfo(&fb_end, &tb_end);
        placement_.free_gib[(size_t)gi] = (double)fb_end / (1024.0 * 1024.0 * 1024.0);
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    std::vector<int> active_numa_nodes;
    bool need_global_pool = false;
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        if (bw.moe.host_numa_node >= 0) {
            if (std::find(active_numa_nodes.begin(), active_numa_nodes.end(), bw.moe.host_numa_node) == active_numa_nodes.end()) {
                active_numa_nodes.push_back(bw.moe.host_numa_node);
            }
        } else if (bw.moe.host_arena_bytes > 0) {
            need_global_pool = true;
        }
    }
    std::sort(active_numa_nodes.begin(), active_numa_nodes.end());
    if (!active_numa_nodes.empty()) {
        std::map<int, int> node_gpu_cnt;
        for (auto& g : impl_->gpus) {
            if (g.numa_node >= 0) {
                g.numa_part_idx = node_gpu_cnt[g.numa_node]++;
            }
        }
        for (auto& g : impl_->gpus) {
            if (g.numa_node >= 0) {
                g.numa_part_count = node_gpu_cnt[g.numa_node];
            }
        }
        const int per_node_thr = (opts.cpu_threads > 0)
            ? std::max(1, opts.cpu_threads / (int)active_numa_nodes.size()) : 0;
        const bool enable_subpools = (std::getenv("STRATA_NC_CPU_SUBPOOLS") == nullptr ||
                                      std::atoi(std::getenv("STRATA_NC_CPU_SUBPOOLS")) != 0);
        for (int nd : active_numa_nodes) {
            auto np = std::make_unique<Impl::NodeCpuPool>();
            np->node = nd;
            np->pool = std::make_unique<CpuMxfp4Pool>(per_node_thr, nd);
            const int n_part = node_gpu_cnt[nd];
            if (enable_subpools && opts.cpu_threads <= 0 && n_part > 1) {
                np->prefill_pools.reserve((size_t)n_part);
                for (int p = 0; p < n_part; ++p) {
                    auto sp = std::make_unique<Impl::NodeCpuPool::PrefillSub>();
                    sp->pool = std::make_unique<CpuMxfp4Pool>(0, nd, p, n_part);
                    np->prefill_pools.push_back(std::move(sp));
                }
            }
            impl_->node_cpu_pools.push_back(std::move(np));
        }
    }
    if (active_numa_nodes.empty() || need_global_pool) {
        impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads, -1);
        const bool enable_global_subpools = (std::getenv("STRATA_NC_CPU_SUBPOOLS") == nullptr ||
                                             std::atoi(std::getenv("STRATA_NC_CPU_SUBPOOLS")) != 0);
        if (enable_global_subpools && opts.cpu_threads <= 0 && n_gpus > 1 && impl_->cpu_pool) {
            const int tot_pf = std::max(1, impl_->cpu_pool->prefill_threads());
            impl_->global_prefill_pools.reserve((size_t)n_gpus);
            for (int p = 0; p < n_gpus; ++p) {
                const int thr = std::max(1, tot_pf / n_gpus + ((p < (tot_pf % n_gpus)) ? 1 : 0));
                auto sp = std::make_unique<Impl::NodeCpuPool::PrefillSub>();
                sp->pool = std::make_unique<CpuMxfp4Pool>(thr, -1);
                impl_->global_prefill_pools.push_back(std::move(sp));
            }
        }
    }

    int tot_cpu_thr = 0, tot_pf_thr = 0;
    if (!impl_->node_cpu_pools.empty()) {
        for (const auto& np : impl_->node_cpu_pools) {
            tot_cpu_thr += np->pool->num_threads();
            tot_pf_thr  += np->pool->prefill_threads();
        }
    } else if (impl_->cpu_pool) {
        tot_cpu_thr = impl_->cpu_pool->num_threads();
        tot_pf_thr  = impl_->cpu_pool->prefill_threads();
    }

    placement_.numa_nodes = std::max(1, (int)impl_->numa_nodes_online.size());
    placement_.numa_ram_gib.assign((size_t)placement_.numa_nodes, 0.0);
    placement_.numa_pool_threads.assign((size_t)placement_.numa_nodes, 0);
    if (!impl_->numa_nodes_online.empty()) {
        const size_t il_share = impl_->numa_interleaved_bytes / impl_->numa_nodes_online.size();
        for (size_t i = 0; i < impl_->numa_nodes_online.size(); ++i) {
            const int nd = impl_->numa_nodes_online[i];
            placement_.numa_ram_gib[i] = (double)(impl_->numa_ram_bytes[i] + il_share) / (1024.0 * 1024.0 * 1024.0);
            for (const auto& np : impl_->node_cpu_pools) {
                if (np->node == nd) placement_.numa_pool_threads[i] = np->pool->num_threads();
            }
        }
    } else {
        placement_.numa_ram_gib[0] = placement_.expert_ram_gib;
        placement_.numa_pool_threads[0] = tot_cpu_thr;
    }

    if (opts.enable_vision && !impl_->is_gguf && cfg_.has_vision &&
        impl_->st.find("vision_encoder.patch_conv.weight") != nullptr) {
        int best_vis = n_gpus - 1;
        // Prefer GPU with largest borrowable pool / free VRAM (typically RTX 3060 12GB GPU 2/3)
        double best_gb = -1.0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            double sc = placement_.borrow_gib[(size_t)gi] + placement_.free_gib[(size_t)gi];
            if (sc > best_gb) { best_gb = sc; best_vis = gi; }
        }
        static const bool vision_lazy = []() {
            const char* e = std::getenv("STRATA_NC_VISION_LAZY");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        impl_->vis_gpu_slot = best_vis;
        if (vision_lazy) {
            // Keep the 3.1 GiB ViT in the safetensors files until the first image request; text-only
            // serving then avoids both the host RAM footprint and startup load time.
            placement_.vision_loaded = true;
            placement_.vision_device = impl_->vision_cpu_only ? -1 : impl_->gpus[(size_t)best_vis].dev_id;
            placement_.vision_ram_gib = 0.0;
        } else {
            std::string verr;
            if (impl_->vision.load(cfg_, impl_->st, impl_->gpus[(size_t)best_vis].dev_id, verr, impl_->vision_cpu_only)) {
                placement_.vision_loaded = true;
                placement_.vision_device = impl_->vision_cpu_only ? -1 : impl_->gpus[(size_t)best_vis].dev_id;
                placement_.vision_ram_gib = (double)impl_->vision.host_bytes() / (1024.0 * 1024.0 * 1024.0);
            } else if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Vision encoder disabled (%s)\n", verr.c_str());
            }
        }
    }
    if (impl_->nvfp4_linear_count > 0 && !opts.quiet) {
        std::fprintf(stderr, "[nc] RHT-128 NVFP4 GDP active (mode=%d): %d projection group(s) at 4.5 bpw\n",
                     impl_->gdp_nvfp4_mode, impl_->nvfp4_linear_count);
    }

    // Optional NemoSand-style cross-model Engram sidecar graft. Off unless explicitly configured via
    // CLI (--engram-*) or NEMOSAND_* env. GPU sidecar weights are allocated after the backbone pools so
    // the backbone's VRAM placement/borrow math is unchanged; the vram-reserve headroom must fit ~152 MiB.
    {
        const auto ecfg = nc_engram_config_from_env(opts.model_dir,
                                                    opts.engram_ds_dir,
                                                    opts.engram_adapter_dir,
                                                    opts.engram_tokenizer_dir,
                                                    opts.engram_file,
                                                    opts.engram_tekken_json);
        if (ecfg.enabled) {
            std::vector<NcEngramBlockGpu> block_gpus;
            for (int gi = 0; gi < n_gpus; ++gi) {
                for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
                    block_gpus.push_back({b, impl_->gpus[(size_t)gi].dev_id});
                }
            }
            auto eng = std::make_unique<NcEngram>();
            if (!eng->init(ecfg, block_gpus, err)) {
                fprintf(stderr, "[nc] NemoSand Engram init failed: %s\n", err.c_str());
                return false;
            }
            if (!eng->active()) {
                if (!opts.quiet) fprintf(stderr, "[nc] NemoSand Engram configured but no active slot; continuing without graft\n");
            } else {
                if (!opts.quiet) {
                    const auto& c = eng->config();
                    fprintf(stderr, "[nc] NemoSand Engram active: block=%d donor=%s adapter=%s alpha=[%.2f,%.2f] tau=[%.3f,%.3f] smask=[%.1f,%.1f,%.1f] window=%d mode=%s%s\n",
                            c.block_index[0], c.ds_model_dir.empty() ? c.engram_file.c_str() : c.ds_model_dir.c_str(),
                            c.adapter_dir.c_str(), c.alpha[0], c.alpha[1], c.tau[0], c.tau[1],
                            c.stream_mask[0], c.stream_mask[1], c.stream_mask[2], c.window_tokens,
                            c.shuffled ? "SHUFFLED_HASH" : "TRUE_HASH",
                            c.phase_enable ? " phase=3" : "");
                }
                placement_.act_gib[(size_t)gpu_of_block(eng->config().block_index[0])] += 0.152;
                impl_->engram = std::move(eng);
            }
        }
    }

    if (!impl_->is_gguf && impl_->st.auto_dontneed) {
        impl_->st.drop_page_cache();
    }
    impl_->slots.clear();
    impl_->slots.resize((size_t)eff_par);
    impl_->free_kv_pages.resize((size_t)kv_pool_pages);
    for (int p = 0; p < kv_pool_pages; ++p) impl_->free_kv_pages[(size_t)p] = kv_pool_pages - 1 - p;
    impl_->kv_page_ref.assign((size_t)kv_pool_pages, 0);
    impl_->swapped_slots.clear();
    impl_->clear_prefix_checkpoints();
    impl_->slot_lru_clock = 0;
    cur_slot_ = 0;
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (pf=%d, mxfp4=%s, sk=%s, numa_bind=%d, numa_il=%d) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | kv=%s dense=%s head=%s borrow=%d | P2P=%d | graphs=%d | spec_T=%d | slots=%d | kv_pool=%d | overlap=%d | promote=%d | eprof=%s | MTP=%d\n",
                     load_s, tot_cpu_thr, tot_pf_thr,
                     active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     (int)placement_.numa_bound, (int)placement_.numa_interleaved,
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     impl_->kv_wht4_active ? "WHT4" : (impl_->kv_fp8_active ? "FP8" : "BF16"),
                     impl_->dense_fp8_active ? "FP8" : "BF16",
                     (!impl_->gpus.empty() && impl_->gpus.back().output_w.is_fp8) ? "FP8" : "BF16",
                     (int)opts.borrow,
                     (int)impl_->p2p_ok, (int)impl_->use_t1_graphs, impl_->perm_T,
                     eff_par, kv_pool_toks,
                     (int)opts.shortcut_overlap, opts.promote_thresh,
                     opts.eprof ? (impl_->eprof_loaded_from_disk ? "warm" : "cold") : "off",
                     (int)impl_->mtp.loaded);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            auto gmoes = impl_->gpu_moes_for(gi, placement_);
            if (!gmoes.empty() && gmoes[0]->tiered_split_pools) {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): weights=%.2f GiB, kv=%.2f GiB, act=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%% [%d U9+%d T3], borrow=%.2f GiB / %d T3 tail)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.act_gib[(size_t)gi], placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts,
                             gmoes[0]->u9_slots, gmoes[0]->t3_slots,
                             placement_.borrow_gib[(size_t)gi], placement_.borrow_tail_slots[(size_t)gi]);
            } else {
                std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): weights=%.2f GiB, kv=%.2f GiB, act=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%, borrow=%.2f GiB / %d tail)\n",
                             opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                             placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                             placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                             placement_.act_gib[(size_t)gi], placement_.expert_vram_gib[(size_t)gi],
                             placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                             100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts,
                             placement_.borrow_gib[(size_t)gi], placement_.borrow_tail_slots[(size_t)gi]);
            }
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
        if (placement_.numa_nodes > 1 && total_ram_bytes > 0) {
            std::fprintf(stderr, " (NUMA");
            for (size_t i = 0; i < impl_->numa_nodes_online.size(); ++i) {
                std::fprintf(stderr, "%s node%d=%.2fGiB/%dt",
                             i == 0 ? "" : ",", impl_->numa_nodes_online[i],
                             placement_.numa_ram_gib[i], placement_.numa_pool_threads[i]);
            }
            std::fprintf(stderr, ")");
        }
        std::fprintf(stderr, "\n");
    }
    // Initialize MoE ordinal mapping + optional lossless RoutePred / TopicPrior hints
    impl_->moe_ord_to_block.clear();
    for (int bi = 0; bi < (int)impl_->blocks.size(); ++bi) {
        if (impl_->blocks[(size_t)bi].spec.ffn == FfnKind::MOE) {
            impl_->blocks[(size_t)bi].moe.moe_ord = (int)impl_->moe_ord_to_block.size();
            impl_->moe_ord_to_block.push_back(bi);
        }
    }
    const int n_moe_ord = (int)impl_->moe_ord_to_block.size();
    const char* rp_env = std::getenv("STRATA_NC_ROUTE_PRED");
    const char* rp_file = std::getenv("STRATA_NC_ROUTE_PRED_FILE");
    impl_->route_pred_on = false;
    if (n_moe_ord > 1 && ((rp_env && std::atoi(rp_env) != 0) || (rp_file && *rp_file))) {
        impl_->route_pred.init(n_moe_ord, cfg_.num_experts, cfg_.num_experts_per_tok);
        impl_->route_pred_on = true;
        if (rp_file && *rp_file) {
            std::string rerr;
            if (impl_->route_pred.load_wmp1(rp_file, cfg_.dim, &rerr)) {
                if (!opts.quiet) std::fprintf(stderr, "[nc] RoutePred loaded WMP1 (%s, %dx%d)\n", rp_file, n_moe_ord, cfg_.num_experts);
            } else if (!opts.quiet) {
                std::fprintf(stderr, "[nc] RoutePred WMP1 skipped (%s); using online predictor\n", rerr.c_str());
            }
        } else if (!opts.quiet) {
            std::fprintf(stderr, "[nc] STRATA_NC_ROUTE_PRED=1: online cross-layer expert predictor active (%dx%d)\n",
                         n_moe_ord, cfg_.num_experts);
        }
    }
    impl_->topic_worker.reset();
    const char* tp_file = std::getenv("STRATA_NC_TOPICS_FILE");
    if (n_moe_ord > 0 && tp_file && *tp_file) {
        std::string terr;
        auto lib = maya::opt::topics::load(tp_file, n_moe_ord, cfg_.num_experts, 0ull, &terr);
        if (lib) {
            impl_->topic_worker = std::make_unique<maya::opt::topics::Worker>(lib);
            impl_->topic_counts.assign((size_t)n_moe_ord * (size_t)cfg_.num_experts, 0u);
            impl_->topic_hist.assign((size_t)n_moe_ord * (size_t)cfg_.num_experts, 0.0f);
            impl_->topic_toks = 0;
            impl_->topic_upd_idx = 0;
            if (!opts.quiet) std::fprintf(stderr, "[nc] TopicPrior loaded (%s, %d clusters)\n", tp_file, lib->rows);
        } else if (!opts.quiet) {
            std::fprintf(stderr, "[nc] TopicPrior skipped (%s): %s\n", tp_file, terr.c_str());
        }
    }
    return true;
}

int NcEngine::cur_pos() const {
    return slot_cur_pos(cur_slot_);
}

void NcEngine::set_active_slot(int slot_id) {
    if (!impl_ || impl_->num_slots <= 0) {
        cur_slot_ = 0;
        cur_pos_ = 0;
        return;
    }
    cur_slot_ = std::clamp(slot_id, 0, impl_->num_slots - 1);
    cur_pos_ = slot_cur_pos(cur_slot_);
}

void NcEngine::set_hold_borrow(bool hold) {
    if (impl_) impl_->hold_borrow = hold;
}

bool NcEngine::release_held_borrow(std::string& err) {
    if (!impl_) return true;
    impl_->hold_borrow = false;
    return impl_->borrow_end_all(placement_, err);
}

int NcEngine::max_slots() const {
    return impl_ ? std::max(1, impl_->num_slots) : 1;
}

int NcEngine::kv_pool_pages_total() const {
    return impl_ ? impl_->kv_pool_pages : 0;
}

int NcEngine::kv_pool_pages_used() const {
    return impl_ ? std::max(0, impl_->kv_pool_pages - (int)impl_->free_kv_pages.size()) : 0;
}

int NcEngine::kv_swapped_slots() const {
    return impl_ ? (int)impl_->swapped_slots.size() : 0;
}

int NcEngine::slot_cur_pos(int slot_id) const {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return 0;
    const auto& sl = impl_->slots[(size_t)slot_id];
    if (sl.resident) return sl.pos;
    auto it = impl_->swapped_slots.find(slot_id);
    return (it != impl_->swapped_slots.end()) ? it->second.pos : sl.pos;
}

bool NcEngine::slot_is_resident(int slot_id) const {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return false;
    return impl_->slots[(size_t)slot_id].resident;
}

void NcEngine::reset_slot_state(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return;
    impl_->reset_slot_internal(slot_id, cfg_);
    if (slot_id == cur_slot_) cur_pos_ = 0;
    if (impl_->mtp.loaded && slot_id == cur_slot_) impl_->mtp.pos = 0;
}

void NcEngine::release_slot_active(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return;
    auto& sl = impl_->slots[(size_t)slot_id];
    sl.active = false;
    sl.last_use = ++impl_->slot_lru_clock;
}

int NcEngine::acquire_slot_for_prompt(const int* token_ids, int len, const uint64_t* token_hashes,
                                      const std::vector<bool>& slot_busy, std::string& err,
                                      int kv_variant) {
    (void)err;
    if (!impl_ || impl_->num_slots <= 0) return -1;
    auto is_busy = [&](int s) -> bool {
        if (s < 0 || s >= impl_->num_slots) return true;
        if (impl_->slots[(size_t)s].active) return true;
        return (s < (int)slot_busy.size()) && slot_busy[(size_t)s];
    };
    auto hash_at = [&](int i) -> uint64_t {
        return token_hashes ? token_hashes[i] : (uint64_t)(uint32_t)token_ids[i];
    };
    // Full-prompt reuse is allowed: a checkpoint at pos == len already carries the
    // hidden state of the last prompt token (saved_last_h), so the server can emit
    // the first output token without re-running the prompt.
    const int max_keep = (token_ids && len > 0) ? len : 0;

    int best_exact = -1;
    int best_exact_len = 0;
    int best_ckpt = -1;
    int best_ckpt_len = 0;
    int best_prefix_len = 0;
    int first_empty = -1;
    int lru_idle = -1;

    for (int s = 0; s < impl_->num_slots; ++s) {
        if (is_busy(s)) continue;
        const auto& sl = impl_->slots[(size_t)s];
        if (sl.resident && sl.pos == 0 && impl_->swapped_slots.count(s) == 0 && first_empty < 0) {
            first_empty = s;
        }
        if (lru_idle < 0 || sl.last_use < impl_->slots[(size_t)lru_idle].last_use) {
            lru_idle = s;
        }
        if (max_keep > 0 && sl.resident && sl.kv_variant == kv_variant &&
            sl.pos > 0 && sl.pos <= max_keep &&
            (int)sl.kv_hashes.size() >= sl.pos && sl.pos > best_exact_len) {
            bool ok = true;
            for (int i = 0; i < sl.pos; ++i) {
                if (sl.kv_hashes[(size_t)i] != hash_at(i)) { ok = false; break; }
            }
            if (ok) { best_exact = s; best_exact_len = sl.pos; }
        }
    }

    if (max_keep > 0) {
        for (const auto& cp : impl_->kv_ckpts) {
            const int s = cp.slot_id;
            if (is_busy(s) || cp.kv_variant != kv_variant || cp.pos <= 0 ||
                cp.pos > max_keep || cp.pos <= best_ckpt_len) continue;
            const auto& sl = impl_->slots[(size_t)s];
            if (!sl.resident || cp.pos > sl.pos || cp.pos > (int)sl.dsa_resident_hashes.size()) continue;
            bool ok = true;
            for (int p = 0; p < cp.pos; ++p) {
                if (cp.hashes[(size_t)p] != hash_at(p) ||
                    cp.hashes[(size_t)p] != sl.dsa_resident_hashes[(size_t)p]) {
                    ok = false; break;
                }
            }
            if (ok) { best_ckpt = s; best_ckpt_len = cp.pos; }
        }
        for (const auto& cp : impl_->prefix_ckpts) {
            if (cp.kv_variant != kv_variant || cp.pos <= 0 ||
                cp.pos > max_keep || cp.pos <= best_prefix_len) continue;
            if ((int)cp.hashes.size() != cp.pos) continue;
            const int npg = (cp.pos + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE;
            if ((int)cp.pages.size() != npg) continue;
            bool ok = true;
            for (int p = 0; p < cp.pos; ++p) {
                if (cp.hashes[(size_t)p] != hash_at(p)) { ok = false; break; }
            }
            if (ok) best_prefix_len = cp.pos;
        }
    }

    int chosen = -1;
    if (best_prefix_len > best_exact_len && best_prefix_len > best_ckpt_len) {
        chosen = (first_empty >= 0) ? first_empty : lru_idle;
    } else if (best_exact >= 0) chosen = best_exact;
    else if (best_ckpt >= 0) chosen = best_ckpt;
    else if (first_empty >= 0) chosen = first_empty;
    else if (lru_idle >= 0) chosen = lru_idle;
    if (chosen < 0) return -1;

    set_active_slot(chosen);
    prepare_kv_prefix(token_ids, len, token_hashes, kv_variant);
    impl_->slots[(size_t)chosen].active = true;
    impl_->slots[(size_t)chosen].last_use = ++impl_->slot_lru_clock;
    cur_pos_ = impl_->slots[(size_t)chosen].pos;
    return chosen;
}

void NcEngine::reset_state() {
    if (!impl_) return;
    for (int s = 0; s < impl_->num_slots; ++s) {
        impl_->reset_slot_internal(s, cfg_);
    }
    impl_->kv_ckpts.clear();
    impl_->clear_prefix_checkpoints();
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    cur_slot_ = 0;
    cur_pos_ = 0;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err,
                              const PrefillProgressFn& on_progress,
                              const std::vector<NcEncodedImage>* images,
                              const uint64_t* token_hashes) {
    return forward_slot_tokens(cur_slot_, token_ids, T, need_full_logits,
                               out_last_logits, out_greedy_id, err, on_progress, images, token_hashes);
}

bool NcEngine::forward_slot_tokens(int slot_id, const int* token_ids, int T,
                                   bool need_full_logits,
                                   std::vector<float>* out_last_logits,
                                   int* out_greedy_id,
                                   std::string& err,
                                   const PrefillProgressFn& on_progress,
                                   const std::vector<NcEncodedImage>* images,
                                   const uint64_t* token_hashes) {
    if (T <= 0) return true;
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) {
        err = "invalid slot_id: " + std::to_string(slot_id);
        return false;
    }
    cur_slot_ = slot_id;
    auto& sl = impl_->slots[(size_t)slot_id];
    impl_->decode_promos_this_step.store(0, std::memory_order_relaxed);
    impl_->decode_step_seq.fetch_add(1, std::memory_order_relaxed);
    for (auto& g_p : impl_->gpus) g_p.decode_promos_this_step = 0;
    if (impl_->ablate_loaded) {
        const uint8_t f = (slot_id < (int)impl_->slot_ablate.size()) ? impl_->slot_ablate[(size_t)slot_id] : (uint8_t)0;
        impl_->ablate_any_step = (f != 0);
        uint8_t* hf = impl_->h_ablate_flags;
        if (hf) {
            const int n = (T < (int)impl_->ablate_flags_cap) ? T : (int)impl_->ablate_flags_cap;
            for (int i = 0; i < n; ++i) hf[i] = f;
        }
    } else {
        impl_->ablate_any_step = false;
    }
    const auto t_prog0 = std::chrono::steady_clock::now();
    std::mutex prog_mu;
    int prog_max = 0;
    auto report_prog = [&](int read_toks) {
        if (!on_progress || T <= 1) return;
        int clamped = std::max(0, std::min(T, read_toks));
        double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prog0).count();
        std::lock_guard<std::mutex> lk(prog_mu);
        if (clamped >= prog_max) {
            prog_max = clamped;
            on_progress(prog_max, T, el_ms);
        }
    };
    const int cur_slot_pos = slot_cur_pos(slot_id);
    if (cur_slot_pos + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_slot_pos) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }
    if (!impl_->ensure_slot_pages(slot_id, cur_slot_pos + T, nullptr, cfg_, err)) return false;

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();
    const int orig_pos = sl.pos;
    cur_pos_ = orig_pos;

    std::vector<const uint16_t*> img_emb_overrides;
    if (images != nullptr && !images->empty()) {
        std::vector<const uint16_t*> flat_rows;
        for (const auto& im : *images) {
            const int n_rows = im.num_img_tokens();
            if ((int)im.embeddings_bf16.size() != n_rows * H) {
                err = "forward_tokens: image embedding size mismatch";
                return false;
            }
            for (int r = 0; r < n_rows; ++r) {
                flat_rows.push_back(im.embeddings_bf16.data() + (size_t)r * (size_t)H);
            }
        }
        img_emb_overrides.assign((size_t)T, nullptr);
        size_t rcursor = 0;
        for (int t = 0; t < T; ++t) {
            if (token_ids[t] == cfg_.vis_image_token_id) {
                if (rcursor >= flat_rows.size()) {
                    err = "forward_tokens: more [IMG] tokens than encoded image embeddings";
                    return false;
                }
                img_emb_overrides[(size_t)t] = flat_rows[rcursor++];
            }
        }
        if (rcursor != flat_rows.size()) {
            err = "forward_tokens: image embedding count mismatch with [IMG] tokens";
            return false;
        }
    }
    const uint16_t* const* emb_ov_ptr = img_emb_overrides.empty() ? nullptr : img_emb_overrides.data();

    auto record_kv_committed = [&]() {
        if (impl_->record_gdp_hist) return;
        const size_t new_len = (size_t)(orig_pos + T);
        if (sl.kv_toks.size() < new_len) {
            sl.kv_toks.resize(new_len);
            sl.kv_hashes.resize(new_len);
        }
        if (sl.dsa_resident_hashes.size() < new_len) {
            sl.dsa_resident_hashes.resize(new_len, 0ULL);
        }
        for (int i = 0; i < T; ++i) {
            const size_t p = (size_t)(orig_pos + i);
            uint64_t th = token_hashes ? token_hashes[i] : (uint64_t)(uint32_t)token_ids[i];
            if (sl.dsa_resident_hashes[p] != th) {
                for (auto it = impl_->kv_ckpts.begin(); it != impl_->kv_ckpts.end();) {
                    if (it->slot_id == slot_id && (size_t)it->pos > p) it = impl_->kv_ckpts.erase(it);
                    else ++it;
                }
            }
            sl.kv_toks[p] = token_ids[i];
            sl.kv_hashes[p] = th;
            sl.dsa_resident_hashes[p] = th;
        }
    };

    static const int pipe_chunk_env = []() {
        const char* e = std::getenv("STRATA_NC_PIPE_CHUNK");
        return e ? std::atoi(e) : 0;
    }();
    const int pipe_chunk = pipe_chunk_env > 0
                         ? std::min(opts_.max_chunk, std::max(1, pipe_chunk_env))
                         : (T > opts_.max_chunk) ? opts_.max_chunk
                         : (n_gpus > 1 && !do_dump && !need_full_logits && T > 2048)
                             ? std::min(opts_.max_chunk, 2048)
                             : opts_.max_chunk;
    const int max_chunk_run = std::min(T, pipe_chunk);
    const bool use_borrow = (max_chunk_run > impl_->perm_T);

    // Periodic aligned prefix checkpoints for cross-slot KV prefix sharing.
    static const bool prefix_ckpt_disabled = []() {
        const char* e = std::getenv("STRATA_NC_PREFIX_CKPT");
        return e != nullptr && std::atoi(e) == 0;
    }();
    struct PrefixCkptBuild {
        Impl::GdpCheckpoint ck;
        std::atomic<int> parts{0};
    };
    std::map<int, std::shared_ptr<PrefixCkptBuild>> prefix_builds;
    std::vector<uint64_t> prefix_base_hashes;
    std::vector<uint64_t> prefix_input_hashes;
    const bool pipe_wavefront = (T > pipe_chunk && n_gpus > 1 && !do_dump && !impl_->ltd_cap.active);
    if (!prefix_ckpt_disabled && !impl_->record_gdp_hist && !do_dump && T > 1 &&
        (int)sl.kv_hashes.size() == orig_pos) {
        const int step = pipe_wavefront ? pipe_chunk : opts_.max_chunk;
        const int first = ((orig_pos / Impl::PREFIX_CKPT_STRIDE) + 1) * Impl::PREFIX_CKPT_STRIDE;
        const int end = orig_pos + T;
        const int n_gdp = (int)impl_->gdp_states.size();
        for (int p = first; p <= end; p += Impl::PREFIX_CKPT_STRIDE) {
            if (p <= orig_pos) continue;
            if (((p - orig_pos) % step) != 0 && p != end) continue;
            auto b = std::make_shared<PrefixCkptBuild>();
            b->ck.slot_id = -1;
            b->ck.pos = p;
            b->ck.kv_variant = sl.kv_variant;
            b->ck.mtp_pos = 0;
            b->ck.q_conv.resize((size_t)n_gdp);
            b->ck.k_conv.resize((size_t)n_gdp);
            b->ck.v_conv.resize((size_t)n_gdp);
            b->ck.ssm.resize((size_t)n_gdp);
            prefix_builds.emplace(p, std::move(b));
        }
        if (!prefix_builds.empty()) {
            prefix_base_hashes.assign(sl.kv_hashes.begin(), sl.kv_hashes.begin() + orig_pos);
            prefix_input_hashes.resize((size_t)T);
            for (int i = 0; i < T; ++i) {
                prefix_input_hashes[(size_t)i] = token_hashes ? token_hashes[i] : (uint64_t)(uint32_t)token_ids[i];
            }
        }
    }
    auto finalize_prefix_builds = [&]() {
        for (auto& kvp : prefix_builds) {
            auto& b = kvp.second;
            if (b->parts.load(std::memory_order_acquire) != n_gpus) continue;
            if (impl_->mtp.loaded && b->ck.mtp_pos != b->ck.pos - 1) continue;
            std::vector<uint64_t> hs;
            hs.reserve((size_t)b->ck.pos);
            hs.insert(hs.end(), prefix_base_hashes.begin(), prefix_base_hashes.end());
            const int need = b->ck.pos - orig_pos;
            if (need < 0 || need > (int)prefix_input_hashes.size()) continue;
            hs.insert(hs.end(), prefix_input_hashes.begin(), prefix_input_hashes.begin() + need);
            if ((int)hs.size() != b->ck.pos) continue;
            const int npg = (b->ck.pos + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE;
            if ((int)sl.pages.size() < npg) continue;
            b->ck.hashes = std::move(hs);
            b->ck.pages.clear();
            b->ck.pages.reserve((size_t)npg);
            for (int i = 0; i < npg; ++i) {
                const int32_t pg = sl.pages[(size_t)i];
                impl_->retain_kv_page(pg);
                b->ck.pages.push_back(pg);
            }
            impl_->store_prefix_checkpoint(std::move(b->ck));
        }
    };
    auto capture_prefix_build_sync = [&](PrefixCkptBuild& b) {
        for (int gi = 0; gi < n_gpus; ++gi) impl_->capture_gdp_state_gpu(slot_id, gi, cfg_, b.ck);
        impl_->capture_saved_last_h(slot_id, cfg_, b.ck);
        b.ck.mtp_pos = sl.mtp_pos;
        b.parts.store(n_gpus, std::memory_order_release);
    };
    auto capture_prefix_build_gpu = [&](int gi, const std::shared_ptr<PrefixCkptBuild>& b) {
        impl_->capture_gdp_state_gpu(slot_id, gi, cfg_, b->ck);
        if (gi == n_gpus - 1) {
            impl_->capture_saved_last_h(slot_id, cfg_, b->ck);
            b->ck.mtp_pos = sl.mtp_pos;
        }
        b->parts.fetch_add(1, std::memory_order_acq_rel);
    };
    auto tpp_all0 = (impl_->prof_enabled && T > 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (impl_->prof_enabled && T > 1) {
        impl_->prof_pp_router_ms = 0.0; impl_->prof_pp_mixer_ms = 0.0;
        impl_->prof_pp_gmoe_ms = 0.0;   impl_->prof_pp_cpu_ms = 0.0;
        impl_->prof_pp_borrow_ms = 0.0;
        for (int k = 0; k < 8; ++k) {
            impl_->prof_pp_gpu_ms[k] = 0.0;
            impl_->prof_pp_gdp_ms[k] = 0.0;
            impl_->prof_pp_dsa_ms[k] = 0.0;
            impl_->prof_pp_dense_ms[k] = 0.0;
            impl_->prof_pp_moe_ms[k] = 0.0;
            impl_->prof_pp_vram_tc_ms[k] = 0.0;
            impl_->prof_pp_stream_ms[k] = 0.0;
            impl_->prof_pp_memcpy_ms[k] = 0.0;
            impl_->prof_pp_cold_bytes[k] = 0;
        }
    }
    if (use_borrow) {
        auto tb0 = std::chrono::steady_clock::now();
        if (!impl_->borrow_begin_all(placement_, cfg_, opts_, max_chunk_run, err)) return false;
        if (impl_->prof_enabled && T > 1) {
            impl_->prof_pp_borrow_ms.store(impl_->prof_pp_borrow_ms.load() +
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count());
        }
    } else {
        if (!impl_->borrow_pause_all(err)) return false;
    }
    struct BorrowScope {
        NcEngine::Impl* impl = nullptr;
        const NcPlacementSummary* pl = nullptr;
        bool active = false;
        std::string* errp = nullptr;
        bool failed = false;
        ~BorrowScope() {
            if (active && impl) {
                std::string berr;
                bool ok = impl->hold_borrow ? impl->borrow_pause_all(berr)
                                            : impl->borrow_end_all(*pl, berr);
                if (!ok && errp && errp->empty()) {
                    *errp = berr;
                    failed = true;
                }
            }
        }
    } borrow_guard{impl_.get(), &placement_, use_borrow, &err, false};

    const bool df2_cap_this = impl_->dflash2.loaded() && !do_dump &&
                              (orig_pos == 0 || impl_->dflash2.slot_ready(slot_id, orig_pos));
    impl_->df2_capture_taps = df2_cap_this;
    struct Df2CapGuard {
        bool& flag;
        ~Df2CapGuard() { flag = false; }
    } df2_cap_guard{impl_->df2_capture_taps};

    // NemoSand Engram graft rows for this forward call (causal history = committed slot prefix + this
    // call's token list; works identically for prefill chunks, decode, and speculative verification).
    std::vector<NcEngramRow> eng_rows;
    if (impl_->engram && (impl_->engram->active_for_block(1) || impl_->engram->active_for_block(14))) {
        eng_rows.resize((size_t)T);
        for (int i = 0; i < T; ++i) {
            eng_rows[(size_t)i].base_tokens = sl.kv_toks.empty() ? nullptr : sl.kv_toks.data();
            eng_rows[(size_t)i].base_len = orig_pos;
            eng_rows[(size_t)i].ext_tokens = token_ids;
            eng_rows[(size_t)i].ext_len = T;
            eng_rows[(size_t)i].pos = orig_pos + i;
        }
    }

    auto run_gpu_stage_blocks = [&](int gi, int chunk, int pos_start, bool allow_dump,
                                    bool overlap_cpu, bool lock_cpu_pool, NcStats& st_out,
                                    int df2_ring_slot = 0, std::string* step_err = nullptr) -> bool {
        auto& g = impl_->gpus[(size_t)gi];
        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        const int L_moe = cfg_.expert_latent_dim;
        const int K_moe = cfg_.num_experts_per_tok;
        const int32_t* d_bt = g.slot_bt(slot_id);
        const bool can_graph_t1 = (slot_id >= 0 && slot_id < impl_->num_slots && chunk == 1 &&
                                   impl_->use_t1_graphs && !allow_dump && !impl_->record_gdp_hist &&
                                   g.d_perm_ws != nullptr && !g.ws_on_tail);
        const bool can_graph_tv = (slot_id >= 0 && slot_id < impl_->num_slots &&
                                   chunk >= 2 && chunk <= 1 + BlockWeights::VERIFY_GRAPH_N &&
                                   impl_->use_t1_graphs && !allow_dump && impl_->record_gdp_hist &&
                                   !impl_->prof_detail &&
                                   g.d_perm_ws != nullptr && !g.ws_on_tail &&
                                   K_moe <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const bool can_graph_step = can_graph_t1 || can_graph_tv;
        const bool is_tv_graph = can_graph_tv;
        const int  tv_idx = is_tv_graph ? (chunk - 2) : 0;
        auto slot_graph_ref = [&](std::vector<cudaGraphExec_t>& vec) -> cudaGraphExec_t& {
            if ((int)vec.size() <= slot_id) vec.resize((size_t)slot_id + 1u, nullptr);
            return vec[(size_t)slot_id];
        };
        auto run_or_capture = [&](cudaGraphExec_t& exec, auto&& fn) {
            if (exec != nullptr) {
                cudaGraphLaunch(exec, g.stream);
                return;
            }
            cudaGraph_t gr = nullptr;
            if (cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                fn();
                if (cudaStreamEndCapture(g.stream, &gr) == cudaSuccess && gr != nullptr) {
                    if (cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        cudaGraphDestroy(gr);
                        cudaGraphLaunch(exec, g.stream);
                        return;
                    }
                    cudaGraphDestroy(gr);
                } else if (gr) {
                    cudaGraphDestroy(gr);
                }
            }
            cudaGetLastError();
            impl_->use_t1_graphs = false;
            fn();
        };

        impl_->upload_ablate_flags(g, chunk);
        const bool fuse_wide_reads = (!cfg_.wide_residual_prebaked && R == 3 && (H & 3) == 0 && H <= 6144);
        const bool fuse_wide_wr = fuse_wide_reads;
        for (int b = b0; b < b1; ++b) {
            if (impl_->engram && impl_->engram->active_for_block(b)) {
                const int row0 = pos_start - orig_pos;
                if (row0 >= 0 && row0 + chunk <= (int)eng_rows.size()) {
                    std::string eerr;
                    if (!impl_->engram->inject_block(b, eng_rows.data() + row0, chunk,
                                                     g.dev_id, g.stream, g.cublas, g.d_streams,
                                                     H, R, cfg_.norm_eps, T == 1, eerr)) {
                        if (step_err) *step_err = eerr;
                        return false;
                    }
                }
            }
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;

            const bool pb = cfg_.wide_residual_prebaked;
            const bool dec_q8 = (chunk == 1 && impl_->is_gguf);
            bool mixer_norm_ready = false;
            if (spec.ffn == FfnKind::MOE) {
                uint8_t* sc_q8 = (dec_q8 && ((nc_qtype_is_kquant(bw.moe.gate.qtype) && bw.moe.gate.hadamard_block == 0) ||
                                             (nc_qtype_is_kquant(bw.moe.down_proj.qtype) && bw.moe.down_proj.hadamard_block == 0)))
                                 ? g.d_act_q8 : nullptr;
                if (can_graph_step) {
                    impl_->commit_promo(bw.moe);
                    auto& router_ge = is_tv_graph ? bw.graph_router_tv[tv_idx] : bw.graph_router_t1;
                    run_or_capture(router_ge, [&]() {
                        if (fuse_wide_reads) {
                            nc_wide_read2_rmsnorm(g.d_streams,
                                                  bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                  bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                                                  chunk, H, R, cfg_.norm_eps, g.stream, pb);
                        } else {
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        }
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8, true);
                    });
                    mixer_norm_ready = fuse_wide_reads;
                    if (K_moe <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr) {
                        cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h,
                                        512u + (size_t)chunk * (size_t)L_moe * sizeof(float),
                                        cudaMemcpyDeviceToHost, g.stream);
                    } else {
                        cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)chunk * (size_t)K_moe * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)chunk * (size_t)K_moe * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                        cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)chunk * (size_t)L_moe * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
                    }
                    cudaEventRecord(g.ev_router, g.stream);
                } else {
                    if (fuse_wide_reads) {
                        nc_wide_read2_rmsnorm(g.d_streams,
                                              bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut,
                                              bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                                              chunk, H, R, cfg_.norm_eps, g.stream, pb);
                        mixer_norm_ready = true;
                    } else {
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                    }
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                }
            }

            if (can_graph_step && spec.mixer == MixerKind::GDP && spec.ffn == FfnKind::MOE) {
                const bool gdp_folded = (bw.gdp.w_fused_in.hadamard_block > 0 || bw.gdp.wq.hadamard_block > 0);
                uint8_t* attn_q8 = (dec_q8 && !gdp_folded) ? g.d_act_q8 : nullptr;
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype) && bw.moe.shared_w1.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                auto& gdp_ge = slot_graph_ref(is_tv_graph ? bw.graph_gdp_shared_tv[tv_idx] : bw.graph_gdp_shared_t1);
                run_or_capture(gdp_ge, [&]() {
                    if (!mixer_norm_ready) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                             bw.attn_norm, g.d_normed,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    }
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8, slot_id);
                    if (fuse_wide_wr) {
                        impl_->wide_write_read_rmsnorm_opt_ablate(
                            g, b, g.d_mixer_out,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg_.wide_max_forget,
                            bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                            chunk, H, R, cfg_.norm_eps, pb, true);
                    } else {
                        impl_->wide_write_opt_ablate(
                            g, b, g.d_mixer_out, nullptr,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                            cfg_.wide_max_forget, chunk, H, R, pb, true);
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    }
                    impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                });
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                             overlap_cpu, opts_.promote_thresh,
                                             st_out, moe_plan, lock_cpu_pool);
                impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, st_out, moe_plan, lock_cpu_pool, true);
                uint8_t* lat_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.up_proj.qtype) && bw.moe.up_proj.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                auto& up_ge = is_tv_graph ? bw.graph_moe_up_tv[tv_idx] : bw.graph_moe_up_t1;
                run_or_capture(up_ge, [&]() {
                    nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed,
                                           chunk, L_moe, cfg_.norm_eps, g.stream, lat_q8);
                    nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out,
                              chunk, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8);
                    impl_->wide_write_opt_ablate(
                        g, b, g.d_routed_out, g.d_shared_out,
                        bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                        cfg_.wide_max_forget, chunk, H, R, pb, true);
                });
            } else if (can_graph_step && spec.mixer == MixerKind::GDP && spec.ffn == FfnKind::DENSE) {
                const bool gdp_folded = (bw.gdp.w_fused_in.hadamard_block > 0 || bw.gdp.wq.hadamard_block > 0);
                uint8_t* attn_q8 = (dec_q8 && !gdp_folded) ? g.d_act_q8 : nullptr;
                uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype) && bw.dense.w1.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype) && bw.dense.w2.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                auto& dense_ge = slot_graph_ref(is_tv_graph ? bw.graph_dense_tv[tv_idx] : bw.graph_dense_t1);
                run_or_capture(dense_ge, [&]() {
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8, slot_id);
                    if (fuse_wide_wr) {
                        impl_->wide_write_read_rmsnorm_opt_ablate(
                            g, b, g.d_mixer_out,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg_.wide_max_forget,
                            bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                            chunk, H, R, cfg_.norm_eps, pb, true);
                    } else {
                        impl_->wide_write_opt_ablate(
                            g, b, g.d_mixer_out, nullptr,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                            cfg_.wide_max_forget, chunk, H, R, pb, true);
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    }
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8);
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8);
                    impl_->wide_write_opt_ablate(
                        g, b, g.d_ffn_out, nullptr,
                        bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                        cfg_.wide_max_forget, chunk, H, R, pb, true);
                });
            } else if (can_graph_step && spec.mixer == MixerKind::GDP && spec.ffn == FfnKind::NONE) {
                const bool gdp_folded = (bw.gdp.w_fused_in.hadamard_block > 0 || bw.gdp.wq.hadamard_block > 0);
                uint8_t* attn_q8 = (dec_q8 && !gdp_folded) ? g.d_act_q8 : nullptr;
                auto& none_ge = slot_graph_ref(is_tv_graph ? bw.graph_gdp_none_tv[tv_idx] : bw.graph_gdp_none_t1);
                run_or_capture(none_ge, [&]() {
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8, slot_id);
                    impl_->wide_write_opt_ablate(
                        g, b, g.d_mixer_out, nullptr,
                        bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                        cfg_.wide_max_forget, chunk, H, R, pb, true);
                });
            } else {
                const bool mix_folded = (spec.mixer == MixerKind::GDP)
                    ? (bw.gdp.w_fused_in.hadamard_block > 0 || bw.gdp.wq.hadamard_block > 0)
                    : (bw.dsa.w_fused_in.hadamard_block > 0 || bw.dsa.wq.hadamard_block > 0);
                uint8_t* attn_q8 = (dec_q8 && !mix_folded) ? g.d_act_q8 : nullptr;
                if (!mixer_norm_ready) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                }
                if (spec.mixer == MixerKind::GDP) {
                    auto tm0 = (impl_->prof_detail && chunk > 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (impl_->prof_detail && chunk > 1) cudaStreamSynchronize(g.stream);
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8, slot_id);
                    if (impl_->prof_detail && chunk > 1) {
                        cudaStreamSynchronize(g.stream);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                        impl_->prof_pp_gdp_ms[(size_t)gi].store(impl_->prof_pp_gdp_ms[(size_t)gi].load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
                    }
                } else {
                    auto tm0 = (impl_->prof_detail && chunk > 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (impl_->prof_detail && chunk > 1) cudaStreamSynchronize(g.stream);
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, pos_start, chunk, attn_q8, d_bt);
                    if (impl_->prof_detail && chunk > 1) {
                        cudaStreamSynchronize(g.stream);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                        impl_->prof_pp_dsa_ms[(size_t)gi].store(impl_->prof_pp_dsa_ms[(size_t)gi].load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
                    }
                }

                const bool defer_wr_to_graph = (can_graph_step && spec.ffn == FfnKind::MOE);
                bool ffn_read_ready = false;
                if (!defer_wr_to_graph) {
                    if (spec.ffn != FfnKind::NONE && fuse_wide_wr) {
                        impl_->wide_write_read_rmsnorm_opt_ablate(
                            g, b, g.d_mixer_out,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg_.wide_max_forget,
                            bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                            chunk, H, R, cfg_.norm_eps, pb, false);
                        ffn_read_ready = true;
                    } else {
                        impl_->wide_write_opt_ablate(
                            g, b, g.d_mixer_out, nullptr,
                            bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                            cfg_.wide_max_forget, chunk, H, R, pb, false);
                    }
                }
                if (spec.ffn == FfnKind::MOE && chunk >= 64 && g.ev_mixer_done) {
                    cudaEventRecord(g.ev_mixer_done, g.stream);
                }

                if (spec.ffn == FfnKind::DENSE) {
                    auto tf0 = (impl_->prof_detail && chunk > 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (impl_->prof_detail && chunk > 1) cudaStreamSynchronize(g.stream);
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype) && bw.dense.w1.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                    if (!ffn_read_ready) {
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    }
                    nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8);
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype) && bw.dense.w2.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8);
                    nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8);
                    impl_->wide_write_opt_ablate(
                        g, b, g.d_ffn_out, nullptr,
                        bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                        cfg_.wide_max_forget, chunk, H, R, pb, false);
                    if (impl_->prof_detail && chunk > 1) {
                        cudaStreamSynchronize(g.stream);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        impl_->prof_pp_dense_ms[(size_t)gi].store(impl_->prof_pp_dense_ms[(size_t)gi].load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
                    }
                } else if (spec.ffn == FfnKind::MOE) {
                    auto tf0 = (impl_->prof_detail && chunk > 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype) && bw.moe.shared_w1.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                    if (can_graph_step) {
                        auto& dsa_sh_ge = is_tv_graph ? bw.graph_dsa_shared_tv[tv_idx] : bw.graph_dsa_shared_t1;
                        run_or_capture(dsa_sh_ge, [&]() {
                            if (fuse_wide_wr) {
                                impl_->wide_write_read_rmsnorm_opt_ablate(
                                    g, b, g.d_mixer_out,
                                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg_.wide_max_forget,
                                    bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                                    chunk, H, R, cfg_.norm_eps, pb, true);
                            } else {
                                impl_->wide_write_opt_ablate(
                                    g, b, g.d_mixer_out, nullptr,
                                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                    cfg_.wide_max_forget, chunk, H, R, pb, true);
                                nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                                     bw.ffn_norm, g.d_ffn_in,
                                                     chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                            }
                            impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                        });
                    } else {
                        if (!ffn_read_ready) {
                            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                                 bw.ffn_norm, g.d_ffn_in,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        }
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 overlap_cpu, opts_.promote_thresh,
                                                 st_out, moe_plan, lock_cpu_pool);
                    if (can_graph_step) {
                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, st_out, moe_plan, lock_cpu_pool, true);
                        uint8_t* lat_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.up_proj.qtype) && bw.moe.up_proj.hadamard_block == 0) ? g.d_act_q8 : nullptr;
                        auto& up_ge = is_tv_graph ? bw.graph_moe_up_tv[tv_idx] : bw.graph_moe_up_t1;
                        run_or_capture(up_ge, [&]() {
                            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed,
                                                   chunk, L_moe, cfg_.norm_eps, g.stream, lat_q8);
                            nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out,
                                      chunk, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8);
                            impl_->wide_write_opt_ablate(
                                g, b, g.d_routed_out, g.d_shared_out,
                                bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                cfg_.wide_max_forget, chunk, H, R, pb, true);
                        });
                    } else {
                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, st_out, moe_plan, lock_cpu_pool);
                        impl_->wide_write_opt_ablate(
                            g, b, g.d_routed_out, g.d_shared_out,
                            bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                            cfg_.wide_max_forget, chunk, H, R, pb, false);
                    }
                    if (impl_->prof_detail && chunk > 1) {
                        cudaStreamSynchronize(g.stream);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                        impl_->prof_pp_moe_ms[(size_t)gi].store(impl_->prof_pp_moe_ms[(size_t)gi].load(std::memory_order_relaxed) + ms, std::memory_order_relaxed);
                    }
                }
            }

            if (impl_->df2_capture_taps && chunk >= 1 && g.d_ffn_out != nullptr) {
                const int ti = impl_->dflash2.tap_index_for_block(b);
                if (ti >= 0 && (size_t)ti < impl_->df2_read_logits.size() && impl_->df2_read_logits[(size_t)ti] != nullptr) {
                    const __nv_bfloat16* nw = ((size_t)ti < impl_->df2_norm_w_gpu.size()) ? impl_->df2_norm_w_gpu[(size_t)ti] : nullptr;
                    __nv_bfloat16* local_d = impl_->dflash2.local_tap_dev_buf(ti, chunk, df2_ring_slot);
                    if (local_d != nullptr) {
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 local_d, chunk, H, R, cfg_.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg_.wide_residual_prebaked, g.stream);
                        impl_->dflash2.set_local_tap_used(ti, true);
                    } else {
                        impl_->dflash2.set_local_tap_used(ti, false);
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 g.d_ffn_out, chunk, H, R, cfg_.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg_.wide_residual_prebaked, g.stream);
                        uint16_t* dst_h = impl_->dflash2.host_tap_buf(ti, df2_ring_slot);
                        cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, df2_ring_slot);
                        if (dst_h && ev_t) {
                            cudaMemcpyAsync(dst_h, g.d_ffn_out, (size_t)chunk * (size_t)H * 2u, cudaMemcpyDeviceToHost, g.stream);
                            cudaEventRecord(ev_t, g.stream);
                        }
                    }
                }
            }

            if (impl_->ltd_cap.active && chunk >= 1 && g.d_ffn_out != nullptr) {
                const int lti = impl_->ltd_cap.tap_index(b);
                if (lti >= 0) {
                    nc_df2_tap_block_readout(g.d_streams, nullptr, nullptr, g.d_ffn_out,
                                             chunk, H, R, cfg_.norm_eps,
                                             NcDf2TapMode::MEAN, cfg_.wide_residual_prebaked, g.stream);
                    auto& hbuf = impl_->ltd_cap.chunk_bf16[(size_t)lti];
                    hbuf.resize((size_t)chunk * (size_t)H);
                    cudaMemcpyAsync(hbuf.data(), g.d_ffn_out, (size_t)chunk * (size_t)H * 2u,
                                    cudaMemcpyDeviceToHost, g.stream);
                    cudaStreamSynchronize(g.stream);
                }
            }

            static const bool dump_all = (std::getenv("STRATA_NC_DUMP_ALL") != nullptr);
            if (allow_dump && (dump_all || b <= 5 || b == cfg_.num_blocks() - 1)) {
                char fn[256];
                std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
            }
        }
        return true;
    };

    auto finish_last_chunk_logits = [&](GpuCtx& gl, int chunk, uint8_t* head_q8) -> bool {
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.saved_last_h_slot(slot_id, H), last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        if (do_dump) {
            impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                           opts_.dump_taps_dir + "/final_norm.bin");
            impl_->taps_dumped = true;
        }
        const bool use_head2_fast_argmax = (!need_full_logits && out_greedy_id != nullptr &&
                                            gl.output_w.head2 != nullptr && gl.output_w.head2->valid());
        if (use_head2_fast_argmax) {
            maya::head2::launch_certified_argmax_bf16(*gl.output_w.head2, reinterpret_cast<const uint16_t*>(last_h),
                                                      gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        } else if (need_full_logits || out_greedy_id != nullptr) {
            // head_q8 aliases gl.d_act_q8, which MTP prefill/decode catch-up may have
            // overwritten after nc_wide_read_rmsnorm produced it. Re-quantize the
            // final hidden state immediately before the output head when prequantized.
            if (head_q8 != nullptr) {
                nc_quant_bf16_to_act_img(last_h, head_q8, 1, H, gl.stream);
            }
            nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, head_q8, gl.d_act_q8);
        }
        if (need_full_logits && out_last_logits) {
            const size_t vbytes = (size_t)cfg_.vocab_size * sizeof(float);
            float* dst_p = gl.h_logits_pinned;
            out_last_logits->resize((size_t)cfg_.vocab_size);
            if (dst_p) {
                NC_CUDA_CHECK(cudaMemcpyAsync(dst_p, gl.d_logits, vbytes, cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                std::memcpy(out_last_logits->data(), dst_p, vbytes);
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits, vbytes, cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            if (out_greedy_id) {
                int best = 0;
                float bv = (*out_last_logits)[0];
                for (int i = 1; i < cfg_.vocab_size; ++i) {
                    if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                }
                *out_greedy_id = best;
            }
        } else if (out_greedy_id) {
            if (!use_head2_fast_argmax) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        } else if (!impl_->record_gdp_hist || use_borrow) {
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        }
        return true;
    };

    // 4-GPU wavefront pipelined prefill when T spans multiple chunks and taps are inactive (now supports MTP too!)
    if (T > pipe_chunk && n_gpus > 1 && !do_dump) {
        const int nc = (T + pipe_chunk - 1) / pipe_chunk;
        struct PipeEdge {
            std::mutex mu;
            std::condition_variable cv;
            int ready_chunk = -1;
            int consumed_chunk = -1;
        };
        std::vector<PipeEdge> edges((size_t)(n_gpus - 1));
        std::vector<NcStats> stage_stats((size_t)n_gpus);
        std::vector<std::string> stage_err((size_t)n_gpus);
        std::atomic<bool> aborted{false};

        auto abort_pipe = [&]() {
            aborted.store(true, std::memory_order_release);
            for (auto& ed : edges) {
                std::lock_guard<std::mutex> lk(ed.mu);
                ed.cv.notify_all();
            }
        };

        std::vector<std::thread> stages;
        stages.reserve((size_t)n_gpus);
        for (int gi = 0; gi < n_gpus; ++gi) {
            stages.emplace_back([&, gi]() {
                auto& g = impl_->gpus[(size_t)gi];
                pin_thread_to_numa_node(g.numa_node);
                if (cudaSetDevice(g.dev_id) != cudaSuccess) {
                    stage_err[(size_t)gi] = "cudaSetDevice failed in prefill pipeline";
                    abort_pipe();
                    return;
                }
                for (int c = 0; c < nc; ++c) {
                    if (impl_->stop_flag && impl_->stop_flag->load(std::memory_order_acquire)) {
                        stage_err[(size_t)gi] = "Interrupted by shutdown";
                        abort_pipe();
                        return;
                    }
                    if (aborted.load(std::memory_order_acquire)) return;
                    const int slot = c & 1;
                    const int prev_slot = (c - 1) & 1;
                    const int off = c * pipe_chunk;
                    const int chunk = std::min(pipe_chunk, T - off);
                    const int chunk_pos = orig_pos + off;
                    const size_t sbytes = (size_t)chunk * R * H * sizeof(float);

                    if (gi == 0) {
                        cudaEventSynchronize(g.ev_emb_done[slot]);
                        impl_->stage_token_embeddings(token_ids + off, chunk, H, cfg_.vocab_size, g.h_emb_ring[slot],
                                                      emb_ov_ptr ? (emb_ov_ptr + off) : nullptr);
                        cudaMemcpyAsync(g.d_emb_in, g.h_emb_ring[slot], (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g.stream);
                        cudaEventRecord(g.ev_emb_done[slot], g.stream);
                        nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
                    } else {
                        auto& ein = edges[(size_t)(gi - 1)];
                        {
                            std::unique_lock<std::mutex> lk(ein.mu);
                            ein.cv.wait(lk, [&]() { return aborted.load(std::memory_order_acquire) || ein.ready_chunk >= c; });
                        }
                        if (aborted.load(std::memory_order_acquire)) return;
                        auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                        if (impl_->p2p_pair[(size_t)gi]) {
                            cudaStreamWaitEvent(g.stream, gprev.ev_bridge_ready[slot], 0);
                            cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream);
                        } else {
                            cudaEventSynchronize(gprev.ev_bridge_ready[slot]);
                            if (gi == n_gpus - 1 && c >= 1) report_prog(off);
                            cudaMemcpyAsync(g.d_streams, gprev.h_bridge_out[slot], sbytes, cudaMemcpyHostToDevice, g.stream);
                        }
                        cudaEventRecord(g.ev_bridge_consumed[slot], g.stream);
                        {
                            std::lock_guard<std::mutex> lk(ein.mu);
                            ein.consumed_chunk = c;
                        }
                        ein.cv.notify_all();
                    }

                    if (gi + 1 < n_gpus && impl_->p2p_pair[(size_t)(gi + 1)] && c >= 1) {
                        auto& eout = edges[(size_t)gi];
                        {
                            std::unique_lock<std::mutex> lk(eout.mu);
                            eout.cv.wait(lk, [&]() { return aborted.load(std::memory_order_acquire) || eout.consumed_chunk >= c - 1; });
                        }
                        if (aborted.load(std::memory_order_acquire)) return;
                        cudaEventSynchronize(impl_->gpus[(size_t)(gi + 1)].ev_bridge_consumed[prev_slot]);
                    }

                    auto ts0 = impl_->prof_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const int df2_rs = impl_->df2_capture_taps ? (c % impl_->dflash2.tap_ring_depth()) : 0;
                    if (!run_gpu_stage_blocks(gi, chunk, chunk_pos, false, false, true,
                                              stage_stats[(size_t)gi], df2_rs, &stage_err[(size_t)gi])) {
                        abort_pipe();
                        return;
                    }
                    if (impl_->prof_enabled) {
                        cudaStreamSynchronize(g.stream);
                        double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        impl_->prof_pp_gpu_ms[(size_t)gi].store(impl_->prof_pp_gpu_ms[(size_t)gi].load(std::memory_order_relaxed) + gms, std::memory_order_relaxed);
                    }

                    if (gi + 1 < n_gpus) {
                        auto& eout = edges[(size_t)gi];
                        if (!impl_->p2p_pair[(size_t)(gi + 1)]) {
                            if (c >= 2) {
                                {
                                    std::unique_lock<std::mutex> lk(eout.mu);
                                    eout.cv.wait(lk, [&]() { return aborted.load(std::memory_order_acquire) || eout.consumed_chunk >= c - 2; });
                                }
                                if (aborted.load(std::memory_order_acquire)) return;
                                cudaEventSynchronize(impl_->gpus[(size_t)(gi + 1)].ev_bridge_consumed[slot]);
                            }
                            cudaMemcpyAsync(g.h_bridge_out[slot], g.d_streams, sbytes, cudaMemcpyDeviceToHost, g.stream);
                        }
                        cudaEventRecord(g.ev_bridge_ready[slot], g.stream);
                        if (c == 0) report_prog((gi + 1) * std::min(pipe_chunk, T) / n_gpus);
                        {
                            std::lock_guard<std::mutex> lk(eout.mu);
                            eout.ready_chunk = c;
                        }
                        eout.cv.notify_all();
                    } else {
                        nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit,
                                             g.d_final_norm_w, g.d_final_h,
                                             chunk, H, R, cfg_.norm_eps, g.stream, cfg_.wide_residual_prebaked, nullptr);
                        if (impl_->mtp.loaded && !impl_->record_gdp_hist &&
                            (orig_pos == 0 || sl.mtp_pos == orig_pos - 1 + off)) {
                            const int32_t* mbt = g.slot_bt(slot_id);
                            if ((off > 0 || orig_pos > 0) && sl.mtp_pos < opts_.max_ctx) {
                                impl_->run_mtp_step(g, cfg_, token_ids[off], g.saved_last_h_slot(slot_id, H),
                                                    nullptr, opts_.shortcut_overlap, 0, stage_stats[(size_t)gi],
                                                    emb_ov_ptr ? emb_ov_ptr[off] : nullptr, &sl.mtp_pos, mbt);
                            }
                            int mtp_batch = std::min(chunk - 1, opts_.max_ctx - sl.mtp_pos);
                            if (mtp_batch > 0) {
                                impl_->run_mtp_batch(g, cfg_, token_ids + off + 1, g.d_final_h,
                                                     mtp_batch, nullptr, opts_.shortcut_overlap, 0, stage_stats[(size_t)gi],
                                                     emb_ov_ptr ? (emb_ov_ptr + off + 1) : nullptr, &sl.mtp_pos, mbt);
                            }
                        }
                        if (impl_->df2_capture_taps && !impl_->record_gdp_hist) {
                            const int df2_rs = c % impl_->dflash2.tap_ring_depth();
                            for (int ti = 0; ti < impl_->dflash2.num_taps(); ++ti) {
                                if (df2_rs == 0 && impl_->dflash2.is_local_tap_used(ti)) continue;
                                cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, df2_rs);
                                if (ev_t) cudaEventSynchronize(ev_t);
                            }
                            std::string derr;
                            if (!impl_->dflash2.commit_taps(g.cublas, g.stream, g.d_fp8_deq,
                                                            g.ws_on_tail ? g.prefill_deq_elems : g.perm_deq_elems,
                                                            slot_id, orig_pos + off, chunk, df2_rs, derr)) {
                                stage_err[(size_t)gi] = derr;
                                abort_pipe();
                                return;
                            }
                        }
                        if (c == nc - 1) {
                            finish_last_chunk_logits(g, chunk, nullptr);
                        } else {
                            const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                            cudaMemcpyAsync(g.saved_last_h_slot(slot_id, H), last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, g.stream);
                        }
                    }

                    if (!prefix_builds.empty()) {
                        auto pit = prefix_builds.find(orig_pos + off + chunk);
                        if (pit != prefix_builds.end()) capture_prefix_build_gpu(gi, pit->second);
                    }

                    cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        stage_err[(size_t)gi] = std::string("CUDA pipeline error on stage ") + std::to_string(gi) + ": " + cudaGetErrorString(ke);
                        abort_pipe();
                        return;
                    }
                }
                cudaStreamSynchronize(g.stream);
            });
        }
        for (auto& th : stages) th.join();
        for (int gi = 0; gi < n_gpus; ++gi) {
            if (!stage_err[(size_t)gi].empty()) {
                err = stage_err[(size_t)gi];
                return false;
            }
            stats_.total_expert_lookups += stage_stats[(size_t)gi].total_expert_lookups;
            stats_.vram_expert_hits     += stage_stats[(size_t)gi].vram_expert_hits;
            stats_.peer_expert_hits     += stage_stats[(size_t)gi].peer_expert_hits;
            stats_.cpu_expert_misses    += stage_stats[(size_t)gi].cpu_expert_misses;
            stats_.lru_promotions       += stage_stats[(size_t)gi].lru_promotions;
        }
        sl.pos += T;
        cur_pos_ = sl.pos;
        finalize_prefix_builds();
        record_kv_committed();
        borrow_guard.active = false;
        auto tb1 = std::chrono::steady_clock::now();
        if (use_borrow) {
            bool bok = impl_->hold_borrow ? impl_->borrow_pause_all(err)
                                          : impl_->borrow_end_all(placement_, err);
            if (!bok) return false;
        }
        report_prog(T);
        if (impl_->prof_enabled && T > 1) {
            double bms = impl_->prof_pp_borrow_ms.load() +
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
            double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpp_all0).count();
            std::fprintf(stderr, "[prof-pp T=%d chunk=%d wave] total=%.1fms (%.1f tok/s) | gpu=(%.1f,%.1f,%.1f,%.1f)ms cpu=%.1fms borrow=%.1fms\n",
                         T, opts_.max_chunk, tot, 1000.0 * T / std::max(tot, 1e-6),
                         impl_->prof_pp_gpu_ms[0].load(), impl_->prof_pp_gpu_ms[1].load(),
                         impl_->prof_pp_gpu_ms[2].load(), impl_->prof_pp_gpu_ms[3].load(),
                         impl_->prof_pp_cpu_ms.load(), bms);
            if (impl_->prof_detail) {
                for (int gi = 0; gi < n_gpus; ++gi) {
                    std::fprintf(stderr, "  [gpu %d] gdp=%.1f dsa=%.1f dense=%.1f moe=%.1f (vram_tc=%.1f stream=%.1f memcpy=%.1f cold=%.2f GiB)\n",
                                 gi, impl_->prof_pp_gdp_ms[gi].load(), impl_->prof_pp_dsa_ms[gi].load(),
                                 impl_->prof_pp_dense_ms[gi].load(), impl_->prof_pp_moe_ms[gi].load(),
                                 impl_->prof_pp_vram_tc_ms[gi].load(), impl_->prof_pp_stream_ms[gi].load(),
                                 impl_->prof_pp_memcpy_ms[gi].load(),
                                 (double)impl_->prof_pp_cold_bytes[gi].load() / (1024.0 * 1024.0 * 1024.0));
                }
            }
        }
        return true;
    }

    int done = 0;
    while (done < T) {
        if (T > 1 && impl_->stop_flag && impl_->stop_flag->load(std::memory_order_acquire)) {
            err = "Interrupted by shutdown";
            return false;
        }
        int chunk = std::min(T - done, opts_.max_chunk);
        bool is_last_chunk = (done + chunk == T);

        impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage,
                                      emb_ov_ptr ? (emb_ov_ptr + done) : nullptr);
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            auto tb0 = (impl_->prof_enabled && chunk == 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, gprev.ev_bridge, 0));
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    NC_CUDA_CHECK(cudaEventSynchronize(gprev.ev_bridge));
                    if (T > 1) report_prog(done + gi * chunk / n_gpus);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }
            if (impl_->prof_enabled && chunk == 1 && gi > 0) {
                impl_->prof_bridge_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            }

            auto tg0 = (impl_->prof_enabled && chunk == 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (!run_gpu_stage_blocks(gi, chunk, sl.pos, do_dump && done == 0,
                                      opts_.shortcut_overlap, false, stats_, 0, &err)) {
                return false;
            }

            if (gi + 1 < n_gpus) {
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (!impl_->p2p_pair[(size_t)(gi + 1)]) {
                    NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_streams_bridge, g.d_streams, sbytes,
                                                  cudaMemcpyDeviceToHost, g.stream));
                }
                NC_CUDA_CHECK(cudaEventRecord(g.ev_bridge, g.stream));
            }
            if (impl_->prof_enabled && chunk == 1) {
                if (gi + 1 == n_gpus) NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                impl_->prof_gpu_ms[(size_t)gi] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            }
        }

        sl.pos += chunk;
        cur_pos_ = sl.pos;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk == 1 && is_last_chunk && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        auto th0 = (impl_->prof_enabled && chunk == 1) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.wide_residual_prebaked, head_q8);

        // If MTP is loaded and not inside speculative verify, keep MTP KV cache 100% contiguous for this slot.
        if (impl_->mtp.loaded && !impl_->record_gdp_hist &&
            (orig_pos == 0 || sl.mtp_pos == orig_pos - 1 + done)) {
            const int32_t* mbt = gl.slot_bt(slot_id);
            if (T > 1) {
                if ((done > 0 || orig_pos > 0) && sl.mtp_pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.saved_last_h_slot(slot_id, H),
                                        nullptr, opts_.shortcut_overlap, 0, stats_,
                                        emb_ov_ptr ? emb_ov_ptr[done] : nullptr, &sl.mtp_pos, mbt);
                }
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - sl.mtp_pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_,
                                         emb_ov_ptr ? (emb_ov_ptr + done + 1) : nullptr, &sl.mtp_pos, mbt);
                }
            } else if (orig_pos > 0 && sl.mtp_pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.saved_last_h_slot(slot_id, H),
                                    nullptr, opts_.shortcut_overlap, opts_.promote_thresh, stats_,
                                    emb_ov_ptr ? emb_ov_ptr[done] : nullptr, &sl.mtp_pos, mbt);
            }
        }
        if (impl_->df2_capture_taps) {
            if (impl_->record_gdp_hist) {
                impl_->df2_pending_slot = slot_id;
                impl_->df2_pending_pos = orig_pos + done;
                impl_->df2_pending_rows = chunk;
            } else {
                for (int ti = 0; ti < impl_->dflash2.num_taps(); ++ti) {
                    if (impl_->dflash2.is_local_tap_used(ti)) continue;
                    cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
                    if (ev_t) NC_CUDA_CHECK(cudaEventSynchronize(ev_t));
                }
                if (!impl_->dflash2.commit_taps(gl.cublas, gl.stream, gl.d_fp8_deq,
                                                gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems,
                                                slot_id, orig_pos + done, chunk, 0, err)) {
                    return false;
                }
            }
        }

        if (impl_->ltd_cap.active && chunk >= 1) {
            impl_->ltd_cap.flush_chunk(token_ids + done, orig_pos + done, chunk);
        }

        done += chunk;

        if (is_last_chunk) {
            if (!finish_last_chunk_logits(gl, chunk, head_q8)) return false;
            if (impl_->prof_enabled && chunk == 1) {
                impl_->prof_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
                if (++impl_->prof_dec_toks == 64) {
                    const double n = 64.0;
                    std::fprintf(stderr, "[prof-64] gpu=(%.2f,%.2f,%.2f,%.2f)ms cpu_wait=%.2fms bridge=%.2fms head=%.2fms\n",
                                 impl_->prof_gpu_ms[0]/n, impl_->prof_gpu_ms[1]/n, impl_->prof_gpu_ms[2]/n, impl_->prof_gpu_ms[3]/n,
                                 impl_->prof_cpu_wait_ms/n, impl_->prof_bridge_ms/n, impl_->prof_head_ms/n);
                    impl_->prof_cpu_wait_ms = impl_->prof_bridge_ms = impl_->prof_head_ms = 0.0;
                    for (int k = 0; k < 8; ++k) impl_->prof_gpu_ms[k] = 0.0;
                    impl_->prof_dec_toks = 0;
                }
            }
        } else {
            const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
            cudaMemcpyAsync(gl.saved_last_h_slot(slot_id, H), last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }
        if (!prefix_builds.empty()) {
            auto pit = prefix_builds.find(sl.pos);
            if (pit != prefix_builds.end()) capture_prefix_build_sync(*pit->second);
        }
    }
    finalize_prefix_builds();
    borrow_guard.active = false;
    auto tb1 = std::chrono::steady_clock::now();
    if (use_borrow) {
        bool bok = impl_->hold_borrow ? impl_->borrow_pause_all(err)
                                      : impl_->borrow_end_all(placement_, err);
        if (!bok) return false;
    }
    record_kv_committed();
    report_prog(T);
    if (impl_->prof_enabled && T > 1) {
        double bms = impl_->prof_pp_borrow_ms.load() +
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
        double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpp_all0).count();
        std::fprintf(stderr, "[prof-pp T=%d chunk=%d seq] total=%.1fms (%.1f tok/s) | gmoe=%.1fms cpu=%.1fms borrow=%.1fms\n",
                     T, opts_.max_chunk, tot, 1000.0 * T / std::max(tot, 1e-6),
                     impl_->prof_pp_gmoe_ms.load(), impl_->prof_pp_cpu_ms.load(), bms);
        if (impl_->prof_detail) {
            for (int gi = 0; gi < n_gpus; ++gi) {
                std::fprintf(stderr, "  [gpu %d] gdp=%.1f dsa=%.1f dense=%.1f moe=%.1f (vram_tc=%.1f stream=%.1f memcpy=%.1f cold=%.2f GiB)\n",
                             gi, impl_->prof_pp_gdp_ms[gi].load(), impl_->prof_pp_dsa_ms[gi].load(),
                             impl_->prof_pp_dense_ms[gi].load(), impl_->prof_pp_moe_ms[gi].load(),
                             impl_->prof_pp_vram_tc_ms[gi].load(), impl_->prof_pp_stream_ms[gi].load(),
                             impl_->prof_pp_memcpy_ms[gi].load(),
                             (double)impl_->prof_pp_cold_bytes[gi].load() / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }
    return true;
}

int NcEngine::spec_verify_max() const {
    return impl_ ? std::max(0, impl_->spec_verify_limit) : 0;
}

bool NcEngine::sample_slot_last_logits_gpu(int slot_id, float temp, float top_p, float min_p, int top_k,
                                           std::mt19937_64& rng, int& out_token, std::string& err) {
    set_active_slot(slot_id);
    return sample_last_logits_gpu(temp, top_p, min_p, top_k, rng, out_token, err);
}

bool NcEngine::sample_saved_h_logits(int slot_id, float temp, float top_p, float min_p, int top_k,
                                     std::mt19937_64& rng, int& out_token, std::string& err) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) {
        err = "invalid slot_id: " + std::to_string(slot_id);
        return false;
    }
    set_active_slot(slot_id);
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_linear_f32(gl.cublas, gl.saved_last_h_slot(slot_id, cfg_.dim), gl.output_w, gl.d_logits,
                  1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
    return sample_last_logits_gpu(temp, top_p, min_p, top_k, rng, out_token, err);
}

bool NcEngine::sample_last_logits_gpu(float temp, float top_p, float min_p, int top_k,
                                      std::mt19937_64& rng, int& out_token, std::string& err) {
    auto& gl = impl_->gpus.back();
    std::vector<NcProbDist> dists;
    if (!impl_->extract_and_build_dists(gl, cfg_, 1, temp, top_p, min_p, top_k, dists, err)) return false;
    out_token = (temp <= 0.0f) ? dists[0].greedy_id : nc_sample_from_dist(dists[0], rng);
    return true;
}

bool NcEngine::step_plain_token(int tok_id, float temp, float top_p, float min_p, int top_k,
                                std::mt19937_64& rng, int& out_next_tok, std::string& err) {
    if (temp <= 0.0f) {
        return forward_slot_tokens(cur_slot_, &tok_id, 1, false, nullptr, &out_next_tok, err);
    }
    if (!forward_slot_tokens(cur_slot_, &tok_id, 1, false, nullptr, nullptr, err)) return false;
    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_linear_f32(gl.cublas, gl.saved_last_h_slot(cur_slot_, cfg_.dim), gl.output_w, gl.d_logits,
                  1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
    return sample_last_logits_gpu(temp, top_p, min_p, top_k, rng, out_next_tok, err);
}

bool NcEngine::step_batch_slots(const std::vector<NcBatchStepItem>& items,
                                std::vector<int>& out_next_tokens,
                                std::string& err) {
    return step_mixed_batch(items, nullptr, out_next_tokens, nullptr, err);
}

bool NcEngine::step_batch_slots_mtp(const std::vector<NcBatchStepItem>& items, int max_depth,
                                    std::vector<std::vector<int>>& out_tokens,
                                    std::string& err,
                                    std::vector<NcBatchMtpSlotStat>* out_slot_stats) {
    const int N = (int)items.size();
    out_tokens.clear();
    out_tokens.assign((size_t)std::max(0, N), {});
    if (out_slot_stats) out_slot_stats->assign((size_t)std::max(0, N), NcBatchMtpSlotStat{});
    auto fallback_plain = [&]() -> bool {
        std::vector<int> nxts;
        if (!step_batch_slots(items, nxts, err)) return false;
        for (int i = 0; i < N; ++i) out_tokens[(size_t)i].push_back(nxts[(size_t)i]);
        return true;
    };
    static const bool bm_enabled = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_MTP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool bdf2_enabled = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    static const int bdf2_max_n = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_MAX_N");
        int v = e ? std::atoi(e) : 3;
        return std::clamp(v, 1, 8);
    }();
    static const int bdf2_depth_cfg = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_DEPTH");
        int v = e ? std::atoi(e) : 3;
        return std::clamp(v, 1, 4);
    }();
    static const int bm_max_n = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_MTP_MAX_N");
        int v = e ? std::atoi(e) : 3;
        return (v <= 0) ? 16 : v;
    }();
    static const bool bdf2_adapt_on = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_ADAPT");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    static const int bdf2_probe_interval = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_PROBE");
        int v = e ? std::atoi(e) : 64;
        return std::max(8, v);
    }();
    static const int bdf2_min_warmup = []() {
        const char* e = std::getenv("STRATA_NC_BATCH_DF2_MIN_WARMUP");
        int v = e ? std::atoi(e) : 6;
        return std::max(2, v);
    }();
    const bool use_bdf2 = impl_ && impl_->dflash2.loaded() && bdf2_enabled;
    if (!use_bdf2 && (!bm_enabled || N > bm_max_n)) return fallback_plain();
    if (use_bdf2 && N > bdf2_max_n) return fallback_plain();
    if (use_bdf2 && bdf2_adapt_on && N >= 2 && N <= 8) {
        auto& ast = impl_->bdf2_adapt[N];
        if (ast.skip_remaining > 0) {
            --ast.skip_remaining;
            if (ast.skip_remaining == 0) {
                ast.probe_left = 4;
                ast.ema_spec_ms = 0.0;
                ast.ema_spec_toks = 0.0;
                ast.spec_samples = 0;
            }
            const auto tp0 = std::chrono::steady_clock::now();
            if (!fallback_plain()) return false;
            const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            ast.ema_plain_ms = (ast.plain_samples == 0) ? pms : (0.8 * ast.ema_plain_ms + 0.2 * pms);
            ++ast.plain_samples;
            return true;
        }
    }
    const auto bm_t0 = std::chrono::steady_clock::now();
    // Concurrent-slot speculation (DFlash2 preferred when loaded, else MTP): greedy and lossless Leviathan
    // stochastic sampling, batched draft + k-major batched trunk verify with per-slot GDP rollback.
    if (!impl_ || N < 2 || (!use_bdf2 && (max_depth < 1 || !impl_->mtp.loaded || impl_->mtp.gpu_slot < 0)) ||
        impl_->spec_verify_limit < 1 || impl_->record_gdp_hist || impl_->hold_borrow) {
        return fallback_plain();
    }
    int depth = use_bdf2
        ? std::min({bdf2_depth_cfg, impl_->dflash2.max_draft(), impl_->spec_verify_limit})
        : std::min({2, max_depth, impl_->spec_verify_limit});
    if (depth < 1) return fallback_plain();
    while (depth >= 2 && impl_->gdp_hist_slots < depth * impl_->num_slots) --depth;
    const int Vlen = 1 + depth;
    const int B = N * Vlen;
    if (B > opts_.max_chunk) return fallback_plain();
    bool all_greedy = true;
    for (const auto& it : items) {
        if (it.slot_id < 0 || it.slot_id >= impl_->num_slots || (it.temp > 0.0f && !it.rng)) {
            return fallback_plain();
        }
        if (it.temp > 0.0f) all_greedy = false;
    }
    const auto& cfg = cfg_;
    const int H = cfg.dim;
    const int R = cfg.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();
    std::vector<int> sids((size_t)N), saved_pos((size_t)N), last_toks((size_t)N);
    for (int i = 0; i < N; ++i) {
        const int s = items[(size_t)i].slot_id;
        auto& sl = impl_->slots[(size_t)s];
        if (use_bdf2) {
            if (sl.pos <= 0 || !impl_->dflash2.slot_ready(s, sl.pos) || sl.pos + Vlen > opts_.max_ctx) {
                return fallback_plain();
            }
        } else {
            if (sl.pos <= 0 || sl.mtp_pos != sl.pos - 1 || sl.pos + Vlen > opts_.max_ctx) {
                return fallback_plain();
            }
        }
        sids[(size_t)i] = s;
        saved_pos[(size_t)i] = sl.pos;
        last_toks[(size_t)i] = items[(size_t)i].last_token;
    }

    // Ensure KV pages for the whole verify window on all active slots before drafting/borrowing.
    {
        std::vector<bool> prot((size_t)impl_->num_slots, true);
        for (int i = 0; i < N; ++i) {
            if (!impl_->ensure_slot_pages(sids[(size_t)i], saved_pos[(size_t)i] + Vlen, &prot, cfg, err)) {
                return false;
            }
        }
    }

    impl_->decode_promos_this_step.store(0, std::memory_order_relaxed);
    impl_->decode_step_seq.fetch_add(1, std::memory_order_relaxed);
    for (auto& g_p : impl_->gpus) g_p.decode_promos_this_step = 0;

    // --- 1. Draft (depth tokens per slot via DFlash2 or batched MTP layer) ---
    auto& gl = use_bdf2 ? impl_->gpus.back() : impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    {
        cudaError_t e0 = cudaSetDevice(gl.dev_id);
        if (e0 != cudaSuccess) { err = cudaGetErrorString(e0); return false; }
    }
    std::vector<std::vector<int>> drafts((size_t)depth, std::vector<int>((size_t)N, 0));
    std::vector<std::vector<NcProbDist>> draft_dists;
    if (!all_greedy) {
        draft_dists.assign((size_t)depth, std::vector<NcProbDist>((size_t)N));
    }
    const int cap = std::max(1, impl_->logits_rows_cap);
    if (use_bdf2) {
        const int Blk = 1 + depth;
        std::vector<int> blk_toks((size_t)Blk, impl_->dflash2.cfg().mask_token_id);
        impl_->df2_block_emb.resize((size_t)N * (size_t)Blk * (size_t)H);
        std::vector<float> b_temps((size_t)N), b_top_ps((size_t)N), b_min_ps((size_t)N);
        std::vector<int> b_top_ks((size_t)N);
        std::vector<std::mt19937_64*> b_rngs((size_t)N, nullptr);
        for (int i = 0; i < N; ++i) {
            const auto& it = items[(size_t)i];
            blk_toks[0] = last_toks[(size_t)i];
            impl_->stage_token_embeddings(blk_toks.data(), Blk, H, cfg.vocab_size,
                                          impl_->df2_block_emb.data() + (size_t)i * Blk * H, nullptr);
            b_temps[(size_t)i] = it.temp;
            b_top_ps[(size_t)i] = it.top_p;
            b_min_ps[(size_t)i] = it.min_p;
            b_top_ks[(size_t)i] = it.top_k;
            b_rngs[(size_t)i] = it.rng;
        }
        const size_t deq_avail = gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems;
        std::vector<std::vector<int>> batch_dids;
        std::vector<std::vector<NcProbDist>> batch_dd;
        if (!impl_->dflash2.draft_batch(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail, gl.d_act_q8,
                                        gl.output_w, gl.d_draft_head_packed, gl.d_draft_head_scale,
                                        gl.draft_head_n, gl.draft_head_k,
                                        sids, last_toks, impl_->df2_block_emb.data(), depth,
                                        b_temps, b_top_ps, b_min_ps, b_top_ks, b_rngs,
                                        batch_dids, batch_dd, err)) {
            return false;
        }
        for (int i = 0; i < N; ++i) {
            if ((int)batch_dids[(size_t)i].size() < depth) return fallback_plain();
            for (int d = 0; d < depth; ++d) {
                drafts[(size_t)d][(size_t)i] = batch_dids[(size_t)i][(size_t)d];
                if (!all_greedy && items[(size_t)i].temp > 0.0f && d < (int)batch_dd[(size_t)i].size()) {
                    draft_dists[(size_t)d][(size_t)i] = std::move(batch_dd[(size_t)i][(size_t)d]);
                }
            }
        }
    } else for (int d = 0; d < depth; ++d) {
        std::vector<int32_t> d_slots((size_t)N), d_pos((size_t)N), d_phys((size_t)N);
        std::vector<const __nv_bfloat16*> prev_h((size_t)N);
        std::vector<int> step_toks((size_t)N);
        for (int i = 0; i < N; ++i) {
            const int s = sids[(size_t)i];
            auto& sl = impl_->slots[(size_t)s];
            const int p = sl.mtp_pos;
            const int lp = p >> NC_KV_PAGE_SHIFT;
            if (lp < 0 || lp >= (int)sl.pages.size()) { err = "batch mtp: missing mtp page"; return false; }
            step_toks[(size_t)i] = (d == 0) ? last_toks[(size_t)i] : drafts[(size_t)(d - 1)][(size_t)i];
            prev_h[(size_t)i] = (d == 0) ? gl.saved_last_h_slot(s, H)
                                         : (gl.d_final_h + (size_t)i * (size_t)H);
            d_slots[(size_t)i] = s;
            d_pos[(size_t)i] = p;
            d_phys[(size_t)i] = sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + (p & NC_KV_PAGE_MASK);
        }
        impl_->run_mtp_forward_multi(gl, cfg, step_toks.data(), prev_h.data(),
                                     d_slots.data(), d_pos.data(), d_phys.data(),
                                     N, gl.d_final_h, opts_.shortcut_overlap, opts_.promote_thresh, stats_);
        for (int i0 = 0; i0 < N; i0 += cap) {
            const int rc = std::min(cap, N - i0);
            int draft_V = cfg.vocab_size;
            if (gl.d_draft_head_packed && gl.d_draft_head_scale && gl.draft_head_n > 0 && gl.draft_head_n <= cfg.vocab_size && gl.draft_head_k == H) {
                draft_V = gl.draft_head_n;
                nc_mxfp4_head_gemv_f32(gl.d_final_h + (size_t)i0 * (size_t)H,
                                       gl.d_draft_head_packed, gl.d_draft_head_scale,
                                       gl.d_logits, rc, draft_V, H, gl.stream);
            } else {
                nc_linear_f32(gl.cublas, gl.d_final_h + (size_t)i0 * (size_t)H, gl.output_w, gl.d_logits, rc,
                              gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
            }
            std::vector<int> row_idx((size_t)rc);
            for (int j = 0; j < rc; ++j) row_idx[(size_t)j] = i0 + j;
            std::vector<NcProbDist> dd;
            if (!impl_->extract_dists_for_rows(gl, cfg, row_idx.data(), rc, items, dd, err, draft_V)) return false;
            for (int j = 0; j < rc; ++j) {
                const int i = i0 + j;
                const auto& it = items[(size_t)i];
                if (it.temp <= 0.0f) {
                    drafts[(size_t)d][(size_t)i] = dd[(size_t)j].greedy_id;
                } else {
                    drafts[(size_t)d][(size_t)i] = nc_sample_from_dist(dd[(size_t)j], *it.rng);
                    draft_dists[(size_t)d][(size_t)i] = std::move(dd[(size_t)j]);
                }
            }
        }
        for (int i = 0; i < N; ++i) {
            impl_->slots[(size_t)sids[(size_t)i]].mtp_pos += 1;
        }
    }

    const auto bm_tdraft = std::chrono::steady_clock::now();
    const bool use_borrow = (B > impl_->perm_T);
    if (use_borrow) {
        if (!impl_->borrow_begin_all(placement_, cfg, opts_, B, err)) return false;
    } else {
        if (!impl_->borrow_pause_all(err)) return false;
    }
    struct BatchBorrowGuard {
        NcEngine::Impl* im;
        bool use;
        const NcPlacementSummary* pl;
        ~BatchBorrowGuard() {
            if (use && im) {
                std::string e;
                im->borrow_end_all(*pl, e);
            }
        }
    } bbg{impl_.get(), use_borrow, &placement_};

    // --- 2. Batched verify: rows k-major (k=0 last_token, k=1..draft rows) ---
    std::vector<int32_t> v_slots((size_t)B), v_pos((size_t)B), v_phys((size_t)B);
    std::vector<int> v_toks((size_t)B);
    int max_kv_all = 0;
    for (int k = 0; k < Vlen; ++k) {
        for (int i = 0; i < N; ++i) {
            const int row = k * N + i;
            const int s = sids[(size_t)i];
            const auto& sl = impl_->slots[(size_t)s];
            const int p = saved_pos[(size_t)i] + k;
            const int lp = p >> NC_KV_PAGE_SHIFT;
            if (lp < 0 || lp >= (int)sl.pages.size()) { err = "batch mtp: missing verify page"; return false; }
            v_slots[(size_t)row] = s;
            v_pos[(size_t)row] = p;
            v_phys[(size_t)row] = sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + (p & NC_KV_PAGE_MASK);
            v_toks[(size_t)row] = (k == 0) ? last_toks[(size_t)i] : drafts[(size_t)(k - 1)][(size_t)i];
            max_kv_all = std::max(max_kv_all, p + 1);
        }
    }

    std::vector<NcEngramRow> eng_rows;
    std::vector<std::vector<int>> eng_ext;
    if (impl_->engram && (impl_->engram->active_for_block(1) || impl_->engram->active_for_block(14))) {
        eng_ext.resize((size_t)N);
        for (int i = 0; i < N; ++i) {
            eng_ext[(size_t)i].push_back(last_toks[(size_t)i]);
            for (int k = 0; k < depth; ++k) eng_ext[(size_t)i].push_back(drafts[(size_t)k][(size_t)i]);
        }
        eng_rows.resize((size_t)B);
        for (int k = 0; k < Vlen; ++k) {
            for (int i = 0; i < N; ++i) {
                const int row = k * N + i;
                const int s = sids[(size_t)i];
                const auto& sl = impl_->slots[(size_t)s];
                eng_rows[(size_t)row].base_tokens = sl.kv_toks.empty() ? nullptr : sl.kv_toks.data();
                eng_rows[(size_t)row].base_len = (int)saved_pos[(size_t)i];
                eng_rows[(size_t)row].ext_tokens = eng_ext[(size_t)i].data();
                eng_rows[(size_t)row].ext_len = k + 1;
                eng_rows[(size_t)row].pos = (int)saved_pos[(size_t)i] + k;
            }
        }
    }

    const bool old_mtp_loaded = impl_->mtp.loaded;
    struct MtpFlagGuard {
        bool* p;
        bool old;
        ~MtpFlagGuard() { *p = old; }
    } mfg{&impl_->mtp.loaded, old_mtp_loaded};
    impl_->mtp.loaded = false;

    impl_->stage_token_embeddings(v_toks.data(), B, H, cfg.vocab_size, impl_->h_emb_stage, nullptr);
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                  (size_t)B * H * 2, cudaMemcpyHostToDevice, g0.stream));
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, B, H, R, g0.stream);

    if (impl_->ablate_loaded && impl_->h_ablate_flags) {
        bool any_ab = false;
        const int cap = impl_->ablate_flags_cap;
        for (int k = 0; k < Vlen; ++k) {
            for (int i = 0; i < N; ++i) {
                const int row = k * N + i;
                const uint8_t f = items[(size_t)i].ablate ? 1 : 0;
                if (row < cap) impl_->h_ablate_flags[row] = f;
                if (f) any_ab = true;
            }
        }
        impl_->ablate_any_step = any_ab;
    } else {
        impl_->ablate_any_step = false;
    }

    const bool pb = cfg.wide_residual_prebaked;
    const bool fuse_wide_reads = (!cfg.wide_residual_prebaked && R == 3 && (H & 3) == 0 && H <= 6144);
    const bool fuse_wide_wr = fuse_wide_reads;
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        impl_->upload_batch_meta(g, B, v_slots.data(), v_pos.data(), v_phys.data());
        impl_->upload_ablate_flags(g, B);
        if (gi > 0) {
            auto& gprev = impl_->gpus[(size_t)(gi - 1)];
            size_t sbytes = (size_t)B * R * H * sizeof(float);
            if (impl_->p2p_pair[(size_t)gi]) {
                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, gprev.ev_bridge, 0));
                NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            } else {
                NC_CUDA_CHECK(cudaEventSynchronize(gprev.ev_bridge));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            }
        }
        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int b = b0; b < b1; ++b) {
            if (impl_->engram && impl_->engram->active_for_block(b)) {
                std::string eerr;
                if (!impl_->engram->inject_block(b, eng_rows.data(), B, g.dev_id, g.stream, g.cublas,
                                                 g.d_streams, H, R, cfg.norm_eps, B == 1, eerr)) {
                    err = eerr;
                    return false;
                }
            }
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;
            bool mixer_norm_ready = false;
            if (spec.ffn == FfnKind::MOE) {
                if (fuse_wide_reads) {
                    nc_wide_read2_rmsnorm(g.d_streams,
                                          bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut,
                                          bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                                          B, H, R, cfg.norm_eps, g.stream, pb);
                    mixer_norm_ready = true;
                } else {
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         B, H, R, cfg.norm_eps, g.stream, pb, nullptr);
                }
                impl_->queue_moe_router(g, bw.moe, cfg, g.d_shortcut, B, nullptr);
            }
            if (!mixer_norm_ready) {
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed,
                                     B, H, R, cfg.norm_eps, g.stream, pb, nullptr);
            }
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch_multi(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                                cfg, g.d_normed, g.d_mixer_out, B, N, Vlen,
                                                Vlen - 1, impl_->num_slots);
            } else {
                impl_->run_dsa_mixer_batch_paged(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                                cfg, g.d_normed, g.d_mixer_out,
                                                B, max_kv_all, nullptr, v_pos.data());
            }
            bool ffn_read_ready = false;
            if (spec.ffn != FfnKind::NONE && fuse_wide_wr) {
                impl_->wide_write_read_rmsnorm_opt_ablate(
                    g, b, g.d_mixer_out,
                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg.wide_max_forget,
                    bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                    B, H, R, cfg.norm_eps, pb, false);
                ffn_read_ready = true;
            } else {
                impl_->wide_write_opt_ablate(
                    g, b, g.d_mixer_out, nullptr,
                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                    cfg.wide_max_forget, B, H, R, pb, false);
            }
            if (spec.ffn == FfnKind::MOE && g.ev_mixer_done && g.copy_stream) {
                cudaEventRecord(g.ev_mixer_done, g.stream);
            }
            if (spec.ffn == FfnKind::DENSE) {
                if (!ffn_read_ready) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         B, H, R, cfg.norm_eps, g.stream, pb, nullptr);
                }
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)B * cfg.hidden_dim, cfg.clamp_scale, g.stream, nullptr);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
                impl_->wide_write_opt_ablate(
                    g, b, g.d_ffn_out, nullptr,
                    bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                    cfg.wide_max_forget, B, H, R, pb, false);
            } else if (spec.ffn == FfnKind::MOE) {
                if (!ffn_read_ready) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         B, H, R, cfg.norm_eps, g.stream, pb, nullptr);
                }
                impl_->queue_moe_shared(g, bw.moe, cfg, g.d_ffn_in, g.d_shared_out, B, nullptr);
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg, B, opts_.shortcut_overlap, opts_.promote_thresh,
                                             stats_, moe_plan, false);
                impl_->finish_moe_routed(g, bw.moe, cfg, g.d_routed_out, B, stats_, moe_plan, false);
                impl_->wide_write_opt_ablate(
                    g, b, g.d_routed_out, g.d_shared_out,
                    bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                    cfg.wide_max_forget, B, H, R, pb, false);
            }
            if (use_bdf2 && g.d_ffn_out != nullptr) {
                const int ti = impl_->dflash2.tap_index_for_block(b);
                if (ti >= 0 && (size_t)ti < impl_->df2_read_logits.size() && impl_->df2_read_logits[(size_t)ti] != nullptr) {
                    const __nv_bfloat16* nw = ((size_t)ti < impl_->df2_norm_w_gpu.size()) ? impl_->df2_norm_w_gpu[(size_t)ti] : nullptr;
                    __nv_bfloat16* local_d = impl_->dflash2.local_tap_dev_buf(ti, B, 0);
                    if (local_d != nullptr) {
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 local_d, B, H, R, cfg.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg.wide_residual_prebaked, g.stream);
                        impl_->dflash2.set_local_tap_used(ti, true);
                    } else {
                        impl_->dflash2.set_local_tap_used(ti, false);
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 g.d_ffn_out, B, H, R, cfg.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg.wide_residual_prebaked, g.stream);
                        uint16_t* dst_h = impl_->dflash2.host_tap_buf(ti, 0);
                        cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
                        if (dst_h && ev_t) {
                            cudaMemcpyAsync(dst_h, g.d_ffn_out, (size_t)B * (size_t)H * 2u, cudaMemcpyDeviceToHost, g.stream);
                            cudaEventRecord(ev_t, g.stream);
                        }
                    }
                }
            }
        }
        if (gi + 1 < n_gpus) {
            size_t sbytes = (size_t)B * R * H * sizeof(float);
            if (!impl_->p2p_pair[(size_t)(gi + 1)]) {
                NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_streams_bridge, g.d_streams, sbytes,
                                              cudaMemcpyDeviceToHost, g.stream));
            }
            NC_CUDA_CHECK(cudaEventRecord(g.ev_bridge, g.stream));
        }
    }

    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                         gl.d_final_norm_w, gl.d_final_h,
                         B, H, R, cfg.norm_eps, gl.stream, pb, nullptr);
    std::vector<NcProbDist> target_dists((size_t)B);
    for (int r0 = 0; r0 < B; r0 += cap) {
        const int rc = std::min(cap, B - r0);
        nc_linear_f32(gl.cublas, gl.d_final_h + (size_t)r0 * (size_t)H, gl.output_w,
                      gl.d_logits, rc, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
        std::vector<int> row_idx((size_t)rc);
        for (int j = 0; j < rc; ++j) row_idx[(size_t)j] = (r0 + j) % N;
        std::vector<NcProbDist> chunk_dists;
        if (!impl_->extract_dists_for_rows(gl, cfg, row_idx.data(), rc, items, chunk_dists, err)) return false;
        for (int j = 0; j < rc; ++j) target_dists[(size_t)(r0 + j)] = std::move(chunk_dists[(size_t)j]);
    }
    impl_->mtp.loaded = old_mtp_loaded;
    if (use_bdf2) {
        for (int ti = 0; ti < impl_->dflash2.num_taps(); ++ti) {
            if (impl_->dflash2.is_local_tap_used(ti)) continue;
            cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
            if (ev_t) NC_CUDA_CHECK(cudaEventSynchronize(ev_t));
        }
    }
    const auto bm_tverify = std::chrono::steady_clock::now();
    const double bm_draft_ms = std::chrono::duration<double, std::milli>(bm_tdraft - bm_t0).count();
    const double bm_verify_ms = std::chrono::duration<double, std::milli>(bm_tverify - bm_tdraft).count();

    if (const char* dbe = std::getenv("STRATA_NC_BATCH_MTP_DEBUG")) {
        if (std::atoi(dbe) != 0) {
            static int dbg_calls = 0;
            if (dbg_calls < 8) {
                ++dbg_calls;
                std::fprintf(stderr, "[bm debug] call=%d N=%d depth=%d stoch=%d draft=%.1fms verify=%.1fms",
                             dbg_calls, N, depth, all_greedy ? 0 : 1, bm_draft_ms, bm_verify_ms);
                for (int i = 0; i < N; ++i) {
                    std::fprintf(stderr, " s%d(pos=%d,t=%.2f", sids[(size_t)i], saved_pos[(size_t)i], items[(size_t)i].temp);
                    for (int d = 0; d < depth; ++d) {
                        std::fprintf(stderr, " d%d=%d/g%d=%d", d, drafts[(size_t)d][(size_t)i],
                                     d, target_dists[(size_t)(d * N + i)].greedy_id);
                    }
                    std::fprintf(stderr, " bonus_g=%d)", target_dists[(size_t)(depth * N + i)].greedy_id);
                }
                std::fprintf(stderr, "\n");
            }
        }
    }

    // --- 3. Accept / reject per slot (exact greedy or lossless Leviathan), rollback GDP history ---
    std::vector<int> acc_all_idx;
    std::vector<NcDf2TapCommitItem> bdf2_commits;
    if (use_bdf2) bdf2_commits.reserve((size_t)N);
    const size_t q_sz = (size_t)cfg.gdp_q_dim() * 3u;
    const size_t k_sz = (size_t)cfg.gdp_k_dim() * 3u;
    const size_t v_sz = (size_t)cfg.gdp_v_dim() * 3u;
    const size_t s_sz = (size_t)cfg.gdp_n_v_heads * (size_t)cfg.gdp_v_head_dim * (size_t)cfg.gdp_qk_head_dim;
    int total_acc = 0;
    std::mt19937_64 dummy_rng(0);
    for (int i = 0; i < N; ++i) {
        const auto& it = items[(size_t)i];
        std::mt19937_64& rng = it.rng ? *it.rng : dummy_rng;
        const int s = sids[(size_t)i];
        auto& sl = impl_->slots[(size_t)s];
        constexpr int kEos = 2; // TekkenTokenizer::ID_EOS
        int accepted = 0;
        int bonus = -1;
        for (int d = 0; d < depth; ++d) {
            const NcProbDist& pdist = target_dists[(size_t)(d * N + i)];
            const NcProbDist* qptr = (!all_greedy && it.temp > 0.0f) ? &draft_dists[(size_t)d][(size_t)i] : nullptr;
            bool acc = false;
            const int tok = nc_verify_dist_step(pdist, drafts[(size_t)d][(size_t)i], qptr, it.temp, rng, acc);
            if (acc) {
                if (drafts[(size_t)d][(size_t)i] == kEos) {
                    bonus = kEos;
                    break;
                }
                ++accepted;
            } else {
                bonus = tok;
                break;
            }
        }
        if (bonus < 0) {
            const NcProbDist& bdist = target_dists[(size_t)(depth * N + i)];
            bonus = (it.temp <= 0.0f) ? bdist.greedy_id : nc_sample_from_dist(bdist, rng);
        }
        total_acc += accepted;
        if (out_slot_stats) {
            auto& ss = (*out_slot_stats)[(size_t)i];
            ss.used_mtp = true;
            ss.used_dflash2 = use_bdf2;
            ss.drafted = depth;
            ss.accepted = accepted;
            ss.draft_ms = bm_draft_ms;
            ss.verify_ms = bm_verify_ms;
        }
        for (int d = 0; d < accepted; ++d) out_tokens[(size_t)i].push_back(drafts[(size_t)d][(size_t)i]);
        out_tokens[(size_t)i].push_back(bonus);

        const int new_pos = saved_pos[(size_t)i] + 1 + accepted;
        if (accepted < depth) {
            const int hidx = accepted * impl_->num_slots + s;
            for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
                auto& g = impl_->gpus[(size_t)gi];
                if (g.n_gdp_rollback <= 0 || !g.d_gdp_rollback) continue;
                cudaSetDevice(g.dev_id);
                nc_gdp_rollback_layers(g.d_gdp_rollback, g.n_gdp_rollback,
                                       s, hidx, (int)q_sz, (int)k_sz, (int)v_sz, (int)s_sz, g.stream);
            }
        }
        {
            NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
            const size_t row = (size_t)(accepted * N + i);
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.saved_last_h_slot(s, H), gl.d_final_h + row * (size_t)H,
                                          (size_t)H * 2u, cudaMemcpyDeviceToDevice, gl.stream));
        }
        sl.pos = new_pos;
        if (accepted < depth) impl_->shrink_slot_pages(s, new_pos);
        for (int kk = 0; kk <= accepted; ++kk) {
            const size_t p = (size_t)(saved_pos[(size_t)i] + kk);
            const int tid = (kk == 0) ? last_toks[(size_t)i] : drafts[(size_t)(kk - 1)][(size_t)i];
            const uint64_t th = (uint64_t)(uint32_t)tid;
            if (sl.kv_toks.size() <= p) {
                sl.kv_toks.resize(p + 1u);
                sl.kv_hashes.resize(p + 1u);
            }
            if (sl.dsa_resident_hashes.size() <= p) sl.dsa_resident_hashes.resize(p + 1u, 0ULL);
            if (sl.dsa_resident_hashes[p] != th) {
                for (auto it = impl_->kv_ckpts.begin(); it != impl_->kv_ckpts.end();) {
                    if (it->slot_id == s && (size_t)it->pos > p) it = impl_->kv_ckpts.erase(it);
                    else ++it;
                }
            }
            sl.kv_toks[p] = tid;
            sl.kv_hashes[p] = th;
            sl.dsa_resident_hashes[p] = th;
        }
        if (use_bdf2) {
            bdf2_commits.push_back(NcDf2TapCommitItem{s, saved_pos[(size_t)i], accepted + 1, N, i});
        } else {
            const int saved_mtp_pos = saved_pos[(size_t)i] - 1 + depth;
            if (accepted < depth) {
                sl.mtp_pos = saved_mtp_pos - depth + accepted + 1;
            } else {
                acc_all_idx.push_back(i);
            }
        }
    }
    if (use_bdf2 && !bdf2_commits.empty()) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const size_t deq_avail = gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems;
        if (!impl_->dflash2.commit_taps_multi(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail,
                                              bdf2_commits.data(), (int)bdf2_commits.size(), 0, err)) {
            return false;
        }
    }
    stats_.mtp_drafted += (uint64_t)(N * depth);
    stats_.mtp_accepted += (uint64_t)total_acc;
    stats_.mtp_steps += (uint64_t)N;
    stats_.mtp_draft_ms += bm_draft_ms;
    stats_.mtp_verify_ms += bm_verify_ms;

    if (use_bdf2 && bdf2_adapt_on && N >= 2 && N <= 8) {
        auto& ast = impl_->bdf2_adapt[N];
        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bm_t0).count();
        const double emitted = (double)(N + total_acc);
        ast.ema_spec_ms = (ast.spec_samples == 0) ? step_ms : (0.8 * ast.ema_spec_ms + 0.2 * step_ms);
        ast.ema_spec_toks = (ast.spec_samples == 0) ? emitted : (0.8 * ast.ema_spec_toks + 0.2 * emitted);
        ++ast.spec_samples;
        bool should_eval = false;
        bool was_probe = false;
        if (ast.probe_left > 0) {
            --ast.probe_left;
            if (ast.probe_left == 0) { should_eval = true; was_probe = true; }
        } else if (ast.spec_samples >= bdf2_min_warmup) {
            should_eval = true;
        }
        if (should_eval) {
            const double plain_ms = (ast.plain_samples > 0) ? ast.ema_plain_ms : (19.0 + 6.5 * (double)(N - 1));
            const double spec_tps = ast.ema_spec_toks / std::max(ast.ema_spec_ms, 1e-3);
            const double plain_tps = (double)N / std::max(plain_ms, 1e-3);
            const double thresh = was_probe ? 0.99 : 0.95;
            if (spec_tps < thresh * plain_tps) {
                const int skip_n = (spec_tps < 0.85 * plain_tps)
                    ? std::min(128, bdf2_probe_interval * 3 / 2)
                    : bdf2_probe_interval;
                ast.skip_remaining = skip_n;
                std::fprintf(stderr, "[nc] batch-df2 adapt N=%d: spec=%.1f tok/s < %.0f%% of plain=%.1f tok/s (%.2f tok/%.1fms) -> plain for %d steps\n",
                             N, spec_tps * 1000.0, thresh * 100.0, plain_tps * 1000.0, ast.ema_spec_toks, ast.ema_spec_ms, skip_n);
            }
        }
    }

    // --- 4. For slots accepting all drafts, advance MTP cache one token (keeps mtp_pos==pos-1) ---
    if (!acc_all_idx.empty()) {
        const int M = (int)acc_all_idx.size();
        std::vector<int> a_toks((size_t)M), a_slots((size_t)M), a_pos((size_t)M), a_phys((size_t)M);
        std::vector<const __nv_bfloat16*> a_prev((size_t)M);
        for (int j = 0; j < M; ++j) {
            const int i = acc_all_idx[(size_t)j];
            const int s = sids[(size_t)i];
            auto& sl = impl_->slots[(size_t)s];
            const int p = sl.mtp_pos;
            const int lp = p >> NC_KV_PAGE_SHIFT;
            if (lp < 0 || lp >= (int)sl.pages.size()) { err = "batch mtp: missing catchup page"; return false; }
            a_toks[(size_t)j] = drafts[(size_t)(depth - 1)][(size_t)i];
            a_slots[(size_t)j] = s;
            a_pos[(size_t)j] = p;
            a_phys[(size_t)j] = sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + (p & NC_KV_PAGE_MASK);
            const size_t prow = (size_t)((depth - 1) * N + i);
            a_prev[(size_t)j] = gl.d_final_h + prow * (size_t)H;
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        impl_->run_mtp_forward_multi(gl, cfg, a_toks.data(), a_prev.data(),
                                     a_slots.data(), a_pos.data(), a_phys.data(),
                                     M, nullptr, opts_.shortcut_overlap, opts_.promote_thresh, stats_);
        for (int j = 0; j < M; ++j) {
            impl_->slots[(size_t)a_slots[(size_t)j]].mtp_pos += 1;
        }
    }
    if (!sids.empty()) {
        cur_slot_ = sids[0];
        cur_pos_ = impl_->slots[(size_t)sids[0]].pos;
    }
    return true;
}

bool NcEngine::step_mixed_batch(const std::vector<NcBatchStepItem>& decode_items,
                                const NcMixedPrefillSlice* prefill_slice,
                                std::vector<int>& out_decode_next_tokens,
                                int* out_prefill_next_token,
                                std::string& err) {
    const int D = (int)decode_items.size();
    const int P = (prefill_slice && prefill_slice->P > 0) ? prefill_slice->P : 0;
    const int B = D + P;
    out_decode_next_tokens.clear();
    if (out_prefill_next_token) *out_prefill_next_token = 0;
    if (B == 0) return true;

    if (impl_->ablate_loaded) {
        uint8_t* hf = impl_->h_ablate_flags;
        bool any = false;
        if (hf) {
            const int cap = (int)impl_->ablate_flags_cap;
            for (int t = 0; t < D && t < cap; ++t) {
                const uint8_t f = decode_items[(size_t)t].ablate ? 1 : 0;
                hf[t] = f;
                if (f) any = true;
                const int s = decode_items[(size_t)t].slot_id;
                if (s >= 0 && s < (int)impl_->slot_ablate.size()) impl_->slot_ablate[(size_t)s] = f;
            }
            const uint8_t pf = (P > 0 && prefill_slice && prefill_slice->ablate) ? 1 : 0;
            for (int j = 0; j < P && (D + j) < cap; ++j) hf[(size_t)(D + j)] = pf;
            if (pf) any = true;
            if (P > 0 && prefill_slice && prefill_slice->slot_id >= 0 &&
                prefill_slice->slot_id < (int)impl_->slot_ablate.size()) {
                impl_->slot_ablate[(size_t)prefill_slice->slot_id] = pf;
            }
        }
        impl_->ablate_any_step = any;
    } else {
        impl_->ablate_any_step = false;
    }

    if (D == 1 && P == 0) {
        const auto& it = decode_items[0];
        if (!it.rng) { err = "step_mixed_batch: null rng"; return false; }
        set_active_slot(it.slot_id);
        if (impl_->ablate_loaded) {
            const int s = it.slot_id;
            if (s >= 0 && s < (int)impl_->slot_ablate.size()) impl_->slot_ablate[(size_t)s] = it.ablate ? 1 : 0;
        }
        int nxt = 0;
        if (!step_plain_token(it.last_token, it.temp, it.top_p, it.min_p, it.top_k, *it.rng, nxt, err)) return false;
        out_decode_next_tokens.push_back(nxt);
        return true;
    }
    if (!impl_ || D > impl_->num_slots || B > opts_.max_chunk) {
        err = "step_mixed_batch: batch size " + std::to_string(B) + " (D=" + std::to_string(D) +
              ", P=" + std::to_string(P) + ") exceeds engine capacity";
        return false;
    }

    const int pf_slot = (P > 0) ? prefill_slice->slot_id : -1;
    const bool need_pf_logit = (P > 0 && prefill_slice->need_logit);
    if (P > 0) {
        if (pf_slot < 0 || pf_slot >= impl_->num_slots || !prefill_slice->token_ids) {
            err = "step_mixed_batch: invalid prefill slice";
            return false;
        }
        if (need_pf_logit && !prefill_slice->rng) {
            err = "step_mixed_batch: null prefill rng";
            return false;
        }
    }

    impl_->decode_promos_this_step.store(0, std::memory_order_relaxed);
    impl_->decode_step_seq.fetch_add(1, std::memory_order_relaxed);
    for (auto& g_p : impl_->gpus) g_p.decode_promos_this_step = 0;
    std::vector<bool> protected_mask((size_t)impl_->num_slots, false);
    for (const auto& it : decode_items) {
        if (it.slot_id < 0 || it.slot_id >= impl_->num_slots) {
            err = "step_mixed_batch: invalid decode slot_id " + std::to_string(it.slot_id);
            return false;
        }
        if (protected_mask[(size_t)it.slot_id]) {
            err = "step_mixed_batch: duplicate decode slot_id " + std::to_string(it.slot_id);
            return false;
        }
        if (P > 0 && it.slot_id == pf_slot) {
            err = "step_mixed_batch: prefill slot collides with decode slot " + std::to_string(pf_slot);
            return false;
        }
        protected_mask[(size_t)it.slot_id] = true;
    }
    if (P > 0) protected_mask[(size_t)pf_slot] = true;

    std::vector<int32_t> h_slots((size_t)B), h_pos((size_t)B), h_phys((size_t)B);
    std::vector<int> h_toks((size_t)B);
    int max_kv_all = 0;
    for (int t = 0; t < D; ++t) {
        const int s = decode_items[(size_t)t].slot_id;
        const int cur_p = slot_cur_pos(s);
        if (cur_p + 1 > opts_.max_ctx) {
            err = "context overflow on slot " + std::to_string(s);
            return false;
        }
        if (!impl_->ensure_slot_pages(s, cur_p + 1, &protected_mask, cfg_, err)) return false;
        const auto& sl = impl_->slots[(size_t)s];
        const int lp = sl.pos >> NC_KV_PAGE_SHIFT;
        const int po = sl.pos & NC_KV_PAGE_MASK;
        h_slots[(size_t)t] = s;
        h_pos[(size_t)t]   = sl.pos;
        h_phys[(size_t)t]  = sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + po;
        h_toks[(size_t)t]  = decode_items[(size_t)t].last_token;
        max_kv_all = std::max(max_kv_all, sl.pos + 1);
    }

    int pf_pos0 = 0;
    if (P > 0) {
        pf_pos0 = slot_cur_pos(pf_slot);
        if (pf_pos0 + P > opts_.max_ctx) {
            err = "context overflow on prefill slot " + std::to_string(pf_slot);
            return false;
        }
        if (!impl_->ensure_slot_pages(pf_slot, pf_pos0 + P, &protected_mask, cfg_, err)) return false;
        const auto& psl = impl_->slots[(size_t)pf_slot];
        for (int j = 0; j < P; ++j) {
            const int t = D + j;
            const int p = pf_pos0 + j;
            const int lp = p >> NC_KV_PAGE_SHIFT;
            const int po = p & NC_KV_PAGE_MASK;
            h_slots[(size_t)t] = pf_slot;
            h_pos[(size_t)t]   = p;
            h_phys[(size_t)t]  = psl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + po;
            h_toks[(size_t)t]  = prefill_slice->token_ids[j];
        }
        max_kv_all = std::max(max_kv_all, pf_pos0 + P);
    }

    std::vector<NcEngramRow> eng_rows;
    if (impl_->engram && (impl_->engram->active_for_block(1) || impl_->engram->active_for_block(14))) {
        eng_rows.resize((size_t)B);
        for (int t = 0; t < D; ++t) {
            const int s = h_slots[(size_t)t];
            const auto& sl = impl_->slots[(size_t)s];
            eng_rows[(size_t)t].base_tokens = sl.kv_toks.empty() ? nullptr : sl.kv_toks.data();
            eng_rows[(size_t)t].base_len = h_pos[(size_t)t];
            eng_rows[(size_t)t].ext_tokens = &h_toks[(size_t)t];
            eng_rows[(size_t)t].ext_len = 1;
            eng_rows[(size_t)t].pos = h_pos[(size_t)t];
        }
        if (P > 0) {
            const auto& psl = impl_->slots[(size_t)pf_slot];
            for (int j = 0; j < P; ++j) {
                const int t = D + j;
                eng_rows[(size_t)t].base_tokens = psl.kv_toks.empty() ? nullptr : psl.kv_toks.data();
                eng_rows[(size_t)t].base_len = pf_pos0;
                eng_rows[(size_t)t].ext_tokens = prefill_slice->token_ids;
                eng_rows[(size_t)t].ext_len = P;
                eng_rows[(size_t)t].pos = pf_pos0 + j;
            }
        }
    }

    const bool df2_active_mixed = impl_->dflash2.loaded();
    std::vector<bool> dec_df2_ready((size_t)D, false);
    bool pf_df2_ready = false;
    bool capture_df2_mixed = false;
    if (df2_active_mixed) {
        for (int t = 0; t < D; ++t) {
            const int s = h_slots[(size_t)t];
            const int p = h_pos[(size_t)t];
            if (p == 0 || impl_->dflash2.slot_ready(s, p)) {
                dec_df2_ready[(size_t)t] = true;
                capture_df2_mixed = true;
            }
        }
        if (P > 0 && (pf_pos0 == 0 || impl_->dflash2.slot_ready(pf_slot, pf_pos0))) {
            pf_df2_ready = true;
            capture_df2_mixed = true;
        }
    }

    const bool use_borrow = (B > impl_->perm_T);
    if (use_borrow) {
        if (!impl_->borrow_begin_all(placement_, cfg_, opts_, B, err)) return false;
    } else {
        if (!impl_->borrow_pause_all(err)) return false;
        if (!impl_->hold_borrow && !impl_->borrow_end_all(placement_, err)) return false;
    }
    struct MixedBorrowScope {
        NcEngine::Impl* impl = nullptr;
        const NcPlacementSummary* pl = nullptr;
        bool active = false;
        std::string* errp = nullptr;
        bool failed = false;
        ~MixedBorrowScope() {
            if (active && impl && !impl->hold_borrow) {
                std::string berr;
                if (!impl->borrow_end_all(*pl, berr) && errp && errp->empty()) {
                    *errp = berr;
                    failed = true;
                }
            }
        }
    } borrow_guard{impl_.get(), &placement_, use_borrow, &err, false};

    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int n_gpus = (int)impl_->gpus.size();
    const bool pb = cfg_.wide_residual_prebaked;
    const bool fuse_wide_reads = (!cfg_.wide_residual_prebaked && R == 3 && (H & 3) == 0 && H <= 6144);
    const bool fuse_wide_wr = fuse_wide_reads;

    // Keep MTP DSA KV cache contiguous for pure-decode batches (e.g. burst-mode fallback while
    // hold_borrow=true) so concurrent slots immediately resume batch MTP once prefill finishes.
    std::vector<bool> mtp_kept((size_t)D, false);
    if (impl_->mtp.loaded && impl_->mtp.gpu_slot >= 0 && !use_borrow && P == 0 && D > 0) {
        auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        if (gl.d_mtp_x && gl.d_mtp_concat && gl.d_mtp_res) {
            std::vector<int> m_toks, m_slots, m_pos, m_phys, m_idx;
            std::vector<const __nv_bfloat16*> m_prev;
            for (int t = 0; t < D; ++t) {
                const int s = h_slots[(size_t)t];
                const auto& sl = impl_->slots[(size_t)s];
                if (sl.pos > 0 && sl.mtp_pos == sl.pos - 1 && sl.mtp_pos < opts_.max_ctx) {
                    const int p = sl.mtp_pos;
                    const int lp = p >> NC_KV_PAGE_SHIFT;
                    if (lp >= 0 && lp < (int)sl.pages.size()) {
                        m_idx.push_back(t);
                        m_toks.push_back(h_toks[(size_t)t]);
                        m_slots.push_back(s);
                        m_pos.push_back(p);
                        m_phys.push_back(sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE + (p & NC_KV_PAGE_MASK));
                        m_prev.push_back(gl.saved_last_h_slot(s, H));
                    }
                }
            }
            if (!m_idx.empty()) {
                NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
                impl_->run_mtp_forward_multi(gl, cfg_, m_toks.data(), m_prev.data(),
                                             m_slots.data(), m_pos.data(), m_phys.data(),
                                             (int)m_idx.size(), nullptr,
                                             opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                // Ensure shared impl_->h_emb_stage DMA and MTP scratch writes finish before main pass.
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                for (int ti : m_idx) mtp_kept[(size_t)ti] = true;
            }
        }
    }

    std::vector<const uint16_t*> mixed_emb_ov;
    const uint16_t* const* emb_ov_ptr = nullptr;
    if (P > 0 && prefill_slice->emb_overrides != nullptr) {
        mixed_emb_ov.assign((size_t)B, nullptr);
        for (int j = 0; j < P; ++j) mixed_emb_ov[(size_t)(D + j)] = prefill_slice->emb_overrides[j];
        emb_ov_ptr = mixed_emb_ov.data();
    }
    impl_->stage_token_embeddings(h_toks.data(), B, H, cfg_.vocab_size, impl_->h_emb_stage, emb_ov_ptr);
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage, (size_t)B * H * 2u, cudaMemcpyHostToDevice, g0.stream));
    nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, B, H, R, g0.stream);

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!use_borrow && g.ws_on_tail) {
            err = "step_mixed_batch: GPU workspace unexpectedly borrowed";
            return false;
        }
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        impl_->upload_batch_meta(g, B, h_slots.data(), h_pos.data(), h_phys.data());
        impl_->upload_ablate_flags(g, B);

        if (gi > 0) {
            auto& gprev = impl_->gpus[(size_t)(gi - 1)];
            size_t sbytes = (size_t)B * R * H * sizeof(float);
            if (impl_->p2p_pair[(size_t)gi]) {
                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, gprev.ev_bridge, 0));
                NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
            } else {
                NC_CUDA_CHECK(cudaEventSynchronize(gprev.ev_bridge));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
            }
        }

        const int b0 = placement_.block_start[(size_t)gi];
        const int b1 = placement_.block_end[(size_t)gi];
        for (int b = b0; b < b1; ++b) {
            if (impl_->engram && impl_->engram->active_for_block(b)) {
                std::string eerr;
                if (!impl_->engram->inject_block(b, eng_rows.data(), B, g.dev_id, g.stream, g.cublas,
                                                 g.d_streams, H, R, cfg_.norm_eps, B == 1, eerr)) {
                    err = eerr;
                    return false;
                }
            }
            auto& bw = impl_->blocks[(size_t)b];
            const auto& spec = bw.spec;
            Impl::MoeDispatchPlan moe_plan;
            bool mixer_norm_ready = false;

            if (spec.ffn == FfnKind::MOE) {
                if (fuse_wide_reads) {
                    nc_wide_read2_rmsnorm(g.d_streams,
                                          bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut,
                                          bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed,
                                          B, H, R, cfg_.norm_eps, g.stream, pb);
                    mixer_norm_ready = true;
                } else {
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         B, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                }
                impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, B, nullptr);
            }

            if (!mixer_norm_ready) {
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed,
                                     B, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            }
            if (spec.mixer == MixerKind::GDP) {
                impl_->run_gdp_mixer_batch(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                           cfg_, g.d_normed, g.d_mixer_out, B, nullptr, P, pf_slot);
            } else {
                impl_->run_dsa_mixer_batch_paged(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                                 cfg_, g.d_normed, g.d_mixer_out, B, max_kv_all, nullptr, h_pos.data());
            }
            bool ffn_read_ready = false;
            if (spec.ffn != FfnKind::NONE && fuse_wide_wr) {
                impl_->wide_write_read_rmsnorm_opt_ablate(
                    g, b, g.d_mixer_out,
                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, cfg_.wide_max_forget,
                    bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in,
                    B, H, R, cfg_.norm_eps, pb, false);
                ffn_read_ready = true;
            } else {
                impl_->wide_write_opt_ablate(
                    g, b, g.d_mixer_out, nullptr,
                    bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                    cfg_.wide_max_forget, B, H, R, pb, false);
            }
            // MoE expert staging on copy_stream writes into the phase-aliased workspace; make
            // sure the mixer kernels on g.stream have finished before copy_stream reuses it.
            if (spec.ffn == FfnKind::MOE && g.ev_mixer_done && g.copy_stream) {
                cudaEventRecord(g.ev_mixer_done, g.stream);
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!ffn_read_ready) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         B, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                }
                nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)B * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, nullptr);
                nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, B, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8);
                impl_->wide_write_opt_ablate(
                    g, b, g.d_ffn_out, nullptr,
                    bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                    cfg_.wide_max_forget, B, H, R, pb, false);
            } else if (spec.ffn == FfnKind::MOE) {
                if (!ffn_read_ready) {
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         B, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                }
                impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, B, nullptr);
                impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, B, opts_.shortcut_overlap, opts_.promote_thresh,
                                             stats_, moe_plan, false);
                impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, B, stats_, moe_plan, false);
                impl_->wide_write_opt_ablate(
                    g, b, g.d_routed_out, g.d_shared_out,
                    bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                    cfg_.wide_max_forget, B, H, R, pb, false);
            }
            if (capture_df2_mixed && g.d_ffn_out != nullptr) {
                const int ti = impl_->dflash2.tap_index_for_block(b);
                if (ti >= 0 && (size_t)ti < impl_->df2_read_logits.size() && impl_->df2_read_logits[(size_t)ti] != nullptr) {
                    const __nv_bfloat16* nw = ((size_t)ti < impl_->df2_norm_w_gpu.size()) ? impl_->df2_norm_w_gpu[(size_t)ti] : nullptr;
                    __nv_bfloat16* local_d = impl_->dflash2.local_tap_dev_buf(ti, B, 0);
                    if (local_d != nullptr) {
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 local_d, B, H, R, cfg_.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg_.wide_residual_prebaked, g.stream);
                        impl_->dflash2.set_local_tap_used(ti, true);
                    } else {
                        impl_->dflash2.set_local_tap_used(ti, false);
                        nc_df2_tap_block_readout(g.d_streams, impl_->df2_read_logits[(size_t)ti], nw,
                                                 g.d_ffn_out, B, H, R, cfg_.norm_eps,
                                                 impl_->dflash2.tap_mode(), cfg_.wide_residual_prebaked, g.stream);
                        uint16_t* dst_h = impl_->dflash2.host_tap_buf(ti, 0);
                        cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
                        if (dst_h && ev_t) {
                            cudaMemcpyAsync(dst_h, g.d_ffn_out, (size_t)B * (size_t)H * 2u, cudaMemcpyDeviceToHost, g.stream);
                            cudaEventRecord(ev_t, g.stream);
                        }
                    }
                }
            }
        }

        if (gi + 1 < n_gpus) {
            size_t sbytes = (size_t)B * R * H * sizeof(float);
            if (!impl_->p2p_pair[(size_t)(gi + 1)]) {
                NC_CUDA_CHECK(cudaMemcpyAsync(impl_->h_streams_bridge, g.d_streams, sbytes,
                                              cudaMemcpyDeviceToHost, g.stream));
            }
            NC_CUDA_CHECK(cudaEventRecord(g.ev_bridge, g.stream));
        }
    }

    const int B_logits = D + (need_pf_logit ? 1 : 0);
    if (B_logits > 0) {
        auto& gl = impl_->gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const int read_rows = need_pf_logit ? B : D;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             read_rows, H, R, cfg_.norm_eps, gl.stream, cfg_.wide_residual_prebaked, nullptr);
        for (int t = 0; t < D; ++t) {
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.saved_last_h_slot(h_slots[(size_t)t], H),
                                          gl.d_final_h + (size_t)t * (size_t)H,
                                          (size_t)H * 2u, cudaMemcpyDeviceToDevice, gl.stream));
        }
        if (need_pf_logit) {
            const __nv_bfloat16* pf_last_h = gl.d_final_h + (size_t)(B - 1) * (size_t)H;
            NC_CUDA_CHECK(cudaMemcpyAsync(gl.saved_last_h_slot(pf_slot, H),
                                          pf_last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, gl.stream));
            if (B - 1 != D) {
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_final_h + (size_t)D * (size_t)H,
                                              pf_last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, gl.stream));
            }
        }
        nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, B_logits, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);

        std::vector<NcBatchStepItem> sample_items = decode_items;
        if (need_pf_logit) {
            NcBatchStepItem pit;
            pit.slot_id = pf_slot;
            pit.last_token = h_toks[(size_t)(B - 1)];
            pit.temp = prefill_slice->temp;
            pit.top_p = prefill_slice->top_p;
            pit.min_p = prefill_slice->min_p;
            pit.top_k = prefill_slice->top_k;
            pit.rng = prefill_slice->rng;
            sample_items.push_back(pit);
        }
        std::vector<int> sampled;
        if (!impl_->sample_batch_logits(gl, cfg_, sample_items, sampled, err)) return false;
        out_decode_next_tokens.assign(sampled.begin(), sampled.begin() + D);
        if (need_pf_logit && out_prefill_next_token) *out_prefill_next_token = sampled[(size_t)D];
    } else {
        auto& gl = impl_->gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    }
    if (capture_df2_mixed) {
        auto& gl = impl_->gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        for (int ti = 0; ti < impl_->dflash2.num_taps(); ++ti) {
            if (impl_->dflash2.is_local_tap_used(ti)) continue;
            cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
            if (ev_t) NC_CUDA_CHECK(cudaEventSynchronize(ev_t));
        }
        const size_t deq_avail = gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems;
        std::vector<NcDf2TapCommitItem> dec_commits;
        dec_commits.reserve((size_t)D);
        for (int t = 0; t < D; ++t) {
            if (!dec_df2_ready[(size_t)t]) continue;
            dec_commits.push_back(NcDf2TapCommitItem{h_slots[(size_t)t], h_pos[(size_t)t], 1, 1, t});
        }
        if (!dec_commits.empty()) {
            if (!impl_->dflash2.commit_taps_multi(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail,
                                                  dec_commits.data(), (int)dec_commits.size(), 0, err)) {
                return false;
            }
        }
        if (pf_df2_ready) {
            if (!impl_->dflash2.commit_taps_strided(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail,
                                                    pf_slot, pf_pos0, P, 1, D, 0, err)) {
                return false;
            }
        }
    }

    auto commit_slot_token = [&](int s, size_t p, int tok, uint64_t th) {
        auto& sl = impl_->slots[(size_t)s];
        if (sl.kv_toks.size() <= p) {
            sl.kv_toks.resize(p + 1u);
            sl.kv_hashes.resize(p + 1u);
        }
        if (sl.dsa_resident_hashes.size() <= p) {
            sl.dsa_resident_hashes.resize(p + 1u, 0ULL);
        }
        if (sl.dsa_resident_hashes[p] != th) {
            for (auto it = impl_->kv_ckpts.begin(); it != impl_->kv_ckpts.end();) {
                if (it->slot_id == s && (size_t)it->pos > p) it = impl_->kv_ckpts.erase(it);
                else ++it;
            }
        }
        sl.kv_toks[p] = tok;
        sl.kv_hashes[p] = th;
        sl.dsa_resident_hashes[p] = th;
    };

    for (int t = 0; t < D; ++t) {
        const int s = h_slots[(size_t)t];
        auto& sl = impl_->slots[(size_t)s];
        const size_t p = (size_t)sl.pos;
        const int tok = h_toks[(size_t)t];
        commit_slot_token(s, p, tok, (uint64_t)(uint32_t)tok);
        sl.pos += 1;
        if (s == cur_slot_) cur_pos_ = sl.pos;
    }
    if (P > 0) {
        auto& psl = impl_->slots[(size_t)pf_slot];
        for (int j = 0; j < P; ++j) {
            const size_t p = (size_t)(pf_pos0 + j);
            const int tok = prefill_slice->token_ids[j];
            const uint64_t th = prefill_slice->token_hashes ? prefill_slice->token_hashes[j] : (uint64_t)(uint32_t)tok;
            commit_slot_token(pf_slot, p, tok, th);
        }
        psl.pos = pf_pos0 + P;
        if (pf_slot == cur_slot_) cur_pos_ = psl.pos;
    }
    // step_mixed_batch writes main-layer DSA KV but does not maintain the separate MTP DSA
    // cache. Invalidate MTP contiguity so later drafts/verifies/evictions never trust stale
    // mtp_pos or dump an out-of-range MTP page span.
    if (impl_->mtp.loaded) {
        for (int t = 0; t < D; ++t) {
            auto& sl = impl_->slots[(size_t)h_slots[(size_t)t]];
            if (mtp_kept[(size_t)t]) sl.mtp_pos += 1;
            else sl.mtp_pos = -1;
        }
        if (P > 0) impl_->slots[(size_t)pf_slot].mtp_pos = -1;
    }
    return true;
}

bool NcEngine::encode_image(const NcVisionImage& img, NcEncodedImage& out, std::string& err) {
    if (!impl_->vision.loaded()) {
        if (!placement_.vision_loaded) {
            err = "vision encoder not loaded";
            return false;
        }
        std::lock_guard<std::mutex> vlk(impl_->vision_load_mu);
        if (!impl_->vision.loaded()) {
            auto& vg0 = impl_->gpus[(size_t)impl_->vis_gpu_slot];
            std::string verr;
            if (!impl_->vision.load(cfg_, impl_->st, vg0.dev_id, verr, impl_->vision_cpu_only)) {
                err = "vision lazy load failed: " + verr;
                return false;
            }
            placement_.vision_ram_gib = (double)impl_->vision.host_bytes() / (1024.0 * 1024.0 * 1024.0);
            placement_.vision_device = impl_->vision.cpu_only() ? -1 : vg0.dev_id;
        }
    }
    if (impl_->vision.cpu_only()) {
        // Zero-VRAM host CPU Pixtral path: never touches GPU memory or borrows expert slots.
        return impl_->vision.encode_cpu(img, out, err);
    }
    const int gi = impl_->vis_gpu_slot;
    auto& vg = impl_->gpus[(size_t)gi];
    const int n_patches = (img.height / std::max(1, cfg_.vis_patch_size)) *
                          (img.width / std::max(1, cfg_.vis_patch_size));
    const size_t need = impl_->vision.room_bytes_for(n_patches);

    // Zero persistent VRAM: temporarily borrow tail expert slots on `vg` when large enough, then restore cleanly.
    if (vg.borrow_active && vg.borrowed && !vg.ws_on_tail) {
        if (!impl_->borrow_end_all(placement_, err)) return false;
    }
    if (vg.borrow_active && !vg.borrowed && vg.d_expert_arena != nullptr && vg.borrow_bytes >= need) {
        NC_CUDA_CHECK(cudaSetDevice(vg.dev_id));
        if (vg.copy_stream) NC_CUDA_CHECK(cudaStreamSynchronize(vg.copy_stream));
        if (vg.stream)      NC_CUDA_CHECK(cudaStreamSynchronize(vg.stream));
        auto moes = impl_->gpu_moes_for(gi, placement_);
        const int total_slots = vg.keep_slots + vg.borrow_tail_k;
        const int vis_tail_k = std::max(1, (int)((need + 256u + vg.expert_slot_stride - 1u) / vg.expert_slot_stride));
        if (vis_tail_k <= vg.borrow_tail_k && total_slots >= vis_tail_k + 1) {
            const int start_slot = total_slots - vis_tail_k;
            for (auto* mp : moes) {
                impl_->commit_promo(*mp);
                const int active_keep = std::min(mp->vram_slots, start_slot);
                const int tail_cnt = std::max(0, mp->vram_slots - active_keep);
                mp->lent_experts.assign((size_t)tail_cnt, -1);
                for (int s = active_keep; s < mp->vram_slots; ++s) {
                    int e = mp->slot_to_expert[(size_t)s];
                    mp->lent_experts[(size_t)(s - active_keep)] = e;
                    if (e >= 0) mp->expert_to_slot[(size_t)e] = -1;
                    mp->slot_to_expert[(size_t)s] = -1;
                }
                mp->active_vram_slots = active_keep;
            }
            vg.borrowed = true;
            uint8_t* tail_raw = vg.d_expert_arena + (size_t)start_slot * vg.expert_slot_stride;
            uint8_t* room_ptr = align256_ptr(tail_raw);
            size_t avail = (size_t)(vg.d_expert_arena + (size_t)total_slots * vg.expert_slot_stride - room_ptr);
            bool ok = impl_->vision.encode(img, room_ptr, avail, out, err);
            std::string berr;
            if (!impl_->borrow_end_all(placement_, berr) && ok) {
                err = berr;
                return false;
            }
            return ok;
        }
    }
    return impl_->vision.encode(img, nullptr, 0, out, err);
}

void NcEngine::save_kv_checkpoint() {
    save_slot_kv_checkpoint(cur_slot_);
}

void NcEngine::save_slot_kv_checkpoint(int slot_id) {
    static const bool ckpt_disabled = (std::getenv("STRATA_NC_KV_CKPT") != nullptr &&
                                       std::atoi(std::getenv("STRATA_NC_KV_CKPT")) == 0);
    if (ckpt_disabled || !impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return;
    const auto& sl = impl_->slots[(size_t)slot_id];
    if (!sl.resident || sl.pos <= 0 || (int)sl.kv_hashes.size() != sl.pos) return;
    for (auto& cp : impl_->kv_ckpts) {
        if (cp.slot_id == slot_id && cp.kv_variant == sl.kv_variant &&
            cp.pos == sl.pos && cp.hashes == sl.kv_hashes) {
            cp.use_clock = ++impl_->kv_ckpt_clock;
            return;
        }
    }

    Impl::GdpCheckpoint cp;
    cp.slot_id = slot_id;
    cp.pos = sl.pos;
    cp.mtp_pos = sl.mtp_pos;
    cp.kv_variant = sl.kv_variant;
    cp.use_clock = ++impl_->kv_ckpt_clock;
    cp.hashes = sl.kv_hashes;

    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;
    const int n_gdp = (int)impl_->gdp_states.size();
    cp.q_conv.resize((size_t)n_gdp);
    cp.k_conv.resize((size_t)n_gdp);
    cp.v_conv.resize((size_t)n_gdp);
    cp.ssm.resize((size_t)n_gdp);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        const int gi = bw.spec.gdp_idx;
        const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& gs = impl_->gdp_states[(size_t)gi];
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        cp.q_conv[(size_t)gi].resize(q_sz);
        cp.k_conv[(size_t)gi].resize(k_sz);
        cp.v_conv[(size_t)gi].resize(v_sz);
        cp.ssm[(size_t)gi].resize(s_sz);
        cudaMemcpy(cp.q_conv[(size_t)gi].data(), gs.q_conv_slot(slot_id, cfg_.gdp_q_dim()), q_sz * 2u, cudaMemcpyDeviceToHost);
        cudaMemcpy(cp.k_conv[(size_t)gi].data(), gs.k_conv_slot(slot_id, cfg_.gdp_k_dim()), k_sz * 2u, cudaMemcpyDeviceToHost);
        cudaMemcpy(cp.v_conv[(size_t)gi].data(), gs.v_conv_slot(slot_id, cfg_.gdp_v_dim()), v_sz * 2u, cudaMemcpyDeviceToHost);
        cudaMemcpy(cp.ssm[(size_t)gi].data(),    gs.ssm_slot(slot_id, s_sz),               s_sz * 4u, cudaMemcpyDeviceToHost);
    }

    auto& gl = impl_->gpus.back();
    cudaSetDevice(gl.dev_id);
    cudaStreamSynchronize(gl.stream);
    cp.saved_last_h.resize((size_t)cfg_.dim);
    cudaMemcpy(cp.saved_last_h.data(), gl.saved_last_h_slot(slot_id, cfg_.dim), (size_t)cfg_.dim * 2u, cudaMemcpyDeviceToHost);

    static constexpr size_t MAX_KV_CKPTS = 16;
    if (impl_->kv_ckpts.size() >= MAX_KV_CKPTS) {
        size_t victim = 0;
        for (size_t i = 1; i < impl_->kv_ckpts.size(); ++i) {
            if (impl_->kv_ckpts[i].use_clock < impl_->kv_ckpts[victim].use_clock) victim = i;
        }
        impl_->kv_ckpts.erase(impl_->kv_ckpts.begin() + (ptrdiff_t)victim);
    }
    impl_->kv_ckpts.push_back(std::move(cp));
}

uint64_t NcEngine::model_ckpt_fingerprint() const {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)b[i];
            h *= 1099511628211ULL;
        }
    };
    auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
    mix_bytes(opts_.model_dir.data(), opts_.model_dir.size());
    mix_u64((uint64_t)cfg_.dim);
    mix_u64((uint64_t)cfg_.vocab_size);
    mix_u64((uint64_t)cfg_.num_gdp_layers);
    mix_u64((uint64_t)cfg_.num_dsa_layers);
    mix_u64((uint64_t)cfg_.head_dim);
    mix_u64((uint64_t)cfg_.dsa_head_dim);
    mix_u64((uint64_t)(impl_ && impl_->is_gguf ? 1 : 0));
    mix_u64((uint64_t)(impl_ && impl_->kv_fp8_active ? 1 : 0));
    mix_u64((uint64_t)(impl_ && impl_->kv_wht4_active ? 1 : 0));
    mix_u64((uint64_t)(impl_ ? impl_->gdp_nvfp4_mode : 0));
    mix_u64((uint64_t)(impl_ && impl_->mtp.loaded ? 1 : 0));
    return h | 1ULL;
}

bool NcEngine::slot_kv_hashes(int slot_id, std::vector<uint64_t>& out_hashes) const {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) return false;
    const auto& sl = impl_->slots[(size_t)slot_id];
    if (sl.pos <= 0 || sl.kv_hashes.size() < (size_t)sl.pos) return false;
    out_hashes.assign(sl.kv_hashes.begin(), sl.kv_hashes.begin() + sl.pos);
    return true;
}

bool NcEngine::save_slot_to_disk(int slot_id, const std::string& path, uint64_t* out_file_bytes, std::string& err) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) {
        err = "save_slot_to_disk: invalid slot_id";
        return false;
    }
    const auto& sl = impl_->slots[(size_t)slot_id];
    if (!sl.resident || sl.pos <= 0) {
        err = "save_slot_to_disk: slot not resident or empty";
        return false;
    }

    Impl::SwappedSlot sw;
    const int max_mtp_pos = (int)sl.pages.size() * Impl::KV_PAGE_SIZE;
    sw.pos = sl.pos;
    sw.mtp_pos = std::max(0, std::min(sl.mtp_pos, std::min(sl.pos, max_mtp_pos)));
    sw.kv_variant = sl.kv_variant;
    sw.kv_toks = sl.kv_toks;
    sw.kv_hashes = sl.kv_hashes;

    const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
    const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
    const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
    const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;
    const int n_gdp = (int)impl_->gdp_states.size();
    sw.q_conv.resize((size_t)n_gdp);
    sw.k_conv.resize((size_t)n_gdp);
    sw.v_conv.resize((size_t)n_gdp);
    sw.ssm.resize((size_t)n_gdp);
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::GDP) continue;
        const int gi = bw.spec.gdp_idx;
        const auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        const auto& gs = impl_->gdp_states[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        sw.q_conv[(size_t)gi].resize(q_sz);
        sw.k_conv[(size_t)gi].resize(k_sz);
        sw.v_conv[(size_t)gi].resize(v_sz);
        sw.ssm[(size_t)gi].resize(s_sz);
        NC_CUDA_CHECK(cudaMemcpyAsync(sw.q_conv[(size_t)gi].data(), gs.q_conv_slot(slot_id, cfg_.gdp_q_dim()), q_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(sw.k_conv[(size_t)gi].data(), gs.k_conv_slot(slot_id, cfg_.gdp_k_dim()), k_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(sw.v_conv[(size_t)gi].data(), gs.v_conv_slot(slot_id, cfg_.gdp_v_dim()), v_sz * 2u, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(sw.ssm[(size_t)gi].data(),    gs.ssm_slot(slot_id, s_sz),               s_sz * 4u, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    sw.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(sw.saved_last_h.data(), gl.saved_last_h_slot(slot_id, cfg_.dim),
                                  (size_t)cfg_.dim * 2u, cudaMemcpyDeviceToHost, gl.stream));

    auto targets = impl_->collect_dsa_targets(sl.pos, sw.mtp_pos);
    sw.dsa_dumps.resize(targets.size());
    const size_t hd = (size_t)cfg_.head_dim;
    const size_t ihd = (size_t)cfg_.dsa_head_dim;
    for (size_t ti = 0; ti < targets.size(); ++ti) {
        auto& tgt = targets[ti];
        auto& g = impl_->gpus[(size_t)tgt.gpu_idx];
        auto& d = sw.dsa_dumps[ti];
        const int n_t = tgt.pos_lim;
        d.kv_fp8 = tgt.cache->kv_fp8;
        d.kv_wht4 = tgt.cache->kv_wht4;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (d.kv_fp8) {
            const size_t kv_s = d.kv_wht4 ? (hd / 2u) : hd;
            d.k_raw.resize((size_t)n_t * kv_s);
            d.v_raw.resize((size_t)n_t * kv_s);
            d.ik_raw.resize((size_t)n_t * ihd);
            d.k_scale.resize((size_t)n_t);
            d.v_scale.resize((size_t)n_t);
            d.ik_scale.resize((size_t)n_t);
        } else {
            d.k_raw.resize((size_t)n_t * hd * 2u);
            d.v_raw.resize((size_t)n_t * hd * 2u);
            d.ik_raw.resize((size_t)n_t * ihd * 2u);
        }
        const int n_pg = (n_t + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE;
        if (n_pg > (int)sl.pages.size()) {
            err = "save_slot_to_disk: MTP page span exceeds slot pages";
            return false;
        }
        for (int lp = 0; lp < n_pg; ++lp) {
            const int cnt = std::min(Impl::KV_PAGE_SIZE, n_t - lp * Impl::KV_PAGE_SIZE);
            const size_t lt0 = (size_t)lp * Impl::KV_PAGE_SIZE;
            const size_t pt0 = (size_t)sl.pages[(size_t)lp] * Impl::KV_PAGE_SIZE;
            if (d.kv_fp8) {
                const size_t kv_s = d.kv_wht4 ? (hd / 2u) : hd;
                NC_CUDA_CHECK(cudaMemcpyAsync(d.k_raw.data() + lt0 * kv_s, tgt.cache->k_cache_fp8 + pt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.v_raw.data() + lt0 * kv_s, tgt.cache->v_cache_fp8 + pt0 * kv_s, (size_t)cnt * kv_s, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_raw.data() + lt0 * ihd, tgt.cache->idx_k_cache_fp8 + pt0 * ihd, (size_t)cnt * ihd, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.k_scale.data() + lt0, tgt.cache->k_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.v_scale.data() + lt0, tgt.cache->v_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_scale.data() + lt0, tgt.cache->idx_k_scale + pt0, (size_t)cnt * 4u, cudaMemcpyDeviceToHost, g.stream));
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(d.k_raw.data() + lt0 * hd * 2u, tgt.cache->k_cache + pt0 * hd, (size_t)cnt * hd * 2u, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.v_raw.data() + lt0 * hd * 2u, tgt.cache->v_cache + pt0 * hd, (size_t)cnt * hd * 2u, cudaMemcpyDeviceToHost, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(d.ik_raw.data() + lt0 * ihd * 2u, tgt.cache->idx_k_cache + pt0 * ihd, (size_t)cnt * ihd * 2u, cudaMemcpyDeviceToHost, g.stream));
            }
        }
    }
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    // Pack SwappedSlot into contiguous byte payload
    std::vector<uint8_t> buf;
    auto wr = [&](const void* src, size_t n) {
        if (n == 0) return;
        const size_t o = buf.size();
        buf.resize(o + n);
        std::memcpy(buf.data() + o, src, n);
    };
    auto wr_u32 = [&](uint32_t v) { wr(&v, 4); };
    auto wr_u64 = [&](uint64_t v) { wr(&v, 8); };
    auto wr_vec = [&](const auto& vec) {
        wr_u64((uint64_t)vec.size());
        if (!vec.empty()) wr(vec.data(), vec.size() * sizeof(vec[0]));
    };

    wr_u32(1u); // payload version
    wr_u32((uint32_t)sw.pos);
    wr_u32((uint32_t)sw.mtp_pos);
    wr_u32((uint32_t)sw.kv_variant);
    wr_vec(sw.kv_toks);
    wr_vec(sw.kv_hashes);
    wr_vec(sw.saved_last_h);
    wr_u32((uint32_t)sw.q_conv.size());
    for (size_t i = 0; i < sw.q_conv.size(); ++i) {
        wr_vec(sw.q_conv[i]);
        wr_vec(sw.k_conv[i]);
        wr_vec(sw.v_conv[i]);
        wr_vec(sw.ssm[i]);
    }
    wr_u32((uint32_t)sw.dsa_dumps.size());
    for (const auto& d : sw.dsa_dumps) {
        uint8_t flags[2] = {(uint8_t)(d.kv_fp8 ? 1 : 0), (uint8_t)(d.kv_wht4 ? 1 : 0)};
        wr(flags, 2);
        wr_vec(d.k_raw);
        wr_vec(d.v_raw);
        wr_vec(d.ik_raw);
        wr_vec(d.k_scale);
        wr_vec(d.v_scale);
        wr_vec(d.ik_scale);
    }

    uint64_t aux[4] = {(uint64_t)sw.pos, (uint64_t)sw.kv_variant, 0ULL, 0ULL};
    const bool want_odirect = []() {
        const char* e = std::getenv("STRATA_NC_RADIX_ODIRECT");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    if (!nc_direct_write_crc32c_file(path, buf.data(), buf.size(), model_ckpt_fingerprint(), err, want_odirect, aux)) {
        return false;
    }
    if (out_file_bytes) *out_file_bytes = (uint64_t)(kNcDirectHeaderPageBytes + buf.size());
    return true;
}

bool NcEngine::load_slot_from_disk(int slot_id, const std::string& path,
                                   const std::vector<bool>* busy_flags, std::string& err) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->num_slots) {
        err = "load_slot_from_disk: invalid slot_id";
        return false;
    }
    const bool want_odirect = []() {
        const char* e = std::getenv("STRATA_NC_RADIX_ODIRECT");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    std::vector<uint8_t> buf;
    if (!nc_direct_read_crc32c_file(path, model_ckpt_fingerprint(), buf, err, want_odirect)) {
        return false;
    }

    size_t off = 0;
    auto rd = [&](void* dst, size_t n) -> bool {
        if (off + n > buf.size()) return false;
        if (n > 0) std::memcpy(dst, buf.data() + off, n);
        off += n;
        return true;
    };
    auto rd_u32 = [&](uint32_t& v) -> bool { return rd(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) -> bool { return rd(&v, 8); };
    auto rd_vec = [&](auto& vec) -> bool {
        uint64_t cnt = 0;
        if (!rd_u64(cnt)) return false;
        using Elem = typename std::decay<decltype(vec)>::type::value_type;
        if (cnt > (buf.size() - off) / sizeof(Elem)) return false;
        vec.resize((size_t)cnt);
        return rd(vec.data(), (size_t)cnt * sizeof(Elem));
    };

    uint32_t ver = 0, upos = 0, umtp = 0, uvar = 0, ngdp = 0, ndsa = 0;
    if (!rd_u32(ver) || ver != 1u || !rd_u32(upos) || !rd_u32(umtp) || !rd_u32(uvar)) {
        err = "load_slot_from_disk: corrupt payload header";
        return false;
    }
    Impl::SwappedSlot sw;
    sw.pos = (int)upos;
    sw.mtp_pos = (int)umtp;
    sw.kv_variant = (int)uvar;
    if (!rd_vec(sw.kv_toks) || !rd_vec(sw.kv_hashes) || !rd_vec(sw.saved_last_h) || !rd_u32(ngdp)) {
        err = "load_slot_from_disk: truncated slot metadata";
        return false;
    }
    if ((size_t)ngdp != impl_->gdp_states.size()) {
        err = "load_slot_from_disk: GDP layer count mismatch";
        return false;
    }
    sw.q_conv.resize(ngdp);
    sw.k_conv.resize(ngdp);
    sw.v_conv.resize(ngdp);
    sw.ssm.resize(ngdp);
    for (uint32_t i = 0; i < ngdp; ++i) {
        if (!rd_vec(sw.q_conv[i]) || !rd_vec(sw.k_conv[i]) || !rd_vec(sw.v_conv[i]) || !rd_vec(sw.ssm[i])) {
            err = "load_slot_from_disk: truncated GDP layer";
            return false;
        }
    }
    if (!rd_u32(ndsa)) {
        err = "load_slot_from_disk: missing DSA count";
        return false;
    }
    sw.dsa_dumps.resize(ndsa);
    for (uint32_t i = 0; i < ndsa; ++i) {
        uint8_t flags[2] = {0, 0};
        if (!rd(flags, 2)) { err = "load_slot_from_disk: truncated DSA flags"; return false; }
        auto& d = sw.dsa_dumps[i];
        d.kv_fp8 = (flags[0] != 0);
        d.kv_wht4 = (flags[1] != 0);
        if (!rd_vec(d.k_raw) || !rd_vec(d.v_raw) || !rd_vec(d.ik_raw) ||
            !rd_vec(d.k_scale) || !rd_vec(d.v_scale) || !rd_vec(d.ik_scale)) {
            err = "load_slot_from_disk: truncated DSA dump";
            return false;
        }
    }

    // Drop any existing resident state in slot_id and restore from the verified SwappedSlot.
    auto& sl = impl_->slots[(size_t)slot_id];
    for (int32_t p : sl.pages) impl_->release_kv_page(p);
    sl.pages.clear();
    for (auto& g : impl_->gpus) {
        if ((int)g.synced_slot_pages.size() > slot_id) g.synced_slot_pages[(size_t)slot_id] = 0;
    }
    sl.resident = false;
    sl.pos = 0;
    sl.mtp_pos = 0;
    sl.kv_toks.clear();
    sl.kv_hashes.clear();
    sl.dsa_resident_hashes.clear();
    for (auto it = impl_->kv_ckpts.begin(); it != impl_->kv_ckpts.end();) {
        if (it->slot_id == slot_id) it = impl_->kv_ckpts.erase(it);
        else ++it;
    }
    impl_->swapped_slots[slot_id] = std::move(sw);
    return impl_->restore_slot_from_host(slot_id, busy_flags, cfg_, err);
}

int NcEngine::prepare_kv_prefix(const int* token_ids, int len, const uint64_t* token_hashes,
                                int kv_variant) {
    if (!impl_ || cur_slot_ < 0 || cur_slot_ >= impl_->num_slots) return 0;
    const int s = cur_slot_;
    std::string rerr;
    if (!impl_->slots[(size_t)s].resident) {
        if (!impl_->restore_slot_from_host(s, nullptr, cfg_, rerr)) {
            // Do not fall through with stale kv_hashes/pos on a non-resident slot whose pages are gone.
            reset_slot_state(s);
            impl_->slots[(size_t)s].kv_variant = kv_variant;
            return 0;
        }
    }
    auto& sl = impl_->slots[(size_t)s];
    if (!token_ids || len <= 0) {
        reset_slot_state(s);
        impl_->slots[(size_t)s].kv_variant = kv_variant;
        return 0;
    }
    auto hash_at = [&](int i) -> uint64_t {
        return token_hashes ? token_hashes[i] : (uint64_t)(uint32_t)token_ids[i];
    };
    const int max_keep = len;

    // 1. Exact continuation of live KV state in `cur_slot_` (zero GPU copy overhead!)
    int live_lcp = 0;
    const int live_lim = std::min(sl.pos, (int)sl.kv_hashes.size());
    while (live_lcp < max_keep && live_lcp < live_lim &&
           sl.kv_hashes[(size_t)live_lcp] == hash_at(live_lcp)) {
        ++live_lcp;
    }
    static const int df2_no_prefix_max = []() {
        const char* e = std::getenv("STRATA_NC_DF2_NO_PREFIX_MAX");
        return e ? std::max(0, std::atoi(e)) : 1024;
    }();
    const bool live_exact = (sl.kv_variant == kv_variant && live_lcp == sl.pos && sl.pos > 0) &&
                            (!impl_->dflash2.loaded() || sl.pos > df2_no_prefix_max ||
                             impl_->dflash2.slot_ready(s, sl.pos));
    int best_len = live_exact ? sl.pos : 0;
    int mode = live_exact ? 1 : 0; // 1=live, 2=per-slot host checkpoint, 3=detached prefix checkpoint

    // 2. Best saved host GDP checkpoint whose prefix is still intact in `cur_slot_` GPU DSA pages!
    const Impl::GdpCheckpoint* best_cp = nullptr;
    int best_idx = -1;
    for (int i = 0; i < (int)impl_->kv_ckpts.size(); ++i) {
        const auto& cp = impl_->kv_ckpts[(size_t)i];
        if (cp.slot_id != s || cp.kv_variant != kv_variant || cp.pos <= 0 ||
            cp.pos > max_keep || cp.pos <= best_len) continue;
        if (!sl.resident || cp.pos > sl.pos || cp.pos > (int)sl.dsa_resident_hashes.size()) continue;
        if (impl_->dflash2.loaded() && cp.pos <= df2_no_prefix_max &&
            !impl_->dflash2.slot_ready(s, cp.pos) && cp.pos > impl_->dflash2.slot_pos(s)) continue;
        bool ok = true;
        for (int p = 0; p < cp.pos; ++p) {
            if (cp.hashes[(size_t)p] != hash_at(p) ||
                cp.hashes[(size_t)p] != sl.dsa_resident_hashes[(size_t)p]) {
                ok = false;
                break;
            }
        }
        if (ok) { best_cp = &cp; best_idx = i; best_len = cp.pos; mode = 2; }
    }

    // 3. Detached aligned prefix checkpoint (cross-slot: pages are refcounted and immutable).
    // When DFlash2 is active, skip restoring very short detached checkpoints that lack a DFlash2
    // KV ring snapshot (re-prefilling <= 1024 tokens is cheaper than decoding without DFlash2).
    int best_prefix_idx = -1;
    for (int i = 0; i < (int)impl_->prefix_ckpts.size(); ++i) {
        const auto& cp = impl_->prefix_ckpts[(size_t)i];
        if (cp.kv_variant != kv_variant || cp.pos <= 0 ||
            cp.pos > max_keep || cp.pos <= best_len) continue;
        if (impl_->dflash2.loaded() && cp.pos <= df2_no_prefix_max) continue;
        if ((int)cp.hashes.size() != cp.pos) continue;
        const int npg = (cp.pos + Impl::KV_PAGE_SIZE - 1) / Impl::KV_PAGE_SIZE;
        if ((int)cp.pages.size() != npg) continue;
        bool ok = true;
        for (int p = 0; p < cp.pos; ++p) {
            if (cp.hashes[(size_t)p] != hash_at(p)) { ok = false; break; }
        }
        if (ok) { best_prefix_idx = i; best_len = cp.pos; mode = 3; }
    }

    if (mode == 1) {
        cur_pos_ = sl.pos;
        return sl.pos;
    }

    if (mode == 2 && best_cp != nullptr) {
        impl_->kv_ckpts[(size_t)best_idx].use_clock = ++impl_->kv_ckpt_clock;
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int gi = bw.spec.gdp_idx;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            auto& gs = impl_->gdp_states[(size_t)gi];
            cudaSetDevice(g.dev_id);
            cudaMemcpyAsync(gs.q_conv_slot(s, cfg_.gdp_q_dim()), best_cp->q_conv[(size_t)gi].data(), q_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv_slot(s, cfg_.gdp_k_dim()), best_cp->k_conv[(size_t)gi].data(), k_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv_slot(s, cfg_.gdp_v_dim()), best_cp->v_conv[(size_t)gi].data(), v_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm_slot(s, s_sz),               best_cp->ssm[(size_t)gi].data(),    s_sz * 4u, cudaMemcpyHostToDevice, g.stream);
        }
        auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        if (!best_cp->saved_last_h.empty()) {
            cudaMemcpyAsync(gl.saved_last_h_slot(s, cfg_.dim), best_cp->saved_last_h.data(),
                            (size_t)cfg_.dim * 2u, cudaMemcpyHostToDevice, gl.stream);
        }
        for (auto& g : impl_->gpus) {
            cudaSetDevice(g.dev_id);
            cudaStreamSynchronize(g.stream);
        }
        const int restored_pos = best_cp->pos;
        const int restored_mtp_pos = best_cp->mtp_pos;
        const std::vector<uint64_t> restored_hashes(best_cp->hashes.begin(),
                                                    best_cp->hashes.begin() + restored_pos);
        // Release KV pages beyond the restored checkpoint so rewound slots do not hold
        // stale tail capacity in the shared paged-KV pool.
        impl_->shrink_slot_pages(s, restored_pos);
        // Any later per-slot checkpoint depended on the pages we just released and on
        // hashes past the restored position; drop it so it can never be selected again.
        for (auto it = impl_->kv_ckpts.begin(); it != impl_->kv_ckpts.end();) {
            if (it->slot_id == s && it->pos > restored_pos) it = impl_->kv_ckpts.erase(it);
            else ++it;
        }
        sl.pos = restored_pos;
        sl.mtp_pos = restored_mtp_pos;
        sl.kv_variant = kv_variant;
        if (impl_->mtp.loaded) impl_->mtp.pos = restored_mtp_pos;
        impl_->dflash2.on_prefix_restore(s, sl.pos);
        cur_pos_ = sl.pos;
        sl.kv_toks.assign(token_ids, token_ids + sl.pos);
        sl.kv_hashes = restored_hashes;
        sl.dsa_resident_hashes = restored_hashes;
        return sl.pos;
    }

    if (mode == 3 && best_prefix_idx >= 0) {
        auto& pc = impl_->prefix_ckpts[(size_t)best_prefix_idx];
        pc.use_clock = ++impl_->prefix_ckpt_clock;
        // Drop this slot's prior KV state/checkpoints, then attach references to the
        // immutable prefix pages and restore the matching host GDP snapshot.
        impl_->reset_slot_internal(s, cfg_);
        auto& sl2 = impl_->slots[(size_t)s];
        sl2.pages.reserve(pc.pages.size());
        for (int32_t pg : pc.pages) {
            impl_->retain_kv_page(pg);
            sl2.pages.push_back(pg);
        }
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;
        for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            const int gi = bw.spec.gdp_idx;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            auto& gs = impl_->gdp_states[(size_t)gi];
            cudaSetDevice(g.dev_id);
            cudaMemcpyAsync(gs.q_conv_slot(s, cfg_.gdp_q_dim()), pc.q_conv[(size_t)gi].data(), q_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv_slot(s, cfg_.gdp_k_dim()), pc.k_conv[(size_t)gi].data(), k_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv_slot(s, cfg_.gdp_v_dim()), pc.v_conv[(size_t)gi].data(), v_sz * 2u, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm_slot(s, s_sz),               pc.ssm[(size_t)gi].data(),    s_sz * 4u, cudaMemcpyHostToDevice, g.stream);
        }
        auto& gl = impl_->gpus.back();
        cudaSetDevice(gl.dev_id);
        if (!pc.saved_last_h.empty()) {
            cudaMemcpyAsync(gl.saved_last_h_slot(s, cfg_.dim), pc.saved_last_h.data(),
                            (size_t)cfg_.dim * 2u, cudaMemcpyHostToDevice, gl.stream);
        }
        impl_->sync_slot_page_tables(s);
        for (auto& g : impl_->gpus) {
            cudaSetDevice(g.dev_id);
            cudaStreamSynchronize(g.stream);
        }
        sl2.pos = pc.pos;
        sl2.mtp_pos = pc.mtp_pos;
        sl2.kv_variant = kv_variant;
        if (impl_->mtp.loaded) impl_->mtp.pos = pc.mtp_pos;
        impl_->dflash2.on_prefix_restore(s, sl2.pos);
        cur_pos_ = sl2.pos;
        sl2.kv_toks.assign(token_ids, token_ids + sl2.pos);
        sl2.kv_hashes = pc.hashes;
        sl2.dsa_resident_hashes = pc.hashes;
        return sl2.pos;
    }

    reset_slot_state(s);
    impl_->slots[(size_t)s].kv_variant = kv_variant;
    return 0;
}

bool NcEngine::draft_mtp(int last_token, int depth, float temp, float top_p, float min_p, int top_k,
                         std::mt19937_64& rng, std::vector<int>& out_draft_ids,
                         std::vector<NcProbDist>& out_draft_dists, std::string& err) {
    out_draft_ids.clear();
    out_draft_dists.clear();
    if (!impl_->mtp.loaded || depth <= 0) return true;
    const int s = cur_slot_;
    auto& sl = impl_->slots[(size_t)s];
    if (!sl.resident && !impl_->restore_slot_from_host(s, nullptr, cfg_, err)) return false;
    const int expected_mtp_pos = (sl.pos > 0) ? (sl.pos - 1) : 0;
    if (sl.mtp_pos != expected_mtp_pos) return true; // MTP history not contiguous for this slot

    const int max_room = std::min(spec_verify_max(), std::max(0, opts_.max_ctx - sl.pos - 1));
    depth = std::min(depth, max_room);
    if (depth <= 0) return true;
    {
        // Restore/ensure pages for the entire MTP draft window (depth entries starting at
        // sl.pos-1 when sl.pos>0, or 0 at the start of a sequence), not just one extra token.
        const int start_mpos = (sl.pos > 0) ? (sl.pos - 1) : 0;
        const int need_end = std::max(1, start_mpos + depth);
        if (!impl_->ensure_slot_pages(s, need_end, nullptr, cfg_, err)) return false;
    }

    auto& gl = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
    const int32_t* mbt = gl.slot_bt(s);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    out_draft_ids.reserve((size_t)depth);
    if (temp > 0.0f) out_draft_dists.reserve((size_t)depth);

    int cur_tok = last_token;
    __nv_bfloat16* cur_h = gl.saved_last_h_slot(s, cfg_.dim);
    const auto td0 = std::chrono::steady_clock::now();
    for (int d = 0; d < depth; ++d) {
        if (sl.mtp_pos >= opts_.max_ctx) break;
        impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                            opts_.shortcut_overlap, opts_.promote_thresh, stats_,
                            nullptr, &sl.mtp_pos, mbt);
        cur_h = gl.d_final_h;
        int draft_V = cfg_.vocab_size;
        if (gl.d_draft_head_packed && gl.d_draft_head_scale && gl.draft_head_n > 0 && gl.draft_head_n <= cfg_.vocab_size && gl.draft_head_k == cfg_.dim) {
            draft_V = gl.draft_head_n;
            nc_mxfp4_head_gemv_f32(gl.d_final_h, gl.d_draft_head_packed, gl.d_draft_head_scale,
                                   gl.d_logits, 1, draft_V, cfg_.dim, gl.stream);
        } else {
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);
        }
        if (temp <= 0.0f) {
            nc_argmax_f32(gl.d_logits, draft_V, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            out_draft_ids.push_back(pred);
            cur_tok = pred;
        } else {
            std::vector<NcProbDist> qv;
            if (!impl_->extract_and_build_dists(gl, cfg_, 1, temp, top_p, min_p, top_k, qv, err, draft_V)) return false;
            int pred = nc_sample_from_dist(qv[0], rng);
            double pred_p = 0.0;
            for (size_t i = 0; i < qv[0].ids.size(); ++i) {
                if (qv[0].ids[i] == pred) { pred_p = qv[0].probs[i]; break; }
            }
            out_draft_ids.push_back(pred);
            out_draft_dists.push_back(std::move(qv[0]));
            cur_tok = pred;
            if (d + 1 < depth && pred_p < 0.08) break; // early-stop hopeless low-confidence tail cleanly
        }
    }
    if (!out_draft_ids.empty()) {
        stats_.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
    return true;
}

void NcEngine::set_stop_flag(const std::atomic<bool>* stop_flag) {
    if (impl_) impl_->stop_flag = stop_flag;
}

bool NcEngine::self_test_rollback_mtp_draft(std::string& err) {
    NcEngine eng;
    eng.impl_ = std::make_unique<Impl>();
    eng.impl_->num_slots = 2;
    eng.impl_->slots.resize(2);
    eng.impl_->mtp.loaded = true;
    eng.cur_slot_ = 0;

    // Case 1: Normal rollback after drafting 2 tokens at pos=100 (target=99, drafted to 101).
    eng.impl_->slots[0].pos = 100;
    eng.impl_->slots[0].mtp_pos = 101;
    eng.impl_->mtp.pos = 101;
    eng.rollback_mtp_draft(2);
    if (eng.impl_->slots[0].mtp_pos != 99 || eng.impl_->mtp.pos != 99) {
        err = "rollback_mtp_draft normal case failed: got slot=" + std::to_string(eng.impl_->slots[0].mtp_pos) +
              " mtp=" + std::to_string(eng.impl_->mtp.pos);
        return false;
    }

    // Case 2: Mismatched mtp_pos must NOT rewind (prevents double-rollback or corrupting another slot's state).
    eng.impl_->slots[0].mtp_pos = 99;
    eng.impl_->mtp.pos = 99;
    eng.rollback_mtp_draft(2);
    if (eng.impl_->slots[0].mtp_pos != 99 || eng.impl_->mtp.pos != 99) {
        err = "rollback_mtp_draft double-rollback guard failed";
        return false;
    }

    // Case 3: Slot isolation — rolling back slot 1 must not touch slot 0.
    eng.cur_slot_ = 1;
    eng.impl_->slots[1].pos = 50;
    eng.impl_->slots[1].mtp_pos = 50; // target=49, n=1
    eng.impl_->mtp.pos = 50;
    eng.rollback_mtp_draft(1);
    if (eng.impl_->slots[1].mtp_pos != 49 || eng.impl_->mtp.pos != 49 || eng.impl_->slots[0].mtp_pos != 99) {
        err = "rollback_mtp_draft slot isolation failed";
        return false;
    }

    // Case 4: pos=0 boundary (target=0) and n<=0 no-op.
    eng.impl_->slots[1].pos = 0;
    eng.impl_->slots[1].mtp_pos = 1;
    eng.impl_->mtp.pos = 1;
    eng.rollback_mtp_draft(0);
    if (eng.impl_->slots[1].mtp_pos != 1) {
        err = "rollback_mtp_draft n=0 should be no-op";
        return false;
    }
    eng.rollback_mtp_draft(1);
    if (eng.impl_->slots[1].mtp_pos != 0 || eng.impl_->mtp.pos != 0) {
        err = "rollback_mtp_draft pos=0 boundary failed";
        return false;
    }
    return true;
}

void NcEngine::rollback_mtp_draft(int n) {
    if (!impl_ || !impl_->mtp.loaded || n <= 0) return;
    if (cur_slot_ < 0 || cur_slot_ >= impl_->num_slots) return;
    auto& sl = impl_->slots[(size_t)cur_slot_];
    const int target = (sl.pos > 0) ? (sl.pos - 1) : 0;
    if (sl.mtp_pos == target + n) {
        sl.mtp_pos = target;
        impl_->mtp.pos = target;
    }
}

bool NcEngine::dflash2_ready() const {
    if (!impl_ || !impl_->dflash2.loaded()) return false;
    const int s = cur_slot_;
    if (s < 0 || s >= impl_->num_slots) return false;
    const auto& sl = impl_->slots[(size_t)s];
    return impl_->dflash2.slot_ready(s, sl.pos);
}

bool NcEngine::draft_dflash2(int last_token, int depth, float temp, float top_p, float min_p, int top_k,
                             std::mt19937_64& rng, std::vector<int>& out_draft_ids,
                             std::vector<NcProbDist>& out_draft_dists, std::string& err) {
    out_draft_ids.clear();
    out_draft_dists.clear();
    if (!impl_ || !impl_->dflash2.loaded() || depth <= 0) return true;
    const int s = cur_slot_;
    auto& sl = impl_->slots[(size_t)s];
    if (!sl.resident && !impl_->restore_slot_from_host(s, nullptr, cfg_, err)) return false;
    if (!impl_->dflash2.sync_slot_state(s, sl.pos, err)) return true;

    const int max_room = std::min({spec_verify_max(), impl_->dflash2.max_draft(), std::max(0, opts_.max_ctx - sl.pos - 1)});
    depth = std::min(depth, max_room);
    if (depth <= 0) return true;

    const int H = cfg_.dim;
    const int B = 1 + depth;
    const bool anchor_only = impl_->dflash2.has_mask_embedding();
    if (anchor_only) {
        impl_->df2_block_emb.resize((size_t)H);
        impl_->stage_token_embeddings(&last_token, 1, H, cfg_.vocab_size, impl_->df2_block_emb.data(), nullptr);
    } else {
        std::vector<int> blk_toks((size_t)B, impl_->dflash2.cfg().mask_token_id);
        blk_toks[0] = last_token;
        impl_->df2_block_emb.resize((size_t)B * (size_t)H);
        impl_->stage_token_embeddings(blk_toks.data(), B, H, cfg_.vocab_size, impl_->df2_block_emb.data(), nullptr);
    }

    auto& gl = impl_->gpus.back();
    const size_t deq_avail = gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems;
    const auto td0 = std::chrono::steady_clock::now();
    if (!impl_->dflash2.draft(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail, gl.d_act_q8,
                              gl.output_w, gl.d_draft_head_packed, gl.d_draft_head_scale,
                              gl.draft_head_n, gl.draft_head_k,
                              impl_->df2_block_emb.data(), last_token, depth,
                              temp, top_p, min_p, top_k, rng, out_draft_ids, out_draft_dists, err,
                              -1, anchor_only)) {
        return false;
    }
    if (!out_draft_ids.empty()) {
        stats_.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
    return true;
}

bool NcEngine::verify_drafts(int last_token, const std::vector<int>& draft_ids,
                             const std::vector<NcProbDist>* draft_dists,
                             float temp, float top_p, float min_p, int top_k,
                             std::mt19937_64& rng, int& out_accepted, int& out_bonus_tok, std::string& err,
                             bool from_dflash2) {
    out_accepted = 0;
    const int s = cur_slot_;
    if (!impl_->restore_slot_from_host(s, nullptr, cfg_, err)) return false;
    auto& sl = impl_->slots[(size_t)s];
    const int D = (int)draft_ids.size();
    const int Vlen = 1 + D;
    if (D <= 0 || Vlen > impl_->perm_T || D > impl_->spec_verify_limit || sl.pos + Vlen > opts_.max_ctx) {
        const bool from_mtp_fb = !from_dflash2 && (draft_dists != nullptr && (!draft_dists->empty() || (temp <= 0.0f && impl_->mtp.loaded)));
        if (from_mtp_fb) rollback_mtp_draft(D);
        return step_plain_token(last_token, temp, top_p, min_p, top_k, rng, out_bonus_tok, err);
    }

    const auto tv0 = std::chrono::steady_clock::now();
    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    const int saved_pos = sl.pos;
    const bool from_mtp_draft = !from_dflash2 && (draft_dists != nullptr && (!draft_dists->empty() || (temp <= 0.0f && m.loaded)));
    const bool from_stoch_draft = (from_mtp_draft || from_dflash2) && draft_dists != nullptr && temp > 0.0f;
    const bool mtp_synced = m.loaded && sl.mtp_pos >= 0 && (saved_pos == 0 ||
        sl.mtp_pos == saved_pos - 1 + (from_mtp_draft ? (int)draft_ids.size() : 0));
    int saved_mtp_pos = m.loaded ? sl.mtp_pos : 0;

    if (mtp_synced && !from_mtp_draft) {
        if (!impl_->ensure_slot_pages(s, saved_pos + 1, nullptr, cfg_, err)) return false;
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        saved_mtp_pos = sl.mtp_pos;
        if (sl.mtp_pos < opts_.max_ctx && saved_pos > 0) {
            impl_->run_mtp_step(gl, cfg_, last_token, gl.saved_last_h_slot(s, H), nullptr,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_,
                                nullptr, &sl.mtp_pos, gl.slot_bt(s));
        }
    }

    std::vector<int> verify_in;
    verify_in.reserve((size_t)Vlen);
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);

    // record_gdp_hist=true already suppresses MTP writes inside forward_slot_tokens.
    // Keep mtp.loaded true so borrow workspace keeps its MTP buffers (flipping it to false
    // applies a no-MTP layout with null d_mtp_* pointers before verify catch-up below).
    impl_->record_gdp_hist = true;
    bool ok = forward_slot_tokens(s, verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->record_gdp_hist = false;
    if (!ok) return false;

    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8);

    std::vector<NcProbDist> target_dists;
    if (!impl_->extract_and_build_dists(gl, cfg_, Vlen, temp, top_p, min_p, top_k, target_dists, err)) return false;

    int accepted = 0;
    int bonus_tok = 0;
    for (int d = 0; d < D; ++d) {
        const NcProbDist* qptr = (from_stoch_draft && d < (int)draft_dists->size())
            ? &(*draft_dists)[(size_t)d] : nullptr;
        bool acc = false;
        int tok = nc_verify_dist_step(target_dists[(size_t)d], draft_ids[(size_t)d], qptr, temp, rng, acc);
        if (acc) {
            constexpr int kTekkenEosId = 2; // TekkenTokenizer::ID_EOS
            if (draft_ids[(size_t)d] == kTekkenEosId) {
                // Never commit tokens past EOS into KV cache; return EOS as the un-forwarded bonus token.
                bonus_tok = kTekkenEosId;
                break;
            }
            accepted++;
        } else {
            bonus_tok = tok;
            break;
        }
    }
    if (accepted == D) {
        bonus_tok = (temp <= 0.0f) ? target_dists[(size_t)D].greedy_id
                                   : nc_sample_from_dist(target_dists[(size_t)D], rng);
    }

    out_accepted = accepted;
    out_bonus_tok = bonus_tok;

    stats_.mtp_drafted += (uint64_t)D;
    stats_.mtp_accepted += (uint64_t)accepted;
    stats_.mtp_steps += 1;
    stats_.mtp_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

    // Roll back GDP recurrent/conv state to exact `accepted` index when any draft rejected (1 launch/GPU!)
    if (accepted < D) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3u;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3u;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3u;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_v_head_dim * (size_t)cfg_.gdp_qk_head_dim;
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            if (g.n_gdp_rollback <= 0 || !g.d_gdp_rollback) continue;
            cudaSetDevice(g.dev_id);
            nc_gdp_rollback_layers(g.d_gdp_rollback, g.n_gdp_rollback,
                                   s, accepted, (int)q_sz, (int)k_sz, (int)v_sz, (int)s_sz, g.stream);
        }
        sl.pos = saved_pos + accepted + 1;
        cur_pos_ = sl.pos;
        impl_->shrink_slot_pages(s, sl.pos);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cudaMemcpyAsync(gl.saved_last_h_slot(s, H), gl.d_final_h + (size_t)accepted * H, (size_t)H * 2u, cudaMemcpyDeviceToDevice, gl.stream);
    }

    // Update KV token/hash trackers for committed [last_token, draft_0 .. draft_{accepted-1}]
    const size_t committed_end = (size_t)(saved_pos + accepted + 1);
    sl.kv_toks.resize(committed_end);
    sl.kv_hashes.resize(committed_end);
    sl.dsa_resident_hashes.resize(committed_end);
    for (int i = 0; i <= accepted; ++i) {
        const size_t p = (size_t)(saved_pos + i);
        int tid = verify_in[(size_t)i];
        uint64_t th = (uint64_t)(uint32_t)tid;
        sl.kv_toks[p] = tid;
        sl.kv_hashes[p] = th;
        sl.dsa_resident_hashes[p] = th;
    }

    // Commit only the exact accepted prefix [last_token, draft_0 .. draft_{accepted-1}] into DFlash2 KV rings.
    if (impl_->dflash2.loaded() && impl_->df2_pending_slot == s &&
        impl_->df2_pending_pos == saved_pos && impl_->df2_pending_rows >= accepted + 1) {
        for (int ti = 0; ti < impl_->dflash2.num_taps(); ++ti) {
            if (impl_->dflash2.is_local_tap_used(ti)) continue;
            cudaEvent_t ev_t = impl_->dflash2.tap_done_event(ti, 0);
            if (ev_t) NC_CUDA_CHECK(cudaEventSynchronize(ev_t));
        }
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const size_t deq_avail = gl.ws_on_tail ? gl.prefill_deq_elems : gl.perm_deq_elems;
        if (!impl_->dflash2.commit_taps(gl.cublas, gl.stream, gl.d_fp8_deq, deq_avail,
                                        s, saved_pos, accepted + 1, 0, err)) {
            impl_->df2_pending_rows = 0;
            return false;
        }
        impl_->df2_pending_rows = 0;
    }

    // Keep MTP DSA KV cache 100% contiguous at sl.mtp_pos == sl.pos - 1
    if (mtp_synced) {
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        const int32_t* mbt = gl.slot_bt(s);
        if (from_mtp_draft) {
            if (accepted < D) {
                sl.mtp_pos = saved_mtp_pos - D + accepted + 1;
                m.pos = sl.mtp_pos;
            } else {
                sl.mtp_pos = saved_mtp_pos;
                m.pos = sl.mtp_pos;
                if (sl.mtp_pos < opts_.max_ctx && accepted > 0) {
                    impl_->run_mtp_step(gl, cfg_, draft_ids.back(),
                                        gl.d_final_h + (size_t)(accepted - 1) * H,
                                        gl.d_mtp_x, false, 0, stats_, nullptr, &sl.mtp_pos, mbt);
                }
            }
        } else if (accepted > 0 && sl.mtp_pos < opts_.max_ctx) {
            int mtp_catchup = std::min(accepted, opts_.max_ctx - sl.mtp_pos);
            if (mtp_catchup > 0) {
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, mtp_catchup,
                                     nullptr, false, 0, stats_, nullptr, &sl.mtp_pos, mbt);
            }
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    if (!impl_->mtp.loaded || depth <= 0) {
        int nxt = 0;
        if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) return false;
        out_tokens.push_back(nxt);
        return true;
    }
    std::mt19937_64 dummy_rng(0);
    std::vector<int> draft_ids;
    std::vector<NcProbDist> dummy_dists;
    if (!draft_mtp(last_token, depth, 0.0f, 1.0f, 0.0f, 0, dummy_rng, draft_ids, dummy_dists, err)) return false;
    int accepted = 0, bonus = 0;
    if (!verify_drafts(last_token, draft_ids, &dummy_dists, 0.0f, 1.0f, 0.0f, 0, dummy_rng, accepted, bonus, err)) return false;
    for (int i = 0; i < accepted; ++i) out_tokens.push_back(draft_ids[(size_t)i]);
    out_tokens.push_back(bonus);
    return true;
}

bool compute_block_splits(int n_blocks,
                          const std::vector<size_t>& free_vram,
                          double reserve_bytes,
                          double lm_head_reserve,
                          int split_block,
                          const std::vector<int>& explicit_counts,
                          bool is_gguf,
                          bool mtp_active,
                          std::vector<int>& out_start,
                          std::vector<int>& out_end,
                          std::string& err) {
    const int n_gpus = (int)free_vram.size();
    if (n_gpus <= 0 || n_blocks < n_gpus) {
        err = "Invalid multi-GPU split configuration: n_gpus=" + std::to_string(n_gpus) +
              " n_blocks=" + std::to_string(n_blocks);
        return false;
    }
    out_start.resize((size_t)n_gpus);
    out_end.resize((size_t)n_gpus);

    if (!explicit_counts.empty()) {
        if ((int)explicit_counts.size() != n_gpus) {
            err = "--splits must specify exactly " + std::to_string(n_gpus) + " block counts (got " +
                  std::to_string(explicit_counts.size()) + ")";
            return false;
        }
        int sum = 0;
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            if (explicit_counts[(size_t)i] <= 0) {
                err = "--splits block counts must all be >= 1";
                return false;
            }
            out_start[(size_t)i] = cur;
            cur += explicit_counts[(size_t)i];
            out_end[(size_t)i]   = cur;
            sum += explicit_counts[(size_t)i];
        }
        if (sum != n_blocks) {
            err = "--splits counts sum to " + std::to_string(sum) + ", expected " + std::to_string(n_blocks);
            return false;
        }
        return true;
    }

    if (n_gpus == 1) {
        out_start[0] = 0;
        out_end[0]   = n_blocks;
    } else if (n_gpus == 2 && split_block > 0 && split_block < n_blocks) {
        out_start[0] = 0;
        out_end[0]   = split_block;
        out_start[1] = split_block;
        out_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (is_gguf && !mtp_active) ? 20 : 21;
        out_start[0] = 0;
        out_end[0]   = auto_split;
        out_start[1] = auto_split;
        out_end[1]   = n_blocks;
    } else if (n_gpus == 4 && n_blocks == 40 &&
               free_vram[0] < (10ULL << 30) && free_vram[1] < (10ULL << 30) &&
               free_vram[2] > (10ULL << 30) && free_vram[3] > (10ULL << 30)) {
        const int het4[4] = {10, 9, 10, 11};
        int cur = 0;
        for (int i = 0; i < 4; ++i) {
            out_start[(size_t)i] = cur;
            cur += het4[i];
            out_end[(size_t)i] = cur;
        }
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - reserve_bytes - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(0.5e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            out_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            out_end[(size_t)i] = cur;
        }
    }
    return true;
}

bool compute_block_splits_cost_aware(const NcConfig& cfg,
                                     const std::vector<size_t>& free_vram,
                                     const std::vector<double>& pcie_bw_gbs,
                                     const std::vector<double>& compute_scale,
                                     double reserve_bytes,
                                     double lm_head_reserve,
                                     double scratch_est,
                                     double dsa_kv_bytes,
                                     double gdp_slot_bytes,
                                     double w_bytes,
                                     double exp_bytes,
                                     std::vector<int>& out_start,
                                     std::vector<int>& out_end,
                                     std::vector<int>& out_est_slots,
                                     std::vector<double>& out_stage_s,
                                     std::string& err,
                                     bool mtp_active,
                                     double prefill_ws_est,
                                     double prefill_ws_last_est,
                                     double scratch_last_est) {
    const int n_gpus = (int)free_vram.size();
    const int n_blocks = cfg.num_blocks();
    if (n_gpus <= 0 || n_blocks < n_gpus || (int)cfg.blocks.size() != n_blocks) {
        err = "cost-aware split: invalid gpu/block count";
        return false;
    }

    // Per-layer prefill compute cost proxies (seconds per 4K chunk, anchored to measured 16K profile).
    constexpr double kGdpS   = 0.036;
    constexpr double kDsaS   = 0.055;
    constexpr double kDenseS = 0.006;
    constexpr double kMoeTcS = 0.041;
    // Fraction of cold (E - slots) experts touched in a 4K token chunk (K=8 over E=512).
    constexpr double kColdTouchFrac = 0.85;

    std::vector<double> pf_fix((size_t)n_blocks + 1, 0.0);
    std::vector<double> pf_exp_b((size_t)n_blocks + 1, 0.0);
    std::vector<int> pf_moe((size_t)n_blocks + 1, 0);
    std::vector<int> pf_gdp((size_t)n_blocks + 1, 0);
    std::vector<int> pf_dsa((size_t)n_blocks + 1, 0);
    std::vector<int> pf_den((size_t)n_blocks + 1, 0);
    for (int b = 0; b < n_blocks; ++b) {
        const auto& sp = cfg.blocks[(size_t)b];
        const double mx_elems = (sp.mixer == MixerKind::GDP)
            ? (double)(cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim() + 2 * cfg.gdp_o_dim()
                       + cfg.gdp_n_v_heads + cfg.gdp_n_v_heads * cfg.gdp_num_householder) * cfg.dim
            : (double)(cfg.n_heads * cfg.head_dim * 2 + 2 * cfg.n_kv_heads * cfg.head_dim
                       + cfg.dsa_head_dim * (1 + cfg.dsa_n_heads)) * cfg.dim;
        const double ffn_elems = (sp.ffn == FfnKind::DENSE)
            ? (double)(2 * cfg.hidden_dim) * cfg.dim
            : ((sp.ffn == FfnKind::MOE)
                ? (double)(2 * (cfg.expert_latent_dim + cfg.expert_hidden_dim) + cfg.num_experts) * cfg.dim
                : 0.0);
        const double blk_fix = (mx_elems + ffn_elems) * w_bytes +
            (sp.mixer == MixerKind::DSA_MQA ? dsa_kv_bytes : gdp_slot_bytes);
        const double blk_exp = (sp.ffn == FfnKind::MOE && cfg.expert_hidden_dim > 0)
            ? (exp_bytes * ((double)cfg.block_moe_inter(b) / (double)cfg.expert_hidden_dim))
            : 0.0;
        pf_fix[(size_t)b + 1] = pf_fix[(size_t)b] + blk_fix;
        pf_exp_b[(size_t)b + 1] = pf_exp_b[(size_t)b] + blk_exp;
        pf_moe[(size_t)b + 1] = pf_moe[(size_t)b] + (sp.ffn == FfnKind::MOE ? 1 : 0);
        pf_gdp[(size_t)b + 1] = pf_gdp[(size_t)b] + (sp.mixer == MixerKind::GDP ? 1 : 0);
        pf_dsa[(size_t)b + 1] = pf_dsa[(size_t)b] + (sp.mixer == MixerKind::DSA_MQA ? 1 : 0);
        pf_den[(size_t)b + 1] = pf_den[(size_t)b] + (sp.ffn == FfnKind::DENSE ? 1 : 0);
    }

    auto eval_stage = [&](int gi, int a, int b, int& out_slots, double& out_time) -> bool {
        const bool is_last_gi = (gi == n_gpus - 1);
        // The last GPU also owns final hidden/logit buffers, and (with MTP) MTP scratch.
        // Use its own workspace estimates so a tight 8/12 GB card is not assigned a split
        // that falls back to full prefill workspace and leaves zero expert slots.
        const double stage_scratch = (is_last_gi && scratch_last_est >= 0.0) ? scratch_last_est : scratch_est;
        const double stage_pf_ws = (is_last_gi && prefill_ws_last_est >= 0.0) ? prefill_ws_last_est : prefill_ws_est;
        const double avail = (double)free_vram[(size_t)gi] - reserve_bytes - stage_scratch -
                             (is_last_gi ? lm_head_reserve : 0.0) -
                             (pf_fix[(size_t)b] - pf_fix[(size_t)a]);
        if (avail < 0.0) return false;
        const int nm  = pf_moe[(size_t)b] - pf_moe[(size_t)a];
        const int ng  = pf_gdp[(size_t)b] - pf_gdp[(size_t)a];
        const int nd  = pf_dsa[(size_t)b] - pf_dsa[(size_t)a];
        const int ndn = pf_den[(size_t)b] - pf_den[(size_t)a];
        // Last GPU hosts the extra unpruned MTP DSA+MoE layer when --mtp 1 is active.
        const int extra_mtp = (mtp_active && gi == n_gpus - 1) ? 1 : 0;
        const double stage_slot_bytes = (pf_exp_b[(size_t)b] - pf_exp_b[(size_t)a]) + (double)extra_mtp * exp_bytes;
        if (stage_slot_bytes <= 0.0) {
            out_slots = cfg.num_experts;
        } else {
            out_slots = std::min(cfg.num_experts, (int)std::floor(avail / stage_slot_bytes));
            if (out_slots < 1) return false;
        }
        // When lend/borrow is active (prefill_ws_est > scratch_est), enforce that every MoE stage can actually
        // lend a contiguous tail holding prefill_ws_est (+ alignment/runtime slack) while keeping >= 1 live slot,
        // and price cold PCIe streaming using the reduced active slot count during prefill.
        int eff_prefill_slots = out_slots;
        if (stage_pf_ws > stage_scratch && stage_slot_bytes > 0.0) {
            const double pf_need = stage_pf_ws + 256.0;
            constexpr double kMargin = 64.0 * 1024.0 * 1024.0;
            const bool need_borrow = (avail < (double)cfg.num_experts * stage_slot_bytes + pf_need);
            if (need_borrow) {
                if (avail < pf_need + stage_slot_bytes + kMargin) return false;
                const int tail_k = (int)std::ceil(pf_need / stage_slot_bytes);
                if (tail_k >= out_slots) return false;
                eff_prefill_slots = std::max(0, out_slots - tail_k);
            }
        }
        const double csc = (gi < (int)compute_scale.size() && compute_scale[(size_t)gi] > 0.1)
                               ? compute_scale[(size_t)gi] : 1.0;
        const double bw_gbs = (gi < (int)pcie_bw_gbs.size() && pcie_bw_gbs[(size_t)gi] > 0.5)
                                  ? pcie_bw_gbs[(size_t)gi] : 12.0;
        const double comp_non_moe = (ng * kGdpS + (nd + extra_mtp) * kDsaS + ndn * kDenseS) / csc;
        const double moe_scale = (exp_bytes > 0.0) ? (stage_slot_bytes / exp_bytes) : (double)(nm + extra_mtp);
        const double moe_tc = (moe_scale * kMoeTcS) / csc;
        const double cold_bytes = stage_slot_bytes * (double)std::max(0, cfg.num_experts - eff_prefill_slots) *
                                  kColdTouchFrac;
        const double stream_s = cold_bytes / (bw_gbs * 1e9);
        // Overlap model: hot TC compute runs concurrently with H2D streaming of cold batches.
        const double moe_s = std::max(moe_tc, stream_s) + 0.35 * std::min(moe_tc, stream_s);
        out_time = comp_non_moe + moe_s;
        return true;
    };

    constexpr double kInf = 1e18;
    std::vector<std::vector<double>> dp_max((size_t)n_gpus + 1, std::vector<double>((size_t)n_blocks + 1, kInf));
    std::vector<std::vector<double>> dp_sum((size_t)n_gpus + 1, std::vector<double>((size_t)n_blocks + 1, kInf));
    std::vector<std::vector<int>> dp_exp((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, -1));
    std::vector<std::vector<int>> dp_prv((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, -1));
    std::vector<std::vector<int>> dp_sl((size_t)n_gpus + 1, std::vector<int>((size_t)n_blocks + 1, 0));
    std::vector<std::vector<double>> dp_st((size_t)n_gpus + 1, std::vector<double>((size_t)n_blocks + 1, 0.0));
    dp_max[0][0] = 0.0;
    dp_sum[0][0] = 0.0;
    dp_exp[0][0] = 0;

    for (int gi = 0; gi < n_gpus; ++gi) {
        for (int b1 = gi + 1; b1 <= n_blocks - (n_gpus - 1 - gi); ++b1) {
            if (gi == n_gpus - 1 && b1 != n_blocks) continue;
            for (int b0 = gi; b0 < b1; ++b0) {
                if (dp_prv[gi][b0] < 0 && !(gi == 0 && b0 == 0)) continue;
                int sl = 0;
                double st_s = 0.0;
                if (!eval_stage(gi, b0, b1, sl, st_s)) continue;
                const int nm = pf_moe[(size_t)b1] - pf_moe[(size_t)b0];
                const double cand_max = std::max(dp_max[gi][b0], st_s);
                const double cand_sum = dp_sum[gi][b0] + st_s;
                const int cand_exp = dp_exp[gi][b0] + (nm > 0 ? nm * sl : 0);
                // Lexicographic: minimize bottleneck stage time, then total stage time, then maximize resident experts.
                const double eps = 1e-4;
                bool better = false;
                if (cand_max + eps < dp_max[gi + 1][b1]) better = true;
                else if (std::abs(cand_max - dp_max[gi + 1][b1]) <= eps) {
                    if (cand_sum + eps < dp_sum[gi + 1][b1]) better = true;
                    else if (std::abs(cand_sum - dp_sum[gi + 1][b1]) <= eps && cand_exp > dp_exp[gi + 1][b1]) better = true;
                }
                if (better) {
                    dp_max[gi + 1][b1] = cand_max;
                    dp_sum[gi + 1][b1] = cand_sum;
                    dp_exp[gi + 1][b1] = cand_exp;
                    dp_prv[gi + 1][b1] = b0;
                    dp_sl[gi + 1][b1]  = sl;
                    dp_st[gi + 1][b1]  = st_s;
                }
            }
        }
    }
    if (dp_prv[n_gpus][n_blocks] < 0) {
        err = "cost-aware split: no feasible assignment fits VRAM";
        return false;
    }
    out_start.assign((size_t)n_gpus, 0);
    out_end.assign((size_t)n_gpus, 0);
    out_est_slots.assign((size_t)n_gpus, 0);
    out_stage_s.assign((size_t)n_gpus, 0.0);
    int cur = n_blocks;
    for (int gi = n_gpus - 1; gi >= 0; --gi) {
        int prv = dp_prv[gi + 1][cur];
        out_start[(size_t)gi] = prv;
        out_end[(size_t)gi] = cur;
        out_est_slots[(size_t)gi] = dp_sl[gi + 1][cur];
        out_stage_s[(size_t)gi] = dp_st[gi + 1][cur];
        cur = prv;
    }
    return true;
}

bool NcEngine::set_ablate(const std::string& file, int layer, double scale, bool default_on, std::string& err) {
    const NcConfig& cfg = cfg_;
    const int nL = (int)impl_->blocks.size();
    const int H = cfg.dim;
    if (nL <= 0 || H <= 0) { err = "the model has no layers to project"; return false; }

    NcGgufDir f;
    if (!f.open(file, err)) return false;
    const GgufMetaVal* arch = f.get_meta("general.architecture");
    if (!arch || arch->str != "controlvector") {
        err = file + ": not a control vector GGUF (general.architecture is '" + (arch ? arch->str : "") +
              "', expected 'controlvector')";
        return false;
    }
    const GgufMetaVal* hint = f.get_meta("controlvector.model_hint");
    if (hint && !hint->str.empty() && hint->str != "nemochonk") {
        std::fprintf(stderr, "[nc] WARNING - %s was made for '%s', not nemochonk\n", file.c_str(), hint->str.c_str());
    }

    // Collect 1-based direction.<l> tensors for l in 1..nL.
    std::vector<const GgufTensorInfo*> by_layer((size_t)(nL + 1), nullptr);
    int found = 0;
    for (const auto& kv : f.tensors()) {
        const std::string& nm = kv.first;
        if (nm.size() <= 10 || nm.compare(0, 10, "direction.") != 0) continue;
        int64_t l = 0;
        bool ok = true;
        for (size_t i = 10; i < nm.size(); ++i) {
            const char c = nm[i];
            if (c < '0' || c > '9') { ok = false; break; }
            l = l * 10 + (c - '0');
            if (l > 1000000) { ok = false; break; }
        }
        if (!ok || l < 1 || l > nL) continue;
        const GgufTensorInfo& ti = kv.second;
        if (ti.qtype != NcQuantType::F32) {
            err = file + ": " + nm + " must hold f32 values";
            return false;
        }
        int64_t ne = 1;
        for (int64_t d : ti.dims) ne *= d;
        if (ne != H) {
            err = file + ": " + nm + " must hold " + std::to_string((long long)H) +
                  " f32 values (it holds " + std::to_string((long long)ne) + ")";
            return false;
        }
        if (by_layer[(size_t)l] == nullptr) ++found;
        by_layer[(size_t)l] = &ti;
    }
    if (found == 0) {
        err = file + ": no direction.<layer> tensors in 1.." + std::to_string(nL);
        return false;
    }

    int want = -1;
    if (layer >= 0) {
        want = layer;
        if (want < 1 || want > nL) { err = "--ablate-layer: expected 1.." + std::to_string(nL); return false; }
        if (by_layer[(size_t)want] == nullptr) {
            err = file + ": the control vector has no direction." + std::to_string(want);
            return false;
        }
    } else if (found == 1) {
        for (int l2 = 1; l2 <= nL; ++l2) {
            if (by_layer[(size_t)l2] != nullptr) { want = l2; break; }
        }
    } else {
        err = file + ": the control vector holds " + std::to_string(found) +
              " directions: --ablate-layer picks one";
        return false;
    }

    double sc = scale;
    if (!(sc > 0.0)) {
        sc = 1.0;
        const GgufMetaVal* sm = f.get_meta("maya.ablate.scale");
        if (sm) sc = sm->as_f64(1.0);
    }
    if (!std::isfinite(sc) || sc < 1e-6 || sc > 1e6) {
        err = "--ablate-scale: a number from 1e-6 to 1e6 is needed (1 removes the component)";
        return false;
    }

    // direction.<want> tensor name: direction.<want>
    std::string tname = "direction." + std::to_string(want);
    std::vector<float> raw;
    if (!f.read_tensor_f32(tname, raw, err)) return false;
    if ((int64_t)raw.size() != H) { err = file + ": " + tname + " size mismatch"; return false; }

    double ss = 0.0;
    for (int j = 0; j < H; ++j) {
        const double v = (double)raw[(size_t)j];
        if (!std::isfinite(v)) { err = file + ": " + tname + " contains non-finite values"; return false; }
        ss += v * v;
    }
    if (!(ss > 0.0) || !std::isfinite(ss)) { err = file + ": " + tname + " is zero or not finite"; return false; }
    const double inv = 1.0 / std::sqrt(ss);

    impl_->ablate_dir.assign((size_t)nL * (size_t)H, 0.0f);
    impl_->ablate_scale.assign((size_t)nL, (float)sc);
    for (int l2 = 0; l2 < nL; ++l2) {
        float* dst = impl_->ablate_dir.data() + (size_t)l2 * (size_t)H;
        for (int j = 0; j < H; ++j) dst[j] = (float)((double)raw[(size_t)j] * inv);
    }
    impl_->ablate_loaded = true;
    impl_->ablate_default_on = default_on;
    impl_->slot_ablate.assign((size_t)impl_->num_slots, default_on ? 1 : 0);

    const int cap = std::max(1, opts_.max_chunk);
    if (!impl_->h_ablate_flags) {
        if (cudaMallocHost(&impl_->h_ablate_flags, (size_t)cap) != cudaSuccess) {
            err = "cudaMallocHost ablate flags failed";
            return false;
        }
    }
    impl_->ablate_flags_cap = cap;
    for (int i = 0; i < cap; ++i) impl_->h_ablate_flags[i] = 0;

    for (size_t gi = 0; gi < impl_->gpus.size(); ++gi) {
        auto& g = impl_->gpus[gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        std::string e2;
        g.d_ablate_dir = g.dev_alloc<float>((size_t)nL * (size_t)H, e2);
        g.d_ablate_flags = g.dev_alloc<uint8_t>((size_t)cap, e2);
        if (!g.d_ablate_dir || !g.d_ablate_flags) { err = e2; return false; }
        NC_CUDA_CHECK(cudaMemcpy(g.d_ablate_dir, impl_->ablate_dir.data(),
                                (size_t)nL * (size_t)H * sizeof(float), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(g.d_ablate_flags, 0, (size_t)cap));
    }
    for (auto& bw : impl_->blocks) {
        auto destroy_ge = [&](cudaGraphExec_t& ge) {
            if (ge) {
                cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
                cudaGraphExecDestroy(ge);
                ge = nullptr;
            }
        };
        destroy_ge(bw.graph_router_t1);
        for (auto& ge : bw.graph_gdp_shared_t1) destroy_ge(ge);
        bw.graph_gdp_shared_t1.clear();
        for (auto& ge : bw.graph_dense_t1) destroy_ge(ge);
        bw.graph_dense_t1.clear();
        for (auto& ge : bw.graph_gdp_none_t1) destroy_ge(ge);
        bw.graph_gdp_none_t1.clear();
        destroy_ge(bw.graph_dsa_shared_t1);
        destroy_ge(bw.graph_moe_up_t1);
        for (int vi = 0; vi < BlockWeights::VERIFY_GRAPH_N; ++vi) {
            destroy_ge(bw.graph_router_tv[vi]);
            for (auto& ge : bw.graph_gdp_shared_tv[vi]) destroy_ge(ge);
            bw.graph_gdp_shared_tv[vi].clear();
            for (auto& ge : bw.graph_dense_tv[vi]) destroy_ge(ge);
            bw.graph_dense_tv[vi].clear();
            for (auto& ge : bw.graph_gdp_none_tv[vi]) destroy_ge(ge);
            bw.graph_gdp_none_tv[vi].clear();
            destroy_ge(bw.graph_dsa_shared_tv[vi]);
            destroy_ge(bw.graph_moe_up_tv[vi]);
        }
    }
    std::fprintf(stderr, "[nc] refusal direction ablate:0-%d scale %g from %s; default %s\n", nL - 1, sc,
                 file.c_str(), default_on ? "on" : "off");
    return true;
}

void NcEngine::flush_expert_profile(bool force) {
    if (!impl_) return;
    impl_->save_expert_profile_if_ready(opts_, cfg_.num_blocks(), cfg_.num_experts, false, force);
}

bool NcEngine::ablate_active() const { return impl_ && impl_->ablate_loaded; }

bool NcEngine::engram_active() const { return impl_ && impl_->engram && impl_->engram->active(); }
NcEngramStats NcEngine::engram_stats() const {
    return (impl_ && impl_->engram) ? impl_->engram->stats() : NcEngramStats{};
}
void NcEngine::engram_set_alpha(float alpha0, float alpha1) {
    if (impl_ && impl_->engram) impl_->engram->set_alpha(alpha0, alpha1);
}
void NcEngine::engram_set_tau(float tau0, float tau1) {
    if (impl_ && impl_->engram) impl_->engram->set_tau(tau0, tau1);
}
void NcEngine::engram_set_mode(bool shuffled, uint64_t shuffle_seed) {
    if (impl_ && impl_->engram) impl_->engram->set_mode(shuffled, shuffle_seed);
}

void NcEngine::set_slot_ablate(int slot_id, bool on) {
    if (!impl_ || !impl_->ablate_loaded) return;
    if (slot_id < 0 || slot_id >= (int)impl_->slot_ablate.size()) return;
    impl_->slot_ablate[(size_t)slot_id] = on ? 1 : 0;
}

}  // namespace strata::nemochonk
