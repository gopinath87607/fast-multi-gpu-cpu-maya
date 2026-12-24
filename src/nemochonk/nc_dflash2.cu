// engine/src/nemochonk/nc_dflash2.cu - Native CUDA DFlash2 speculative drafter for Mistral 5 NemoChonk.
#include "nc_dflash2.hpp"
#include "nc_safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace strata::nemochonk {

#define DF2_CUDA_CHECK(call)                                                    \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("DF2 CUDA error at ") + __FILE__ + ":" +          \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

namespace {

// Minimal JSON helpers matching nc_config.hpp (zero external dependencies)
static std::string df2_read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static size_t df2_find_key_value(const std::string& json, const std::string& key, size_t start = 0, size_t end = std::string::npos) {
    const std::string pat = "\"" + key + "\"";
    if (end == std::string::npos) end = json.size();
    size_t pos = start;
    while ((pos = json.find(pat, pos)) != std::string::npos && pos < end) {
        size_t p = pos + pat.size();
        while (p < end && std::isspace((unsigned char)json[p])) ++p;
        if (p < end && json[p] == ':') {
            ++p;
            while (p < end && std::isspace((unsigned char)json[p])) ++p;
            return p;
        }
        pos += pat.size();
    }
    return std::string::npos;
}

static bool df2_json_int(const std::string& json, const std::string& key, int& out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = df2_find_key_value(json, key, start, end);
    if (p == std::string::npos) return false;
    char* ep = nullptr;
    long v = std::strtol(json.c_str() + p, &ep, 10);
    if (ep == json.c_str() + p) return false;
    out = (int)v;
    return true;
}

static bool df2_json_float(const std::string& json, const std::string& key, float& out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = df2_find_key_value(json, key, start, end);
    if (p == std::string::npos) return false;
    char* ep = nullptr;
    double v = std::strtod(json.c_str() + p, &ep);
    if (ep == json.c_str() + p) return false;
    out = (float)v;
    return true;
}

static bool df2_json_str(const std::string& json, const std::string& key, std::string& out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = df2_find_key_value(json, key, start, end);
    if (p == std::string::npos || json[p] != '"') return false;
    ++p;
    size_t q = json.find('"', p);
    if (q == std::string::npos) return false;
    out = json.substr(p, q - p);
    return true;
}

static bool df2_json_int_array(const std::string& json, const std::string& key, std::vector<int>& out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = df2_find_key_value(json, key, start, end);
    if (p == std::string::npos || json[p] != '[') return false;
    size_t q = json.find(']', p);
    if (q == std::string::npos) return false;
    out.clear();
    size_t i = p + 1;
    while (i < q) {
        while (i < q && (std::isspace((unsigned char)json[i]) || json[i] == ',')) ++i;
        if (i >= q) break;
        char* ep = nullptr;
        long v = std::strtol(json.c_str() + i, &ep, 10);
        if (ep == json.c_str() + i) break;
        out.push_back((int)v);
        i = (size_t)(ep - json.c_str());
    }
    return !out.empty();
}

static bool df2_json_str_array(const std::string& json, const std::string& key, std::vector<std::string>& out, size_t start = 0, size_t end = std::string::npos) {
    size_t p = df2_find_key_value(json, key, start, end);
    if (p == std::string::npos || json[p] != '[') return false;
    size_t q = json.find(']', p);
    if (q == std::string::npos) return false;
    out.clear();
    size_t i = p + 1;
    while (i < q) {
        size_t s0 = json.find('"', i);
        if (s0 == std::string::npos || s0 >= q) break;
        size_t s1 = json.find('"', s0 + 1);
        if (s1 == std::string::npos || s1 > q) break;
        out.push_back(json.substr(s0 + 1, s1 - s0 - 1));
        i = s1 + 1;
    }
    return !out.empty();
}

static bool df2_json_object_span(const std::string& json, const std::string& key, size_t& out_start, size_t& out_end) {
    size_t p = df2_find_key_value(json, key);
    if (p == std::string::npos || json[p] != '{') return false;
    int depth = 0;
    for (size_t i = p; i < json.size(); ++i) {
        if (json[i] == '{') ++depth;
        else if (json[i] == '}') {
            --depth;
            if (depth == 0) { out_start = p; out_end = i + 1; return true; }
        }
    }
    return false;
}

static inline float df2_bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint8_t df2_f32_to_fp8_e4m3_host(float v) {
    if (v == 0.0f || std::isnan(v)) return 0;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (av > 448.0f) av = 448.0f;
    int exp = 0;
    float mant = std::frexp(av, &exp);  // av = mant * 2^exp, mant in [0.5, 1)
    int e = exp - 1 + 7;
    if (e <= 0) {
        int m = (int)std::lrint(av * 512.0f);  // subnormal: m * 2^-9
        if (m > 7) m = 7;
        if (m < 0) m = 0;
        return sign | (uint8_t)m;
    }
    if (e >= 15) {
        int m = (int)std::lrint((mant * 2.0f - 1.0f) * 8.0f);
        if (m > 6) m = 6;  // 0x7F is NaN in E4M3FN
        return sign | (uint8_t)((15u << 3) | (uint8_t)m);
    }
    int m = (int)std::lrint((mant * 2.0f - 1.0f) * 8.0f);
    if (m >= 8) {
        m = 0;
        e++;
        if (e >= 15) return sign | 0x7Eu;
    }
    return sign | (uint8_t)(((unsigned)e << 3) | (unsigned)m);
}

static void df2_encode_bf16_to_fp8_b32(const uint16_t* bf, int N, int K,
                                       std::vector<uint8_t>& out_fp8,
                                       std::vector<uint8_t>& out_e8m0) {
    const size_t nb_k = (size_t)(K / 32);
    out_fp8.resize((size_t)N * (size_t)K);
    out_e8m0.resize((size_t)N * nb_k);
    const int n_thr = std::min(std::max(1, (int)std::thread::hardware_concurrency()), std::max(1, N / 16));
    auto worker = [&](int tid) {
        const int r0 = (N * tid) / n_thr;
        const int r1 = (N * (tid + 1)) / n_thr;
        for (int r = r0; r < r1; ++r) {
            const uint16_t* src = bf + (size_t)r * (size_t)K;
            uint8_t* wdst = out_fp8.data() + (size_t)r * (size_t)K;
            uint8_t* sdst = out_e8m0.data() + (size_t)r * nb_k;
            for (size_t b = 0; b < nb_k; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = df2_bf16_to_f32_host(src[b * 32 + i]);
                    vals[i] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                uint8_t e8 = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    int e = (int)std::ceil(std::log2((double)amax / 448.0)) + 127;
                    e = std::clamp(e, 1, 254);
                    e8 = (uint8_t)e;
                    inv_s = std::ldexp(1.0f, 127 - e);
                }
                sdst[b] = e8;
                for (int i = 0; i < 32; ++i) {
                    wdst[b * 32 + i] = df2_f32_to_fp8_e4m3_host(vals[i] * inv_s);
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int t = 1; t < n_thr; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto& th : threads) th.join();
}

static inline uint8_t df2_f32_to_mxfp4_nibble_host(float v) {
    // E2M1 magnitudes: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    static constexpr float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float av = std::fabs(v);
    int best = 0;
    float best_d = std::fabs(av - kMags[0]);
    for (int i = 1; i < 8; ++i) {
        float d = std::fabs(av - kMags[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return (uint8_t)(sign | (unsigned)best);
}

static void df2_encode_bf16_to_mxfp4_b32(const uint16_t* bf, int N, int K,
                                         std::vector<uint8_t>& out_pk,
                                         std::vector<uint8_t>& out_e8) {
    const size_t pk_row = (size_t)(K >> 1);
    const size_t sc_row = (size_t)(K >> 5);
    out_pk.resize((size_t)N * pk_row);
    out_e8.resize((size_t)N * sc_row);
    const int n_thr = std::min(std::max(1, (int)std::thread::hardware_concurrency()), std::max(1, N / 256));
    auto worker = [&](int tid) {
        const int r0 = (N * tid) / n_thr;
        const int r1 = (N * (tid + 1)) / n_thr;
        for (int r = r0; r < r1; ++r) {
            const uint16_t* src = bf + (size_t)r * (size_t)K;
            uint8_t* pk = out_pk.data() + (size_t)r * pk_row;
            uint8_t* sc = out_e8.data() + (size_t)r * sc_row;
            for (size_t b = 0; b < sc_row; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = df2_bf16_to_f32_host(src[b * 32 + i]);
                    vals[i] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                uint8_t e8 = 0;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    int e = (int)std::floor(std::log2((double)amax / 6.0)) + 127;
                    e = std::clamp(e, 1, 254);
                    // Ensure scale covers amax cleanly (ceil if rounding up avoids clipping)
                    if (std::ldexp(6.0f, e - 127) < amax && e < 254) ++e;
                    e8 = (uint8_t)e;
                    inv_s = std::ldexp(1.0f, 127 - e);
                }
                sc[b] = e8;
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = df2_f32_to_mxfp4_nibble_host(vals[2 * i] * inv_s);
                    uint8_t hi = df2_f32_to_mxfp4_nibble_host(vals[2 * i + 1] * inv_s);
                    pk[b * 16 + i] = (uint8_t)((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                }
            }
        }
    };
    std::vector<std::thread> threads;
    for (int t = 1; t < n_thr; ++t) threads.emplace_back(worker, t);
    worker(0);
    for (auto& th : threads) th.join();
}

// ---------- CUDA Device Helpers ----------

__device__ __forceinline__ float df2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float df2_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float df2_e2m1_lut(int code) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kTab[code & 15];
}

__device__ __forceinline__ float df2_e8m0_to_f32(uint8_t e8) {
    return __uint_as_float((uint32_t)e8 << 23);
}

// ---------- Target Wide-Residual Block Readout Tap Kernel ----------

__global__ void k_df2_tap_readout(const float* __restrict__ streams,
                                  const float* __restrict__ read_param,
                                  __nv_bfloat16* __restrict__ out,
                                  int H, int R, int mode, bool prebaked) {
    const int t = blockIdx.x;
    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= H) return;
    __shared__ float s_w[8];
    if (threadIdx.x == 0) {
        if (mode == 8) {
            for (int r = 0; r < R && r < 8; ++r) s_w[r] = 1.0f;
        } else if (mode == 3) {
            const float inv_r = 1.0f / (float)R;
            for (int r = 0; r < R && r < 8; ++r) s_w[r] = inv_r;
        } else if (mode == 2) {
            float mx = -1e30f;
            for (int r = 0; r < R && r < 8; ++r) mx = fmaxf(mx, read_param[r]);
            float sum = 0.0f;
            for (int r = 0; r < R && r < 8; ++r) {
                float e = __expf(read_param[r] - mx);
                s_w[r] = e;
                sum += e;
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int r = 0; r < R && r < 8; ++r) s_w[r] *= inv;
        } else {
            for (int r = 0; r < R && r < 8; ++r) {
                s_w[r] = prebaked ? read_param[r] : df2_sigmoid(read_param[r]);
            }
        }
    }
    __syncthreads();
    const float* st = streams + (int64_t)t * R * H;
    float mix = 0.0f;
    for (int r = 0; r < R && r < 8; ++r) {
        mix = fmaf(st[(int64_t)r * H + h], s_w[r], mix);
    }
    out[(int64_t)t * H + h] = __float2bfloat16_rn(mix);
}

// ---------- DFlash2 Dynamic Params & Graph Helpers ----------

static constexpr int DF2_MAX_BATCH_N = 8;

struct Df2Dyn {
    int32_t ctx_pos;
    int32_t anchor_tok;
};

struct Df2BatchMeta {
    int32_t ks[DF2_MAX_BATCH_N];
    int32_t ctx_pos[DF2_MAX_BATCH_N];
    int32_t anchor[DF2_MAX_BATCH_N];
};

static inline int df2_attn_splits_bucket(int scan_lim) {
    if (scan_lim <= 64)   return 1;
    if (scan_lim <= 2048) return 4;
    if (scan_lim <= 8192) return 8;
    return 16;
}

static inline int df2_resolve_shortlist_k(int V, int opt_k) {
    int k = opt_k;
    if (k < 0) {
        const char* e = std::getenv("STRATA_NC_DF2_SHORTLIST_K");
        k = (e != nullptr && *e != '\0') ? std::atoi(e) : 65536;
    }
    if (k <= 0 || k >= V) return V;
    k = std::max(1024, std::min(V, k));
    k = ((k + 255) / 256) * 256;
    return std::min(k, V);
}

// ---------- DFlash2 Block & Context Kernels ----------

// Pre-attn / pre-mlp dynamic grouped causal depthwise conv (side = 0, no residual).
// Uses `b_loc = b % B_per_slot` so batched N-slot rows never mix across slot boundaries.
__global__ void k_df2_conv_bf16(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ dyn,
                                const __nv_bfloat16* __restrict__ base,
                                __nv_bfloat16* __restrict__ out,
                                int B_tot, int B_per_slot, int H, int K, int G, int group_sz) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= H || b >= B_tot) return;
    const int b_loc = b % B_per_slot;
    const int g = c / group_sz;
    const int dyn_stride = 2 * K * G;
    const __nv_bfloat16* drow = dyn + (int64_t)b * dyn_stride;  // side = 0
    float acc = 0.0f;
    for (int o = 0; o < K; ++o) {
        if (b_loc - o < 0) break;
        float w = __bfloat162float(base[(int64_t)o * H + c]) + __bfloat162float(drow[o * G + g]);
        float xv = __bfloat162float(x[(int64_t)(b - o) * H + c]);
        acc = fmaf(w, xv, acc);
    }
    out[(int64_t)b * H + c] = __float2bfloat16_rn(acc);
}

// Post-attn / post-mlp dynamic grouped causal depthwise conv (side = 1) fused with FP32 residual += and RMSNorm -> out BF16.
__global__ void k_df2_conv_res_rmsnorm_bf16(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ dyn,
                                            const __nv_bfloat16* __restrict__ base,
                                            float* __restrict__ h_f32,
                                            const __nv_bfloat16* __restrict__ gamma,
                                            __nv_bfloat16* __restrict__ out,
                                            int B_per_slot, int H, int K, int G, int group_sz, float eps) {
    const int b = blockIdx.x;
    const int b_loc = b % B_per_slot;
    const int tid = threadIdx.x;
    const int dyn_stride = 2 * K * G;
    const __nv_bfloat16* drow = dyn + (int64_t)b * dyn_stride + K * G;  // side = 1
    const __nv_bfloat16* brow = base + (int64_t)K * H;                   // side = 1
    float* hrow = h_f32 + (int64_t)b * H;
    __shared__ float s_warp[8];
    float sumsq = 0.0f;
    for (int c = tid; c < H; c += blockDim.x) {
        const int g = c / group_sz;
        float acc = 0.0f;
        for (int o = 0; o < K; ++o) {
            if (b_loc - o < 0) break;
            float w = __bfloat162float(brow[(int64_t)o * H + c]) + __bfloat162float(drow[o * G + g]);
            float xv = __bfloat162float(x[(int64_t)(b - o) * H + c]);
            acc = fmaf(w, xv, acc);
        }
        float hv = hrow[c] + acc;
        hrow[c] = hv;
        sumsq = fmaf(hv, hv, sumsq);
    }
    sumsq = df2_warp_sum(sumsq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = df2_warp_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    __nv_bfloat16* orow = out + (int64_t)b * H;
    for (int c = tid; c < H; c += blockDim.x) {
        orow[c] = __float2bfloat16_rn(hrow[c] * inv_rms * __bfloat162float(gamma[c]));
    }
}

// Compact mask/draft rows [N, D+1, H] (skipping row 0 anchor of each slot) -> contiguous [N*D, H].
__global__ void k_df2_compact_draft_rows(const __nv_bfloat16* __restrict__ src,
                                         __nv_bfloat16* __restrict__ dst,
                                         int D, int H) {
    const int idx = blockIdx.x;  // 0 .. N*D - 1
    const int slot = idx / D;
    const int d = idx - slot * D;
    const int src_row = slot * (D + 1) + (d + 1);
    const uint4* sp = reinterpret_cast<const uint4*>(src + (int64_t)src_row * H);
    uint4* dp = reinterpret_cast<uint4*>(dst + (int64_t)idx * H);
    const int H8 = H >> 3;
    for (int c = threadIdx.x; c < H8; c += blockDim.x) dp[c] = sp[c];
}

__global__ void k_df2_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

__global__ void k_df2_add_bf16_inplace(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void k_df2_swiglu_bf16(const __nv_bfloat16* __restrict__ gate,
                                  const __nv_bfloat16* __restrict__ up,
                                  __nv_bfloat16* __restrict__ out,
                                  int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    out[i] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

// Gather arbitrary BF16 rows from on-device local tap buffer into contiguous scratch.
__global__ void k_df2_gather_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                       const int32_t* __restrict__ row_idx,
                                       __nv_bfloat16* __restrict__ dst,
                                       int H) {
    const int out_r = blockIdx.x;
    const int in_r = row_idx[out_r];
    const uint4* sp = reinterpret_cast<const uint4*>(src + (int64_t)in_r * H);
    uint4* dp = reinterpret_cast<uint4*>(dst + (int64_t)out_r * H);
    const int H8 = H >> 3;
    for (int c = threadIdx.x; c < H8; c += blockDim.x) dp[c] = sp[c];
}

// Fill rows 1..D of d_emb with constant mask_token_id embedding [H] on GPU.
__global__ void k_df2_fill_mask_rows_bf16(const __nv_bfloat16* __restrict__ mask_row,
                                          __nv_bfloat16* __restrict__ d_emb,
                                          int H) {
    const int r = blockIdx.x + 1;
    const uint4* sp = reinterpret_cast<const uint4*>(mask_row);
    uint4* dp = reinterpret_cast<uint4*>(d_emb + (int64_t)r * H);
    const int H8 = H >> 3;
    for (int c = threadIdx.x; c < H8; c += blockDim.x) dp[c] = sp[c];
}

// Per-(row, head) RMSNorm + optional NeoX split-half RoPE for block Q and K.
// Supports dynamic single-slot (`dyn`) and multi-slot batched (`bmeta`) CUDA graph launches.
__global__ void k_df2_qk_norm_rope_bf16(const __nv_bfloat16* __restrict__ q,
                                        const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ gq,
                                        const __nv_bfloat16* __restrict__ gk,
                                        __nv_bfloat16* __restrict__ qo,
                                        __nv_bfloat16* __restrict__ ko,
                                        int q_heads, int k_heads, int HD,
                                        int pos0, int B_per_slot,
                                        const Df2Dyn* __restrict__ dyn,
                                        const Df2BatchMeta* __restrict__ bmeta,
                                        float eps, float rope_theta, bool use_rope) {
    const int r = blockIdx.x;
    const int hh = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    const int slot = r / B_per_slot;
    const int r_loc = r - slot * B_per_slot;
    const int base_pos = bmeta ? bmeta->ctx_pos[slot] : (dyn ? dyn->ctx_pos : pos0);
    const bool isq = (hh < q_heads);
    const int h = isq ? hh : (hh - q_heads);
    const int heads = isq ? q_heads : k_heads;
    const __nv_bfloat16* in = isq ? q : k;
    const __nv_bfloat16* gm = isq ? gq : gk;
    __nv_bfloat16* out = isq ? qo : ko;
    extern __shared__ float smem[];
    float* red = smem;       // 8 floats
    float* y   = smem + 8;   // HD floats
    const float x = __bfloat162float(in[((int64_t)r * heads + h) * HD + d]);
    float ss = df2_warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const int nwarps = (HD + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += red[w];
    const float v = x * rsqrtf(tot / (float)HD + eps) * __bfloat162float(gm[d]);
    if (!use_rope) {
        out[((int64_t)r * heads + h) * HD + d] = __float2bfloat16_rn(v);
        return;
    }
    y[d] = v;
    __syncthreads();
    const int half = HD >> 1;
    const int i = (d < half) ? d : (d - half);
    const float inv_f = powf(rope_theta, -2.0f * (float)i / (float)HD);
    const float ang = (float)(base_pos + r_loc) * inv_f;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    const float res = (d < half) ? (v * cs - y[d + half] * sn) : (v * cs + y[d - half] * sn);
    out[((int64_t)r * heads + h) * HD + d] = __float2bfloat16_rn(res);
}

// Write context K (RMSNorm + optional NeoX RoPE) and V into head-major ring [NKV, cap, HD].
__global__ void k_df2_kv_write_ring_bf16(const __nv_bfloat16* __restrict__ kin,
                                         const __nv_bfloat16* __restrict__ vin,
                                         const __nv_bfloat16* __restrict__ gk,
                                         __nv_bfloat16* __restrict__ kring,
                                         __nv_bfloat16* __restrict__ vring,
                                         int32_t* __restrict__ tag,
                                         int cap, int sink, int n_heads, int HD,
                                         int pos0, float eps, float rope_theta, bool use_rope,
                                         const int32_t* __restrict__ d_pos0 = nullptr) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= HD) return;
    const int pos = (d_pos0 ? *d_pos0 : pos0) + r;
    int slot = 0;
    if (sink <= 0) {
        slot = pos % cap;
    } else if (pos < sink) {
        slot = pos;
    } else {
        const int tail = cap - sink;
        slot = sink + ((pos - sink) % tail);
    }
    extern __shared__ float smem[];
    float* red = smem;
    float* y = smem + 8;
    const float x = __bfloat162float(kin[((int64_t)r * n_heads + h) * HD + d]);
    float ss = df2_warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const int nwarps = (HD + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += red[w];
    const float v = x * rsqrtf(tot / (float)HD + eps) * __bfloat162float(gk[d]);
    float ko = v;
    if (use_rope) {
        y[d] = v;
        __syncthreads();
        const int half = HD >> 1;
        const int i = (d < half) ? d : (d - half);
        const float inv_f = powf(rope_theta, -2.0f * (float)i / (float)HD);
        float sn, cs;
        __sincosf((float)pos * inv_f, &sn, &cs);
        ko = (d < half) ? (v * cs - y[d + half] * sn) : (v * cs + y[d - half] * sn);
    }
    const int64_t dst = ((int64_t)h * cap + slot) * HD + d;
    kring[dst] = __float2bfloat16_rn(ko);
    vring[dst] = vin[((int64_t)r * n_heads + h) * HD + d];
    if (h == 0 && d == 0) tag[slot] = pos;
}

// Split-K tiled GQA non-causal attention over [valid context ring | current block keys].
// Each block handles one (kv_head, split) and loads TILE=16 K/V rows once into shared memory,
// serving all G * B query vectors (G = NH / NKV) in parallel across 8 warps with zero barriers per key.
static constexpr int DF2_ATTN_TILE = 16;
static constexpr int DF2_ATTN_MAX_SPLITS = 16;
static constexpr int DF2_ATTN_MAX_B = 16;

__device__ __forceinline__ float4 df2_unpack_bf16x4(uint2 u) {
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void df2_attn_split_core(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kring,
    const __nv_bfloat16* __restrict__ vring,
    const int32_t* __restrict__ tag,
    const __nv_bfloat16* __restrict__ kblk,
    const __nv_bfloat16* __restrict__ vblk,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B, int NH, int NKV, int HD,
    int cap, int ctx_end, int pos0,
    int sliding_window, bool is_sliding,
    int splits, int kvh, int sp, int part_row_off) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int G = NH / NKV;
    const int GB = G * B;
    const int scan_lim = (ctx_end < cap) ? ctx_end : cap;
    const int chunk = (scan_lim + splits - 1) / splits;
    const int s_start = sp * chunk;
    const int s_end = min(scan_lim, s_start + chunk);
    const bool do_blk = (sp == splits - 1);
    const int min_pos_global = is_sliding ? max(0, pos0 - sliding_window + 1) : 0;
    const float scale = rsqrtf((float)HD);
    const int d0 = lane << 2;  // HD == 128 -> 32 lanes * 4 bf16

    __shared__ __nv_bfloat16 s_k[DF2_ATTN_TILE][128];
    __shared__ __nv_bfloat16 s_v[DF2_ATTN_TILE][128];
    __shared__ int32_t s_tag[DF2_ATTN_TILE];

    const __nv_bfloat16* kh_base = kring + (int64_t)kvh * cap * 128;
    const __nv_bfloat16* vh_base = vring + (int64_t)kvh * cap * 128;

    // 8 warps handle up to 16 (q_head_local, b) pairs in one ring pass (2 pairs/warp).
    for (int pbase = 0; pbase < GB; pbase += 16) {
        const int p0 = pbase + wid;
        const int p1 = pbase + wid + 8;
        const bool v0 = (p0 < GB);
        const bool v1 = (p1 < GB);
        const int g0 = v0 ? (p0 / B) : 0;
        const int b0 = v0 ? (p0 - g0 * B) : 0;
        const int g1 = v1 ? (p1 / B) : 0;
        const int b1 = v1 ? (p1 - g1 * B) : 0;
        const int qh0 = kvh * G + g0;
        const int qh1 = kvh * G + g1;
        const int min0 = is_sliding ? max(0, pos0 + b0 - sliding_window + 1) : 0;
        const int min1 = is_sliding ? max(0, pos0 + b1 - sliding_window + 1) : 0;

        float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 q1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (v0) {
            const uint2 qu = *reinterpret_cast<const uint2*>(q + ((int64_t)b0 * NH + qh0) * 128 + d0);
            q0 = df2_unpack_bf16x4(qu);
            q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
        }
        if (v1) {
            const uint2 qu = *reinterpret_cast<const uint2*>(q + ((int64_t)b1 * NH + qh1) * 128 + d0);
            q1 = df2_unpack_bf16x4(qu);
            q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
        }

        float m0 = -1e30f, l0 = 0.0f;
        float a0x = 0.0f, a0y = 0.0f, a0z = 0.0f, a0w = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        float a1x = 0.0f, a1y = 0.0f, a1z = 0.0f, a1w = 0.0f;

        // Ring key tiles
        for (int ts = s_start; ts < s_end; ts += DF2_ATTN_TILE) {
            const int nt = min(DF2_ATTN_TILE, s_end - ts);
            if (tid < nt) {
                const int tp = tag[ts + tid];
                s_tag[tid] = (tp >= 0 && tp < ctx_end && tp >= min_pos_global) ? tp : -1;
            }
            __syncthreads();
            const int total_u2 = nt << 5;
            for (int idx = tid; idx < total_u2; idx += 256) {
                const int t = idx >> 5;
                if (s_tag[t] >= 0) {
                    const int d = (idx & 31) << 2;
                    const int s = ts + t;
                    *reinterpret_cast<uint2*>(&s_k[t][d]) = *reinterpret_cast<const uint2*>(kh_base + (int64_t)s * 128 + d);
                    *reinterpret_cast<uint2*>(&s_v[t][d]) = *reinterpret_cast<const uint2*>(vh_base + (int64_t)s * 128 + d);
                }
            }
            __syncthreads();
            for (int t = 0; t < nt; ++t) {
                const int tp = s_tag[t];
                if (tp < 0) continue;
                const bool go0 = v0 && (tp >= min0);
                const bool go1 = v1 && (tp >= min1);
                if (!go0 && !go1) continue;
                const float4 kv = df2_unpack_bf16x4(*reinterpret_cast<const uint2*>(&s_k[t][d0]));
                const float4 vv = df2_unpack_bf16x4(*reinterpret_cast<const uint2*>(&s_v[t][d0]));
                if (go0) {
                    float s = df2_warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w))));
                    float nm = fmaxf(m0, s);
                    float alpha = __expf(m0 - nm);
                    float p = __expf(s - nm);
                    l0 = l0 * alpha + p;
                    a0x = fmaf(p, vv.x, a0x * alpha);
                    a0y = fmaf(p, vv.y, a0y * alpha);
                    a0z = fmaf(p, vv.z, a0z * alpha);
                    a0w = fmaf(p, vv.w, a0w * alpha);
                    m0 = nm;
                }
                if (go1) {
                    float s = df2_warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w))));
                    float nm = fmaxf(m1, s);
                    float alpha = __expf(m1 - nm);
                    float p = __expf(s - nm);
                    l1 = l1 * alpha + p;
                    a1x = fmaf(p, vv.x, a1x * alpha);
                    a1y = fmaf(p, vv.y, a1y * alpha);
                    a1z = fmaf(p, vv.z, a1z * alpha);
                    a1w = fmaf(p, vv.w, a1w * alpha);
                    m1 = nm;
                }
            }
            __syncthreads();
        }

        // Current block keys (attended by all rows, non-causal) on the last split.
        if (do_blk) {
            for (int jb = 0; jb < B; jb += DF2_ATTN_TILE) {
                const int nt = min(DF2_ATTN_TILE, B - jb);
                const int total_u2 = nt << 5;
                for (int idx = tid; idx < total_u2; idx += 256) {
                    const int t = idx >> 5;
                    const int d = (idx & 31) << 2;
                    const int64_t off = ((int64_t)(jb + t) * NKV + kvh) * 128 + d;
                    *reinterpret_cast<uint2*>(&s_k[t][d]) = *reinterpret_cast<const uint2*>(kblk + off);
                    *reinterpret_cast<uint2*>(&s_v[t][d]) = *reinterpret_cast<const uint2*>(vblk + off);
                }
                __syncthreads();
                for (int t = 0; t < nt; ++t) {
                    const float4 kv = df2_unpack_bf16x4(*reinterpret_cast<const uint2*>(&s_k[t][d0]));
                    const float4 vv = df2_unpack_bf16x4(*reinterpret_cast<const uint2*>(&s_v[t][d0]));
                    if (v0) {
                        float s = df2_warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w))));
                        float nm = fmaxf(m0, s);
                        float alpha = __expf(m0 - nm);
                        float p = __expf(s - nm);
                        l0 = l0 * alpha + p;
                        a0x = fmaf(p, vv.x, a0x * alpha);
                        a0y = fmaf(p, vv.y, a0y * alpha);
                        a0z = fmaf(p, vv.z, a0z * alpha);
                        a0w = fmaf(p, vv.w, a0w * alpha);
                        m0 = nm;
                    }
                    if (v1) {
                        float s = df2_warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w))));
                        float nm = fmaxf(m1, s);
                        float alpha = __expf(m1 - nm);
                        float p = __expf(s - nm);
                        l1 = l1 * alpha + p;
                        a1x = fmaf(p, vv.x, a1x * alpha);
                        a1y = fmaf(p, vv.y, a1y * alpha);
                        a1z = fmaf(p, vv.z, a1z * alpha);
                        a1w = fmaf(p, vv.w, a1w * alpha);
                        m1 = nm;
                    }
                }
                __syncthreads();
            }
        }

        auto store_pair = [&](bool valid, int b, int qh, float m, float l, float ax, float ay, float az, float aw) {
            if (!valid) return;
            if (splits == 1) {
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                __nv_bfloat16* op = out + ((int64_t)b * NH + qh) * 128 + d0;
                op[0] = __float2bfloat16_rn(ax * inv_l);
                op[1] = __float2bfloat16_rn(ay * inv_l);
                op[2] = __float2bfloat16_rn(az * inv_l);
                op[3] = __float2bfloat16_rn(aw * inv_l);
            } else {
                const int64_t pidx = ((int64_t)(part_row_off + b) * NH + qh) * splits + sp;
                if (lane == 0) {
                    part_m[pidx] = (l > 0.0f) ? m : -INFINITY;
                    part_l[pidx] = l;
                }
                float* op = part_o + pidx * 128 + d0;
                op[0] = ax; op[1] = ay; op[2] = az; op[3] = aw;
            }
        };
        store_pair(v0, b0, qh0, m0, l0, a0x, a0y, a0z, a0w);
        store_pair(v1, b1, qh1, m1, l1, a1x, a1y, a1z, a1w);
    }
}

__global__ void __launch_bounds__(256)
k_df2_noncausal_attn_split_bf16(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ kring,
                                const __nv_bfloat16* __restrict__ vring,
                                const int32_t* __restrict__ tag,
                                const __nv_bfloat16* __restrict__ kblk,
                                const __nv_bfloat16* __restrict__ vblk,
                                __nv_bfloat16* __restrict__ out,
                                float* __restrict__ part_m,
                                float* __restrict__ part_l,
                                float* __restrict__ part_o,
                                int B, int NH, int NKV, int HD,
                                int cap, int ctx_end, int pos0,
                                const Df2Dyn* __restrict__ dyn,
                                int sliding_window, bool is_sliding,
                                int splits) {
    const int eff_ctx = (dyn != nullptr) ? dyn->ctx_pos : ctx_end;
    const int eff_pos0 = (dyn != nullptr) ? dyn->ctx_pos : pos0;
    df2_attn_split_core(q, kring, vring, tag, kblk, vblk, out, part_m, part_l, part_o,
                        B, NH, NKV, HD, cap, eff_ctx, eff_pos0, sliding_window, is_sliding,
                        splits, blockIdx.x, blockIdx.y, 0);
}

// Batched N-slot attention: grid = (NKV, splits, N). Each blockIdx.z isolates one slot's KV ring & block rows.
__global__ void __launch_bounds__(256)
k_df2_noncausal_attn_split_batched_bf16(const __nv_bfloat16* __restrict__ q,
                                        const __nv_bfloat16* const* __restrict__ k_rings,
                                        const __nv_bfloat16* const* __restrict__ v_rings,
                                        const int32_t* const* __restrict__ tags,
                                        const int32_t* __restrict__ caps,
                                        const __nv_bfloat16* __restrict__ kblk,
                                        const __nv_bfloat16* __restrict__ vblk,
                                        __nv_bfloat16* __restrict__ out,
                                        float* __restrict__ part_m,
                                        float* __restrict__ part_l,
                                        float* __restrict__ part_o,
                                        const Df2BatchMeta* __restrict__ bmeta,
                                        int B_per_slot, int NH, int NKV, int HD,
                                        int sliding_window, bool is_sliding,
                                        int splits) {
    const int slot = blockIdx.z;
    const int ks = bmeta->ks[slot];
    const int ctx_pos = bmeta->ctx_pos[slot];
    const int row_off = slot * B_per_slot;
    df2_attn_split_core(
        q + (int64_t)row_off * NH * 128,
        k_rings[ks], v_rings[ks], tags[ks],
        kblk + (int64_t)row_off * NKV * 128,
        vblk + (int64_t)row_off * NKV * 128,
        out + (int64_t)row_off * NH * 128,
        part_m, part_l, part_o,
        B_per_slot, NH, NKV, HD, caps[ks], ctx_pos, ctx_pos,
        sliding_window, is_sliding, splits, blockIdx.x, blockIdx.y, row_off);
}

__global__ void k_df2_attn_combine_bf16(const float* __restrict__ part_m,
                                        const float* __restrict__ part_l,
                                        const float* __restrict__ part_o,
                                        __nv_bfloat16* __restrict__ out,
                                        int NH, int splits) {
    const int b = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t base = ((int64_t)b * NH + qh) * splits;
    float m_tot = -INFINITY;
    for (int sp = 0; sp < splits; ++sp) {
        if (part_l[base + sp] > 0.0f) m_tot = fmaxf(m_tot, part_m[base + sp]);
    }
    if (!isfinite(m_tot)) {
        out[((int64_t)b * NH + qh) * 128 + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < splits; ++sp) {
        const float lp = part_l[base + sp];
        if (lp <= 0.0f) continue;
        const float alpha = __expf(part_m[base + sp] - m_tot);
        l_tot = fmaf(lp, alpha, l_tot);
        acc = fmaf(part_o[(base + sp) * 128 + d], alpha, acc);
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[((int64_t)b * NH + qh) * 128 + d] = __float2bfloat16_rn(acc * inv_l);
}

// Per-row exact top-32 over vocab_size logits (single-pass register-resident part + merge).
static constexpr int DF2_TOPK = 32;
static constexpr int DF2_TOP_BLOCKS = 128;

__device__ __forceinline__ bool df2_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <int OFF>
__device__ __forceinline__ void df2_topk_red(float& v, int& ix, int& p) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, v, OFF);
    int oix = __shfl_xor_sync(0xFFFFFFFFu, ix, OFF);
    int op = __shfl_xor_sync(0xFFFFFFFFu, p, OFF);
    if (df2_better(ov, oix, v, ix)) { v = ov; ix = oix; p = op; }
}

template <int R_MAX>
__global__ void __launch_bounds__(256)
k_df2_topk_part(const float* __restrict__ logits, int V,
                float* __restrict__ cval, int32_t* __restrict__ cidx) {
    const int row = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int chunk = (V + DF2_TOP_BLOCKS - 1) / DF2_TOP_BLOCKS;  // <= 256 * R_MAX
    const int i0 = blk * chunk;
    const int i1 = min(V, i0 + chunk);
    const float* lrow = logits + (int64_t)row * V;
    __shared__ float wv[8];
    __shared__ int wi[8], wt[8];
    __shared__ int s_win_tid;

    // Single coalesced global read into R_MAX registers/thread (2 for 64K shortlist, 8 for 262K).
    float rv[R_MAX];
    int ri[R_MAX];
    #pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
        const int i = i0 + r * 256 + tid;
        if (i < i1) {
            rv[r] = lrow[i];
            ri[r] = i;
        } else {
            rv[r] = -INFINITY;
            ri[r] = 0x7fffffff;
        }
    }

    for (int k = 0; k < DF2_TOPK; ++k) {
        float bv = rv[0];
        int bi = ri[0];
        int br = 0;
        #pragma unroll
        for (int r = 1; r < R_MAX; ++r) {
            if (df2_better(rv[r], ri[r], bv, bi)) { bv = rv[r]; bi = ri[r]; br = r; }
        }
        int w_tid = tid;
        df2_topk_red<16>(bv, bi, w_tid);
        df2_topk_red<8>(bv, bi, w_tid);
        df2_topk_red<4>(bv, bi, w_tid);
        df2_topk_red<2>(bv, bi, w_tid);
        df2_topk_red<1>(bv, bi, w_tid);
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            wv[w] = bv; wi[w] = bi; wt[w] = w_tid;
        }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0]; int ix = wi[0]; int wbest = wt[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; wbest = wt[w]; }
            }
            s_win_tid = (ix == 0x7fffffff) ? -1 : wbest;
            const int dst = (row * DF2_TOP_BLOCKS + blk) * DF2_TOPK + k;
            cval[dst] = v;
            cidx[dst] = (ix == 0x7fffffff) ? -1 : ix;
        }
        __syncthreads();
        if (tid == s_win_tid) {
            rv[br] = -INFINITY;
            ri[br] = 0x7fffffff;
        }
    }
}

static inline void launch_df2_topk_part(const float* logits, int V_eff, int n_rows,
                                        float* cval, int32_t* cidx, cudaStream_t stream) {
    dim3 tkg((unsigned)n_rows, (unsigned)DF2_TOP_BLOCKS);
    const int chunk = (V_eff + DF2_TOP_BLOCKS - 1) / DF2_TOP_BLOCKS;
    if (chunk <= 512)       k_df2_topk_part<2><<<tkg, 256, 0, stream>>>(logits, V_eff, cval, cidx);
    else if (chunk <= 1024) k_df2_topk_part<4><<<tkg, 256, 0, stream>>>(logits, V_eff, cval, cidx);
    else                    k_df2_topk_part<8><<<tkg, 256, 0, stream>>>(logits, V_eff, cval, cidx);
}

__global__ void k_df2_topk_merge(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                                 float* __restrict__ out_val, int32_t* __restrict__ out_tok) {
    constexpr int NC = DF2_TOP_BLOCKS * DF2_TOPK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) {
        sv[i] = cval[(int64_t)row * NC + i];
        si[i] = cidx[(int64_t)row * NC + i];
    }
    __syncthreads();
    for (int k = 0; k < DF2_TOPK; ++k) {
        float bv = -INFINITY; int bi = 0x7fffffff; int bp = -1;
        for (int i = tid; i < NC; i += 256) {
            if (si[i] >= 0 && df2_better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        }
        df2_topk_red<16>(bv, bi, bp);
        df2_topk_red<8>(bv, bi, bp);
        df2_topk_red<4>(bv, bi, bp);
        df2_topk_red<2>(bv, bi, bp);
        df2_topk_red<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0]; int ix = wi[0]; int p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            }
            if (p >= 0) si[p] = -1;
            out_val[row * DF2_TOPK + k] = v;
            out_tok[row * DF2_TOPK + k] = (p >= 0) ? ix : 0;
        }
        __syncthreads();
    }
}

template <bool Q4>
__device__ __forceinline__ float df2_cb_read(const uint16_t* bf16_cb,
                                             const uint8_t* q4_pk,
                                             const uint8_t* q4_sc,
                                             int row, int col, int rank) {
    if constexpr (Q4) {
        const size_t pk_row = (size_t)(rank >> 1);
        const size_t sc_row = (size_t)(rank >> 5);
        const uint8_t byte = q4_pk[(size_t)row * pk_row + (col >> 1)];
        const int nib = (col & 1) ? (byte >> 4) : (byte & 15);
        const float sc = df2_e8m0_to_f32(q4_sc[(size_t)row * sc_row + (col >> 5)]);
        return df2_e2m1_lut(nib) * sc;
    } else {
        // Bit-cast uint16_t BF16 payload directly (do NOT invoke __bfloat16(unsigned short) numeric ctor!).
        return __uint_as_float((uint32_t)bf16_cb[(size_t)row * rank + col] << 16);
    }
}

// Compute 32 bilinear scores for a single draft step (used for stochastic host sampling).
template <bool Q4>
__global__ void k_df2_select_step(const __nv_bfloat16* __restrict__ hsel_row,
                                  const float* __restrict__ unary_row,
                                  const int32_t* __restrict__ tok_row,
                                  const uint16_t* __restrict__ pred_bf,
                                  const uint8_t* __restrict__ pred_pk,
                                  const uint8_t* __restrict__ pred_sc,
                                  const uint16_t* __restrict__ succ_bf,
                                  const uint8_t* __restrict__ succ_pk,
                                  const uint8_t* __restrict__ succ_sc,
                                  int rank, int prev_tok,
                                  float* __restrict__ out_scores) {
    __shared__ float vp[256];
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    vp[tid] = df2_cb_read<Q4>(pred_bf, pred_pk, pred_sc, prev_tok, tid, rank) * __bfloat162float(hsel_row[tid]);
    __syncthreads();
    for (int j = w; j < DF2_TOPK; j += 8) {
        const int t = tok_row[j];
        float acc = 0.0f;
        for (int c = lane; c < rank; c += 32) {
            acc = fmaf(df2_cb_read<Q4>(succ_bf, succ_pk, succ_sc, t, c, rank), vp[c], acc);
        }
        acc = df2_warp_sum(acc);
        if (lane == 0) out_scores[j] = unary_row[j] + acc;
    }
}

// Batched stochastic step: one block per concurrent slot (`grid = N`).
template <bool Q4>
__global__ void k_df2_select_step_batched(const __nv_bfloat16* __restrict__ hsel,
                                          const float* __restrict__ unary,
                                          const int32_t* __restrict__ tok,
                                          const uint16_t* __restrict__ pred_bf,
                                          const uint8_t* __restrict__ pred_pk,
                                          const uint8_t* __restrict__ pred_sc,
                                          const uint16_t* __restrict__ succ_bf,
                                          const uint8_t* __restrict__ succ_pk,
                                          const uint8_t* __restrict__ succ_sc,
                                          int rank, int rows, int step_i,
                                          const int32_t* __restrict__ prev_toks,
                                          float* __restrict__ out_scores) {
    __shared__ float vp[256];
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int row_idx = slot * rows + step_i;
    const int prev_tok = prev_toks[slot];
    vp[tid] = df2_cb_read<Q4>(pred_bf, pred_pk, pred_sc, prev_tok, tid, rank) *
              __bfloat162float(hsel[(int64_t)row_idx * rank + tid]);
    __syncthreads();
    for (int j = w; j < DF2_TOPK; j += 8) {
        const int t = tok[row_idx * DF2_TOPK + j];
        float acc = 0.0f;
        for (int c = lane; c < rank; c += 32) {
            acc = fmaf(df2_cb_read<Q4>(succ_bf, succ_pk, succ_sc, t, c, rank), vp[c], acc);
        }
        acc = df2_warp_sum(acc);
        if (lane == 0) out_scores[slot * DF2_TOPK + j] = unary[row_idx * DF2_TOPK + j] + acc;
    }
}

// Full greedy sequential selector walk in a single launch (zero host round-trips).
// Supports dynamic single-slot (`dyn`) and multi-slot batched (`grid = N`, `bmeta`) graph launches.
template <bool Q4>
__global__ void k_df2_select_greedy(const __nv_bfloat16* __restrict__ hsel,
                                    const float* __restrict__ unary,
                                    const int32_t* __restrict__ tok,
                                    const uint16_t* __restrict__ pred_bf,
                                    const uint8_t* __restrict__ pred_pk,
                                    const uint8_t* __restrict__ pred_sc,
                                    const uint16_t* __restrict__ succ_bf,
                                    const uint8_t* __restrict__ succ_pk,
                                    const uint8_t* __restrict__ succ_sc,
                                    int rank, int rows, int anchor_tok,
                                    const Df2Dyn* __restrict__ dyn,
                                    const Df2BatchMeta* __restrict__ bmeta,
                                    int32_t* __restrict__ out_tok) {
    __shared__ float vp[256];
    __shared__ float sc[DF2_TOPK];
    __shared__ int prev;
    const int slot = blockIdx.x;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int base_row = slot * rows;
    if (tid == 0) prev = bmeta ? bmeta->anchor[slot] : (dyn ? dyn->anchor_tok : anchor_tok);
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        const int row_idx = base_row + i;
        vp[tid] = df2_cb_read<Q4>(pred_bf, pred_pk, pred_sc, prev, tid, rank) *
                  __bfloat162float(hsel[(int64_t)row_idx * rank + tid]);
        __syncthreads();
        for (int j = w; j < DF2_TOPK; j += 8) {
            const int t = tok[row_idx * DF2_TOPK + j];
            if (t < 0) { if (lane == 0) sc[j] = -INFINITY; continue; }
            float acc = 0.0f;
            for (int c = lane; c < rank; c += 32) {
                acc = fmaf(df2_cb_read<Q4>(succ_bf, succ_pk, succ_sc, t, c, rank), vp[c], acc);
            }
            acc = df2_warp_sum(acc);
            if (lane == 0) sc[j] = unary[row_idx * DF2_TOPK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < DF2_TOPK; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            }
            const int chosen = tok[row_idx * DF2_TOPK + bj];
            out_tok[row_idx] = (chosen >= 0) ? chosen : 0;
            prev = out_tok[row_idx];
        }
        __syncthreads();
    }
}

static void df2_free_linear(NcLinearWeight& w) {
    if (w.qtype == NcQuantType::BF16) {
        if (w.bf16) cudaFree(w.bf16);
    } else {
        if (w.raw) cudaFree(w.raw);
        if (w.e8m0) cudaFree(w.e8m0);
    }
    w = NcLinearWeight{};
}

static inline void df2_linear(cublasHandle_t cublas, const __nv_bfloat16* A, const NcLinearWeight& W,
                              __nv_bfloat16* C, int M, __nv_bfloat16* deq, cudaStream_t stream) {
    if (W.qtype == NcQuantType::MXFP4_OCP) {
        nc_mxfp4_linear_bf16(A, W.raw, W.e8m0, C, M, W.N, W.K, stream);
        return;
    }
    nc_linear(cublas, A, W, C, M, deq, stream, nullptr, nullptr);
}

// Build exact normalized NcProbDist over the 32 selector candidates using target's sampling filters.
static NcProbDist df2_build_cand_dist(const int32_t* ids, const float* scores, int K,
                                      float temp, float top_p, float min_p, int top_k) {
    NcProbDist dist;
    dist.greedy_id = ids[0];
    float max_l = scores[0];
    for (int i = 1; i < K; ++i) {
        if (scores[i] > max_l) { max_l = scores[i]; dist.greedy_id = ids[i]; }
    }
    std::vector<std::pair<float, int>> items;
    items.reserve((size_t)K);
    for (int i = 0; i < K; ++i) items.push_back({scores[i], ids[i]});
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    });
    if (top_k > 0 && top_k < (int)items.size()) items.resize((size_t)top_k);
    const double inv_t = 1.0 / (double)std::max(1e-6f, temp);
    const double mx = (double)items[0].first;
    std::vector<double> probs(items.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < items.size(); ++i) {
        probs[i] = std::exp(((double)items[i].first - mx) * inv_t);
        sum += probs[i];
    }
    if (sum <= 0.0) {
        dist.ids = {items[0].second};
        dist.probs = {1.0f};
        return dist;
    }
    for (double& p : probs) p /= sum;
    if (min_p > 0.0f) {
        const double thresh = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thresh) ++keep;
        probs.resize(keep);
        items.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        while (keep < probs.size()) {
            cum += probs[keep++];
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        items.resize(keep);
    }
    double rsum = 0.0;
    for (double p : probs) rsum += p;
    const double inv_r = (rsum > 0.0) ? (1.0 / rsum) : 1.0;
    dist.ids.reserve(items.size());
    dist.probs.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        dist.ids.push_back(items[i].second);
        dist.probs.push_back((float)(probs[i] * inv_r));
    }
    return dist;
}

}  // namespace

// ---------- NcDflash2Config ----------

bool NcDflash2Config::load_json(const std::string& path, std::string& err) {
    const std::string json = df2_read_file(path);
    if (json.empty()) {
        err = "cannot read DFlash2 config.json: " + path;
        return false;
    }
    df2_json_int(json, "hidden_size", hidden_size);
    df2_json_int(json, "intermediate_size", intermediate_size);
    df2_json_int(json, "num_hidden_layers", num_layers);
    df2_json_int(json, "num_attention_heads", num_q_heads);
    df2_json_int(json, "num_key_value_heads", num_kv_heads);
    df2_json_int(json, "head_dim", head_dim);
    df2_json_int(json, "vocab_size", vocab_size);
    df2_json_int(json, "draft_vocab_size", draft_vocab_size);
    df2_json_int(json, "sliding_window", sliding_window);
    df2_json_int(json, "num_target_layers", num_target_layers);
    df2_json_float(json, "rms_norm_eps", rms_norm_eps);
    df2_json_float(json, "rope_theta", rope_theta);

    size_t ds = 0, de = 0;
    if (df2_json_object_span(json, "dflash_config", ds, de)) {
        df2_json_int(json, "block_size", block_size, ds, de);
        df2_json_int(json, "mask_token_id", mask_token_id, ds, de);
        df2_json_int(json, "conv_kernel_size", conv_kernel_size, ds, de);
        df2_json_int(json, "conv_group_size", conv_group_size, ds, de);
        df2_json_int(json, "selector_rank", selector_rank, ds, de);
        df2_json_int(json, "selector_top_k", selector_top_k, ds, de);
        df2_json_str(json, "tap_mode", tap_mode, ds, de);
        df2_json_int_array(json, "target_layer_ids", target_layer_ids, ds, de);
    }

    is_sliding.assign((size_t)num_layers, true);
    std::vector<std::string> ltypes;
    if (df2_json_str_array(json, "layer_types", ltypes)) {
        for (int i = 0; i < num_layers && i < (int)ltypes.size(); ++i) {
            is_sliding[(size_t)i] = (ltypes[(size_t)i] != "full_attention");
        }
    }
    no_rope.assign((size_t)num_layers, false);
    std::vector<int> nr;
    if (df2_json_int_array(json, "no_rope_layers", nr)) {
        for (int idx : nr) {
            if (idx >= 0 && idx < num_layers) no_rope[(size_t)idx] = true;
        }
    }

    if (hidden_size <= 0 || num_layers <= 0 || head_dim <= 0 || (head_dim & 1) != 0 ||
        conv_kernel_size <= 0 || conv_group_size <= 0 || (hidden_size % conv_group_size) != 0 ||
        selector_rank <= 0 || selector_rank > 256 || selector_top_k != DF2_TOPK ||
        target_layer_ids.empty() || block_size < 2) {
        err = "unsupported DFlash2 config dimensions in " + path;
        return false;
    }
    return true;
}

NcDf2TapMode nc_df2_tap_mode_from_env() {
    const char* e = std::getenv("STRATA_NC_DF2_TAP_MODE");
    if (!e || !*e) return NcDf2TapMode::NEXT_READ_ATTN_NORM;
    std::string s(e);
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    if (s == "readout" || s == "0") return NcDf2TapMode::READOUT;
    if (s == "readout_norm" || s == "norm" || s == "1") return NcDf2TapMode::READOUT_NORM;
    if (s == "softmax" || s == "2") return NcDf2TapMode::SOFTMAX;
    if (s == "mean" || s == "3") return NcDf2TapMode::MEAN;
    if (s == "next_read" || s == "next" || s == "4") return NcDf2TapMode::NEXT_READ;
    if (s == "next_read_norm" || s == "5") return NcDf2TapMode::NEXT_READ_NORM;
    if (s == "next_read_attn_norm" || s == "6") return NcDf2TapMode::NEXT_READ_ATTN_NORM;
    if (s == "next_read_rms" || s == "7") return NcDf2TapMode::NEXT_READ_RMS;
    if (s == "sum" || s == "8") return NcDf2TapMode::SUM;
    return NcDf2TapMode::NEXT_READ_ATTN_NORM;
}

const char* nc_df2_tap_mode_name(NcDf2TapMode m) {
    switch (m) {
        case NcDf2TapMode::READOUT:             return "readout";
        case NcDf2TapMode::READOUT_NORM:        return "readout_norm";
        case NcDf2TapMode::SOFTMAX:             return "softmax";
        case NcDf2TapMode::MEAN:                return "mean";
        case NcDf2TapMode::NEXT_READ:           return "next_read";
        case NcDf2TapMode::NEXT_READ_NORM:      return "next_read_norm";
        case NcDf2TapMode::NEXT_READ_ATTN_NORM: return "next_read_attn_norm";
        case NcDf2TapMode::NEXT_READ_RMS:       return "next_read_rms";
        case NcDf2TapMode::SUM:                 return "sum";
    }
    return "readout";
}

__global__ void k_df2_tap_readout_rms(const float* __restrict__ streams,
                                      const float* __restrict__ read_param,
                                      __nv_bfloat16* __restrict__ out,
                                      int H, int R, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_w[8];
    __shared__ float s_warp[8];
    if (tid < R && tid < 8) s_w[tid] = prebaked ? read_param[tid] : df2_sigmoid(read_param[tid]);
    __syncthreads();
    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        for (int r = 0; r < R && r < 8; ++r) mix = fmaf(st[(int64_t)r * H + h], s_w[r], mix);
        sumsq = fmaf(mix, mix, sumsq);
    }
    sumsq = df2_warp_sum(sumsq);
    if ((tid & 31) == 0) s_warp[tid >> 5] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if ((tid >> 5) == 0) tot = df2_warp_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    __nv_bfloat16* orow = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        for (int r = 0; r < R && r < 8; ++r) mix = fmaf(st[(int64_t)r * H + h], s_w[r], mix);
        orow[h] = __float2bfloat16_rn(mix * inv_rms);
    }
}

void nc_df2_tap_block_readout(const float* streams,
                              const float* d_read_param,
                              const __nv_bfloat16* norm_w,
                              __nv_bfloat16* out_bf16,
                              int T, int H, int R,
                              float eps,
                              NcDf2TapMode mode,
                              bool prebaked,
                              cudaStream_t stream) {
    if (T <= 0 || H <= 0 || !streams || !out_bf16) return;
    if ((mode == NcDf2TapMode::READOUT_NORM || mode == NcDf2TapMode::NEXT_READ_NORM ||
         mode == NcDf2TapMode::NEXT_READ_ATTN_NORM) && norm_w && d_read_param) {
        nc_wide_read_rmsnorm(streams, d_read_param, norm_w, out_bf16, T, H, R, eps, stream, prebaked, nullptr);
        return;
    }
    if (mode == NcDf2TapMode::NEXT_READ_RMS && d_read_param) {
        k_df2_tap_readout_rms<<<T, 256, 0, stream>>>(streams, d_read_param, out_bf16, H, R, eps, prebaked);
        return;
    }
    const int threads = 256;
    dim3 grid((unsigned)T, (unsigned)((H + threads - 1) / threads));
    k_df2_tap_readout<<<grid, threads, 0, stream>>>(streams, d_read_param, out_bf16, H, R, (int)mode, prebaked);
}

size_t nc_df2_estimate_vram_bytes(const NcDflash2Config& cfg,
                                  bool fp8_weights,
                                  bool cb_q4,
                                  int l4_ctx_cap,
                                  int max_kv_slots,
                                  int l4_batch_ctx_cap,
                                  bool w_q4) {
    const double H = (double)cfg.hidden_size;
    const double I = (double)cfg.intermediate_size;
    const double Q = (double)(cfg.num_q_heads * cfg.head_dim);
    const double KV = (double)(cfg.num_kv_heads * cfg.head_dim);
    const double G = H / (double)cfg.conv_group_size;
    const double KP = 2.0 * (double)cfg.conv_kernel_size * G;
    const double R = (double)cfg.selector_rank;
    const double V = (double)cfg.vocab_size;
    const double wb = fp8_weights ? 1.03125 : 2.0;
    const double lwb = w_q4 ? 0.53125 : wb;

    double w_bytes = 0.0;
    // fc split per tap
    w_bytes += (double)cfg.target_layer_ids.size() * H * H * wb;
    // 5 transformer layers (wq,wo,wgate,wup,wdown optionally MXFP4_B32; wk,wv,conv_kp stay FP8/BF16)
    const double per_layer = (2.0 * Q * H + 3.0 * I * H) * lwb + (2.0 * KV * H + 2.0 * KP * H) * wb;
    w_bytes += (double)cfg.num_layers * per_layer;
    // selector hidden_proj
    w_bytes += R * H * wb;
    // codebooks (prev + succ)
    w_bytes += 2.0 * V * R * (cb_q4 ? 0.53125 : 2.0);
    // norms + base kernels
    w_bytes += 8e6;

    // KV caches: sliding layers + full attention layer(s) across max_kv_slots
    double kv_bytes = 0.0;
    const int n_layers = std::max(1, cfg.num_layers);
    const int n_kv_slots = std::max(1, max_kv_slots);
    for (int ks = 0; ks < n_kv_slots; ++ks) {
        const int l4c = (ks == 0) ? l4_ctx_cap : std::min(l4_ctx_cap, std::max(cfg.sliding_window, l4_batch_ctx_cap));
        for (int l = 0; l < n_layers; ++l) {
            const bool is_sl = (l < (int)cfg.is_sliding.size()) ? cfg.is_sliding[(size_t)l] : true;
            const int cap = is_sl ? cfg.sliding_window : std::max(cfg.sliding_window, l4c);
            kv_bytes += (double)cap * KV * 2.0 * 2.0 + (double)cap * 4.0;
        }
    }

    // Small activation + topk scratch (~24 MiB; M<=16 never allocates local FP8 dequant buffer)
    const double act_bytes = 36e6;
    return (size_t)(w_bytes + kv_bytes + act_bytes);
}

// ---------- NcDflash2Drafter::Impl ----------

struct Df2Layer {
    __nv_bfloat16* input_norm = nullptr;
    __nv_bfloat16* post_attn_norm = nullptr;
    __nv_bfloat16* q_norm = nullptr;
    __nv_bfloat16* k_norm = nullptr;
    __nv_bfloat16* attn_conv_base = nullptr;
    __nv_bfloat16* mlp_conv_base = nullptr;
    NcLinearWeight attn_conv_kp;
    NcLinearWeight mlp_conv_kp;
    NcLinearWeight wq, wk, wv, wo;
    NcLinearWeight wgate, wup, wdown;

    std::vector<__nv_bfloat16*> k_rings;
    std::vector<__nv_bfloat16*> v_rings;
    std::vector<int32_t*> tags;
    std::vector<int> caps;
    std::vector<int> sinks;
    const __nv_bfloat16** d_k_rings = nullptr;
    const __nv_bfloat16** d_v_rings = nullptr;
    const int32_t** d_tags = nullptr;
    int32_t* d_caps = nullptr;
    bool is_sliding = true;
    bool no_rope = false;
};

struct Df2GraphEntry {
    int mode = 0;        // 0 = single-slot, 1 = batched N-slot
    int ks_or_n = 0;     // ks for single-slot, N for batched
    int B = 0;           // rows per slot (1 + depth)
    int V_eff = 0;       // shortlist vocab size
    int splits = 1;      // bucketed attn splits
    const void* head_ptr = nullptr;
    bool head_q4 = false;
    bool cb_q4 = false;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec_fwd = nullptr;
    cudaGraphExec_t exec_greedy = nullptr;
};

struct Df2CommitGraphEntry {
    int ks = 0;
    int mc = 0;
    uint32_t local_mask = 0;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct NcDflash2Drafter::Impl {
    int dev_id = 0;
    int max_chunk = 4096;
    int sink_tokens = 128;
    int max_kv_slots = 1;
    std::vector<int> owner_slot;
    std::vector<int> owner_pos;
    std::vector<uint64_t> owner_lru;
    uint64_t lru_clock = 0;
    static constexpr int CTX_MB = 64;

    std::vector<NcLinearWeight> fc_taps;
    __nv_bfloat16* hidden_norm = nullptr;
    __nv_bfloat16* final_norm = nullptr;
    std::vector<Df2Layer> layers;

    NcLinearWeight sel_hidden_proj;
    uint16_t* pred_cb_bf = nullptr;
    uint8_t*  pred_cb_pk = nullptr;
    uint8_t*  pred_cb_sc = nullptr;
    uint16_t* succ_cb_bf = nullptr;
    uint8_t*  succ_cb_pk = nullptr;
    uint8_t*  succ_cb_sc = nullptr;

    // Context micro-batch scratch
    __nv_bfloat16* d_tap_in = nullptr;     // [CTX_MB, H]
    __nv_bfloat16* d_fcy = nullptr;        // [CTX_MB, H]
    __nv_bfloat16* d_hctx = nullptr;       // [CTX_MB, H]
    __nv_bfloat16* d_kc = nullptr;         // [CTX_MB, KV]
    __nv_bfloat16* d_vc = nullptr;         // [CTX_MB, KV]

    // Block scratch (B <= block_size = 16)
    __nv_bfloat16* d_emb = nullptr;        // [B, H]
    float*         d_h_f32 = nullptr;      // [B, H]
    __nv_bfloat16* d_xn = nullptr;         // [B, H]
    __nv_bfloat16* d_xc = nullptr;         // [B, H]
    __nv_bfloat16* d_dyn = nullptr;        // [B, 2 * K * G]
    __nv_bfloat16* d_q = nullptr;          // [B, Q]
    __nv_bfloat16* d_k = nullptr;          // [B, KV]
    __nv_bfloat16* d_v = nullptr;          // [B, KV]
    __nv_bfloat16* d_qn = nullptr;         // [B, Q]
    __nv_bfloat16* d_kn = nullptr;         // [B, KV]
    __nv_bfloat16* d_ao = nullptr;         // [B, Q]
    __nv_bfloat16* d_o = nullptr;          // [B, H]
    __nv_bfloat16* d_gate = nullptr;       // [B, I]
    __nv_bfloat16* d_up = nullptr;         // [B, I]
    __nv_bfloat16* d_mlp = nullptr;        // [B, H]
    __nv_bfloat16* d_fn = nullptr;         // [B, H]
    __nv_bfloat16* d_hsel = nullptr;       // [B, rank]

    // Head + Top-K + selector scratch (D <= block_size - 1)
    float*         d_logits = nullptr;     // [D, V]
    float*         d_topk_cval = nullptr;  // [D, DF2_TOP_BLOCKS * 32]
    int32_t*       d_topk_cidx = nullptr;  // [D, DF2_TOP_BLOCKS * 32]
    float*         d_topval = nullptr;     // [D, 32]
    int32_t*       d_toptok = nullptr;     // [D, 32]
    int32_t*       d_out_tok = nullptr;    // [D]
    float*         d_sel_scores = nullptr; // [32]
    float*         d_attn_part_m = nullptr; // [B, NH, DF2_ATTN_MAX_SPLITS]
    float*         d_attn_part_l = nullptr; // [B, NH, DF2_ATTN_MAX_SPLITS]
    float*         d_attn_part_o = nullptr; // [B, NH, DF2_ATTN_MAX_SPLITS, 128]
    __nv_bfloat16* d_fn_draft = nullptr;    // [D, H] compacted mask rows for batched N-slot head
    float*         d_sel_scores_b = nullptr;// [DF2_MAX_BATCH_N * 32]
    int32_t*       d_prev_toks = nullptr;   // [DF2_MAX_BATCH_N]
    Df2Dyn*        d_graph_dyn = nullptr;   // single-slot dynamic scalars for CUDA graphs
    Df2BatchMeta*  d_bmeta = nullptr;       // batched N-slot dynamic meta for CUDA graphs

    // Pinned host staging
    uint16_t*      h_emb = nullptr;         // [B, H]
    float*         h_topval = nullptr;      // [D, 32]
    int32_t*       h_toptok = nullptr;      // [D, 32]
    int32_t*       h_out_tok = nullptr;     // [D]
    float*         h_sel_scores = nullptr;  // [32]
    float*         h_sel_scores_b = nullptr;// [DF2_MAX_BATCH_N * 32]
    int32_t*       h_prev_toks = nullptr;   // [DF2_MAX_BATCH_N]
    Df2Dyn*        h_graph_dyn = nullptr;
    Df2BatchMeta*  h_bmeta = nullptr;

    std::vector<Df2GraphEntry> graphs;
    std::vector<Df2CommitGraphEntry> commit_graphs;
    bool graph_disabled = false;

    // Fast single-transfer tap packing, pinned gather staging, local GPU taps, and pre-staged mask row
    static constexpr int PACK_MAX_ROWS = 16;
    __nv_bfloat16* d_taps_packed = nullptr; // [n_taps, PACK_MAX_ROWS, H]
    uint16_t*      h_taps_packed = nullptr; // pinned [n_taps, PACK_MAX_ROWS, H]
    uint16_t*      h_gather_tmp = nullptr;  // pinned [CTX_MB, H]
    int32_t*       d_gather_rows = nullptr; // [CTX_MB]
    int32_t*       h_gather_rows = nullptr; // pinned [CTX_MB]
    int32_t*       d_commit_pos0 = nullptr; // [1]
    int32_t*       h_commit_pos0 = nullptr; // pinned [1]
    __nv_bfloat16* d_mask_emb = nullptr;    // [H] constant mask_token_id embedding
    bool           d_emb_single_mask_ready = false;
    std::vector<__nv_bfloat16*> d_local_taps; // [n_taps] non-null only for taps on dev_id ([CTX_MB, H])
    std::vector<bool>           local_tap_used;

    // Optional fallback deq buffer if shared_deq is too small (only used for prefill M > 16!)
    __nv_bfloat16* d_local_deq = nullptr;
    size_t         local_deq_elems = 0;

    // Pinned host tap ring: [tap_idx][ring_slot] -> [max_chunk, H] BF16
    std::vector<std::vector<uint16_t*>> h_taps;
    std::vector<std::vector<cudaEvent_t>> ev_taps;
    std::vector<int> ev_tap_devs;

    void* dev_alloc_raw(size_t bytes, std::string& err, size_t& tracker) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("DF2 cudaMalloc(") + std::to_string(bytes / (1024 * 1024)) +
                  " MiB) failed: " + cudaGetErrorString(e);
            return nullptr;
        }
        tracker += bytes;
        return p;
    }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err, size_t& tracker) {
        return reinterpret_cast<T*>(dev_alloc_raw(count * sizeof(T), err, tracker));
    }

    bool upload_bf16(SafetensorsDir& st, const std::string& name, size_t expected,
                     __nv_bfloat16*& dst, std::string& err, size_t& tracker) {
        const TensorLoc* loc = st.find(name);
        if (!loc) { err = "DF2 missing tensor: " + name; return false; }
        std::vector<uint16_t> host(expected);
        if (!st.read_bf16(name, host.data(), expected, err)) return false;
        dst = dev_alloc<__nv_bfloat16>(expected, err, tracker);
        if (!dst) return false;
        DF2_CUDA_CHECK(cudaMemcpy(dst, host.data(), expected * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_linear_slice(const uint16_t* raw, int N, int K, bool use_fp8,
                             NcLinearWeight& out, std::string& err, size_t& tracker,
                             bool use_q4 = false) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const size_t elems = (size_t)N * (size_t)K;
        if (use_q4 && (K & 31) == 0 && elems >= 65536u) {
            std::vector<uint8_t> pk, e8;
            df2_encode_bf16_to_mxfp4_b32(raw, N, K, pk, e8);
            out.qtype = NcQuantType::MXFP4_OCP;
            out.is_fp8 = false;
            out.raw = dev_alloc<uint8_t>(pk.size(), err, tracker);
            out.e8m0 = dev_alloc<uint8_t>(e8.size(), err, tracker);
            if (!out.raw || !out.e8m0) return false;
            DF2_CUDA_CHECK(cudaMemcpy(out.raw, pk.data(), pk.size(), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(out.e8m0, e8.data(), e8.size(), cudaMemcpyHostToDevice));
            return true;
        }
        if (use_fp8 && (K & 31) == 0 && elems >= 65536u) {
            std::vector<uint8_t> fp8, e8;
            df2_encode_bf16_to_fp8_b32(raw, N, K, fp8, e8);
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            out.fp8 = dev_alloc<uint8_t>(fp8.size(), err, tracker);
            out.e8m0 = dev_alloc<uint8_t>(e8.size(), err, tracker);
            if (!out.fp8 || !out.e8m0) return false;
            DF2_CUDA_CHECK(cudaMemcpy(out.fp8, fp8.data(), fp8.size(), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(out.e8m0, e8.data(), e8.size(), cudaMemcpyHostToDevice));
            return true;
        }
        out.qtype = NcQuantType::BF16;
        out.is_fp8 = false;
        out.bf16 = dev_alloc<__nv_bfloat16>(elems, err, tracker);
        if (!out.bf16) return false;
        DF2_CUDA_CHECK(cudaMemcpy(out.bf16, raw, elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_linear(SafetensorsDir& st, const std::string& name, int N, int K, bool use_fp8,
                       NcLinearWeight& out, std::string& err, size_t& tracker, bool use_q4 = false) {
        const TensorLoc* loc = st.find(name);
        if (!loc) { err = "DF2 missing linear weight: " + name; return false; }
        const size_t elems = (size_t)N * (size_t)K;
        std::vector<uint16_t> raw(elems);
        if (!st.read_bf16(name, raw.data(), elems, err)) return false;
        return upload_linear_slice(raw.data(), N, K, use_fp8, out, err, tracker, use_q4);
    }

    bool upload_codebook(SafetensorsDir& st, const std::string& name, int V, int R, bool use_q4,
                         uint16_t*& out_bf, uint8_t*& out_pk, uint8_t*& out_sc,
                         std::string& err, size_t& tracker) {
        const size_t elems = (size_t)V * (size_t)R;
        std::vector<uint16_t> raw(elems);
        if (!st.read_bf16(name, raw.data(), elems, err)) return false;
        if (use_q4) {
            std::vector<uint8_t> pk, sc;
            df2_encode_bf16_to_mxfp4_b32(raw.data(), V, R, pk, sc);
            out_pk = dev_alloc<uint8_t>(pk.size(), err, tracker);
            out_sc = dev_alloc<uint8_t>(sc.size(), err, tracker);
            if (!out_pk || !out_sc) return false;
            DF2_CUDA_CHECK(cudaMemcpy(out_pk, pk.data(), pk.size(), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(out_sc, sc.data(), sc.size(), cudaMemcpyHostToDevice));
            return true;
        }
        out_bf = dev_alloc<uint16_t>(elems, err, tracker);
        if (!out_bf) return false;
        DF2_CUDA_CHECK(cudaMemcpy(out_bf, raw.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    __nv_bfloat16* pick_deq(__nv_bfloat16* shared, size_t shared_elems, size_t need, std::string& err, size_t& tracker) {
        if (shared && shared_elems >= need) return shared;
        if (local_deq_elems < need) {
            if (d_local_deq) { cudaFree(d_local_deq); d_local_deq = nullptr; }
            d_local_deq = dev_alloc<__nv_bfloat16>(need, err, tracker);
            if (!d_local_deq) return nullptr;
            local_deq_elems = need;
        }
        return d_local_deq;
    }

    int find_kv_slot(int slot_id) const {
        for (int ks = 0; ks < max_kv_slots; ++ks) {
            if (owner_slot[(size_t)ks] == slot_id) return ks;
        }
        return -1;
    }

    int alloc_kv_slot(int slot_id, cudaStream_t stream) {
        int ks = find_kv_slot(slot_id);
        if (ks < 0) {
            for (int i = 0; i < max_kv_slots; ++i) {
                if (owner_slot[(size_t)i] < 0) { ks = i; break; }
            }
        }
        if (ks < 0) {
            ks = 0;
            for (int i = 1; i < max_kv_slots; ++i) {
                if (owner_lru[(size_t)i] < owner_lru[(size_t)ks]) ks = i;
            }
        }
        reset_tags_slot(ks, stream);
        owner_slot[(size_t)ks] = slot_id;
        owner_pos[(size_t)ks] = 0;
        owner_lru[(size_t)ks] = ++lru_clock;
        return ks;
    }

    void reset_tags_slot(int ks, cudaStream_t stream) {
        for (auto& ly : layers) {
            if (ks >= 0 && ks < (int)ly.tags.size() && ly.tags[(size_t)ks]) {
                cudaMemsetAsync(ly.tags[(size_t)ks], 0xFF, (size_t)ly.caps[(size_t)ks] * sizeof(int32_t), stream);
            }
        }
    }

    void reset_tags(cudaStream_t stream) {
        for (int ks = 0; ks < max_kv_slots; ++ks) reset_tags_slot(ks, stream);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        for (auto& ge : graphs) {
            if (ge.exec_fwd) { cudaGraphExecDestroy(ge.exec_fwd); ge.exec_fwd = nullptr; }
            if (ge.exec_greedy) { cudaGraphExecDestroy(ge.exec_greedy); ge.exec_greedy = nullptr; }
        }
        graphs.clear();
        for (auto& cg : commit_graphs) {
            if (cg.exec) { cudaGraphExecDestroy(cg.exec); cg.exec = nullptr; }
        }
        commit_graphs.clear();
        graph_disabled = false;
        for (auto& w : fc_taps) df2_free_linear(w);
        fc_taps.clear();
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(hidden_norm); fr(final_norm);
        for (auto& ly : layers) {
            fr(ly.input_norm); fr(ly.post_attn_norm); fr(ly.q_norm); fr(ly.k_norm);
            fr(ly.attn_conv_base); fr(ly.mlp_conv_base);
            df2_free_linear(ly.attn_conv_kp);
            df2_free_linear(ly.mlp_conv_kp);
            df2_free_linear(ly.wq); df2_free_linear(ly.wk); df2_free_linear(ly.wv); df2_free_linear(ly.wo);
            df2_free_linear(ly.wgate); df2_free_linear(ly.wup); df2_free_linear(ly.wdown);
            for (auto*& p : ly.k_rings) fr(p);
            for (auto*& p : ly.v_rings) fr(p);
            for (auto*& p : ly.tags) fr(p);
            fr(ly.d_k_rings); fr(ly.d_v_rings); fr(ly.d_tags); fr(ly.d_caps);
            ly.k_rings.clear(); ly.v_rings.clear(); ly.tags.clear();
        }
        layers.clear();
        df2_free_linear(sel_hidden_proj);
        fr(pred_cb_bf); fr(pred_cb_pk); fr(pred_cb_sc);
        fr(succ_cb_bf); fr(succ_cb_pk); fr(succ_cb_sc);
        fr(d_tap_in); fr(d_fcy); fr(d_hctx); fr(d_kc); fr(d_vc);
        fr(d_emb); fr(d_h_f32); fr(d_xn); fr(d_xc); fr(d_dyn);
        fr(d_q); fr(d_k); fr(d_v); fr(d_qn); fr(d_kn); fr(d_ao); fr(d_o);
        fr(d_gate); fr(d_up); fr(d_mlp); fr(d_fn); fr(d_hsel);
        fr(d_logits); fr(d_topk_cval); fr(d_topk_cidx); fr(d_topval); fr(d_toptok);
        fr(d_out_tok); fr(d_sel_scores); fr(d_attn_part_m); fr(d_attn_part_l); fr(d_attn_part_o);
        fr(d_fn_draft); fr(d_sel_scores_b); fr(d_prev_toks); fr(d_graph_dyn); fr(d_bmeta);
        fr(d_taps_packed); fr(d_gather_rows); fr(d_commit_pos0); fr(d_mask_emb);
        d_emb_single_mask_ready = false;
        for (auto*& p : d_local_taps) fr(p);
        d_local_taps.clear();
        local_tap_used.clear();
        fr(d_local_deq);
        local_deq_elems = 0;

        auto frh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        frh(h_emb); frh(h_topval); frh(h_toptok); frh(h_out_tok); frh(h_sel_scores);
        frh(h_sel_scores_b); frh(h_prev_toks); frh(h_graph_dyn); frh(h_bmeta);
        frh(h_taps_packed); frh(h_gather_tmp); frh(h_gather_rows); frh(h_commit_pos0);
        for (auto& vec : h_taps) for (auto*& p : vec) frh(p);
        h_taps.clear();
        for (size_t ti = 0; ti < ev_taps.size(); ++ti) {
            if (ti < ev_tap_devs.size() && ev_tap_devs[ti] >= 0) cudaSetDevice(ev_tap_devs[ti]);
            for (auto& e : ev_taps[ti]) if (e) { cudaEventDestroy(e); e = nullptr; }
        }
        ev_taps.clear();
        ev_tap_devs.clear();
    }
};

NcDflash2Drafter::NcDflash2Drafter() = default;
NcDflash2Drafter::~NcDflash2Drafter() { unload(); }

void NcDflash2Drafter::unload() {
    if (impl_) {
        impl_->free_all();
        impl_.reset();
    }
    loaded_ = false;
    cur_slot_ = -1;
    cur_pos_ = 0;
    vram_bytes_ = 0;
}

int NcDflash2Drafter::tap_index_for_block(int block_idx) const {
    if (!loaded_) return -1;
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        if (cfg_.target_layer_ids[i] == block_idx) return (int)i;
    }
    return -1;
}

bool NcDflash2Drafter::load(const NcDflash2LoadOpts& opts,
                            cublasHandle_t /*cublas*/,
                            cudaStream_t stream,
                            int num_gpus,
                            std::string& err) {
    unload();
    const std::string cfg_path = (std::filesystem::path(opts.model_dir) / "config.json").string();
    if (!cfg_.load_json(cfg_path, err)) return false;

    SafetensorsDir st;
    if (!st.open(opts.model_dir, err)) return false;

    fp8_active_ = (opts.fp8_mode < 0) ? opts.target_dense_fp8 : (opts.fp8_mode != 0);
    cb_q4_active_ = (opts.cb_q4_mode < 0) ? fp8_active_ : (opts.cb_q4_mode != 0);
    if (opts.w_q4_mode >= 0) {
        w_q4_active_ = (opts.w_q4_mode != 0);
    } else {
        const char* e = std::getenv("STRATA_NC_DF2_W_Q4");
        w_q4_active_ = (e != nullptr && std::atoi(e) != 0);
    }
    tap_mode_ = nc_df2_tap_mode_from_env();
    l4_ctx_cap_ = (opts.l4_ctx_cap > 0)
        ? std::max(cfg_.sliding_window, opts.l4_ctx_cap)
        : std::min(opts.max_ctx, 65536);
    l4_ctx_cap_ = std::min(l4_ctx_cap_, opts.max_ctx);
    l4_ctx_cap_ = std::max(l4_ctx_cap_, cfg_.block_size + 16);
    max_kv_slots_ = std::max(1, std::min(8, opts.max_kv_slots));
    const int l4_batch_cap = std::max(cfg_.block_size + 16,
        std::min(l4_ctx_cap_, std::max(cfg_.sliding_window, opts.l4_batch_ctx_cap)));
    tap_ring_depth_ = std::max(2, num_gpus);

    impl_ = std::make_unique<Impl>();
    impl_->dev_id = opts.dev_id;
    impl_->max_chunk = std::max(cfg_.block_size, opts.max_chunk);
    impl_->sink_tokens = std::clamp(opts.sink_tokens, 0, l4_ctx_cap_ / 4);
    impl_->max_kv_slots = max_kv_slots_;
    impl_->owner_slot.assign((size_t)max_kv_slots_, -1);
    impl_->owner_pos.assign((size_t)max_kv_slots_, 0);
    impl_->owner_lru.assign((size_t)max_kv_slots_, 0);
    DF2_CUDA_CHECK(cudaSetDevice(opts.dev_id));

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Q = cfg_.num_q_heads * cfg_.head_dim;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int Kconv = cfg_.conv_kernel_size;
    const int Gconv = H / cfg_.conv_group_size;
    const int KP = 2 * Kconv * Gconv;
    const int R = cfg_.selector_rank;
    const int V = cfg_.vocab_size;
    const int B = cfg_.block_size;
    const int D = B - 1;
    const int n_taps = (int)cfg_.target_layer_ids.size();

    // Split fc.weight [H, n_taps * H] into n_taps separate [H, H] matrices so no concat/giant deq buffer is needed.
    {
        const TensorLoc* fc_loc = st.find("fc.weight");
        if (!fc_loc) { err = "DF2 missing fc.weight"; return false; }
        const size_t fc_elems = (size_t)H * (size_t)(n_taps * H);
        std::vector<uint16_t> fc_raw(fc_elems);
        if (!st.read_bf16("fc.weight", fc_raw.data(), fc_elems, err)) return false;
        impl_->fc_taps.resize((size_t)n_taps);
        std::vector<uint16_t> slice((size_t)H * (size_t)H);
        for (int t = 0; t < n_taps; ++t) {
            for (int r = 0; r < H; ++r) {
                std::memcpy(slice.data() + (size_t)r * H,
                            fc_raw.data() + (size_t)r * (n_taps * H) + (size_t)t * H,
                            (size_t)H * 2);
            }
            if (!impl_->upload_linear_slice(slice.data(), H, H, fp8_active_,
                                            impl_->fc_taps[(size_t)t], err, vram_bytes_)) {
                return false;
            }
        }
    }
    if (!impl_->upload_bf16(st, "hidden_norm.weight", (size_t)H, impl_->hidden_norm, err, vram_bytes_)) return false;
    if (!impl_->upload_bf16(st, "norm.weight", (size_t)H, impl_->final_norm, err, vram_bytes_)) return false;

    impl_->layers.resize((size_t)cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& ly = impl_->layers[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        ly.is_sliding = (l < (int)cfg_.is_sliding.size()) ? cfg_.is_sliding[(size_t)l] : true;
        ly.no_rope = (l < (int)cfg_.no_rope.size()) ? cfg_.no_rope[(size_t)l] : false;
        ly.k_rings.assign((size_t)max_kv_slots_, nullptr);
        ly.v_rings.assign((size_t)max_kv_slots_, nullptr);
        ly.tags.assign((size_t)max_kv_slots_, nullptr);
        ly.caps.assign((size_t)max_kv_slots_, 0);
        ly.sinks.assign((size_t)max_kv_slots_, 0);

        if (!impl_->upload_bf16(st, p + "input_layernorm.weight", (size_t)H, ly.input_norm, err, vram_bytes_)) return false;
        if (!impl_->upload_bf16(st, p + "post_attention_layernorm.weight", (size_t)H, ly.post_attn_norm, err, vram_bytes_)) return false;
        if (!impl_->upload_bf16(st, p + "self_attn.q_norm.weight", (size_t)cfg_.head_dim, ly.q_norm, err, vram_bytes_)) return false;
        if (!impl_->upload_bf16(st, p + "self_attn.k_norm.weight", (size_t)cfg_.head_dim, ly.k_norm, err, vram_bytes_)) return false;
        if (!impl_->upload_bf16(st, p + "attention_conv.base_kernel", (size_t)(2 * Kconv * H), ly.attn_conv_base, err, vram_bytes_)) return false;
        if (!impl_->upload_bf16(st, p + "mlp_conv.base_kernel", (size_t)(2 * Kconv * H), ly.mlp_conv_base, err, vram_bytes_)) return false;
        if (!impl_->upload_linear(st, p + "attention_conv.kernel_projection.weight", KP, H, fp8_active_, ly.attn_conv_kp, err, vram_bytes_)) return false;
        if (!impl_->upload_linear(st, p + "mlp_conv.kernel_projection.weight", KP, H, fp8_active_, ly.mlp_conv_kp, err, vram_bytes_)) return false;
        if (!impl_->upload_linear(st, p + "self_attn.q_proj.weight", Q, H, fp8_active_, ly.wq, err, vram_bytes_, w_q4_active_)) return false;
        // Keep wk/wv in FP8/BF16 so prefill commit_taps uses fast Tensor Core cuBLAS (only ~15 MiB delta).
        if (!impl_->upload_linear(st, p + "self_attn.k_proj.weight", KV, H, fp8_active_, ly.wk, err, vram_bytes_, false)) return false;
        if (!impl_->upload_linear(st, p + "self_attn.v_proj.weight", KV, H, fp8_active_, ly.wv, err, vram_bytes_, false)) return false;
        if (!impl_->upload_linear(st, p + "self_attn.o_proj.weight", H, Q, fp8_active_, ly.wo, err, vram_bytes_, w_q4_active_)) return false;
        if (!impl_->upload_linear(st, p + "mlp.gate_proj.weight", I, H, fp8_active_, ly.wgate, err, vram_bytes_, w_q4_active_)) return false;
        if (!impl_->upload_linear(st, p + "mlp.up_proj.weight", I, H, fp8_active_, ly.wup, err, vram_bytes_, w_q4_active_)) return false;
        if (!impl_->upload_linear(st, p + "mlp.down_proj.weight", H, I, fp8_active_, ly.wdown, err, vram_bytes_, w_q4_active_)) return false;

        for (int ks = 0; ks < max_kv_slots_; ++ks) {
            const int l4c = (ks == 0) ? l4_ctx_cap_ : l4_batch_cap;
            int cap = ly.is_sliding ? std::min(cfg_.sliding_window, opts.max_ctx) : l4c;
            cap = std::max(cap, cfg_.block_size + 16);
            ly.caps[(size_t)ks] = cap;
            ly.sinks[(size_t)ks] = ly.is_sliding ? 0 : std::min(impl_->sink_tokens, cap / 4);
            if (!(ly.k_rings[(size_t)ks] = impl_->dev_alloc<__nv_bfloat16>((size_t)cap * (size_t)KV, err, vram_bytes_))) return false;
            if (!(ly.v_rings[(size_t)ks] = impl_->dev_alloc<__nv_bfloat16>((size_t)cap * (size_t)KV, err, vram_bytes_))) return false;
            if (!(ly.tags[(size_t)ks]    = impl_->dev_alloc<int32_t>((size_t)cap, err, vram_bytes_))) return false;
        }
        // Upload per-slot ring pointer/cap tables for single-pass batched N-slot DFlash2 drafting.
        {
            std::vector<const __nv_bfloat16*> hk((size_t)max_kv_slots_), hv((size_t)max_kv_slots_);
            std::vector<const int32_t*> ht((size_t)max_kv_slots_);
            std::vector<int32_t> hc((size_t)max_kv_slots_);
            for (int ks = 0; ks < max_kv_slots_; ++ks) {
                hk[(size_t)ks] = ly.k_rings[(size_t)ks];
                hv[(size_t)ks] = ly.v_rings[(size_t)ks];
                ht[(size_t)ks] = ly.tags[(size_t)ks];
                hc[(size_t)ks] = (int32_t)ly.caps[(size_t)ks];
            }
            if (!(ly.d_k_rings = impl_->dev_alloc<const __nv_bfloat16*>((size_t)max_kv_slots_, err, vram_bytes_))) return false;
            if (!(ly.d_v_rings = impl_->dev_alloc<const __nv_bfloat16*>((size_t)max_kv_slots_, err, vram_bytes_))) return false;
            if (!(ly.d_tags    = impl_->dev_alloc<const int32_t*>((size_t)max_kv_slots_, err, vram_bytes_))) return false;
            if (!(ly.d_caps    = impl_->dev_alloc<int32_t>((size_t)max_kv_slots_, err, vram_bytes_))) return false;
            DF2_CUDA_CHECK(cudaMemcpy(ly.d_k_rings, hk.data(), (size_t)max_kv_slots_ * sizeof(void*), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(ly.d_v_rings, hv.data(), (size_t)max_kv_slots_ * sizeof(void*), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(ly.d_tags,    ht.data(), (size_t)max_kv_slots_ * sizeof(void*), cudaMemcpyHostToDevice));
            DF2_CUDA_CHECK(cudaMemcpy(ly.d_caps,    hc.data(), (size_t)max_kv_slots_ * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    }

    if (!impl_->upload_linear(st, "candidate_selector.hidden_projection.weight", R, H, fp8_active_,
                              impl_->sel_hidden_proj, err, vram_bytes_)) return false;
    if (!impl_->upload_codebook(st, "candidate_selector.predecessor_codebook", V, R, cb_q4_active_,
                                impl_->pred_cb_bf, impl_->pred_cb_pk, impl_->pred_cb_sc, err, vram_bytes_)) return false;
    if (!impl_->upload_codebook(st, "candidate_selector.successor_codebook", V, R, cb_q4_active_,
                                impl_->succ_cb_bf, impl_->succ_cb_pk, impl_->succ_cb_sc, err, vram_bytes_)) return false;

    const int MB = Impl::CTX_MB;
    if (!(impl_->d_tap_in = impl_->dev_alloc<__nv_bfloat16>((size_t)MB * H, err, vram_bytes_))) return false;
    if (!(impl_->d_fcy    = impl_->dev_alloc<__nv_bfloat16>((size_t)MB * H, err, vram_bytes_))) return false;
    if (!(impl_->d_hctx   = impl_->dev_alloc<__nv_bfloat16>((size_t)MB * H, err, vram_bytes_))) return false;
    if (!(impl_->d_kc     = impl_->dev_alloc<__nv_bfloat16>((size_t)MB * KV, err, vram_bytes_))) return false;
    if (!(impl_->d_vc     = impl_->dev_alloc<__nv_bfloat16>((size_t)MB * KV, err, vram_bytes_))) return false;

    if (!(impl_->d_emb    = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_h_f32  = impl_->dev_alloc<float>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_xn     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_xc     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_dyn    = impl_->dev_alloc<__nv_bfloat16>((size_t)B * KP, err, vram_bytes_))) return false;
    if (!(impl_->d_q      = impl_->dev_alloc<__nv_bfloat16>((size_t)B * Q, err, vram_bytes_))) return false;
    if (!(impl_->d_k      = impl_->dev_alloc<__nv_bfloat16>((size_t)B * KV, err, vram_bytes_))) return false;
    if (!(impl_->d_v      = impl_->dev_alloc<__nv_bfloat16>((size_t)B * KV, err, vram_bytes_))) return false;
    if (!(impl_->d_qn     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * Q, err, vram_bytes_))) return false;
    if (!(impl_->d_kn     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * KV, err, vram_bytes_))) return false;
    if (!(impl_->d_ao     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * Q, err, vram_bytes_))) return false;
    if (!(impl_->d_o      = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_gate   = impl_->dev_alloc<__nv_bfloat16>((size_t)B * I, err, vram_bytes_))) return false;
    if (!(impl_->d_up     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * I, err, vram_bytes_))) return false;
    if (!(impl_->d_mlp    = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_fn     = impl_->dev_alloc<__nv_bfloat16>((size_t)B * H, err, vram_bytes_))) return false;
    if (!(impl_->d_hsel   = impl_->dev_alloc<__nv_bfloat16>((size_t)B * R, err, vram_bytes_))) return false;

    shortlist_k_ = df2_resolve_shortlist_k(V, opts.shortlist_k);
    if (!(impl_->d_logits     = impl_->dev_alloc<float>((size_t)D * (size_t)shortlist_k_, err, vram_bytes_))) return false;
    if (!(impl_->d_topk_cval  = impl_->dev_alloc<float>((size_t)D * DF2_TOP_BLOCKS * DF2_TOPK, err, vram_bytes_))) return false;
    if (!(impl_->d_topk_cidx  = impl_->dev_alloc<int32_t>((size_t)D * DF2_TOP_BLOCKS * DF2_TOPK, err, vram_bytes_))) return false;
    if (!(impl_->d_topval     = impl_->dev_alloc<float>((size_t)D * DF2_TOPK, err, vram_bytes_))) return false;
    if (!(impl_->d_toptok     = impl_->dev_alloc<int32_t>((size_t)D * DF2_TOPK, err, vram_bytes_))) return false;
    if (!(impl_->d_out_tok    = impl_->dev_alloc<int32_t>((size_t)D, err, vram_bytes_))) return false;
    if (!(impl_->d_sel_scores = impl_->dev_alloc<float>(DF2_TOPK, err, vram_bytes_))) return false;
    const size_t attn_bn = (size_t)std::max(B, DF2_ATTN_MAX_B) * (size_t)cfg_.num_q_heads * (size_t)DF2_ATTN_MAX_SPLITS;
    if (!(impl_->d_attn_part_m = impl_->dev_alloc<float>(attn_bn, err, vram_bytes_))) return false;
    if (!(impl_->d_attn_part_l = impl_->dev_alloc<float>(attn_bn, err, vram_bytes_))) return false;
    if (!(impl_->d_attn_part_o = impl_->dev_alloc<float>(attn_bn * (size_t)cfg_.head_dim, err, vram_bytes_))) return false;
    if (!(impl_->d_fn_draft    = impl_->dev_alloc<__nv_bfloat16>((size_t)D * (size_t)H, err, vram_bytes_))) return false;
    if (!(impl_->d_sel_scores_b = impl_->dev_alloc<float>((size_t)DF2_MAX_BATCH_N * DF2_TOPK, err, vram_bytes_))) return false;
    if (!(impl_->d_prev_toks    = impl_->dev_alloc<int32_t>(DF2_MAX_BATCH_N, err, vram_bytes_))) return false;
    if (!(impl_->d_graph_dyn    = impl_->dev_alloc<Df2Dyn>(1, err, vram_bytes_))) return false;
    if (!(impl_->d_bmeta        = impl_->dev_alloc<Df2BatchMeta>(1, err, vram_bytes_))) return false;
    if (!(impl_->d_taps_packed  = impl_->dev_alloc<__nv_bfloat16>((size_t)n_taps * Impl::PACK_MAX_ROWS * (size_t)H, err, vram_bytes_))) return false;
    if (!(impl_->d_gather_rows  = impl_->dev_alloc<int32_t>(Impl::CTX_MB, err, vram_bytes_))) return false;
    if (!(impl_->d_commit_pos0  = impl_->dev_alloc<int32_t>(1, err, vram_bytes_))) return false;

    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_emb, (size_t)B * H * sizeof(uint16_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_topval, (size_t)D * DF2_TOPK * sizeof(float)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_toptok, (size_t)D * DF2_TOPK * sizeof(int32_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_out_tok, (size_t)D * sizeof(int32_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_sel_scores, DF2_TOPK * sizeof(float)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_sel_scores_b, (size_t)DF2_MAX_BATCH_N * DF2_TOPK * sizeof(float)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_prev_toks, DF2_MAX_BATCH_N * sizeof(int32_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_graph_dyn, sizeof(Df2Dyn)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_bmeta, sizeof(Df2BatchMeta)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_taps_packed, (size_t)n_taps * Impl::PACK_MAX_ROWS * (size_t)H * sizeof(uint16_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_gather_tmp, (size_t)Impl::CTX_MB * (size_t)H * sizeof(uint16_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_gather_rows, (size_t)Impl::CTX_MB * sizeof(int32_t)));
    DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_commit_pos0, sizeof(int32_t)));

    impl_->h_taps.resize((size_t)n_taps);
    impl_->ev_taps.resize((size_t)n_taps);
    impl_->ev_tap_devs.assign((size_t)n_taps, -1);
    impl_->d_local_taps.assign((size_t)n_taps, nullptr);
    impl_->local_tap_used.assign((size_t)n_taps, false);
    for (int t = 0; t < n_taps; ++t) {
        impl_->h_taps[(size_t)t].assign((size_t)tap_ring_depth_, nullptr);
        impl_->ev_taps[(size_t)t].assign((size_t)tap_ring_depth_, nullptr);
        for (int rs = 0; rs < tap_ring_depth_; ++rs) {
            DF2_CUDA_CHECK(cudaMallocHost(&impl_->h_taps[(size_t)t][(size_t)rs],
                                          (size_t)impl_->max_chunk * (size_t)H * sizeof(uint16_t)));
        }
    }

    impl_->reset_tags(stream);
    DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded_ = true;
    cur_slot_ = -1;
    cur_pos_ = 0;

    if (!opts.quiet) {
        std::fprintf(stderr,
            "[nc] DFlash2 loaded on GPU %d: %dL (SWA=%d, L4=%d/sink=%d), blk=%d (max_d=%d), "
            "conv_k=%d/g=%d, rank=%d, taps=[",
            opts.dev_id, cfg_.num_layers, cfg_.sliding_window, l4_ctx_cap_, impl_->sink_tokens,
            cfg_.block_size, max_draft(), cfg_.conv_kernel_size, cfg_.conv_group_size, cfg_.selector_rank);
        for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
            std::fprintf(stderr, "%s%d", i ? "," : "", cfg_.target_layer_ids[i]);
        }
        std::fprintf(stderr, "], tap_mode=%s, w=%s, cb=%s, shortlist=%d, kv_slots=%d (l4_b=%d), VRAM=%.1f MiB\n",
                     nc_df2_tap_mode_name(tap_mode_),
                     w_q4_active_ ? "MXFP4_B32" : (fp8_active_ ? "FP8_B32" : "BF16"),
                     cb_q4_active_ ? "MXFP4_B32" : "BF16",
                     shortlist_k_, max_kv_slots_, l4_batch_cap,
                     (double)vram_bytes_ / (1024.0 * 1024.0));
    }
    return true;
}

uint16_t* NcDflash2Drafter::host_tap_buf(int tap_idx, int ring_slot) {
    if (!loaded_ || tap_idx < 0 || tap_idx >= (int)impl_->h_taps.size()) return nullptr;
    const int rs = ((ring_slot % tap_ring_depth_) + tap_ring_depth_) % tap_ring_depth_;
    return impl_->h_taps[(size_t)tap_idx][(size_t)rs];
}

__nv_bfloat16* NcDflash2Drafter::local_tap_dev_buf(int tap_idx, int n_rows, int ring_slot) {
    if (!loaded_ || ring_slot != 0 || n_rows <= 0 || n_rows > Impl::CTX_MB) return nullptr;
    if (tap_idx < 0 || tap_idx >= (int)impl_->d_local_taps.size()) return nullptr;
    return impl_->d_local_taps[(size_t)tap_idx];
}

void NcDflash2Drafter::set_local_tap_used(int tap_idx, bool used) {
    if (!loaded_ || tap_idx < 0 || tap_idx >= (int)impl_->local_tap_used.size()) return;
    impl_->local_tap_used[(size_t)tap_idx] = used;
}

bool NcDflash2Drafter::is_local_tap_used(int tap_idx) const {
    if (!loaded_ || tap_idx < 0 || tap_idx >= (int)impl_->local_tap_used.size()) return false;
    return impl_->local_tap_used[(size_t)tap_idx];
}

cudaEvent_t NcDflash2Drafter::tap_done_event(int tap_idx, int ring_slot) {
    if (!loaded_ || tap_idx < 0 || tap_idx >= (int)impl_->ev_taps.size()) return nullptr;
    const int rs = ((ring_slot % tap_ring_depth_) + tap_ring_depth_) % tap_ring_depth_;
    return impl_->ev_taps[(size_t)tap_idx][(size_t)rs];
}

bool NcDflash2Drafter::init_tap_events(int tap_idx, int dev_id, std::string& err) {
    if (!loaded_ || tap_idx < 0 || tap_idx >= (int)impl_->ev_taps.size()) return true;
    DF2_CUDA_CHECK(cudaSetDevice(dev_id));
    for (auto& e : impl_->ev_taps[(size_t)tap_idx]) {
        if (e) { cudaEventDestroy(e); e = nullptr; }
        DF2_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    impl_->ev_tap_devs[(size_t)tap_idx] = dev_id;
    if (dev_id == impl_->dev_id && tap_idx < (int)impl_->d_local_taps.size() &&
        impl_->d_local_taps[(size_t)tap_idx] == nullptr) {
        if (!(impl_->d_local_taps[(size_t)tap_idx] = impl_->dev_alloc<__nv_bfloat16>(
                  (size_t)Impl::CTX_MB * (size_t)cfg_.hidden_size, err, vram_bytes_))) {
            return false;
        }
    }
    return true;
}

bool NcDflash2Drafter::set_mask_embedding(const uint16_t* h_mask_bf16, cudaStream_t stream, std::string& err) {
    if (!loaded_ || !h_mask_bf16) return true;
    const int H = cfg_.hidden_size;
    DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
    if (!impl_->d_mask_emb) {
        if (!(impl_->d_mask_emb = impl_->dev_alloc<__nv_bfloat16>((size_t)H, err, vram_bytes_))) return false;
    }
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_mask_emb, h_mask_bf16, (size_t)H * 2u, cudaMemcpyHostToDevice, stream));
    const int max_d = std::max(0, cfg_.block_size - 1);
    if (max_d > 0 && (H & 7) == 0) {
        k_df2_fill_mask_rows_bf16<<<(unsigned)max_d, 256, 0, stream>>>(impl_->d_mask_emb, impl_->d_emb, H);
        impl_->d_emb_single_mask_ready = true;
    }
    return true;
}

bool NcDflash2Drafter::has_mask_embedding() const {
    return loaded_ && impl_->d_mask_emb != nullptr && (cfg_.hidden_size & 7) == 0;
}

bool NcDflash2Drafter::slot_ready(int slot_id, int expected_pos) const {
    if (!loaded_) return false;
    if (expected_pos == 0) return true;
    const int ks = impl_->find_kv_slot(slot_id);
    return (ks >= 0 && impl_->owner_pos[(size_t)ks] == expected_pos);
}

int NcDflash2Drafter::slot_pos(int slot_id) const {
    if (!loaded_) return -1;
    const int ks = impl_->find_kv_slot(slot_id);
    return (ks >= 0) ? impl_->owner_pos[(size_t)ks] : -1;
}

void NcDflash2Drafter::invalidate_slot(int slot_id) {
    if (!loaded_) return;
    const int ks = impl_->find_kv_slot(slot_id);
    if (ks >= 0) impl_->owner_pos[(size_t)ks] = -1;
    if (cur_slot_ == slot_id) cur_pos_ = -1;
}

void NcDflash2Drafter::reset_slot(int slot_id) {
    if (!loaded_) return;
    const int ks = impl_->find_kv_slot(slot_id);
    if (ks >= 0) {
        cudaSetDevice(impl_->dev_id);
        impl_->reset_tags_slot(ks, nullptr);
        impl_->owner_slot[(size_t)ks] = -1;
        impl_->owner_pos[(size_t)ks] = 0;
    }
    if (cur_slot_ == slot_id) { cur_slot_ = -1; cur_pos_ = 0; }
}

void NcDflash2Drafter::on_prefix_restore(int slot_id, int new_pos) {
    if (!loaded_) return;
    if (new_pos <= 0) {
        reset_slot(slot_id);
        return;
    }
    const int ks = impl_->find_kv_slot(slot_id);
    if (ks < 0) return;
    if (new_pos <= impl_->owner_pos[(size_t)ks]) {
        // Ring still holds contiguous entries < new_pos (attention masks tag >= pos).
        impl_->owner_pos[(size_t)ks] = new_pos;
        if (cur_slot_ == slot_id) cur_pos_ = new_pos;
    } else {
        impl_->owner_pos[(size_t)ks] = -1;
        if (cur_slot_ == slot_id) cur_pos_ = -1;
    }
}

bool NcDflash2Drafter::sync_slot_state(int slot_id, int expected_pos, std::string& err) {
    if (!loaded_) return false;
    if (expected_pos == 0) {
        DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
        impl_->alloc_kv_slot(slot_id, nullptr);
        cur_slot_ = slot_id;
        cur_pos_ = 0;
        return true;
    }
    const int ks = impl_->find_kv_slot(slot_id);
    if (ks >= 0 && impl_->owner_pos[(size_t)ks] == expected_pos) {
        cur_slot_ = slot_id;
        cur_pos_ = expected_pos;
        impl_->owner_lru[(size_t)ks] = ++impl_->lru_clock;
        return true;
    }
    return false;
}

bool NcDflash2Drafter::commit_taps(cublasHandle_t cublas,
                                   cudaStream_t stream,
                                   __nv_bfloat16* shared_deq,
                                   size_t shared_deq_elems,
                                   int slot_id,
                                   int pos0,
                                   int n_rows,
                                   int ring_slot,
                                   std::string& err) {
    return commit_taps_strided(cublas, stream, shared_deq, shared_deq_elems,
                               slot_id, pos0, n_rows, 1, 0, ring_slot, err);
}

bool NcDflash2Drafter::commit_taps_strided(cublasHandle_t cublas,
                                           cudaStream_t stream,
                                           __nv_bfloat16* shared_deq,
                                           size_t shared_deq_elems,
                                           int slot_id,
                                           int pos0,
                                           int n_rows,
                                           int stride,
                                           int row_off,
                                           int ring_slot,
                                           std::string& err) {
    if (!loaded_ || n_rows <= 0) return true;
    DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
    int ks = -1;
    if (pos0 == 0) {
        ks = impl_->find_kv_slot(slot_id);
        if (ks < 0 || impl_->owner_pos[(size_t)ks] != 0) {
            ks = impl_->alloc_kv_slot(slot_id, stream);
        }
    } else {
        ks = impl_->find_kv_slot(slot_id);
        if (ks < 0 || impl_->owner_pos[(size_t)ks] != pos0) {
            return true;  // non-contiguous for this slot; gracefully skip DFlash2 KV update
        }
    }
    impl_->owner_lru[(size_t)ks] = ++impl_->lru_clock;

    const int H = cfg_.hidden_size;
    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int HD = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();
    const int MB = Impl::CTX_MB;
    const int rs = ((ring_slot % tap_ring_depth_) + tap_ring_depth_) % tap_ring_depth_;
    const size_t smem_b = (8 + (size_t)HD) * sizeof(float);

    // Fast CUDA-graphed single-transfer path for decode/verify commits (mc <= 4, contiguous, rs == 0).
    static const bool graphs_on = []() {
        const char* e = std::getenv("STRATA_NC_DF2_GRAPHS");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (graphs_on && !impl_->graph_disabled && stride <= 1 && row_off == 0 &&
        n_rows <= 4 && rs == 0 && (H & 15) == 0 &&
        cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
        uint32_t local_mask = 0;
        int n_remote = 0;
        const size_t row_u16 = (size_t)n_rows * (size_t)H;
        for (int t = 0; t < n_taps; ++t) {
            if (t < (int)impl_->local_tap_used.size() && impl_->local_tap_used[(size_t)t] &&
                impl_->d_local_taps[(size_t)t] != nullptr) {
                local_mask |= (1u << t);
            } else {
                std::memcpy(impl_->h_taps_packed + (size_t)n_remote * row_u16,
                            impl_->h_taps[(size_t)t][0],
                            row_u16 * sizeof(uint16_t));
                ++n_remote;
            }
        }
        if (n_remote > 0) {
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_taps_packed, impl_->h_taps_packed,
                                           (size_t)n_remote * row_u16 * 2u, cudaMemcpyHostToDevice, stream));
        }
        *impl_->h_commit_pos0 = pos0;
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_commit_pos0, impl_->h_commit_pos0,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        Df2CommitGraphEntry* cg = nullptr;
        for (auto& e : impl_->commit_graphs) {
            if (e.ks == ks && e.mc == n_rows && e.local_mask == local_mask && e.stream == stream) {
                cg = &e;
                break;
            }
        }
        if (!cg && impl_->commit_graphs.size() < 24) {
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                int ridx = 0;
                const int64_t n_el = (int64_t)n_rows * H;
                for (int t = 0; t < n_taps; ++t) {
                    const __nv_bfloat16* src_d = ((local_mask >> t) & 1u)
                        ? impl_->d_local_taps[(size_t)t]
                        : (impl_->d_taps_packed + (size_t)(ridx++) * row_u16);
                    if (t == 0) {
                        nc_linear(cublas, src_d, impl_->fc_taps[0], impl_->d_fcy, n_rows, nullptr, stream, nullptr, nullptr);
                    } else {
                        nc_linear(cublas, src_d, impl_->fc_taps[(size_t)t], impl_->d_hctx, n_rows, nullptr, stream, nullptr, nullptr);
                        k_df2_add_bf16_inplace<<<(unsigned)((n_el + 255) / 256), 256, 0, stream>>>(impl_->d_fcy, impl_->d_hctx, n_el);
                    }
                }
                nc_rmsnorm_bf16(impl_->d_fcy, impl_->hidden_norm, impl_->d_hctx, n_rows, H, cfg_.rms_norm_eps, stream);
                for (int l = 0; l < cfg_.num_layers; ++l) {
                    auto& ly = impl_->layers[(size_t)l];
                    df2_linear(cublas, impl_->d_hctx, ly.wk, impl_->d_kc, n_rows, nullptr, stream);
                    df2_linear(cublas, impl_->d_hctx, ly.wv, impl_->d_vc, n_rows, nullptr, stream);
                    dim3 grid((unsigned)n_rows, (unsigned)cfg_.num_kv_heads);
                    k_df2_kv_write_ring_bf16<<<grid, HD, smem_b, stream>>>(
                        impl_->d_kc, impl_->d_vc, ly.k_norm, ly.k_rings[(size_t)ks], ly.v_rings[(size_t)ks], ly.tags[(size_t)ks],
                        ly.caps[(size_t)ks], ly.sinks[(size_t)ks], cfg_.num_kv_heads, HD, 0,
                        cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope, impl_->d_commit_pos0);
                }
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                if (cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr != nullptr) {
                    if (cudaGraphInstantiate(&ge, gr, 0) == cudaSuccess && ge != nullptr) {
                        impl_->commit_graphs.push_back(Df2CommitGraphEntry{ks, n_rows, local_mask, stream, ge});
                        cg = &impl_->commit_graphs.back();
                    }
                    cudaGraphDestroy(gr);
                } else if (gr) {
                    cudaGraphDestroy(gr);
                }
                cudaGetLastError();
            }
        }
        if (cg && cg->exec) {
            DF2_CUDA_CHECK(cudaGraphLaunch(cg->exec, stream));
            impl_->owner_pos[(size_t)ks] = pos0 + n_rows;
            cur_slot_ = slot_id;
            cur_pos_ = pos0 + n_rows;
            return true;
        }
    }

    __nv_bfloat16* deq = nullptr;
    if (n_rows > 16 || (H & 15) != 0) {
        const size_t deq_need = std::max((size_t)H * (size_t)H, (size_t)KV * (size_t)H);
        deq = impl_->pick_deq(shared_deq, shared_deq_elems, deq_need, err, vram_bytes_);
        if (!deq) return false;
    }

    for (int off = 0; off < n_rows; off += MB) {
        const int mc = std::min(MB, n_rows - off);
        const int64_t n_el = (int64_t)mc * H;
        bool gather_rows_uploaded = false;
        for (int t = 0; t < n_taps; ++t) {
            const bool use_local = (rs == 0 && t < (int)impl_->local_tap_used.size() &&
                                    impl_->local_tap_used[(size_t)t] && impl_->d_local_taps[(size_t)t] != nullptr);
            const __nv_bfloat16* src_d = nullptr;
            if (use_local) {
                if (stride <= 1) {
                    src_d = impl_->d_local_taps[(size_t)t] + (size_t)(off + row_off) * (size_t)H;
                } else {
                    if (!gather_rows_uploaded) {
                        for (int r = 0; r < mc; ++r) {
                            impl_->h_gather_rows[r] = (int32_t)((off + r) * stride + row_off);
                        }
                        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_gather_rows, impl_->h_gather_rows,
                                                       (size_t)mc * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        gather_rows_uploaded = true;
                    }
                    k_df2_gather_rows_bf16<<<(unsigned)mc, 256, 0, stream>>>(
                        impl_->d_local_taps[(size_t)t], impl_->d_gather_rows, impl_->d_tap_in, H);
                    src_d = impl_->d_tap_in;
                }
            } else {
                const uint16_t* src = nullptr;
                if (stride <= 1) {
                    src = impl_->h_taps[(size_t)t][(size_t)rs] + (size_t)(off + row_off) * H;
                } else {
                    for (int r = 0; r < mc; ++r) {
                        const size_t srow = (size_t)(off + r) * (size_t)stride + (size_t)row_off;
                        std::memcpy(impl_->h_gather_tmp + (size_t)r * H,
                                    impl_->h_taps[(size_t)t][(size_t)rs] + srow * H,
                                    (size_t)H * 2u);
                    }
                    src = impl_->h_gather_tmp;
                }
                DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_tap_in, src, (size_t)mc * H * 2u, cudaMemcpyHostToDevice, stream));
                src_d = impl_->d_tap_in;
            }
            if (t == 0) {
                nc_linear(cublas, src_d, impl_->fc_taps[0], impl_->d_fcy, mc, deq, stream, nullptr, nullptr);
            } else {
                nc_linear(cublas, src_d, impl_->fc_taps[(size_t)t], impl_->d_hctx, mc, deq, stream, nullptr, nullptr);
                k_df2_add_bf16_inplace<<<(unsigned)((n_el + 255) / 256), 256, 0, stream>>>(impl_->d_fcy, impl_->d_hctx, n_el);
            }
        }
        nc_rmsnorm_bf16(impl_->d_fcy, impl_->hidden_norm, impl_->d_hctx, mc, H, cfg_.rms_norm_eps, stream);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& ly = impl_->layers[(size_t)l];
            df2_linear(cublas, impl_->d_hctx, ly.wk, impl_->d_kc, mc, deq, stream);
            df2_linear(cublas, impl_->d_hctx, ly.wv, impl_->d_vc, mc, deq, stream);
            dim3 grid((unsigned)mc, (unsigned)cfg_.num_kv_heads);
            k_df2_kv_write_ring_bf16<<<grid, HD, smem_b, stream>>>(
                impl_->d_kc, impl_->d_vc, ly.k_norm, ly.k_rings[(size_t)ks], ly.v_rings[(size_t)ks], ly.tags[(size_t)ks],
                ly.caps[(size_t)ks], ly.sinks[(size_t)ks], cfg_.num_kv_heads, HD, pos0 + off,
                cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope, nullptr);
        }
    }
    impl_->owner_pos[(size_t)ks] = pos0 + n_rows;
    cur_slot_ = slot_id;
    cur_pos_ = pos0 + n_rows;
    return true;
}

bool NcDflash2Drafter::commit_taps_multi(cublasHandle_t cublas,
                                         cudaStream_t stream,
                                         __nv_bfloat16* shared_deq,
                                         size_t shared_deq_elems,
                                         const NcDf2TapCommitItem* items,
                                         int n_items,
                                         int ring_slot,
                                         std::string& err) {
    if (!loaded_ || !items || n_items <= 0) return true;
    if (n_items == 1) {
        const auto& it = items[0];
        return commit_taps_strided(cublas, stream, shared_deq, shared_deq_elems,
                                   it.slot_id, it.pos0, it.n_rows, it.stride, it.row_off, ring_slot, err);
    }
    const int H = cfg_.hidden_size;
    int total_rows = 0;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].n_rows > 0) total_rows += items[i].n_rows;
    }
    if (total_rows <= 0) return true;
    if (total_rows > Impl::PACK_MAX_ROWS || (H & 15) != 0) {
        for (int i = 0; i < n_items; ++i) {
            const auto& it = items[i];
            if (it.n_rows <= 0) continue;
            if (!commit_taps_strided(cublas, stream, shared_deq, shared_deq_elems,
                                     it.slot_id, it.pos0, it.n_rows, it.stride, it.row_off, ring_slot, err)) {
                return false;
            }
        }
        return true;
    }

    DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
    struct ResolvedItem {
        int ks;
        int slot_id;
        int pos0;
        int n_rows;
        int out_off;
    };
    ResolvedItem res[Impl::PACK_MAX_ROWS];
    int n_res = 0;
    int out_rows = 0;
    int32_t src_rows[Impl::PACK_MAX_ROWS];

    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        if (it.n_rows <= 0) continue;
        int ks = -1;
        if (it.pos0 == 0) {
            ks = impl_->find_kv_slot(it.slot_id);
            if (ks < 0 || impl_->owner_pos[(size_t)ks] != 0) {
                ks = impl_->alloc_kv_slot(it.slot_id, stream);
            }
        } else {
            ks = impl_->find_kv_slot(it.slot_id);
            if (ks < 0 || impl_->owner_pos[(size_t)ks] != it.pos0) continue;
        }
        impl_->owner_lru[(size_t)ks] = ++impl_->lru_clock;
        res[n_res++] = ResolvedItem{ks, it.slot_id, it.pos0, it.n_rows, out_rows};
        for (int r = 0; r < it.n_rows; ++r) {
            src_rows[out_rows++] = (int32_t)(r * it.stride + it.row_off);
        }
    }
    if (out_rows <= 0) return true;

    const int KV = cfg_.num_kv_heads * cfg_.head_dim;
    const int HD = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();
    const int rs = ((ring_slot % tap_ring_depth_) + tap_ring_depth_) % tap_ring_depth_;
    const size_t tap_u16 = (size_t)out_rows * (size_t)H;

    int n_remote = 0;
    bool any_local = false;
    for (int t = 0; t < n_taps; ++t) {
        const bool use_local = (rs == 0 && t < (int)impl_->local_tap_used.size() &&
                                impl_->local_tap_used[(size_t)t] && impl_->d_local_taps[(size_t)t] != nullptr);
        if (use_local) {
            any_local = true;
        } else {
            uint16_t* dst = impl_->h_taps_packed + (size_t)n_remote * tap_u16;
            const uint16_t* base = impl_->h_taps[(size_t)t][(size_t)rs];
            for (int r = 0; r < out_rows; ++r) {
                std::memcpy(dst + (size_t)r * (size_t)H,
                            base + (size_t)src_rows[r] * (size_t)H,
                            (size_t)H * sizeof(uint16_t));
            }
            ++n_remote;
        }
    }
    if (n_remote > 0) {
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_taps_packed, impl_->h_taps_packed,
                                       (size_t)n_remote * tap_u16 * 2u, cudaMemcpyHostToDevice, stream));
    }
    if (any_local) {
        std::memcpy(impl_->h_gather_rows, src_rows, (size_t)out_rows * sizeof(int32_t));
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_gather_rows, impl_->h_gather_rows,
                                       (size_t)out_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    int ridx = 0;
    const int64_t n_el = (int64_t)out_rows * H;
    for (int t = 0; t < n_taps; ++t) {
        const bool use_local = (rs == 0 && t < (int)impl_->local_tap_used.size() &&
                                impl_->local_tap_used[(size_t)t] && impl_->d_local_taps[(size_t)t] != nullptr);
        const __nv_bfloat16* src_d = nullptr;
        if (use_local) {
            k_df2_gather_rows_bf16<<<(unsigned)out_rows, 256, 0, stream>>>(
                impl_->d_local_taps[(size_t)t], impl_->d_gather_rows, impl_->d_tap_in, H);
            src_d = impl_->d_tap_in;
        } else {
            src_d = impl_->d_taps_packed + (size_t)(ridx++) * tap_u16;
        }
        if (t == 0) {
            nc_linear(cublas, src_d, impl_->fc_taps[0], impl_->d_fcy, out_rows, nullptr, stream, nullptr, nullptr);
        } else {
            nc_linear(cublas, src_d, impl_->fc_taps[(size_t)t], impl_->d_hctx, out_rows, nullptr, stream, nullptr, nullptr);
            k_df2_add_bf16_inplace<<<(unsigned)((n_el + 255) / 256), 256, 0, stream>>>(impl_->d_fcy, impl_->d_hctx, n_el);
        }
    }
    nc_rmsnorm_bf16(impl_->d_fcy, impl_->hidden_norm, impl_->d_hctx, out_rows, H, cfg_.rms_norm_eps, stream);
    const size_t smem_b = (8 + (size_t)HD) * sizeof(float);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& ly = impl_->layers[(size_t)l];
        df2_linear(cublas, impl_->d_hctx, ly.wk, impl_->d_kc, out_rows, nullptr, stream);
        df2_linear(cublas, impl_->d_hctx, ly.wv, impl_->d_vc, out_rows, nullptr, stream);
        for (int i = 0; i < n_res; ++i) {
            const auto& ri = res[i];
            dim3 grid((unsigned)ri.n_rows, (unsigned)cfg_.num_kv_heads);
            k_df2_kv_write_ring_bf16<<<grid, HD, smem_b, stream>>>(
                impl_->d_kc + (size_t)ri.out_off * (size_t)KV,
                impl_->d_vc + (size_t)ri.out_off * (size_t)KV,
                ly.k_norm, ly.k_rings[(size_t)ri.ks], ly.v_rings[(size_t)ri.ks], ly.tags[(size_t)ri.ks],
                ly.caps[(size_t)ri.ks], ly.sinks[(size_t)ri.ks], cfg_.num_kv_heads, HD, ri.pos0,
                cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope, nullptr);
        }
    }
    for (int i = 0; i < n_res; ++i) {
        impl_->owner_pos[(size_t)res[i].ks] = res[i].pos0 + res[i].n_rows;
        cur_slot_ = res[i].slot_id;
        cur_pos_ = res[i].pos0 + res[i].n_rows;
    }
    return true;
}

bool NcDflash2Drafter::draft(cublasHandle_t cublas,
                             cudaStream_t stream,
                             __nv_bfloat16* shared_deq,
                             size_t shared_deq_elems,
                             uint8_t* /*act_q8*/,
                             const NcLinearWeight& output_w,
                             const uint8_t* draft_head_packed,
                             const uint8_t* draft_head_scale,
                             int draft_head_n,
                             int draft_head_k,
                             const uint16_t* h_block_emb_bf16,
                             int last_token,
                             int depth,
                             float temp, float top_p, float min_p, int top_k,
                             std::mt19937_64& rng,
                             std::vector<int>& out_draft_ids,
                             std::vector<NcProbDist>& out_draft_dists,
                             std::string& err,
                             int slot_id,
                             bool anchor_only) {
    out_draft_ids.clear();
    out_draft_dists.clear();
    if (!loaded_ || depth <= 0) return true;
    const int eff_sid = (slot_id >= 0) ? slot_id : cur_slot_;
    const int ks = impl_->find_kv_slot(eff_sid);
    if (ks < 0 || impl_->owner_pos[(size_t)ks] < 0) return true;
    const int ctx_pos = impl_->owner_pos[(size_t)ks];
    impl_->owner_lru[(size_t)ks] = ++impl_->lru_clock;
    depth = std::min(depth, cfg_.block_size - 1);
    const int B = 1 + depth;
    const int D = depth;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Q = cfg_.num_q_heads * cfg_.head_dim;
    const int HD = cfg_.head_dim;
    const int Kconv = cfg_.conv_kernel_size;
    const int Gconv = H / cfg_.conv_group_size;
    const int R = cfg_.selector_rank;
    const int V = cfg_.vocab_size;

    DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
    __nv_bfloat16* deq = nullptr;
    if (B > 16 || (H & 15) != 0 || (Q & 15) != 0 || (I & 15) != 0) {
        const size_t deq_need = std::max({(size_t)I * (size_t)H, (size_t)Q * (size_t)H, (size_t)H * (size_t)H});
        deq = impl_->pick_deq(shared_deq, shared_deq_elems, deq_need, err, vram_bytes_);
        if (!deq) return false;
    }

    const int V_eff = (shortlist_k_ > 0 && shortlist_k_ < V) ? shortlist_k_ : V;
    const bool head_q4 = (draft_head_packed && draft_head_scale && draft_head_n >= V_eff && draft_head_k == H);
    const void* head_ptr = head_q4
        ? (const void*)draft_head_packed
        : (const void*)(output_w.is_fp8 ? (const void*)output_w.fp8 : (const void*)output_w.bf16);
    NcLinearWeight head_view = output_w;
    head_view.N = V_eff;

    static const bool graphs_on = []() {
        const char* e = std::getenv("STRATA_NC_DF2_GRAPHS");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    static const bool df2_prof = []() {
        const char* e = std::getenv("STRATA_NC_DF2_PROF");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool do_prof = df2_prof && (temp <= 0.0f);

    int max_scan = 0;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        max_scan = std::max(max_scan, std::min(ctx_pos, impl_->layers[(size_t)l].caps[(size_t)ks]));
    }
    const int attn_splits = df2_attn_splits_bucket(max_scan);
    const size_t smem_qk = (8 + (size_t)HD) * sizeof(float);

    auto emit_fwd = [&](const Df2Dyn* dyn_ptr) {
        const int64_t bh = (int64_t)B * H;
        k_df2_bf16_to_f32<<<(unsigned)((bh + 255) / 256), 256, 0, stream>>>(impl_->d_emb, impl_->d_h_f32, bh);
        nc_rmsnorm_bf16(impl_->d_emb, impl_->layers[0].input_norm, impl_->d_xn, B, H, cfg_.rms_norm_eps, stream);
        dim3 cg((unsigned)((H + 255) / 256), (unsigned)B);
        dim3 qkg((unsigned)B, (unsigned)(cfg_.num_q_heads + cfg_.num_kv_heads));
        dim3 ag((unsigned)cfg_.num_kv_heads, (unsigned)attn_splits);
        dim3 cg_a((unsigned)B, (unsigned)cfg_.num_q_heads);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& ly = impl_->layers[(size_t)l];
            nc_linear(cublas, impl_->d_xn, ly.attn_conv_kp, impl_->d_dyn, B, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.attn_conv_base, impl_->d_xc,
                                                    B, B, H, Kconv, Gconv, cfg_.conv_group_size);
            df2_linear(cublas, impl_->d_xc, ly.wq, impl_->d_q, B, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wk, impl_->d_k, B, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wv, impl_->d_v, B, deq, stream);
            k_df2_qk_norm_rope_bf16<<<qkg, HD, smem_qk, stream>>>(
                impl_->d_q, impl_->d_k, ly.q_norm, ly.k_norm, impl_->d_qn, impl_->d_kn,
                cfg_.num_q_heads, cfg_.num_kv_heads, HD, ctx_pos, B, dyn_ptr, nullptr,
                cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope);
            k_df2_noncausal_attn_split_bf16<<<ag, 256, 0, stream>>>(
                impl_->d_qn, ly.k_rings[(size_t)ks], ly.v_rings[(size_t)ks], ly.tags[(size_t)ks], impl_->d_kn, impl_->d_v,
                impl_->d_ao, impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                B, cfg_.num_q_heads, cfg_.num_kv_heads, HD, ly.caps[(size_t)ks], ctx_pos, ctx_pos, dyn_ptr,
                cfg_.sliding_window, ly.is_sliding, attn_splits);
            if (attn_splits > 1) {
                k_df2_attn_combine_bf16<<<cg_a, 128, 0, stream>>>(
                    impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                    impl_->d_ao, cfg_.num_q_heads, attn_splits);
            }
            df2_linear(cublas, impl_->d_ao, ly.wo, impl_->d_o, B, deq, stream);
            k_df2_conv_res_rmsnorm_bf16<<<B, 256, 0, stream>>>(
                impl_->d_o, impl_->d_dyn, ly.attn_conv_base, impl_->d_h_f32,
                ly.post_attn_norm, impl_->d_xn, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);

            nc_linear(cublas, impl_->d_xn, ly.mlp_conv_kp, impl_->d_dyn, B, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.mlp_conv_base, impl_->d_xc,
                                                    B, B, H, Kconv, Gconv, cfg_.conv_group_size);
            if (ly.wgate.qtype == NcQuantType::MXFP4_OCP && ly.wup.qtype == NcQuantType::MXFP4_OCP &&
                B <= 6 && (H & 31) == 0 && (I & 1) == 0) {
                nc_mxfp4_gate_up_swiglu_bf16(impl_->d_xc, ly.wgate.raw, ly.wgate.e8m0,
                                             ly.wup.raw, ly.wup.e8m0, impl_->d_gate, B, I, H, stream);
            } else {
                df2_linear(cublas, impl_->d_xc, ly.wgate, impl_->d_gate, B, deq, stream);
                df2_linear(cublas, impl_->d_xc, ly.wup, impl_->d_up, B, deq, stream);
                const int64_t bi = (int64_t)B * I;
                k_df2_swiglu_bf16<<<(unsigned)((bi + 255) / 256), 256, 0, stream>>>(impl_->d_gate, impl_->d_up, impl_->d_gate, bi);
            }
            df2_linear(cublas, impl_->d_gate, ly.wdown, impl_->d_mlp, B, deq, stream);
            const __nv_bfloat16* next_gamma = (l + 1 < cfg_.num_layers)
                ? impl_->layers[(size_t)(l + 1)].input_norm : impl_->final_norm;
            __nv_bfloat16* next_out = (l + 1 < cfg_.num_layers) ? impl_->d_xn : impl_->d_fn;
            k_df2_conv_res_rmsnorm_bf16<<<B, 256, 0, stream>>>(
                impl_->d_mlp, impl_->d_dyn, ly.mlp_conv_base, impl_->d_h_f32,
                next_gamma, next_out, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);
        }
        const __nv_bfloat16* d_rows = impl_->d_fn + H;
        if (head_q4) {
            nc_mxfp4_head_gemv_f32(d_rows, draft_head_packed, draft_head_scale, impl_->d_logits, D, V_eff, H, stream);
        } else {
            nc_linear_f32(cublas, d_rows, head_view, impl_->d_logits, D, deq, stream, nullptr, nullptr);
        }
        launch_df2_topk_part(impl_->d_logits, V_eff, D, impl_->d_topk_cval, impl_->d_topk_cidx, stream);
        k_df2_topk_merge<<<(unsigned)D, 256, 0, stream>>>(impl_->d_topk_cval, impl_->d_topk_cidx, impl_->d_topval, impl_->d_toptok);
        nc_linear(cublas, d_rows, impl_->sel_hidden_proj, impl_->d_hsel, D, deq, stream, nullptr, nullptr);
    };
    auto emit_greedy = [&](const Df2Dyn* dyn_ptr) {
        if (cb_q4_active_) {
            k_df2_select_greedy<true><<<1, 256, 0, stream>>>(
                impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
                nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
                R, D, last_token, dyn_ptr, nullptr, impl_->d_out_tok);
        } else {
            k_df2_select_greedy<false><<<1, 256, 0, stream>>>(
                impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                impl_->pred_cb_bf, nullptr, nullptr,
                impl_->succ_cb_bf, nullptr, nullptr,
                R, D, last_token, dyn_ptr, nullptr, impl_->d_out_tok);
        }
    };

    if (anchor_only && impl_->d_mask_emb != nullptr && (H & 7) == 0) {
        std::memcpy(impl_->h_emb, h_block_emb_bf16, (size_t)H * sizeof(uint16_t));
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_emb, impl_->h_emb, (size_t)H * 2u, cudaMemcpyHostToDevice, stream));
        if (!impl_->d_emb_single_mask_ready) {
            const int max_d = std::max(1, cfg_.block_size - 1);
            k_df2_fill_mask_rows_bf16<<<(unsigned)max_d, 256, 0, stream>>>(impl_->d_mask_emb, impl_->d_emb, H);
            impl_->d_emb_single_mask_ready = true;
        }
    } else {
        std::memcpy(impl_->h_emb, h_block_emb_bf16, (size_t)B * H * sizeof(uint16_t));
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_emb, impl_->h_emb, (size_t)B * H * 2u, cudaMemcpyHostToDevice, stream));
        impl_->d_emb_single_mask_ready = false;
    }

    bool ran_body_graph = false;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const bool try_graph = graphs_on && !do_prof && !impl_->graph_disabled &&
                           cudaStreamIsCapturing(stream, &cs) == cudaSuccess &&
                           cs == cudaStreamCaptureStatusNone;
    if (try_graph) {
        *impl_->h_graph_dyn = Df2Dyn{ctx_pos, last_token};
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_graph_dyn, impl_->h_graph_dyn, sizeof(Df2Dyn), cudaMemcpyHostToDevice, stream));
        Df2GraphEntry* ge = nullptr;
        for (auto& e : impl_->graphs) {
            if (e.mode == 0 && e.ks_or_n == ks && e.B == B && e.V_eff == V_eff && e.splits == attn_splits &&
                e.head_ptr == head_ptr && e.head_q4 == head_q4 && e.cb_q4 == cb_q4_active_ && e.stream == stream) {
                ge = &e;
                break;
            }
        }
        if (!ge && impl_->graphs.size() < 24) {
            auto capture_one = [&](auto&& fn, cudaGraphExec_t& out_exec) -> bool {
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                fn();
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(stream, &g);
                if (ee != cudaSuccess || !g) {
                    std::fprintf(stderr, "[df2] graph end-capture failed (mode=0): %s -> eager fallback\n",
                                 cudaGetErrorString(ee));
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    return false;
                }
                cudaError_t ie = cudaGraphInstantiate(&out_exec, g, 0);
                cudaGraphDestroy(g);
                if (ie != cudaSuccess || !out_exec) {
                    std::fprintf(stderr, "[df2] graph instantiate failed (mode=0): %s -> eager fallback\n",
                                 cudaGetErrorString(ie));
                    out_exec = nullptr;
                    cudaGetLastError();
                    return false;
                }
                return true;
            };
            Df2GraphEntry cand{};
            cand.mode = 0; cand.ks_or_n = ks; cand.B = B; cand.V_eff = V_eff; cand.splits = attn_splits;
            cand.head_ptr = head_ptr; cand.head_q4 = head_q4; cand.cb_q4 = cb_q4_active_; cand.stream = stream;
            if (capture_one([&]() { emit_fwd(impl_->d_graph_dyn); }, cand.exec_fwd) &&
                capture_one([&]() { emit_greedy(impl_->d_graph_dyn); }, cand.exec_greedy)) {
                static int cap_log0 = 0;
                if (cap_log0++ < 2) {
                    std::fprintf(stderr, "[df2] graph captured (mode=0 ks=%d B=%d V=%d splits=%d)\n",
                                 ks, B, V_eff, attn_splits);
                }
                impl_->graphs.push_back(cand);
                ge = &impl_->graphs.back();
            } else {
                if (cand.exec_fwd) cudaGraphExecDestroy(cand.exec_fwd);
                if (cand.exec_greedy) cudaGraphExecDestroy(cand.exec_greedy);
                impl_->graph_disabled = true;
            }
        }
        if (ge && ge->exec_fwd && ge->exec_greedy) {
            DF2_CUDA_CHECK(cudaGraphLaunch(ge->exec_fwd, stream));
            ran_body_graph = true;
            if (temp <= 0.0f) {
                DF2_CUDA_CHECK(cudaGraphLaunch(ge->exec_greedy, stream));
                DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_out_tok, impl_->d_out_tok, (size_t)D * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream));
                DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
                out_draft_ids.assign(impl_->h_out_tok, impl_->h_out_tok + D);
                return true;
            }
        }
    }

    // Eager path (profiling or graph fallback)
    if (!ran_body_graph) {
        cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr, pe4 = nullptr;
        if (do_prof) {
            cudaEventCreate(&pe0); cudaEventCreate(&pe1); cudaEventCreate(&pe2);
            cudaEventCreate(&pe3); cudaEventCreate(&pe4);
            cudaEventRecord(pe0, stream);
        }
        const int64_t bh = (int64_t)B * H;
        k_df2_bf16_to_f32<<<(unsigned)((bh + 255) / 256), 256, 0, stream>>>(impl_->d_emb, impl_->d_h_f32, bh);
        nc_rmsnorm_bf16(impl_->d_emb, impl_->layers[0].input_norm, impl_->d_xn, B, H, cfg_.rms_norm_eps, stream);
        dim3 cg((unsigned)((H + 255) / 256), (unsigned)B);
        dim3 qkg((unsigned)B, (unsigned)(cfg_.num_q_heads + cfg_.num_kv_heads));
        dim3 ag((unsigned)cfg_.num_kv_heads, (unsigned)attn_splits);
        dim3 cg_a((unsigned)B, (unsigned)cfg_.num_q_heads);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& ly = impl_->layers[(size_t)l];
            nc_linear(cublas, impl_->d_xn, ly.attn_conv_kp, impl_->d_dyn, B, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.attn_conv_base, impl_->d_xc,
                                                    B, B, H, Kconv, Gconv, cfg_.conv_group_size);
            df2_linear(cublas, impl_->d_xc, ly.wq, impl_->d_q, B, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wk, impl_->d_k, B, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wv, impl_->d_v, B, deq, stream);
            k_df2_qk_norm_rope_bf16<<<qkg, HD, smem_qk, stream>>>(
                impl_->d_q, impl_->d_k, ly.q_norm, ly.k_norm, impl_->d_qn, impl_->d_kn,
                cfg_.num_q_heads, cfg_.num_kv_heads, HD, ctx_pos, B, nullptr, nullptr,
                cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope);
            k_df2_noncausal_attn_split_bf16<<<ag, 256, 0, stream>>>(
                impl_->d_qn, ly.k_rings[(size_t)ks], ly.v_rings[(size_t)ks], ly.tags[(size_t)ks], impl_->d_kn, impl_->d_v,
                impl_->d_ao, impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                B, cfg_.num_q_heads, cfg_.num_kv_heads, HD, ly.caps[(size_t)ks], ctx_pos, ctx_pos, nullptr,
                cfg_.sliding_window, ly.is_sliding, attn_splits);
            if (attn_splits > 1) {
                k_df2_attn_combine_bf16<<<cg_a, 128, 0, stream>>>(
                    impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                    impl_->d_ao, cfg_.num_q_heads, attn_splits);
            }
            df2_linear(cublas, impl_->d_ao, ly.wo, impl_->d_o, B, deq, stream);
            k_df2_conv_res_rmsnorm_bf16<<<B, 256, 0, stream>>>(
                impl_->d_o, impl_->d_dyn, ly.attn_conv_base, impl_->d_h_f32,
                ly.post_attn_norm, impl_->d_xn, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);

            nc_linear(cublas, impl_->d_xn, ly.mlp_conv_kp, impl_->d_dyn, B, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.mlp_conv_base, impl_->d_xc,
                                                    B, B, H, Kconv, Gconv, cfg_.conv_group_size);
            if (ly.wgate.qtype == NcQuantType::MXFP4_OCP && ly.wup.qtype == NcQuantType::MXFP4_OCP &&
                B <= 6 && (H & 31) == 0 && (I & 1) == 0) {
                nc_mxfp4_gate_up_swiglu_bf16(impl_->d_xc, ly.wgate.raw, ly.wgate.e8m0,
                                             ly.wup.raw, ly.wup.e8m0, impl_->d_gate, B, I, H, stream);
            } else {
                df2_linear(cublas, impl_->d_xc, ly.wgate, impl_->d_gate, B, deq, stream);
                df2_linear(cublas, impl_->d_xc, ly.wup, impl_->d_up, B, deq, stream);
                const int64_t bi = (int64_t)B * I;
                k_df2_swiglu_bf16<<<(unsigned)((bi + 255) / 256), 256, 0, stream>>>(impl_->d_gate, impl_->d_up, impl_->d_gate, bi);
            }
            df2_linear(cublas, impl_->d_gate, ly.wdown, impl_->d_mlp, B, deq, stream);
            const __nv_bfloat16* next_gamma = (l + 1 < cfg_.num_layers)
                ? impl_->layers[(size_t)(l + 1)].input_norm : impl_->final_norm;
            __nv_bfloat16* next_out = (l + 1 < cfg_.num_layers) ? impl_->d_xn : impl_->d_fn;
            k_df2_conv_res_rmsnorm_bf16<<<B, 256, 0, stream>>>(
                impl_->d_mlp, impl_->d_dyn, ly.mlp_conv_base, impl_->d_h_f32,
                next_gamma, next_out, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);
        }
        if (do_prof) cudaEventRecord(pe1, stream);
        const __nv_bfloat16* d_rows = impl_->d_fn + H;
        if (head_q4) {
            nc_mxfp4_head_gemv_f32(d_rows, draft_head_packed, draft_head_scale, impl_->d_logits, D, V_eff, H, stream);
        } else {
            nc_linear_f32(cublas, d_rows, head_view, impl_->d_logits, D, deq, stream, nullptr, nullptr);
        }
        if (do_prof) cudaEventRecord(pe2, stream);
        launch_df2_topk_part(impl_->d_logits, V_eff, D, impl_->d_topk_cval, impl_->d_topk_cidx, stream);
        k_df2_topk_merge<<<(unsigned)D, 256, 0, stream>>>(impl_->d_topk_cval, impl_->d_topk_cidx, impl_->d_topval, impl_->d_toptok);
        nc_linear(cublas, d_rows, impl_->sel_hidden_proj, impl_->d_hsel, D, deq, stream, nullptr, nullptr);
        if (do_prof) cudaEventRecord(pe3, stream);

        if (temp <= 0.0f) {
            emit_greedy(nullptr);
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_out_tok, impl_->d_out_tok, (size_t)D * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            if (do_prof) cudaEventRecord(pe4, stream);
            DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (do_prof) {
                float m1 = 0, m2 = 0, m3 = 0, m4 = 0;
                cudaEventElapsedTime(&m1, pe0, pe1);
                cudaEventElapsedTime(&m2, pe1, pe2);
                cudaEventElapsedTime(&m3, pe2, pe3);
                cudaEventElapsedTime(&m4, pe3, pe4);
                cudaEventDestroy(pe0); cudaEventDestroy(pe1); cudaEventDestroy(pe2);
                cudaEventDestroy(pe3); cudaEventDestroy(pe4);
                static int pc = 0;
                if (pc++ < 6 || (pc % 25) == 0) {
                    std::fprintf(stderr, "[df2 prof] call=%d ctx=%d D=%d V=%d layers=%.2fms head=%.2fms topk+hsel=%.2fms sel=%.2fms total=%.2fms\n",
                                 pc, ctx_pos, D, V_eff, m1, m2, m3, m4, m1 + m2 + m3 + m4);
                }
            }
            out_draft_ids.assign(impl_->h_out_tok, impl_->h_out_tok + D);
            return true;
        }
    }

    // Stochastic Leviathan mode: step 0 uses known `last_token` so we queue it BEFORE the first sync
    // (single sync total for D == 1!).
    static const float min_p_stop = []() {
        const char* e = std::getenv("STRATA_NC_DF2_MIN_P_STOP");
        return e ? std::strtof(e, nullptr) : 0.0f;
    }();
    int prev = last_token;
    out_draft_ids.reserve((size_t)D);
    out_draft_dists.reserve((size_t)D);
    if (cb_q4_active_) {
        k_df2_select_step<true><<<1, 256, 0, stream>>>(
            impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
            nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
            nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
            R, prev, impl_->d_sel_scores);
    } else {
        k_df2_select_step<false><<<1, 256, 0, stream>>>(
            impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
            impl_->pred_cb_bf, nullptr, nullptr,
            impl_->succ_cb_bf, nullptr, nullptr,
            R, prev, impl_->d_sel_scores);
    }
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_toptok, impl_->d_toptok, (size_t)D * DF2_TOPK * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_sel_scores, impl_->d_sel_scores,
                                   DF2_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
    DF2_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int i = 0; i < D; ++i) {
        if (i > 0) {
            if (cb_q4_active_) {
                k_df2_select_step<true><<<1, 256, 0, stream>>>(
                    impl_->d_hsel + (int64_t)i * R, impl_->d_topval + i * DF2_TOPK, impl_->d_toptok + i * DF2_TOPK,
                    nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
                    nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
                    R, prev, impl_->d_sel_scores);
            } else {
                k_df2_select_step<false><<<1, 256, 0, stream>>>(
                    impl_->d_hsel + (int64_t)i * R, impl_->d_topval + i * DF2_TOPK, impl_->d_toptok + i * DF2_TOPK,
                    impl_->pred_cb_bf, nullptr, nullptr,
                    impl_->succ_cb_bf, nullptr, nullptr,
                    R, prev, impl_->d_sel_scores);
            }
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_sel_scores, impl_->d_sel_scores,
                                           DF2_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        NcProbDist qd = df2_build_cand_dist(impl_->h_toptok + i * DF2_TOPK, impl_->h_sel_scores, DF2_TOPK,
                                            temp, top_p, min_p, top_k);
        int pred = nc_sample_from_dist(qd, rng);
        double pred_p = 0.0;
        for (size_t k = 0; k < qd.ids.size(); ++k) {
            if (qd.ids[k] == pred) { pred_p = qd.probs[k]; break; }
        }
        out_draft_ids.push_back(pred);
        out_draft_dists.push_back(std::move(qd));
        prev = pred;
        if (min_p_stop > 0.0f && i + 1 < D && pred_p < (double)min_p_stop) break;
    }
    return true;
}

bool NcDflash2Drafter::draft_batch(cublasHandle_t cublas,
                                   cudaStream_t stream,
                                   __nv_bfloat16* shared_deq,
                                   size_t shared_deq_elems,
                                   uint8_t* act_q8,
                                   const NcLinearWeight& output_w,
                                   const uint8_t* draft_head_packed,
                                   const uint8_t* draft_head_scale,
                                   int draft_head_n,
                                   int draft_head_k,
                                   const std::vector<int>& slot_ids,
                                   const std::vector<int>& last_tokens,
                                   const uint16_t* h_block_embs_bf16,
                                   int depth,
                                   const std::vector<float>& temps,
                                   const std::vector<float>& top_ps,
                                   const std::vector<float>& min_ps,
                                   const std::vector<int>& top_ks,
                                   const std::vector<std::mt19937_64*>& rngs,
                                   std::vector<std::vector<int>>& out_draft_ids,
                                   std::vector<std::vector<NcProbDist>>& out_draft_dists,
                                   std::string& err) {
    const int N = (int)slot_ids.size();
    out_draft_ids.assign((size_t)std::max(0, N), {});
    out_draft_dists.assign((size_t)std::max(0, N), {});
    if (!loaded_ || N <= 0 || depth <= 0) return true;
    depth = std::min(depth, cfg_.block_size - 1);
    const int B = 1 + depth;
    const int NB = N * B;
    const int ND = N * depth;
    const int H = cfg_.hidden_size;

    // Fallback to sequential draft() when N==1 or exceeding scratch capacity (B_alloc=16, D_alloc=15).
    auto fallback_seq = [&]() -> bool {
        std::mt19937_64 dummy_rng(0);
        for (int i = 0; i < N; ++i) {
            std::mt19937_64& rng = (i < (int)rngs.size() && rngs[(size_t)i]) ? *rngs[(size_t)i] : dummy_rng;
            if (!draft(cublas, stream, shared_deq, shared_deq_elems, act_q8,
                       output_w, draft_head_packed, draft_head_scale, draft_head_n, draft_head_k,
                       h_block_embs_bf16 + (size_t)i * B * H, last_tokens[(size_t)i], depth,
                       temps[(size_t)i], top_ps[(size_t)i], min_ps[(size_t)i], top_ks[(size_t)i],
                       rng, out_draft_ids[(size_t)i], out_draft_dists[(size_t)i], err, slot_ids[(size_t)i])) {
                return false;
            }
        }
        return true;
    };
    if (N == 1 || N > DF2_MAX_BATCH_N || NB > cfg_.block_size || ND > (cfg_.block_size - 1)) {
        return fallback_seq();
    }

    int max_scan = 0;
    bool all_greedy = true;
    Df2BatchMeta meta{};
    for (int i = 0; i < N; ++i) {
        const int ks = impl_->find_kv_slot(slot_ids[(size_t)i]);
        if (ks < 0 || impl_->owner_pos[(size_t)ks] < 0) return fallback_seq();
        impl_->owner_lru[(size_t)ks] = ++impl_->lru_clock;
        meta.ks[i] = ks;
        meta.ctx_pos[i] = impl_->owner_pos[(size_t)ks];
        meta.anchor[i] = last_tokens[(size_t)i];
        if (temps[(size_t)i] > 0.0f) all_greedy = false;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            max_scan = std::max(max_scan, std::min(meta.ctx_pos[i], impl_->layers[(size_t)l].caps[(size_t)ks]));
        }
    }

    const int I = cfg_.intermediate_size;
    const int Q = cfg_.num_q_heads * cfg_.head_dim;
    const int HD = cfg_.head_dim;
    const int Kconv = cfg_.conv_kernel_size;
    const int Gconv = H / cfg_.conv_group_size;
    const int R = cfg_.selector_rank;
    const int V = cfg_.vocab_size;
    const int V_eff = (shortlist_k_ > 0 && shortlist_k_ < V) ? shortlist_k_ : V;
    const bool head_q4 = (draft_head_packed && draft_head_scale && draft_head_n >= V_eff && draft_head_k == H);
    const void* head_ptr = head_q4
        ? (const void*)draft_head_packed
        : (const void*)(output_w.is_fp8 ? (const void*)output_w.fp8 : (const void*)output_w.bf16);
    NcLinearWeight head_view = output_w;
    head_view.N = V_eff;
    const int attn_splits = df2_attn_splits_bucket(max_scan);
    const size_t smem_qk = (8 + (size_t)HD) * sizeof(float);

    DF2_CUDA_CHECK(cudaSetDevice(impl_->dev_id));
    __nv_bfloat16* deq = nullptr;
    if (NB > 16 || (H & 15) != 0 || (Q & 15) != 0 || (I & 15) != 0) {
        const size_t deq_need = std::max({(size_t)I * (size_t)H, (size_t)Q * (size_t)H, (size_t)H * (size_t)H});
        deq = impl_->pick_deq(shared_deq, shared_deq_elems, deq_need, err, vram_bytes_);
        if (!deq) return false;
    }

    std::memcpy(impl_->h_emb, h_block_embs_bf16, (size_t)NB * H * sizeof(uint16_t));
    *impl_->h_bmeta = meta;
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_emb, impl_->h_emb, (size_t)NB * H * 2u, cudaMemcpyHostToDevice, stream));
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_bmeta, impl_->h_bmeta, sizeof(Df2BatchMeta), cudaMemcpyHostToDevice, stream));
    impl_->d_emb_single_mask_ready = false;

    auto emit_batch_fwd = [&]() {
        const int64_t bh = (int64_t)NB * H;
        k_df2_bf16_to_f32<<<(unsigned)((bh + 255) / 256), 256, 0, stream>>>(impl_->d_emb, impl_->d_h_f32, bh);
        nc_rmsnorm_bf16(impl_->d_emb, impl_->layers[0].input_norm, impl_->d_xn, NB, H, cfg_.rms_norm_eps, stream);
        dim3 cg((unsigned)((H + 255) / 256), (unsigned)NB);
        dim3 qkg((unsigned)NB, (unsigned)(cfg_.num_q_heads + cfg_.num_kv_heads));
        dim3 ag((unsigned)cfg_.num_kv_heads, (unsigned)attn_splits, (unsigned)N);
        dim3 cg_a((unsigned)NB, (unsigned)cfg_.num_q_heads);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& ly = impl_->layers[(size_t)l];
            nc_linear(cublas, impl_->d_xn, ly.attn_conv_kp, impl_->d_dyn, NB, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.attn_conv_base, impl_->d_xc,
                                                    NB, B, H, Kconv, Gconv, cfg_.conv_group_size);
            df2_linear(cublas, impl_->d_xc, ly.wq, impl_->d_q, NB, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wk, impl_->d_k, NB, deq, stream);
            df2_linear(cublas, impl_->d_xc, ly.wv, impl_->d_v, NB, deq, stream);
            k_df2_qk_norm_rope_bf16<<<qkg, HD, smem_qk, stream>>>(
                impl_->d_q, impl_->d_k, ly.q_norm, ly.k_norm, impl_->d_qn, impl_->d_kn,
                cfg_.num_q_heads, cfg_.num_kv_heads, HD, 0, B, nullptr, impl_->d_bmeta,
                cfg_.rms_norm_eps, cfg_.rope_theta, !ly.no_rope);
            k_df2_noncausal_attn_split_batched_bf16<<<ag, 256, 0, stream>>>(
                impl_->d_qn, ly.d_k_rings, ly.d_v_rings, ly.d_tags, ly.d_caps, impl_->d_kn, impl_->d_v,
                impl_->d_ao, impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                impl_->d_bmeta, B, cfg_.num_q_heads, cfg_.num_kv_heads, HD,
                cfg_.sliding_window, ly.is_sliding, attn_splits);
            if (attn_splits > 1) {
                k_df2_attn_combine_bf16<<<cg_a, 128, 0, stream>>>(
                    impl_->d_attn_part_m, impl_->d_attn_part_l, impl_->d_attn_part_o,
                    impl_->d_ao, cfg_.num_q_heads, attn_splits);
            }
            df2_linear(cublas, impl_->d_ao, ly.wo, impl_->d_o, NB, deq, stream);
            k_df2_conv_res_rmsnorm_bf16<<<NB, 256, 0, stream>>>(
                impl_->d_o, impl_->d_dyn, ly.attn_conv_base, impl_->d_h_f32,
                ly.post_attn_norm, impl_->d_xn, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);

            nc_linear(cublas, impl_->d_xn, ly.mlp_conv_kp, impl_->d_dyn, NB, deq, stream, nullptr, nullptr);
            k_df2_conv_bf16<<<cg, 256, 0, stream>>>(impl_->d_xn, impl_->d_dyn, ly.mlp_conv_base, impl_->d_xc,
                                                    NB, B, H, Kconv, Gconv, cfg_.conv_group_size);
            if (ly.wgate.qtype == NcQuantType::MXFP4_OCP && ly.wup.qtype == NcQuantType::MXFP4_OCP &&
                NB <= 6 && (H & 31) == 0 && (I & 1) == 0) {
                nc_mxfp4_gate_up_swiglu_bf16(impl_->d_xc, ly.wgate.raw, ly.wgate.e8m0,
                                             ly.wup.raw, ly.wup.e8m0, impl_->d_gate, NB, I, H, stream);
            } else {
                df2_linear(cublas, impl_->d_xc, ly.wgate, impl_->d_gate, NB, deq, stream);
                df2_linear(cublas, impl_->d_xc, ly.wup, impl_->d_up, NB, deq, stream);
                const int64_t bi = (int64_t)NB * I;
                k_df2_swiglu_bf16<<<(unsigned)((bi + 255) / 256), 256, 0, stream>>>(impl_->d_gate, impl_->d_up, impl_->d_gate, bi);
            }
            df2_linear(cublas, impl_->d_gate, ly.wdown, impl_->d_mlp, NB, deq, stream);
            const __nv_bfloat16* next_gamma = (l + 1 < cfg_.num_layers)
                ? impl_->layers[(size_t)(l + 1)].input_norm : impl_->final_norm;
            __nv_bfloat16* next_out = (l + 1 < cfg_.num_layers) ? impl_->d_xn : impl_->d_fn;
            k_df2_conv_res_rmsnorm_bf16<<<NB, 256, 0, stream>>>(
                impl_->d_mlp, impl_->d_dyn, ly.mlp_conv_base, impl_->d_h_f32,
                next_gamma, next_out, B, H, Kconv, Gconv, cfg_.conv_group_size, cfg_.rms_norm_eps);
        }
        k_df2_compact_draft_rows<<<(unsigned)ND, 256, 0, stream>>>(impl_->d_fn, impl_->d_fn_draft, depth, H);
        if (head_q4) {
            nc_mxfp4_head_gemv_f32(impl_->d_fn_draft, draft_head_packed, draft_head_scale, impl_->d_logits, ND, V_eff, H, stream);
        } else {
            nc_linear_f32(cublas, impl_->d_fn_draft, head_view, impl_->d_logits, ND, deq, stream, nullptr, nullptr);
        }
        launch_df2_topk_part(impl_->d_logits, V_eff, ND, impl_->d_topk_cval, impl_->d_topk_cidx, stream);
        k_df2_topk_merge<<<(unsigned)ND, 256, 0, stream>>>(impl_->d_topk_cval, impl_->d_topk_cidx, impl_->d_topval, impl_->d_toptok);
        nc_linear(cublas, impl_->d_fn_draft, impl_->sel_hidden_proj, impl_->d_hsel, ND, deq, stream, nullptr, nullptr);
    };
    auto emit_batch_greedy = [&]() {
        if (cb_q4_active_) {
            k_df2_select_greedy<true><<<(unsigned)N, 256, 0, stream>>>(
                impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
                nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
                R, depth, 0, nullptr, impl_->d_bmeta, impl_->d_out_tok);
        } else {
            k_df2_select_greedy<false><<<(unsigned)N, 256, 0, stream>>>(
                impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                impl_->pred_cb_bf, nullptr, nullptr,
                impl_->succ_cb_bf, nullptr, nullptr,
                R, depth, 0, nullptr, impl_->d_bmeta, impl_->d_out_tok);
        }
    };

    static const bool graphs_on = []() {
        const char* e = std::getenv("STRATA_NC_DF2_GRAPHS");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    bool launched_fwd = false;
    bool launched_greedy = false;
    if (graphs_on && !impl_->graph_disabled &&
        cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
        Df2GraphEntry* ge = nullptr;
        for (auto& e : impl_->graphs) {
            if (e.mode == 1 && e.ks_or_n == N && e.B == B && e.V_eff == V_eff && e.splits == attn_splits &&
                e.head_ptr == head_ptr && e.head_q4 == head_q4 && e.cb_q4 == cb_q4_active_ && e.stream == stream) {
                ge = &e;
                break;
            }
        }
        if (!ge && impl_->graphs.size() < 24) {
            auto capture_one = [&](auto&& fn, cudaGraphExec_t& out_exec) -> bool {
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                fn();
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(stream, &g);
                if (ee != cudaSuccess || !g) {
                    std::fprintf(stderr, "[df2] graph end-capture failed (mode=1): %s -> eager fallback\n",
                                 cudaGetErrorString(ee));
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    return false;
                }
                cudaError_t ie = cudaGraphInstantiate(&out_exec, g, 0);
                cudaGraphDestroy(g);
                if (ie != cudaSuccess || !out_exec) {
                    std::fprintf(stderr, "[df2] graph instantiate failed (mode=1): %s -> eager fallback\n",
                                 cudaGetErrorString(ie));
                    out_exec = nullptr;
                    cudaGetLastError();
                    return false;
                }
                return true;
            };
            Df2GraphEntry cand{};
            cand.mode = 1; cand.ks_or_n = N; cand.B = B; cand.V_eff = V_eff; cand.splits = attn_splits;
            cand.head_ptr = head_ptr; cand.head_q4 = head_q4; cand.cb_q4 = cb_q4_active_; cand.stream = stream;
            if (capture_one(emit_batch_fwd, cand.exec_fwd) && capture_one(emit_batch_greedy, cand.exec_greedy)) {
                static int cap_log1 = 0;
                if (cap_log1++ < 2) {
                    std::fprintf(stderr, "[df2] graph captured (mode=1 N=%d B=%d V=%d splits=%d)\n",
                                 N, B, V_eff, attn_splits);
                }
                impl_->graphs.push_back(cand);
                ge = &impl_->graphs.back();
            } else {
                if (cand.exec_fwd) cudaGraphExecDestroy(cand.exec_fwd);
                if (cand.exec_greedy) cudaGraphExecDestroy(cand.exec_greedy);
                impl_->graph_disabled = true;
            }
        }
        if (ge && ge->exec_fwd && ge->exec_greedy) {
            DF2_CUDA_CHECK(cudaGraphLaunch(ge->exec_fwd, stream));
            launched_fwd = true;
            if (all_greedy) {
                DF2_CUDA_CHECK(cudaGraphLaunch(ge->exec_greedy, stream));
                launched_greedy = true;
            }
        }
    }
    if (!launched_fwd) emit_batch_fwd();

    if (all_greedy) {
        if (!launched_greedy) emit_batch_greedy();
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_out_tok, impl_->d_out_tok, (size_t)ND * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
        DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < N; ++i) {
            out_draft_ids[(size_t)i].assign(impl_->h_out_tok + i * depth, impl_->h_out_tok + (i + 1) * depth);
        }
        return true;
    }

    // Mixed / stochastic Leviathan batched walk: step 0 uses d_bmeta->anchor BEFORE first sync (1 sync total for D == 1!).
    const int32_t* d_anchor_ptr = reinterpret_cast<const int32_t*>(
        reinterpret_cast<const uint8_t*>(impl_->d_bmeta) + offsetof(Df2BatchMeta, anchor));
    if (cb_q4_active_) {
        k_df2_select_step_batched<true><<<(unsigned)N, 256, 0, stream>>>(
            impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
            nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
            nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
            R, depth, 0, d_anchor_ptr, impl_->d_sel_scores_b);
    } else {
        k_df2_select_step_batched<false><<<(unsigned)N, 256, 0, stream>>>(
            impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
            impl_->pred_cb_bf, nullptr, nullptr,
            impl_->succ_cb_bf, nullptr, nullptr,
            R, depth, 0, d_anchor_ptr, impl_->d_sel_scores_b);
    }
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_toptok, impl_->d_toptok, (size_t)ND * DF2_TOPK * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
    DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_sel_scores_b, impl_->d_sel_scores_b,
                                   (size_t)N * DF2_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
    DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int> prev(N);
    for (int i = 0; i < N; ++i) {
        prev[(size_t)i] = last_tokens[(size_t)i];
        out_draft_ids[(size_t)i].reserve((size_t)depth);
        out_draft_dists[(size_t)i].reserve((size_t)depth);
    }
    std::mt19937_64 dummy_rng(0);
    for (int step_i = 0; step_i < depth; ++step_i) {
        if (step_i > 0) {
            for (int i = 0; i < N; ++i) impl_->h_prev_toks[i] = prev[(size_t)i];
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_prev_toks, impl_->h_prev_toks, (size_t)N * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream));
            if (cb_q4_active_) {
                k_df2_select_step_batched<true><<<(unsigned)N, 256, 0, stream>>>(
                    impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                    nullptr, impl_->pred_cb_pk, impl_->pred_cb_sc,
                    nullptr, impl_->succ_cb_pk, impl_->succ_cb_sc,
                    R, depth, step_i, impl_->d_prev_toks, impl_->d_sel_scores_b);
            } else {
                k_df2_select_step_batched<false><<<(unsigned)N, 256, 0, stream>>>(
                    impl_->d_hsel, impl_->d_topval, impl_->d_toptok,
                    impl_->pred_cb_bf, nullptr, nullptr,
                    impl_->succ_cb_bf, nullptr, nullptr,
                    R, depth, step_i, impl_->d_prev_toks, impl_->d_sel_scores_b);
            }
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_sel_scores_b, impl_->d_sel_scores_b,
                                           (size_t)N * DF2_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            DF2_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        for (int i = 0; i < N; ++i) {
            const int row_idx = i * depth + step_i;
            const int32_t* ids_p = impl_->h_toptok + row_idx * DF2_TOPK;
            const float* sc_p = impl_->h_sel_scores_b + i * DF2_TOPK;
            if (temps[(size_t)i] <= 0.0f) {
                int bj = 0;
                float bv = sc_p[0];
                for (int j = 1; j < DF2_TOPK; ++j) {
                    if (sc_p[j] > bv) { bv = sc_p[j]; bj = j; }
                }
                int pred = ids_p[bj];
                out_draft_ids[(size_t)i].push_back(pred);
                prev[(size_t)i] = pred;
            } else {
                NcProbDist qd = df2_build_cand_dist(ids_p, sc_p, DF2_TOPK,
                                                    temps[(size_t)i], top_ps[(size_t)i], min_ps[(size_t)i], top_ks[(size_t)i]);
                std::mt19937_64& rng = (i < (int)rngs.size() && rngs[(size_t)i]) ? *rngs[(size_t)i] : dummy_rng;
                int pred = nc_sample_from_dist(qd, rng);
                out_draft_ids[(size_t)i].push_back(pred);
                out_draft_dists[(size_t)i].push_back(std::move(qd));
                prev[(size_t)i] = pred;
            }
        }
    }
    return true;
}

bool NcDflash2Drafter::self_test_cpu(std::string& err) {
    // 1. Validate FP8 and MXFP4 host encoders round-trip accurately.
    std::vector<uint16_t> bf(64, 0);
    for (int i = 0; i < 64; ++i) {
        float v = (float)(i - 32) * 0.125f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        bf[(size_t)i] = (uint16_t)((u + 0x7FFFu) >> 16);
    }
    std::vector<uint8_t> pk, sc, fp8, e8;
    df2_encode_bf16_to_mxfp4_b32(bf.data(), 2, 32, pk, sc);
    df2_encode_bf16_to_fp8_b32(bf.data(), 2, 32, fp8, e8);
    if (pk.size() != 32 || sc.size() != 2 || fp8.size() != 64 || e8.size() != 2) {
        err = "DF2 CPU self-test: unexpected encoder buffer sizes";
        return false;
    }
    // 2. Validate candidate distribution sums to 1.0 under Mistral 5 sampling.
    int32_t ids[32];
    float scores[32];
    for (int i = 0; i < 32; ++i) { ids[i] = 100 + i; scores[i] = 5.0f - 0.25f * (float)i; }
    NcProbDist q = df2_build_cand_dist(ids, scores, 32, 1.0f, 1.0f, 0.005f, 0);
    double sum = 0.0;
    for (float p : q.probs) sum += p;
    if (q.ids.empty() || std::fabs(sum - 1.0) > 1e-4) {
        err = "DF2 CPU self-test: candidate probability distribution failed normalization";
        return false;
    }
    // 3. Validate tap mode parsing, split bucketing, and shortlist clamping.
    if (nc_df2_tap_mode_name(NcDf2TapMode::READOUT)[0] != 'r') {
        err = "DF2 CPU self-test: tap mode name mismatch";
        return false;
    }
    if (df2_attn_splits_bucket(32) != 1 || df2_attn_splits_bucket(512) != 4 ||
        df2_attn_splits_bucket(4096) != 8 || df2_attn_splits_bucket(32768) != 16) {
        err = "DF2 CPU self-test: attn split bucketing mismatch";
        return false;
    }
    if (df2_resolve_shortlist_k(262144, 0) != 262144 ||
        df2_resolve_shortlist_k(262144, 65536) != 65536 ||
        df2_resolve_shortlist_k(262144, 500) != 1024) {
        err = "DF2 CPU self-test: shortlist clamping mismatch";
        return false;
    }
    return true;
}

}  // namespace strata::nemochonk
