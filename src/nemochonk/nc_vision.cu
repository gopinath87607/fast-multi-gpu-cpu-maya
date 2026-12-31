// engine/src/nemochonk/nc_vision.cu - Native CUDA Pixtral/Mistral-5 Vision Encoder + PatchMerger for NemoChonk.
#include "nc_vision.hpp"
#include "nc_tekken.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "compat/stb_image.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif

namespace strata::nemochonk {
namespace {

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255); }
inline int cdiv(int a, int b) { return (a + b - 1) / b; }

static uint64_t fnv1a_64(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h | 1ULL;
}

static bool decode_url_or_raw_bytes(const std::string& input, std::vector<uint8_t>& out, std::string& err) {
    if (input.rfind("data:", 0) == 0) {
        size_t comma = input.find(',');
        if (comma == std::string::npos) {
            err = "vision: invalid data URL (missing comma)";
            return false;
        }
        std::string hdr = input.substr(0, comma);
        if (hdr.find(";base64") != std::string::npos) {
            std::string dec = TekkenTokenizer::base64_decode(input.substr(comma + 1));
            out.assign(dec.begin(), dec.end());
            if (out.empty()) {
                err = "vision: empty base64 image payload";
                return false;
            }
            return true;
        }
        err = "vision: only base64 data URLs are supported";
        return false;
    }
    // Check raw file path if caller passes an explicit path or file:// URI
    std::string path = (input.rfind("file://", 0) == 0) ? input.substr(7) : input;
    if (!path.empty() && path.size() < 4096) {
        std::ifstream ifs(path, std::ios::binary);
        if (ifs) {
            ifs.seekg(0, std::ios::end);
            std::streamsize sz = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            if (sz > 0) {
                out.resize((size_t)sz);
                if (ifs.read(reinterpret_cast<char*>(out.data()), sz)) return true;
            }
        }
    }
    // Fallback: treat input bytes directly as encoded image buffer if non-empty binary
    if (input.size() >= 8) {
        out.assign(input.begin(), input.end());
        return true;
    }
    err = "vision: unsupported image URL or unreadable path";
    return false;
}

static void compute_target_grid(int src_w, int src_h, const NcConfig& cfg,
                                int& out_nw, int& out_nh, int& out_w, int& out_h) {
    const int align = std::max(1, cfg.vis_patch_size * cfg.vis_merge_size);
    const double max_sz = (double)std::max(align, cfg.vis_max_image_size);
    int w = std::max(1, src_w);
    int h = std::max(1, src_h);
    const double ratio = std::max((double)w / max_sz, (double)h / max_sz);
    if (ratio > 1.0) {
        w = std::max(1, (int)std::nearbyint((double)w / ratio));
        h = std::max(1, (int)std::nearbyint((double)h / ratio));
    }
    out_nw = (w - 1) / align + 1;
    out_nh = (h - 1) / align + 1;
    out_w  = out_nw * align;
    out_h  = out_nh * align;
}

static std::vector<int> build_image_tokens(int nw, int nh, const NcConfig& cfg) {
    std::vector<int> toks;
    toks.reserve((size_t)nh * (size_t)(nw + 1));
    for (int r = 0; r < nh; ++r) {
        for (int c = 0; c < nw; ++c) toks.push_back(cfg.vis_image_token_id);
        toks.push_back((r + 1 < nh) ? cfg.vis_image_break_token_id : cfg.vis_image_end_token_id);
    }
    return toks;
}

// Composite RGBA / GrayAlpha / Gray into RGB u8 over white background (matches PIL/mistral-common _convert_to_rgb).
static void normalize_to_rgb_u8(const uint8_t* src, int w, int h, int comp, std::vector<uint8_t>& rgb_out) {
    const size_t npix = (size_t)w * (size_t)h;
    rgb_out.resize(npix * 3);
    if (comp == 3) {
        std::memcpy(rgb_out.data(), src, npix * 3);
        return;
    }
    for (size_t i = 0; i < npix; ++i) {
        if (comp == 4) {
            uint32_t a = src[i * 4 + 3];
            uint32_t inv = 255u - a;
            rgb_out[i * 3 + 0] = (uint8_t)((src[i * 4 + 0] * a + 255u * inv + 127u) / 255u);
            rgb_out[i * 3 + 1] = (uint8_t)((src[i * 4 + 1] * a + 255u * inv + 127u) / 255u);
            rgb_out[i * 3 + 2] = (uint8_t)((src[i * 4 + 2] * a + 255u * inv + 127u) / 255u);
        } else if (comp == 2) {
            uint32_t g = src[i * 2 + 0];
            uint32_t a = src[i * 2 + 1];
            uint8_t v = (uint8_t)((g * a + 255u * (255u - a) + 127u) / 255u);
            rgb_out[i * 3 + 0] = v;
            rgb_out[i * 3 + 1] = v;
            rgb_out[i * 3 + 2] = v;
        } else {
            uint8_t v = src[i];
            rgb_out[i * 3 + 0] = v;
            rgb_out[i * 3 + 1] = v;
            rgb_out[i * 3 + 2] = v;
        }
    }
}

// OpenCV Keys bicubic (a = -0.75) resize on [0, 1] floats + OpenCLIP Pixtral normalization.
static void resize_bicubic_and_normalize(const uint8_t* rgb, int in_w, int in_h,
                                         int out_w, int out_h, std::vector<float>& out_norm) {
    static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float kStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

    out_norm.resize((size_t)out_h * (size_t)out_w * 3);
    if (in_w == out_w && in_h == out_h) {
        const size_t n = (size_t)out_w * (size_t)out_h;
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 3; ++c) {
                float v = (float)rgb[i * 3 + c] / 255.0f;
                out_norm[i * 3 + c] = (v - kMean[c]) / kStd[c];
            }
        }
        return;
    }

    struct Filter { int idx[4]; float w[4]; };
    auto make_filters = [](int in_dim, int out_dim) {
        std::vector<Filter> res((size_t)out_dim);
        const double scale = (double)in_dim / (double)out_dim;
        constexpr float a = -0.75f;
        for (int i = 0; i < out_dim; ++i) {
            const float pos = (float)(((double)i + 0.5) * scale - 0.5);
            const int base = (int)std::floor(pos);
            const float x = pos - (float)base;
            const float y = 1.0f - x;
            Filter& f = res[(size_t)i];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::max(0, std::min(base + j - 1, in_dim - 1));
            }
            f.w[0] = a * x * y * y;
            f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
        }
        return res;
    };

    const auto cols = make_filters(in_w, out_w);
    const auto rows = make_filters(in_h, out_h);

    // Separable horizontal -> vertical bicubic resize (exact algebraic identity to 4x4, ~8x faster!)
    std::vector<float> tmp((size_t)in_h * (size_t)out_w * 3);
    for (int y = 0; y < in_h; ++y) {
        const uint8_t* src_row = rgb + (size_t)y * (size_t)in_w * 3;
        float* dst_row = tmp.data() + (size_t)y * (size_t)out_w * 3;
        for (int x = 0; x < out_w; ++x) {
            const auto& c = cols[(size_t)x];
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t* p = src_row + (size_t)c.idx[k] * 3;
                const float w = c.w[k];
                r0 += (float)p[0] * w;
                r1 += (float)p[1] * w;
                r2 += (float)p[2] * w;
            }
            dst_row[x * 3 + 0] = r0;
            dst_row[x * 3 + 1] = r1;
            dst_row[x * 3 + 2] = r2;
        }
    }

    const float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < out_h; ++y) {
        const auto& r = rows[(size_t)y];
        const float* r0 = tmp.data() + (size_t)r.idx[0] * (size_t)out_w * 3;
        const float* r1 = tmp.data() + (size_t)r.idx[1] * (size_t)out_w * 3;
        const float* r2 = tmp.data() + (size_t)r.idx[2] * (size_t)out_w * 3;
        const float* r3 = tmp.data() + (size_t)r.idx[3] * (size_t)out_w * 3;
        float* dst = out_norm.data() + (size_t)y * (size_t)out_w * 3;
        const float w0 = r.w[0], w1 = r.w[1], w2 = r.w[2], w3 = r.w[3];
        for (int x = 0; x < out_w; ++x) {
            const int o = x * 3;
            for (int c = 0; c < 3; ++c) {
                float val = (r0[o + c] * w0 + r1[o + c] * w1 + r2[o + c] * w2 + r3[o + c] * w3) * inv255;
                dst[o + c] = (val - kMean[c]) / kStd[c];
            }
        }
    }
}

// ---- CUDA Kernels ----
__device__ __forceinline__ float vis_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}
__device__ __forceinline__ uint16_t vis_f32_to_bf16(float f) {
    __nv_bfloat16 bv = __float2bfloat16_rn(f);
    uint16_t u;
    std::memcpy(&u, &bv, sizeof(u));
    return u;
}

__global__ void k_vis_patchify(const float* __restrict__ rgb_norm, int width, int gw, int P,
                               uint16_t* __restrict__ patches_bf16) {
    const int i = (int)blockIdx.x;
    const int e = (int)threadIdx.x;
    const int pp = P * P;
    const int feat = 3 * pp;
    for (int f = e; f < feat; f += (int)blockDim.x) {
        const int c = f / pp;
        const int rem = f % pp;
        const int y = (i / gw) * P + rem / P;
        const int x = (i % gw) * P + rem % P;
        const float v = rgb_norm[((size_t)y * (size_t)width + (size_t)x) * 3 + c];
        patches_bf16[(size_t)i * feat + f] = vis_f32_to_bf16(v);
    }
}

__global__ void k_vis_rmsnorm_f32_to_bf16(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                          int dim, float eps, uint16_t* __restrict__ out) {
    const int r = (int)blockIdx.x;
    const float* xr = x + (size_t)r * (size_t)dim;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[16];
    __shared__ float sh_rs;
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nw = ((int)blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sh_rs = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float rs = sh_rs;
    uint16_t* dst = out + (size_t)r * (size_t)dim;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) {
        dst[i] = vis_f32_to_bf16(vis_bf16_to_f32(w[i]) * (xr[i] * rs));
    }
}

__global__ void k_vis_rmsnorm_bf16_to_bf16(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                           int dim, float eps, uint16_t* __restrict__ out) {
    const int r = (int)blockIdx.x;
    const uint16_t* xr = x + (size_t)r * (size_t)dim;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) {
        float v = vis_bf16_to_f32(xr[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem[16];
    __shared__ float sh_rs;
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        int nw = ((int)blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sh_rs = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float rs = sh_rs;
    uint16_t* dst = out + (size_t)r * (size_t)dim;
    for (int i = (int)threadIdx.x; i < dim; i += (int)blockDim.x) {
        dst[i] = vis_f32_to_bf16(vis_bf16_to_f32(w[i]) * (vis_bf16_to_f32(xr[i]) * rs));
    }
}

__global__ void k_vis_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = vis_bf16_to_f32(src[i]);
}

__global__ void k_vis_add_bf16_to_f32(float* __restrict__ dst, const uint16_t* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += vis_bf16_to_f32(src[i]);
}

// Pixtral 2D Axial Interleaved RoPE:
// head_dim = hd (128), half = hd/2 (64), nf = hd/4 (32).
// Dims [0..half-1] pair (2j, 2j+1) using pos_y with inv_freq = base^(-4j/hd) (even freqs).
// Dims [half..hd-1] pair (half+2j, half+2j+1) using pos_x with inv_freq = base^(-(4j+2)/hd) (odd freqs).
__global__ void k_vis_rope_2d_interleaved(uint16_t* __restrict__ qk, int N, int heads, int hd, int gw, float theta) {
    const int r = (int)blockIdx.x;
    const int pos_y = r / gw;
    const int pos_x = r % gw;
    const int half = hd >> 1;
    const int nf = hd >> 2;
    const int total_pairs = heads * half;
    uint16_t* row = qk + (size_t)r * (size_t)(heads * hd);
    for (int p = (int)threadIdx.x; p < total_pairs; p += (int)blockDim.x) {
        const int h = p / half;
        const int pair = p % half;
        const bool is_x = (pair >= nf);
        const int j = is_x ? (pair - nf) : pair;
        const int k_exp = is_x ? (2 * j + 1) : (2 * j);
        const float freq = __powf(theta, -(float)(2 * k_exp) / (float)hd);
        const float ang = (float)(is_x ? pos_x : pos_y) * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const int idx0 = h * hd + (pair << 1);
        const float x0 = vis_bf16_to_f32(row[idx0]);
        const float x1 = vis_bf16_to_f32(row[idx0 + 1]);
        row[idx0]     = vis_f32_to_bf16(x0 * cs - x1 * sn);
        row[idx0 + 1] = vis_f32_to_bf16(x1 * cs + x0 * sn);
    }
}

// Tiled FlashAttention over all N patches (full bidirectional, zero N*N attention buffer!):
// grid = (cdiv(N, 4), heads), block = 128 threads (4 warps: 1 warp per query row, 32 lanes * 4 dims = 128 head_dim).
__global__ void __launch_bounds__(128, 4) k_vis_flash_attn_hd128(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ O,
    int N, int heads, float scale) {

    constexpr int HD = 128;
    constexpr int BK = 32;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)blockIdx.y;
    const int q_idx = (int)blockIdx.x * 4 + warp;
    const int stride_n = heads * HD;
    const int h_off = h * HD;

    __shared__ float sK[BK][HD + 4];
    __shared__ float sV[BK][HD + 4];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_idx < N) {
        const uint16_t* qp = Q + (size_t)q_idx * stride_n + h_off;
        q_reg[0] = vis_bf16_to_f32(qp[lane + 0]);
        q_reg[1] = vis_bf16_to_f32(qp[lane + 32]);
        q_reg[2] = vis_bf16_to_f32(qp[lane + 64]);
        q_reg[3] = vis_bf16_to_f32(qp[lane + 96]);
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < N; k0 += BK) {
        const int tile_k = min(BK, N - k0);
        // Cooperatively load BK x 128 K and V into shared memory using 128 threads (each loads 32 elements / 4 tiles)
        for (int r = warp; r < tile_k; r += 4) {
            const uint16_t* kp = K + (size_t)(k0 + r) * stride_n + h_off;
            const uint16_t* vp = V + (size_t)(k0 + r) * stride_n + h_off;
            sK[r][lane + 0]  = vis_bf16_to_f32(kp[lane + 0]);
            sK[r][lane + 32] = vis_bf16_to_f32(kp[lane + 32]);
            sK[r][lane + 64] = vis_bf16_to_f32(kp[lane + 64]);
            sK[r][lane + 96] = vis_bf16_to_f32(kp[lane + 96]);
            sV[r][lane + 0]  = vis_bf16_to_f32(vp[lane + 0]);
            sV[r][lane + 32] = vis_bf16_to_f32(vp[lane + 32]);
            sV[r][lane + 64] = vis_bf16_to_f32(vp[lane + 64]);
            sV[r][lane + 96] = vis_bf16_to_f32(vp[lane + 96]);
        }
        __syncthreads();

        if (q_idx < N) {
            for (int r = 0; r < tile_k; ++r) {
                float p_sum = q_reg[0] * sK[r][lane + 0]
                            + q_reg[1] * sK[r][lane + 32]
                            + q_reg[2] * sK[r][lane + 64]
                            + q_reg[3] * sK[r][lane + 96];
                for (int off = 16; off > 0; off >>= 1) {
                    p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);
                }
                const float qk = p_sum * scale;
                const float m_new = fmaxf(m_i, qk);
                const float alpha = __expf(m_i - m_new);
                const float p = __expf(qk - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
                acc[0] = acc[0] * alpha + p * sV[r][lane + 0];
                acc[1] = acc[1] * alpha + p * sV[r][lane + 32];
                acc[2] = acc[2] * alpha + p * sV[r][lane + 64];
                acc[3] = acc[3] * alpha + p * sV[r][lane + 96];
            }
        }
        __syncthreads();
    }

    if (q_idx < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* op = O + (size_t)q_idx * stride_n + h_off;
        op[lane + 0]  = vis_f32_to_bf16(acc[0] * inv_l);
        op[lane + 32] = vis_f32_to_bf16(acc[1] * inv_l);
        op[lane + 64] = vis_f32_to_bf16(acc[2] * inv_l);
        op[lane + 96] = vis_f32_to_bf16(acc[3] * inv_l);
    }
}

__global__ void k_vis_swiglu_inplace(uint16_t* __restrict__ w1_out, const uint16_t* __restrict__ w3_out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = vis_bf16_to_f32(w1_out[i]);
        float u = vis_bf16_to_f32(w3_out[i]);
        float s = g / (1.0f + __expf(-g));
        w1_out[i] = vis_f32_to_bf16(s * u);
    }
}

// PyTorch F.unfold kernel on [nh, nw] blocks of m x m patches: feature idx = c * m * m + kh * m + kw
__global__ void k_vis_unfold_2d(const uint16_t* __restrict__ x_norm, int gh, int gw, int m, int dim,
                                uint16_t* __restrict__ out_unfold) {
    const int nh = gh / m;
    const int nw = gw / m;
    const int blk = (int)blockIdx.x;
    if (blk >= nh * nw) return;
    const int bi = blk / nw;
    const int bj = blk % nw;
    const int mm = m * m;
    const int feat = dim * mm;
    uint16_t* dst = out_unfold + (size_t)blk * (size_t)feat;
    for (int f = (int)threadIdx.x; f < feat; f += (int)blockDim.x) {
        const int c = f / mm;
        const int k = f % mm;
        const int y = bi * m + k / m;
        const int x = bj * m + k % m;
        dst[f] = x_norm[((size_t)y * (size_t)gw + (size_t)x) * (size_t)dim + (size_t)c];
    }
}

__global__ void k_vis_gelu_tanh_inplace(uint16_t* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = vis_bf16_to_f32(x[i]);
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        float out = 0.5f * v * (1.0f + tanhf(inner));
        x[i] = vis_f32_to_bf16(out);
    }
}

static bool vis_gemm(cublasHandle_t h, const uint16_t* W, const uint16_t* X, uint16_t* Y,
                     int rows, int in_dim, int out_dim, std::string& err) {
    // Row-major Y[rows, out] = X[rows, in] * W[out, in]^T  <==> Col-major C^T = W^T * X^T
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                     out_dim, rows, in_dim,
                                     &alpha,
                                     W, CUDA_R_16BF, in_dim,
                                     X, CUDA_R_16BF, in_dim,
                                     &beta,
                                     Y, CUDA_R_16BF, out_dim,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = "vision: cublasGemmEx failed status=" + std::to_string((int)st);
        return false;
    }
    return true;
}

}  // namespace

NcVisionEncoder::~NcVisionEncoder() { unload(); }

void NcVisionEncoder::unload() {
    if (loaded_ && !cpu_only_) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(dev_id_);
        if (st_) cudaStreamSynchronize((cudaStream_t)st_);
        if (cs_) cudaStreamSynchronize((cudaStream_t)cs_);
        for (int i = 0; i < 2; ++i) {
            if (ev_h2d_[i]) { cudaEventDestroy((cudaEvent_t)ev_h2d_[i]); ev_h2d_[i] = nullptr; }
            if (ev_used_[i]) { cudaEventDestroy((cudaEvent_t)ev_used_[i]); ev_used_[i] = nullptr; }
            if (h_stage_[i]) { cudaFreeHost(h_stage_[i]); h_stage_[i] = nullptr; }
        }
        if (blas_) { cublasDestroy((cublasHandle_t)blas_); blas_ = nullptr; }
        if (st_) { cudaStreamDestroy((cudaStream_t)st_); st_ = nullptr; }
        if (cs_) { cudaStreamDestroy((cudaStream_t)cs_); cs_ = nullptr; }
        cudaSetDevice(prev_dev);
    }
    h_patch_conv_.clear();
    h_ln_pre_.clear();
    h_small_norms_.clear();
    h_blocks_.clear();
    h_patch_merger_.clear();
    h_adapter_in_.clear();
    h_adapter_out_.clear();
    host_bytes_ = 0;
    stage_bytes_ = 0;
    loaded_ = false;
    cpu_only_ = false;
}

bool NcVisionEncoder::load(const NcConfig& cfg, const SafetensorsDir& st, int dev_id, std::string& err,
                           bool cpu_only) {
    unload();
    if (!cfg.has_vision) {
        err = "vision: model config does not define vision_encoder";
        return false;
    }
    const char* cpu_env = std::getenv("STRATA_NC_VISION_CPU");
    cpu_only_ = cpu_only || (cpu_env != nullptr && std::atoi(cpu_env) != 0);
    cfg_ = cfg;
    dev_id_ = cpu_only_ ? -1 : dev_id;
    text_dim_ = cfg.dim;
    const int D = cfg.vis_dim;
    const int I = cfg.vis_inter;
    const int P = cfg.vis_patch_size;
    const int M = cfg.vis_merge_size;
    const int L = cfg.vis_layers;

    if (D <= 0 || I <= 0 || P <= 0 || M <= 0 || L <= 0 || cfg.vis_heads <= 0 || (D / cfg.vis_heads) != 128) {
        err = "vision: unsupported vision geometry (expected head_dim=128)";
        return false;
    }

    auto read_bf16 = [&](const std::string& name, std::vector<uint16_t>& dst, size_t offset_elems, size_t elems) -> bool {
        const auto* loc = st.find(name);
        if (!loc) { err = "vision: missing tensor " + name; return false; }
        if (loc->dtype != "BF16") { err = "vision: expected BF16 for " + name + " got " + loc->dtype; return false; }
        return st.read_into(*loc, dst.data() + offset_elems, elems * 2u, err);
    };

    const size_t pc_elems = (size_t)D * 3u * (size_t)P * (size_t)P;
    h_patch_conv_.resize(pc_elems);
    if (!read_bf16("vision_encoder.patch_conv.weight", h_patch_conv_, 0, pc_elems)) return false;

    h_ln_pre_.resize((size_t)D);
    if (!read_bf16("vision_encoder.ln_pre.weight", h_ln_pre_, 0, (size_t)D)) return false;

    const size_t norm_elems = (size_t)(2 * L + 1) * (size_t)D;
    h_small_norms_.resize(norm_elems);
    for (int l = 0; l < L; ++l) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        if (!read_bf16(p + "attention_norm.weight", h_small_norms_, (size_t)(2 * l + 0) * (size_t)D, (size_t)D)) return false;
        if (!read_bf16(p + "ffn_norm.weight",       h_small_norms_, (size_t)(2 * l + 1) * (size_t)D, (size_t)D)) return false;
    }
    if (!read_bf16("pre_mm_projector_norm.weight", h_small_norms_, (size_t)(2 * L) * (size_t)D, (size_t)D)) return false;

    const size_t dd = (size_t)D * (size_t)D;
    const size_t id = (size_t)I * (size_t)D;
    block_elems_ = 4u * dd + 3u * id; // wq, wk, wv, wo, w1, w3, w2
    h_blocks_.resize((size_t)L * block_elems_);
    for (int l = 0; l < L; ++l) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        size_t off = (size_t)l * block_elems_;
        if (!read_bf16(p + "attention.wq.weight",    h_blocks_, off + 0u * dd, dd)) return false;
        if (!read_bf16(p + "attention.wk.weight",    h_blocks_, off + 1u * dd, dd)) return false;
        if (!read_bf16(p + "attention.wv.weight",    h_blocks_, off + 2u * dd, dd)) return false;
        if (!read_bf16(p + "attention.wo.weight",    h_blocks_, off + 3u * dd, dd)) return false;
        if (!read_bf16(p + "feed_forward.w1.weight", h_blocks_, off + 4u * dd + 0u * id, id)) return false;
        if (!read_bf16(p + "feed_forward.w3.weight", h_blocks_, off + 4u * dd + 1u * id, id)) return false;
        if (!read_bf16(p + "feed_forward.w2.weight", h_blocks_, off + 4u * dd + 2u * id, id)) return false;
    }

    const size_t pm_elems = (size_t)D * (size_t)D * (size_t)(M * M);
    h_patch_merger_.resize(pm_elems);
    if (!read_bf16("patch_merger.merging_layer.weight", h_patch_merger_, 0, pm_elems)) return false;

    const size_t ai_elems = (size_t)text_dim_ * (size_t)D;
    const size_t ao_elems = (size_t)text_dim_ * (size_t)text_dim_;
    h_adapter_in_.resize(ai_elems);
    h_adapter_out_.resize(ao_elems);
    if (!read_bf16("vision_language_adapter.w_in.weight",  h_adapter_in_,  0, ai_elems)) return false;
    if (!read_bf16("vision_language_adapter.w_out.weight", h_adapter_out_, 0, ao_elems)) return false;

    host_bytes_ = (pc_elems + (size_t)D + norm_elems + h_blocks_.size() + pm_elems + ai_elems + ao_elems) * 2u;

    if (cpu_only_) {
        stage_bytes_ = 0;
        loaded_ = true;
        return true;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (cudaSetDevice(dev_id_) != cudaSuccess) {
        err = "vision: cudaSetDevice failed";
        unload();
        return false;
    }
    stage_bytes_ = std::max(block_elems_, pm_elems + ai_elems + ao_elems) * 2u;
    for (int i = 0; i < 2; ++i) {
        if (cudaMallocHost(&h_stage_[i], stage_bytes_) != cudaSuccess) {
            err = "vision: cudaMallocHost staging failed";
            cudaSetDevice(prev_dev);
            unload();
            return false;
        }
        cudaEventCreateWithFlags((cudaEvent_t*)&ev_h2d_[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags((cudaEvent_t*)&ev_used_[i], cudaEventDisableTiming);
    }
    cudaStreamCreateWithFlags((cudaStream_t*)&st_, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags((cudaStream_t*)&cs_, cudaStreamNonBlocking);
    cublasHandle_t bh = nullptr;
    if (cublasCreate(&bh) != CUBLAS_STATUS_SUCCESS) {
        err = "vision: cublasCreate failed";
        cudaSetDevice(prev_dev);
        unload();
        return false;
    }
    cublasSetStream(bh, (cudaStream_t)st_);
    blas_ = bh;
    cudaSetDevice(prev_dev);

    loaded_ = true;
    return true;
}

size_t NcVisionEncoder::room_bytes_for(int n_patches) const {
    const size_t D = (size_t)cfg_.vis_dim;
    const size_t I = (size_t)cfg_.vis_inter;
    const size_t T = (size_t)std::max(4, n_patches);
    const size_t rb = (size_t)std::min<int>(n_patches, 1024);
    const size_t dd = D * D;
    const size_t id = I * D;
    const size_t slot_b = std::max(block_elems_,
        D * D * (size_t)(cfg_.vis_merge_size * cfg_.vis_merge_size) + (size_t)text_dim_ * D + (size_t)text_dim_ * (size_t)text_dim_) * 2u;
    size_t sz = 0;
    sz += align256(T * 3u * (size_t)(cfg_.vis_patch_size * cfg_.vis_patch_size) * 4u)
        + align256(T * 3u * (size_t)(cfg_.vis_patch_size * cfg_.vis_patch_size) * 2u); // rgb_norm (f32) + aligned patches (bf16)
    sz += align256(T * D * 4u);                 // x (FP32 residual)
    sz += align256(T * D * 2u);                 // xn (BF16)
    sz += align256(T * D * 2u);                 // Q
    sz += align256(T * D * 2u);                 // K
    sz += align256(T * D * 2u);                 // V
    sz += align256(T * D * 2u);                 // O / out
    sz += align256(rb * I * 2u) * 2u;           // y1, y3 (sliced FFN)
    sz += align256(rb * D * 2u);                // ffn_out chunk
    sz += align256(h_patch_conv_.size() * 2u);  // patch_conv
    sz += align256(h_ln_pre_.size() * 2u);      // ln_pre
    sz += align256(h_small_norms_.size() * 2u); // small norms
    sz += align256(slot_b) * 2u;                // double-buffered weight slots (also fits projector)
    sz += align256(8u << 20);                   // cuBLAS workspace
    (void)dd; (void)id;
    return sz;
}

size_t NcVisionEncoder::max_room_bytes() const {
    const int side = std::max(1, cfg_.vis_max_image_size / std::max(1, cfg_.vis_patch_size));
    return room_bytes_for(side * side);
}

bool NcVisionEncoder::inspect_image_tokens(const std::string& data_or_url, const NcConfig& cfg,
                                           std::vector<int>& out_tokens, uint64_t* out_hash, std::string& err) {
    std::vector<uint8_t> raw;
    if (!decode_url_or_raw_bytes(data_or_url, raw, err)) return false;
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(raw.data(), (int)raw.size(), &w, &h, &comp) || w <= 0 || h <= 0) {
        err = "vision: unsupported or corrupt image bytes";
        return false;
    }
    int nw = 0, nh = 0, tw = 0, th = 0;
    compute_target_grid(w, h, cfg, nw, nh, tw, th);
    out_tokens = build_image_tokens(nw, nh, cfg);
    if (out_hash) *out_hash = fnv1a_64(raw.data(), raw.size());
    return true;
}

bool NcVisionEncoder::preprocess_image_bytes(const uint8_t* raw, size_t raw_len, const NcConfig& cfg,
                                             NcVisionImage& out, std::string& err) {
    if (!raw || raw_len == 0) {
        err = "vision: empty image bytes";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    uint8_t* pix = stbi_load_from_memory(raw, (int)raw_len, &w, &h, &comp, 0);
    if (!pix || w <= 0 || h <= 0) {
        if (pix) stbi_image_free(pix);
        err = std::string("vision: stbi_load failed (") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown") + ")";
        return false;
    }
    std::vector<uint8_t> rgb;
    normalize_to_rgb_u8(pix, w, h, comp, rgb);
    stbi_image_free(pix);

    int nw = 0, nh = 0, tw = 0, th = 0;
    compute_target_grid(w, h, cfg, nw, nh, tw, th);
    out.width = tw;
    out.height = th;
    out.grid_w = nw;
    out.grid_h = nh;
    out.content_hash = fnv1a_64(raw, raw_len);
    out.token_ids = build_image_tokens(nw, nh, cfg);
    resize_bicubic_and_normalize(rgb.data(), w, h, tw, th, out.normalized_rgb);
    return true;
}

bool NcVisionEncoder::preprocess_image(const std::string& data_or_url, const NcConfig& cfg,
                                       NcVisionImage& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!decode_url_or_raw_bytes(data_or_url, raw, err)) return false;
    return preprocess_image_bytes(raw.data(), raw.size(), cfg, out, err);
}

bool NcVisionEncoder::preprocess_image_file(const std::string& path, const NcConfig& cfg,
                                            NcVisionImage& out, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { err = "vision: cannot open image file: " + path; return false; }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return preprocess_image_bytes(raw.data(), raw.size(), cfg, out, err);
}

bool NcVisionEncoder::encode(const NcVisionImage& img, uint8_t* d_room, size_t room_len,
                             NcEncodedImage& out, std::string& err) {
    if (!loaded_) { err = "vision: encoder not loaded"; return false; }
    if (cpu_only_) return encode_cpu(img, out, err);
    const int P = cfg_.vis_patch_size;
    const int M = cfg_.vis_merge_size;
    const int D = cfg_.vis_dim;
    const int I = cfg_.vis_inter;
    const int H = cfg_.vis_heads;
    const int HD = D / H; // 128
    const int gh = img.height / P;
    const int gw = img.width / P;
    const int N = gh * gw;
    if (N <= 0 || gh % M != 0 || gw % M != 0) {
        err = "vision: invalid aligned dimensions";
        return false;
    }
    const size_t need = room_bytes_for(N);

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(dev_id_);

    uint8_t* tmp_alloc = nullptr;
    uint8_t* base = d_room;
    if (!base || room_len < need) {
        if (cudaMalloc(&tmp_alloc, need) != cudaSuccess) {
            err = "vision: cudaMalloc(" + std::to_string(need >> 20) + " MiB) failed";
            cudaSetDevice(prev_dev);
            return false;
        }
        base = tmp_alloc;
    }

    auto cleanup = [&]() {
        if (tmp_alloc) cudaFree(tmp_alloc);
        cudaSetDevice(prev_dev);
    };

    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };

    const int rb = std::min(N, 1024);
    const size_t patch_elems = (size_t)N * 3u * (size_t)P * (size_t)P;
    const size_t rgb_bytes = align256(img.normalized_rgb.size() * 4u);
    float*    d_rgb_norm = reinterpret_cast<float*>(take(rgb_bytes + patch_elems * 2u));
    float*    d_x        = reinterpret_cast<float*>(take((size_t)N * (size_t)D * 4u));
    uint16_t* d_xn       = reinterpret_cast<uint16_t*>(take((size_t)N * (size_t)D * 2u));
    uint16_t* d_q        = reinterpret_cast<uint16_t*>(take((size_t)N * (size_t)D * 2u));
    uint16_t* d_k        = reinterpret_cast<uint16_t*>(take((size_t)N * (size_t)D * 2u));
    uint16_t* d_v        = reinterpret_cast<uint16_t*>(take((size_t)N * (size_t)D * 2u));
    uint16_t* d_o        = reinterpret_cast<uint16_t*>(take((size_t)N * (size_t)D * 2u));
    uint16_t* d_y1       = reinterpret_cast<uint16_t*>(take((size_t)rb * (size_t)I * 2u));
    uint16_t* d_y3       = reinterpret_cast<uint16_t*>(take((size_t)rb * (size_t)I * 2u));
    uint16_t* d_ffn_out  = reinterpret_cast<uint16_t*>(take((size_t)rb * (size_t)D * 2u));
    uint16_t* d_pconv    = reinterpret_cast<uint16_t*>(take(h_patch_conv_.size() * 2u));
    uint16_t* d_ln_pre   = reinterpret_cast<uint16_t*>(take(h_ln_pre_.size() * 2u));
    uint16_t* d_snorms   = reinterpret_cast<uint16_t*>(take(h_small_norms_.size() * 2u));
    const size_t slot_b = std::max(block_elems_, h_patch_merger_.size() + h_adapter_in_.size() + h_adapter_out_.size()) * 2u;
    uint16_t* d_slot[2] = {
        reinterpret_cast<uint16_t*>(take(slot_b)),
        reinterpret_cast<uint16_t*>(take(slot_b))
    };
    void* d_cublas_ws = take(8u << 20);

    cudaStream_t st = (cudaStream_t)st_;
    cudaStream_t cs = (cudaStream_t)cs_;
    cublasHandle_t bh = (cublasHandle_t)blas_;
    cublasSetWorkspace(bh, d_cublas_ws, 8u << 20);

    cudaMemcpyAsync(d_rgb_norm, img.normalized_rgb.data(), img.normalized_rgb.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_pconv,    h_patch_conv_.data(),      h_patch_conv_.size() * 2u, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_ln_pre,   h_ln_pre_.data(),          h_ln_pre_.size() * 2u, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_snorms,   h_small_norms_.data(),     h_small_norms_.size() * 2u, cudaMemcpyHostToDevice, st);

    // Stage block 0 async on copy stream while patch_conv runs
    auto start_block_h2d = [&](int l) {
        const int s = l & 1;
        // Wait for prior H2D DMA reading h_stage_[s] to finish before host overwrites it!
        if (l >= 2) cudaEventSynchronize((cudaEvent_t)ev_h2d_[s]);
        cudaStreamWaitEvent(cs, (cudaEvent_t)ev_used_[s], 0);
        std::memcpy(h_stage_[s], h_blocks_.data() + (size_t)l * block_elems_, block_elems_ * 2u);
        cudaMemcpyAsync(d_slot[s], h_stage_[s], block_elems_ * 2u, cudaMemcpyHostToDevice, cs);
        cudaEventRecord((cudaEvent_t)ev_h2d_[s], cs);
    };
    cudaEventRecord((cudaEvent_t)ev_used_[0], st);
    cudaEventRecord((cudaEvent_t)ev_used_[1], st);
    if (cfg_.vis_layers > 0) start_block_h2d(0);

    // 1. Patchify [gh*gw, 3*P*P] BF16 -> patch_conv -> x (FP32)
    uint16_t* d_patches = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_rgb_norm) + rgb_bytes);
    k_vis_patchify<<<N, 256, 0, st>>>(d_rgb_norm, img.width, gw, P, d_patches);
    if (!vis_gemm(bh, d_pconv, d_patches, d_xn, N, 3 * P * P, D, err)) { cleanup(); return false; }
    k_vis_rmsnorm_bf16_to_bf16<<<N, 256, 0, st>>>(d_xn, d_ln_pre, D, cfg_.norm_eps, d_o);
    k_vis_bf16_to_f32<<<cdiv((int)((size_t)N * D), 256), 256, 0, st>>>(d_o, d_x, (size_t)N * D);

    const size_t dd = (size_t)D * (size_t)D;
    const size_t id = (size_t)I * (size_t)D;
    const float attn_scale = 1.0f / std::sqrt((float)HD);

    // 2. 30 ViT blocks (streamed double-buffered)
    for (int l = 0; l < cfg_.vis_layers; ++l) {
        const int s = l & 1;
        if (l + 1 < cfg_.vis_layers) start_block_h2d(l + 1);
        cudaStreamWaitEvent(st, (cudaEvent_t)ev_h2d_[s], 0);

        const uint16_t* bw = d_slot[s];
        const uint16_t* wq = bw + 0u * dd;
        const uint16_t* wk = bw + 1u * dd;
        const uint16_t* wv = bw + 2u * dd;
        const uint16_t* wo = bw + 3u * dd;
        const uint16_t* w1 = bw + 4u * dd + 0u * id;
        const uint16_t* w3 = bw + 4u * dd + 1u * id;
        const uint16_t* w2 = bw + 4u * dd + 2u * id;

        const uint16_t* anorm = d_snorms + (size_t)(2 * l + 0) * (size_t)D;
        const uint16_t* fnorm = d_snorms + (size_t)(2 * l + 1) * (size_t)D;

        k_vis_rmsnorm_f32_to_bf16<<<N, 256, 0, st>>>(d_x, anorm, D, cfg_.norm_eps, d_xn);
        if (!vis_gemm(bh, wq, d_xn, d_q, N, D, D, err)) { cleanup(); return false; }
        if (!vis_gemm(bh, wk, d_xn, d_k, N, D, D, err)) { cleanup(); return false; }
        if (!vis_gemm(bh, wv, d_xn, d_v, N, D, D, err)) { cleanup(); return false; }

        k_vis_rope_2d_interleaved<<<N, 256, 0, st>>>(d_q, N, H, HD, gw, cfg_.vis_rope_theta);
        k_vis_rope_2d_interleaved<<<N, 256, 0, st>>>(d_k, N, H, HD, gw, cfg_.vis_rope_theta);

        dim3 grid_attn((unsigned)cdiv(N, 4), (unsigned)H);
        k_vis_flash_attn_hd128<<<grid_attn, 128, 0, st>>>(d_q, d_k, d_v, d_o, N, H, attn_scale);
        if (!vis_gemm(bh, wo, d_o, d_xn, N, D, D, err)) { cleanup(); return false; }
        k_vis_add_bf16_to_f32<<<cdiv((int)((size_t)N * D), 256), 256, 0, st>>>(d_x, d_xn, (size_t)N * D);

        k_vis_rmsnorm_f32_to_bf16<<<N, 256, 0, st>>>(d_x, fnorm, D, cfg_.norm_eps, d_xn);
        for (int r0 = 0; r0 < N; r0 += rb) {
            const int rc = std::min(rb, N - r0);
            const uint16_t* xr = d_xn + (size_t)r0 * (size_t)D;
            if (!vis_gemm(bh, w1, xr, d_y1, rc, D, I, err)) { cleanup(); return false; }
            if (!vis_gemm(bh, w3, xr, d_y3, rc, D, I, err)) { cleanup(); return false; }
            k_vis_swiglu_inplace<<<cdiv((int)((size_t)rc * I), 256), 256, 0, st>>>(d_y1, d_y3, (size_t)rc * I);
            if (!vis_gemm(bh, w2, d_y1, d_ffn_out, rc, I, D, err)) { cleanup(); return false; }
            k_vis_add_bf16_to_f32<<<cdiv((int)((size_t)rc * D), 256), 256, 0, st>>>(
                d_x + (size_t)r0 * (size_t)D, d_ffn_out, (size_t)rc * D);
        }
        cudaEventRecord((cudaEvent_t)ev_used_[s], st);
    }

    // 3. Upload projector weights into d_slot[0] (reuses slot after last even block)
    const size_t pm_elems = h_patch_merger_.size();
    const size_t ai_elems = h_adapter_in_.size();
    const size_t ao_elems = h_adapter_out_.size();
    if (cfg_.vis_layers > 0) cudaEventSynchronize((cudaEvent_t)ev_h2d_[0]);
    cudaStreamWaitEvent(cs, (cudaEvent_t)ev_used_[0], 0);
    std::memcpy(h_stage_[0],                         h_patch_merger_.data(), pm_elems * 2u);
    std::memcpy(h_stage_[0] + pm_elems,              h_adapter_in_.data(),   ai_elems * 2u);
    std::memcpy(h_stage_[0] + pm_elems + ai_elems,   h_adapter_out_.data(),  ao_elems * 2u);
    cudaMemcpyAsync(d_slot[0], h_stage_[0], (pm_elems + ai_elems + ao_elems) * 2u, cudaMemcpyHostToDevice, cs);
    cudaEventRecord((cudaEvent_t)ev_h2d_[0], cs);

    // 4. Pre-MM RMSNorm -> 2x2 unfold -> PatchMerger -> Adapter(w_in -> gelu_tanh -> w_out)
    const uint16_t* pre_mm_w = d_snorms + (size_t)(2 * cfg_.vis_layers) * (size_t)D;
    k_vis_rmsnorm_f32_to_bf16<<<N, 256, 0, st>>>(d_x, pre_mm_w, D, cfg_.norm_eps, d_xn);

    const int n_vis_toks = img.grid_h * img.grid_w;
    // Reuse d_q/d_k/d_v/d_o contiguous region (>= 4 * N * D * 2 bytes, exact fit for unfold [N/4, 4*D]!)
    uint16_t* d_unfold = d_q;
    k_vis_unfold_2d<<<n_vis_toks, 256, 0, st>>>(d_xn, gh, gw, M, D, d_unfold);

    cudaStreamWaitEvent(st, (cudaEvent_t)ev_h2d_[0], 0);
    const uint16_t* d_pm = d_slot[0];
    const uint16_t* d_ai = d_slot[0] + pm_elems;
    const uint16_t* d_ao = d_slot[0] + pm_elems + ai_elems;

    uint16_t* d_merged = d_xn;
    uint16_t* d_hid    = reinterpret_cast<uint16_t*>(d_x);
    uint16_t* d_final  = d_o;
    if (!vis_gemm(bh, d_pm, d_unfold, d_merged, n_vis_toks, D * M * M, D, err)) { cleanup(); return false; }
    if (!vis_gemm(bh, d_ai, d_merged, d_hid,    n_vis_toks, D, text_dim_, err)) { cleanup(); return false; }
    k_vis_gelu_tanh_inplace<<<cdiv((int)((size_t)n_vis_toks * text_dim_), 256), 256, 0, st>>>(
        d_hid, (size_t)n_vis_toks * (size_t)text_dim_);
    if (!vis_gemm(bh, d_ao, d_hid, d_final, n_vis_toks, text_dim_, text_dim_, err)) { cleanup(); return false; }

    out.grid_w = img.grid_w;
    out.grid_h = img.grid_h;
    out.content_hash = img.content_hash;
    out.token_ids = img.token_ids;
    out.embeddings_bf16.resize((size_t)n_vis_toks * (size_t)text_dim_);
    cudaMemcpyAsync(out.embeddings_bf16.data(), d_final, (size_t)n_vis_toks * (size_t)text_dim_ * 2u,
                    cudaMemcpyDeviceToHost, st);
    cudaError_t ce = cudaStreamSynchronize(st);
    if (ce != cudaSuccess) {
        err = std::string("vision: cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
        cleanup();
        return false;
    }
    cleanup();
    return true;
}

// ---- Zero-VRAM Host CPU Pixtral Vision Encoder (STRATA_NC_VISION_CPU=1) ----
// Matches the CUDA Pixtral path numerically with 0 B GPU VRAM allocation.
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Inspired by NimbleChonk zero-VRAM CPU Pixtral vision encoder (BSD-3-Clause).
namespace {

inline float cpu_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t cpu_f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + round_bias) >> 16);
}

inline float cpu_dot_f32_bf16(const float* x, const uint16_t* w, int K) noexcept {
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 15 < K; k += 16) {
        __m128i w0_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k));
        __m128i w1_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 8));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1_16), 16));
        __m256 x0 = _mm256_loadu_ps(x + k);
        __m256 x1 = _mm256_loadu_ps(x + k + 8);
        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        acc1 = _mm256_fmadd_ps(x1, w1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, shuf);
    float sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    for (; k < K; ++k) sum += x[k] * cpu_bf16_to_f32(w[k]);
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += x[k] * cpu_bf16_to_f32(w[k]);
    return sum;
#endif
}

template <typename Fn>
void vis_parallel_for(int count, int n_threads, Fn&& fn) {
    if (count <= 0) return;
    const int T = std::max(1, std::min(n_threads, count));
    if (T == 1) {
        fn(0, count);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)(T - 1));
    for (int t = 0; t < T; ++t) {
        int b = (count * t) / T;
        int e = (count * (t + 1)) / T;
        if (t + 1 == T) {
            fn(b, e);
        } else {
            workers.emplace_back([&, b, e]() { fn(b, e); });
        }
    }
    for (auto& w : workers) w.join();
}

// Multi-threaded BF16 weight * F32 input GEMM: Y[rows, out_dim] = X[rows, in_dim] * W[out_dim, in_dim]^T
// Rounds outputs through BF16 (matching cuBLAS BF16-TC output precision) and stores as F32 for downstream ops.
void vis_gemm_cpu_f32(const uint16_t* W, const float* X, float* Y,
                      int rows, int in_dim, int out_dim, int n_threads) {
    vis_parallel_for(out_dim, n_threads, [&](int c0, int c1) {
        for (int o = c0; o < c1; ++o) {
            const uint16_t* wr = W + (size_t)o * (size_t)in_dim;
            for (int r = 0; r < rows; ++r) {
                const float* xr = X + (size_t)r * (size_t)in_dim;
                Y[(size_t)r * (size_t)out_dim + (size_t)o] = cpu_bf16_to_f32(cpu_f32_to_bf16(cpu_dot_f32_bf16(xr, wr, in_dim)));
            }
        }
    });
}

void vis_rmsnorm_cpu(const float* x, const uint16_t* w, float* out,
                     int rows, int dim, float eps, int n_threads) {
    vis_parallel_for(rows, n_threads, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + (size_t)r * (size_t)dim;
            float* dr = out + (size_t)r * (size_t)dim;
            double ss = 0.0;
            for (int i = 0; i < dim; ++i) ss += (double)xr[i] * (double)xr[i];
            const float rs = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
            for (int i = 0; i < dim; ++i) {
                dr[i] = cpu_bf16_to_f32(cpu_f32_to_bf16(cpu_bf16_to_f32(w[i]) * (xr[i] * rs)));
            }
        }
    });
}

void vis_rope_2d_cpu(float* qk, int N, int heads, int hd, int gw, float theta, int n_threads) {
    const int half = hd >> 1;
    const int nf = hd >> 2;
    std::vector<float> inv_freq((size_t)half);
    for (int pair = 0; pair < half; ++pair) {
        const bool is_x = (pair >= nf);
        const int j = is_x ? (pair - nf) : pair;
        const int k_exp = is_x ? (2 * j + 1) : (2 * j);
        inv_freq[(size_t)pair] = std::pow(theta, -(float)(2 * k_exp) / (float)hd);
    }
    vis_parallel_for(N, n_threads, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float pos_y = (float)(r / gw);
            const float pos_x = (float)(r % gw);
            float* row = qk + (size_t)r * (size_t)(heads * hd);
            for (int h = 0; h < heads; ++h) {
                float* hr = row + (size_t)h * (size_t)hd;
                for (int pair = 0; pair < half; ++pair) {
                    const float ang = ((pair >= nf) ? pos_x : pos_y) * inv_freq[(size_t)pair];
                    const float sn = std::sin(ang);
                    const float cs = std::cos(ang);
                    const float x0 = hr[pair * 2 + 0];
                    const float x1 = hr[pair * 2 + 1];
                    hr[pair * 2 + 0] = cpu_bf16_to_f32(cpu_f32_to_bf16(x0 * cs - x1 * sn));
                    hr[pair * 2 + 1] = cpu_bf16_to_f32(cpu_f32_to_bf16(x1 * cs + x0 * sn));
                }
            }
        }
    });
}

void vis_flash_attn_cpu(const float* Q, const float* K, const float* V, float* O,
                        int N, int heads, int hd, float scale, int n_threads) {
    const int stride = heads * hd;
    vis_parallel_for(heads, n_threads, [&](int h0, int h1) {
        std::vector<float> acc((size_t)hd);
        for (int h = h0; h < h1; ++h) {
            const int hoff = h * hd;
            for (int qi = 0; qi < N; ++qi) {
                const float* qp = Q + (size_t)qi * (size_t)stride + hoff;
                float m_i = -1e30f;
                float l_i = 0.0f;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int ki = 0; ki < N; ++ki) {
                    const float* kp = K + (size_t)ki * (size_t)stride + hoff;
                    const float* vp = V + (size_t)ki * (size_t)stride + hoff;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                    const float qk = dot * scale;
                    const float m_new = std::max(m_i, qk);
                    const float alpha = std::exp(m_i - m_new);
                    const float p = std::exp(qk - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                    for (int d = 0; d < hd; ++d) acc[(size_t)d] = acc[(size_t)d] * alpha + p * vp[d];
                }
                const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                float* op = O + (size_t)qi * (size_t)stride + hoff;
                for (int d = 0; d < hd; ++d) op[d] = cpu_bf16_to_f32(cpu_f32_to_bf16(acc[(size_t)d] * inv_l));
            }
        }
    });
}

}  // namespace

bool NcVisionEncoder::encode_cpu(const NcVisionImage& img, NcEncodedImage& out, std::string& err) {
    if (!loaded_) { err = "vision(cpu): encoder not loaded"; return false; }
    const int P  = cfg_.vis_patch_size;
    const int M  = cfg_.vis_merge_size;
    const int D  = cfg_.vis_dim;
    const int I  = cfg_.vis_inter;
    const int H  = cfg_.vis_heads;
    const int HD = D / H;
    const int gh = img.height / P;
    const int gw = img.width / P;
    const int N  = gh * gw;
    if (N <= 0 || gh % M != 0 || gw % M != 0) {
        err = "vision(cpu): invalid aligned dimensions";
        return false;
    }

    int n_threads = (int)std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    if (const char* te = std::getenv("STRATA_NC_VISION_THREADS")) {
        int v = std::atoi(te);
        if (v > 0) n_threads = v;
    }

    // 1. Patchify [N, 3*P*P] -> patch_conv -> ln_pre -> x (FP32)
    const int pp = P * P;
    const int feat = 3 * pp;
    std::vector<float> patches((size_t)N * (size_t)feat);
    vis_parallel_for(N, n_threads, [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            float* dst = patches.data() + (size_t)i * (size_t)feat;
            for (int f = 0; f < feat; ++f) {
                const int c = f / pp;
                const int rem = f % pp;
                const int y = (i / gw) * P + rem / P;
                const int x = (i % gw) * P + rem % P;
                float v = img.normalized_rgb[((size_t)y * (size_t)img.width + (size_t)x) * 3u + (size_t)c];
                dst[f] = cpu_bf16_to_f32(cpu_f32_to_bf16(v));
            }
        }
    });

    std::vector<float> x((size_t)N * (size_t)D);
    std::vector<float> xn((size_t)N * (size_t)D);
    vis_gemm_cpu_f32(h_patch_conv_.data(), patches.data(), xn.data(), N, feat, D, n_threads);
    vis_rmsnorm_cpu(xn.data(), h_ln_pre_.data(), x.data(), N, D, cfg_.norm_eps, n_threads);

    std::vector<float> q((size_t)N * (size_t)D);
    std::vector<float> k((size_t)N * (size_t)D);
    std::vector<float> v((size_t)N * (size_t)D);
    std::vector<float> o((size_t)N * (size_t)D);
    const int rb = std::min(N, 256);
    std::vector<float> y1((size_t)rb * (size_t)I);
    std::vector<float> y3((size_t)rb * (size_t)I);
    std::vector<float> ffn_out((size_t)rb * (size_t)D);

    const size_t dd = (size_t)D * (size_t)D;
    const size_t id = (size_t)I * (size_t)D;
    const float attn_scale = 1.0f / std::sqrt((float)HD);

    // 2. ViT blocks (0 B GPU VRAM)
    for (int l = 0; l < cfg_.vis_layers; ++l) {
        const uint16_t* bw = h_blocks_.data() + (size_t)l * block_elems_;
        const uint16_t* wq = bw + 0u * dd;
        const uint16_t* wk = bw + 1u * dd;
        const uint16_t* wv = bw + 2u * dd;
        const uint16_t* wo = bw + 3u * dd;
        const uint16_t* w1 = bw + 4u * dd + 0u * id;
        const uint16_t* w3 = bw + 4u * dd + 1u * id;
        const uint16_t* w2 = bw + 4u * dd + 2u * id;
        const uint16_t* anorm = h_small_norms_.data() + (size_t)(2 * l + 0) * (size_t)D;
        const uint16_t* fnorm = h_small_norms_.data() + (size_t)(2 * l + 1) * (size_t)D;

        vis_rmsnorm_cpu(x.data(), anorm, xn.data(), N, D, cfg_.norm_eps, n_threads);
        vis_gemm_cpu_f32(wq, xn.data(), q.data(), N, D, D, n_threads);
        vis_gemm_cpu_f32(wk, xn.data(), k.data(), N, D, D, n_threads);
        vis_gemm_cpu_f32(wv, xn.data(), v.data(), N, D, D, n_threads);

        vis_rope_2d_cpu(q.data(), N, H, HD, gw, cfg_.vis_rope_theta, n_threads);
        vis_rope_2d_cpu(k.data(), N, H, HD, gw, cfg_.vis_rope_theta, n_threads);
        vis_flash_attn_cpu(q.data(), k.data(), v.data(), o.data(), N, H, HD, attn_scale, n_threads);

        vis_gemm_cpu_f32(wo, o.data(), xn.data(), N, D, D, n_threads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += xn[i];

        vis_rmsnorm_cpu(x.data(), fnorm, xn.data(), N, D, cfg_.norm_eps, n_threads);
        for (int r0 = 0; r0 < N; r0 += rb) {
            const int rc = std::min(rb, N - r0);
            const float* xr = xn.data() + (size_t)r0 * (size_t)D;
            vis_gemm_cpu_f32(w1, xr, y1.data(), rc, D, I, n_threads);
            vis_gemm_cpu_f32(w3, xr, y3.data(), rc, D, I, n_threads);
            const size_t ni = (size_t)rc * (size_t)I;
            for (size_t i = 0; i < ni; ++i) {
                float g = y1[i];
                float s = g / (1.0f + std::exp(-g));
                y1[i] = cpu_bf16_to_f32(cpu_f32_to_bf16(s * y3[i]));
            }
            vis_gemm_cpu_f32(w2, y1.data(), ffn_out.data(), rc, I, D, n_threads);
            float* xd = x.data() + (size_t)r0 * (size_t)D;
            const size_t nd = (size_t)rc * (size_t)D;
            for (size_t i = 0; i < nd; ++i) xd[i] += ffn_out[i];
        }
    }

    // 3. Pre-MM RMSNorm -> 2x2 unfold -> PatchMerger -> Adapter(w_in -> gelu_tanh -> w_out)
    const uint16_t* pre_mm_w = h_small_norms_.data() + (size_t)(2 * cfg_.vis_layers) * (size_t)D;
    vis_rmsnorm_cpu(x.data(), pre_mm_w, xn.data(), N, D, cfg_.norm_eps, n_threads);

    const int nh = gh / M;
    const int nw = gw / M;
    const int n_vis_toks = nh * nw;
    const int mm = M * M;
    const int ufeat = D * mm;
    std::vector<float> unfold((size_t)n_vis_toks * (size_t)ufeat);
    for (int blk = 0; blk < n_vis_toks; ++blk) {
        const int bi = blk / nw;
        const int bj = blk % nw;
        float* dst = unfold.data() + (size_t)blk * (size_t)ufeat;
        for (int f = 0; f < ufeat; ++f) {
            const int c = f / mm;
            const int kk = f % mm;
            const int y = bi * M + kk / M;
            const int xx = bj * M + kk % M;
            dst[f] = xn[((size_t)y * (size_t)gw + (size_t)xx) * (size_t)D + (size_t)c];
        }
    }

    std::vector<float> merged((size_t)n_vis_toks * (size_t)D);
    std::vector<float> hid((size_t)n_vis_toks * (size_t)text_dim_);
    std::vector<float> fin((size_t)n_vis_toks * (size_t)text_dim_);
    vis_gemm_cpu_f32(h_patch_merger_.data(), unfold.data(), merged.data(), n_vis_toks, ufeat, D, n_threads);
    vis_gemm_cpu_f32(h_adapter_in_.data(),   merged.data(), hid.data(),    n_vis_toks, D, text_dim_, n_threads);
    for (size_t i = 0; i < hid.size(); ++i) {
        float val = hid[i];
        float inner = 0.7978845608028654f * (val + 0.044715f * val * val * val);
        hid[i] = cpu_bf16_to_f32(cpu_f32_to_bf16(0.5f * val * (1.0f + std::tanh(inner))));
    }
    vis_gemm_cpu_f32(h_adapter_out_.data(), hid.data(), fin.data(), n_vis_toks, text_dim_, text_dim_, n_threads);

    out.grid_w = img.grid_w;
    out.grid_h = img.grid_h;
    out.content_hash = img.content_hash;
    out.token_ids = img.token_ids;
    out.embeddings_bf16.resize((size_t)n_vis_toks * (size_t)text_dim_);
    for (size_t i = 0; i < fin.size(); ++i) {
        out.embeddings_bf16[i] = cpu_f32_to_bf16(fin[i]);
    }
    return true;
}

}  // namespace strata::nemochonk
