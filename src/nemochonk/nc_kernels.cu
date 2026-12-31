// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "../core/hkv_kv_opt.hpp"
#include "maya/cuda_l2_hint.cuh"
#include "maya/head2_bf16.cuh"
#include "strata/kernels/dp4a.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <float.h>
#include <mma.h>
#include <vector>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_act_q8 != nullptr && t == 0) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7, out_act_q8, H, dsz);
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 127) == 0);
        k_wide_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T == 1) nc_quant_bf16_to_act_img(out, out_act_q8, 1, H, stream);
    }
}

// Fused dual read: one pass over the 3 FP32 wide-residual streams produces both
// the mixer normed input and the MoE shortcut normed input. Pattern inspired by
// Mistral5-NemoChonk-Preview vLLM `wide_reads` (Apache-2.0); Strata CUDA port by
// Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
__global__ void k_wide_read2_rmsnorm_v4(const float* __restrict__ streams,
                                        const float* __restrict__ read_param,
                                        const __nv_bfloat16* __restrict__ norm_w,
                                        __nv_bfloat16* __restrict__ out,
                                        const float* __restrict__ read_param2,
                                        const __nv_bfloat16* __restrict__ norm_w2,
                                        __nv_bfloat16* __restrict__ out2,
                                        int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    __shared__ float s_warp1[8];
    __shared__ float s_warp2[8];

    const float f10 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f11 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f12 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    const float f20 = prebaked ? read_param2[0] : d_sigmoid(read_param2[0]);
    const float f21 = prebaked ? read_param2[1] : d_sigmoid(read_param2[1]);
    const float f22 = prebaked ? read_param2[2] : d_sigmoid(read_param2[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr1[6];
    float4 xr2[6];
    float sumsq1 = 0.0f;
    float sumsq2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m1, m2;
            m1.x = d_bf16_round(fmaf(a.x, f10, fmaf(b.x, f11, c.x * f12)));
            m1.y = d_bf16_round(fmaf(a.y, f10, fmaf(b.y, f11, c.y * f12)));
            m1.z = d_bf16_round(fmaf(a.z, f10, fmaf(b.z, f11, c.z * f12)));
            m1.w = d_bf16_round(fmaf(a.w, f10, fmaf(b.w, f11, c.w * f12)));
            m2.x = d_bf16_round(fmaf(a.x, f20, fmaf(b.x, f21, c.x * f22)));
            m2.y = d_bf16_round(fmaf(a.y, f20, fmaf(b.y, f21, c.y * f22)));
            m2.z = d_bf16_round(fmaf(a.z, f20, fmaf(b.z, f21, c.z * f22)));
            m2.w = d_bf16_round(fmaf(a.w, f20, fmaf(b.w, f21, c.w * f22)));
            xr1[k] = m1;
            xr2[k] = m2;
            sumsq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, fmaf(m1.w, m1.w, sumsq1))));
            sumsq2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, fmaf(m2.z, m2.z, fmaf(m2.w, m2.w, sumsq2))));
        }
    }

    sumsq1 = warp_reduce_sum(sumsq1);
    sumsq2 = warp_reduce_sum(sumsq2);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) { s_warp1[wid] = sumsq1; s_warp2[wid] = sumsq2; }
    __syncthreads();
    float total1 = (tid < 8) ? s_warp1[tid] : 0.0f;
    float total2 = (tid < 8) ? s_warp2[tid] : 0.0f;
    if (wid == 0) {
        total1 = warp_reduce_sum(total1);
        total2 = warp_reduce_sum(total2);
    }
    if (tid == 0) {
        s_warp1[0] = rsqrtf(total1 / (float)H + eps);
        s_warp2[0] = rsqrtf(total2 / (float)H + eps);
    }
    __syncthreads();
    const float inv1 = s_warp1[0];
    const float inv2 = s_warp2[0];

    const uint2* nw1 = reinterpret_cast<const uint2*>(norm_w);
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w2);
    uint2* dst1 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    uint2* dst2 = reinterpret_cast<uint2*>(out2 + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wb1 = nw1[i];
            uint2 wb2 = nw2[i];
            float2 w101 = nc_bf162_to_f32x2_dev(wb1.x);
            float2 w123 = nc_bf162_to_f32x2_dev(wb1.y);
            float2 w201 = nc_bf162_to_f32x2_dev(wb2.x);
            float2 w223 = nc_bf162_to_f32x2_dev(wb2.y);
            float4 a = xr1[k];
            float4 b = xr2[k];
            uint2 o1, o2;
            o1.x = nc_f32x2_to_bf162_bits(a.x * inv1 * w101.x, a.y * inv1 * w101.y);
            o1.y = nc_f32x2_to_bf162_bits(a.z * inv1 * w123.x, a.w * inv1 * w123.y);
            o2.x = nc_f32x2_to_bf162_bits(b.x * inv2 * w201.x, b.y * inv2 * w201.y);
            o2.y = nc_f32x2_to_bf162_bits(b.z * inv2 * w223.x, b.w * inv2 * w223.y);
            dst1[i] = o1;
            dst2[i] = o2;
        }
    }
}

void nc_wide_read2_rmsnorm(const float* streams,
                           const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                           const float* d_read_param2, const __nv_bfloat16* norm_w2, __nv_bfloat16* out2,
                           int T, int H, int R, float eps, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_read2_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, d_read_param, norm_w, out, d_read_param2, norm_w2, out2, H, eps, prebaked);
    } else {
        nc_wide_read_rmsnorm(streams, d_read_param, norm_w, out, T, H, R, eps, stream, prebaked, nullptr);
        nc_wide_read_rmsnorm(streams, d_read_param2, norm_w2, out2, T, H, R, eps, stream, prebaked, nullptr);
    }
}

// Fused wide write + next read: updates the 3 FP32 streams and immediately mixes the
// updated streams into a BF16 RMSNorm output in the same pass. Pattern inspired by
// Mistral5-NemoChonk-Preview vLLM `wide_reads` (Apache-2.0); Strata CUDA port by
// Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
__global__ void k_wide_write_read_rmsnorm_v4(float* __restrict__ streams,
                                             const __nv_bfloat16* __restrict__ update,
                                             const __nv_bfloat16* __restrict__ extra_update,
                                             const float* __restrict__ write_param,
                                             const float* __restrict__ ret_param,
                                             float max_forget,
                                             const float* __restrict__ read_param,
                                             const __nv_bfloat16* __restrict__ norm_w,
                                             __nv_bfloat16* __restrict__ out,
                                             int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    __shared__ float s_warp[8];

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));
    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)t * H);
    const uint2* eu4 = extra_update ? reinterpret_cast<const uint2*>(extra_update + (int64_t)t * H) : nullptr;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 ub = up4[i];
            float2 u01 = nc_bf162_to_f32x2_dev(ub.x);
            float2 u23 = nc_bf162_to_f32x2_dev(ub.y);
            if (eu4 != nullptr) {
                uint2 eb = eu4[i];
                float2 e01 = nc_bf162_to_f32x2_dev(eb.x);
                float2 e23 = nc_bf162_to_f32x2_dev(eb.y);
                u01.x += e01.x; u01.y += e01.y;
                u23.x += e23.x; u23.y += e23.y;
            }
            float4 s0 = st0[i];
            float4 s1 = st1[i];
            float4 s2 = st2[i];
            s0.x = fmaf(s0.x, r0, w0 * u01.x); s0.y = fmaf(s0.y, r0, w0 * u01.y);
            s0.z = fmaf(s0.z, r0, w0 * u23.x); s0.w = fmaf(s0.w, r0, w0 * u23.y);
            s1.x = fmaf(s1.x, r1, w1 * u01.x); s1.y = fmaf(s1.y, r1, w1 * u01.y);
            s1.z = fmaf(s1.z, r1, w1 * u23.x); s1.w = fmaf(s1.w, r1, w1 * u23.y);
            s2.x = fmaf(s2.x, r2, w2 * u01.x); s2.y = fmaf(s2.y, r2, w2 * u01.y);
            s2.z = fmaf(s2.z, r2, w2 * u23.x); s2.w = fmaf(s2.w, r2, w2 * u23.y);
            st0[i] = s0; st1[i] = s1; st2[i] = s2;
            float4 m;
            m.x = d_bf16_round(fmaf(s0.x, f0, fmaf(s1.x, f1, s2.x * f2)));
            m.y = d_bf16_round(fmaf(s0.y, f0, fmaf(s1.y, f1, s2.y * f2)));
            m.z = d_bf16_round(fmaf(s0.z, f0, fmaf(s1.z, f1, s2.z * f2)));
            m.w = d_bf16_round(fmaf(s0.w, f0, fmaf(s1.w, f1, s2.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
        }
    }
}

// Fused refusal-direction ablation + wide write + next-sublayer read+RMSNorm (R=3, H<=6144).
// Matches ablate_pre_write + nc_wide_write + nc_wide_read_rmsnorm in a single global pass.
__global__ void k_wide_write_read_rmsnorm_v4_abl(float* __restrict__ streams,
                                                 const __nv_bfloat16* __restrict__ update,
                                                 const __nv_bfloat16* __restrict__ extra_update,
                                                 const float* __restrict__ write_param,
                                                 const float* __restrict__ ret_param,
                                                 float max_forget,
                                                 const float* __restrict__ read_param,
                                                 const __nv_bfloat16* __restrict__ norm_w,
                                                 __nv_bfloat16* __restrict__ out,
                                                 const float* __restrict__ ablate_dir,
                                                 const uint8_t* __restrict__ ablate_flags,
                                                 float ablate_scale,
                                                 int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_warp[8];

    const bool do_abl = (ablate_dir != nullptr && ablate_scale != 0.0f &&
                         ablate_flags != nullptr && ablate_flags[t] != 0);

    const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)t * H);
    const uint2* eu4 = extra_update ? reinterpret_cast<const uint2*>(extra_update + (int64_t)t * H) : nullptr;
    const float4* dir4 = do_abl ? reinterpret_cast<const float4*>(ablate_dir) : nullptr;

    float4 ur[6];
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 ub = up4[i];
            float2 u01 = nc_bf162_to_f32x2_dev(ub.x);
            float2 u23 = nc_bf162_to_f32x2_dev(ub.y);
            if (eu4 != nullptr) {
                uint2 eb = eu4[i];
                float2 e01 = nc_bf162_to_f32x2_dev(eb.x);
                float2 e23 = nc_bf162_to_f32x2_dev(eb.y);
                u01.x = d_bf16_round(u01.x + e01.x);
                u01.y = d_bf16_round(u01.y + e01.y);
                u23.x = d_bf16_round(u23.x + e23.x);
                u23.y = d_bf16_round(u23.y + e23.y);
            }
            ur[k] = make_float4(u01.x, u01.y, u23.x, u23.y);
            if (do_abl) {
                float4 d = __ldg(dir4 + i);
                dot = fmaf(u01.x, d.x, fmaf(u01.y, d.y, fmaf(u23.x, d.z, fmaf(u23.y, d.w, dot))));
            }
        }
    }

    float k_abl = 0.0f;
    if (do_abl) {
        float wsum = warp_reduce_sum(dot);
        if (lane == 0) s_warp[wid] = wsum;
        __syncthreads();
        float tot = (tid < 8) ? s_warp[tid] : 0.0f;
        if (wid == 0) tot = warp_reduce_sum(tot);
        if (tid == 0) s_warp[0] = ablate_scale * tot;
        __syncthreads();
        k_abl = s_warp[0];
    }

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));
    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;

    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 u = ur[k];
            if (do_abl) {
                float4 d = __ldg(dir4 + i);
                u.x = d_bf16_round(u.x - k_abl * d.x);
                u.y = d_bf16_round(u.y - k_abl * d.y);
                u.z = d_bf16_round(u.z - k_abl * d.z);
                u.w = d_bf16_round(u.w - k_abl * d.w);
            }
            float4 s0 = st0[i];
            float4 s1 = st1[i];
            float4 s2 = st2[i];
            s0.x = fmaf(s0.x, r0, w0 * u.x); s0.y = fmaf(s0.y, r0, w0 * u.y);
            s0.z = fmaf(s0.z, r0, w0 * u.z); s0.w = fmaf(s0.w, r0, w0 * u.w);
            s1.x = fmaf(s1.x, r1, w1 * u.x); s1.y = fmaf(s1.y, r1, w1 * u.y);
            s1.z = fmaf(s1.z, r1, w1 * u.z); s1.w = fmaf(s1.w, r1, w1 * u.w);
            s2.x = fmaf(s2.x, r2, w2 * u.x); s2.y = fmaf(s2.y, r2, w2 * u.y);
            s2.z = fmaf(s2.z, r2, w2 * u.z); s2.w = fmaf(s2.w, r2, w2 * u.w);
            st0[i] = s0; st1[i] = s1; st2[i] = s2;
            float4 m;
            m.x = d_bf16_round(fmaf(s0.x, f0, fmaf(s1.x, f1, s2.x * f2)));
            m.y = d_bf16_round(fmaf(s0.y, f0, fmaf(s1.y, f1, s2.y * f2)));
            m.z = d_bf16_round(fmaf(s0.z, f0, fmaf(s1.z, f1, s2.z * f2)));
            m.w = d_bf16_round(fmaf(s0.w, f0, fmaf(s1.w, f1, s2.w * f2)));
            ur[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = ur[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
        }
    }
}

void nc_wide_write_read_rmsnorm(float* streams, const __nv_bfloat16* update,
                                const __nv_bfloat16* extra_update,
                                const float* d_write_param, const float* d_ret_param, float max_forget,
                                const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                int T, int H, int R, float eps, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_write_read_rmsnorm_v4<<<T, 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget,
            d_read_param, norm_w, out, H, eps, prebaked);
    } else {
        nc_wide_write(streams, update, extra_update, d_write_param, d_ret_param,
                      max_forget, T, H, R, stream, prebaked);
        nc_wide_read_rmsnorm(streams, d_read_param, norm_w, out, T, H, R, eps, stream, prebaked, nullptr);
    }
}

void nc_wide_write_read_rmsnorm_ablated(float* streams, const __nv_bfloat16* update,
                                        const __nv_bfloat16* extra_update,
                                        const float* d_write_param, const float* d_ret_param, float max_forget,
                                        const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                        const float* ablate_dir, const uint8_t* ablate_flags, float ablate_scale,
                                        int T, int H, int R, float eps, cudaStream_t stream, bool prebaked) {
    if (ablate_dir == nullptr || ablate_flags == nullptr || ablate_scale == 0.0f) {
        nc_wide_write_read_rmsnorm(streams, update, extra_update, d_write_param, d_ret_param, max_forget,
                                   d_read_param, norm_w, out, T, H, R, eps, stream, prebaked);
        return;
    }
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_write_read_rmsnorm_v4_abl<<<T, 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget,
            d_read_param, norm_w, out, ablate_dir, ablate_flags, ablate_scale, H, eps, prebaked);
    } else {
        nc_wide_write_ablated(streams, update, extra_update, d_write_param, d_ret_param, max_forget,
                              ablate_dir, ablate_flags, ablate_scale, T, H, R, stream, prebaked);
        nc_wide_read_rmsnorm(streams, d_read_param, norm_w, out, T, H, R, eps, stream, prebaked, nullptr);
    }
}

// Fused (update + optional extra_update) -> optional refusal-direction ablation -> wide write (R=3, H<=6144).
// Eliminates nc_add_bf16 + k_ablate_rows_bf16 + nc_wide_write (3 kernels -> 1) on MoE/Dense/NONE outputs.
__global__ void k_wide_write_v4_abl(float* __restrict__ streams,
                                    const __nv_bfloat16* __restrict__ update,
                                    const __nv_bfloat16* __restrict__ extra_update,
                                    const float* __restrict__ write_param,
                                    const float* __restrict__ ret_param,
                                    float max_forget,
                                    const float* __restrict__ ablate_dir,
                                    const uint8_t* __restrict__ ablate_flags,
                                    float ablate_scale,
                                    int H, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float s_warp[8];

    const bool do_abl = (ablate_dir != nullptr && ablate_scale != 0.0f &&
                         ablate_flags != nullptr && ablate_flags[t] != 0);

    const uint2* up4 = reinterpret_cast<const uint2*>(update + (int64_t)t * H);
    const uint2* eu4 = extra_update ? reinterpret_cast<const uint2*>(extra_update + (int64_t)t * H) : nullptr;
    const float4* dir4 = do_abl ? reinterpret_cast<const float4*>(ablate_dir) : nullptr;

    float4 ur[6];
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 ub = up4[i];
            float2 u01 = nc_bf162_to_f32x2_dev(ub.x);
            float2 u23 = nc_bf162_to_f32x2_dev(ub.y);
            if (eu4 != nullptr) {
                uint2 eb = eu4[i];
                float2 e01 = nc_bf162_to_f32x2_dev(eb.x);
                float2 e23 = nc_bf162_to_f32x2_dev(eb.y);
                u01.x = d_bf16_round(u01.x + e01.x);
                u01.y = d_bf16_round(u01.y + e01.y);
                u23.x = d_bf16_round(u23.x + e23.x);
                u23.y = d_bf16_round(u23.y + e23.y);
            }
            ur[k] = make_float4(u01.x, u01.y, u23.x, u23.y);
            if (do_abl) {
                float4 d = __ldg(dir4 + i);
                dot = fmaf(u01.x, d.x, fmaf(u01.y, d.y, fmaf(u23.x, d.z, fmaf(u23.y, d.w, dot))));
            }
        }
    }

    float k_abl = 0.0f;
    if (do_abl) {
        float wsum = warp_reduce_sum(dot);
        if (lane == 0) s_warp[wid] = wsum;
        __syncthreads();
        float tot = (tid < 8) ? s_warp[tid] : 0.0f;
        if (wid == 0) tot = warp_reduce_sum(tot);
        if (tid == 0) s_warp[0] = ablate_scale * tot;
        __syncthreads();
        k_abl = s_warp[0];
    }

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 u = ur[k];
            if (do_abl) {
                float4 d = __ldg(dir4 + i);
                u.x = d_bf16_round(u.x - k_abl * d.x);
                u.y = d_bf16_round(u.y - k_abl * d.y);
                u.z = d_bf16_round(u.z - k_abl * d.z);
                u.w = d_bf16_round(u.w - k_abl * d.w);
            }
            float4 s0 = st0[i], s1 = st1[i], s2 = st2[i];
            s0.x = fmaf(s0.x, r0, w0 * u.x); s0.y = fmaf(s0.y, r0, w0 * u.y);
            s0.z = fmaf(s0.z, r0, w0 * u.z); s0.w = fmaf(s0.w, r0, w0 * u.w);
            s1.x = fmaf(s1.x, r1, w1 * u.x); s1.y = fmaf(s1.y, r1, w1 * u.y);
            s1.z = fmaf(s1.z, r1, w1 * u.z); s1.w = fmaf(s1.w, r1, w1 * u.w);
            s2.x = fmaf(s2.x, r2, w2 * u.x); s2.y = fmaf(s2.y, r2, w2 * u.y);
            s2.z = fmaf(s2.z, r2, w2 * u.z); s2.w = fmaf(s2.w, r2, w2 * u.w);
            st0[i] = s0; st1[i] = s1; st2[i] = s2;
        }
    }
}

void nc_wide_write_ablated(float* streams, const __nv_bfloat16* update,
                           const __nv_bfloat16* extra_update,
                           const float* d_write_param, const float* d_ret_param,
                           float max_forget, const float* ablate_dir, const uint8_t* ablate_flags,
                           float ablate_scale, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (ablate_dir == nullptr || ablate_flags == nullptr || ablate_scale == 0.0f) {
        nc_wide_write(streams, update, extra_update, d_write_param, d_ret_param,
                      max_forget, T, H, R, stream, prebaked);
        return;
    }
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_write_v4_abl<<<T, 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget,
            ablate_dir, ablate_flags, ablate_scale, H, prebaked);
    } else {
        nc_wide_write(streams, update, extra_update, d_write_param, d_ret_param,
                      max_forget, T, H, R, stream, prebaked);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        k_wide_write_v4<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// Refusal-direction ablation: projects the unit direction out of bf16 sublayer outputs in place
// (row <- row - scale * (row . dir) * dir) right before the wide residual write. A row is skipped
// unless flags[r] != 0. Weights untouched: runtime projection only.
__global__ void k_ablate_rows_bf16(__nv_bfloat16* __restrict__ y, const float* __restrict__ dir,
                                   const uint8_t* __restrict__ flags, float scale, int T, int H) {
    const int r = blockIdx.x;
    if (r >= T) return;
    if (!flags[r]) return;
    __nv_bfloat16* row = y + (size_t)r * (size_t)H;
    float dot = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float v = nc_bf16_to_f32_dev(row[h]);
        dot += v * dir[h];
    }
    __shared__ float s_warp[8];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float wsum = warp_reduce_sum(dot);
    if (lane == 0) s_warp[wid] = wsum;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? s_warp[threadIdx.x] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (threadIdx.x == 0) s_warp[0] = scale * tot;
    __syncthreads();
    const float k = s_warp[0];
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float v = nc_bf16_to_f32_dev(row[h]);
        row[h] = nc_f32_to_bf16_dev(v - k * dir[h]);
    }
}

// Host launcher: T rows of H bf16, in place, on stream st (device must be current).
void nc_ablate_rows_bf16(__nv_bfloat16* y, const float* dir, const uint8_t* flags, float scale,
                         int T, int H, cudaStream_t st) {
    if (T <= 0 || scale == 0.0f || H <= 0) return;
    k_ablate_rows_bf16<<<(unsigned)T, 256, 0, st>>>(y, dir, flags, scale, T, H);
}

// NemoSand cross-model Engram graft injection: signed-sqrt sigmoid gate over RMS-normalized
// (wide stream, projected key) with post-sigmoid sparse threshold / stream mask, then adds val.
__global__ void __launch_bounds__(256) k_engram_inject_f32(
        float* __restrict__ streams,
        const float* __restrict__ kv,
        const float* __restrict__ gate_w,
        const float* __restrict__ alpha,
        const float* __restrict__ tau,
        const float* __restrict__ smooth,
        const float* __restrict__ keep,
        float sm0, float sm1, float sm2,
        int H, float eps) {
    const int t = blockIdx.y;
    const int r = blockIdx.x;
    const float sm = (r == 0) ? sm0 : ((r == 1) ? sm1 : sm2);
    if (sm == 0.0f || keep[t] == 0.0f || alpha[t] == 0.0f) return;

    float* x = streams + (size_t)t * 3u * (size_t)H + (size_t)r * (size_t)H;
    const float* kvt = kv + (size_t)t * 4u * (size_t)H;
    const float* key = kvt + (size_t)r * (size_t)H;
    const float* val = kvt + 3u * (size_t)H;
    const float* w   = gate_w + (size_t)r * (size_t)H;

    float sx = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        const float xv = x[h];
        const float kvv = key[h];
        sx = fmaf(xv, xv, sx);
        sk = fmaf(kvv, kvv, sk);
        sd = fmaf(xv * kvv, w[h], sd);
    }
    sx = warp_reduce_sum(sx);
    sk = warp_reduce_sum(sk);
    sd = warp_reduce_sum(sd);
    __shared__ float s_warp[3][8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[0][wid] = sx;
        s_warp[1][wid] = sk;
        s_warp[2][wid] = sd;
    }
    __syncthreads();
    float tx = (threadIdx.x < 8) ? s_warp[0][threadIdx.x] : 0.0f;
    float tk = (threadIdx.x < 8) ? s_warp[1][threadIdx.x] : 0.0f;
    float td = (threadIdx.x < 8) ? s_warp[2][threadIdx.x] : 0.0f;
    if (wid == 0) {
        tx = warp_reduce_sum(tx);
        tk = warp_reduce_sum(tk);
        td = warp_reduce_sum(td);
    }
    __shared__ float s_gate;
    if (threadIdx.x == 0) {
        const float inv_h = 1.0f / (float)H;
        const float rstd_x = rsqrtf(tx * inv_h + eps);
        const float rstd_k = rsqrtf(tk * inv_h + eps);
        const float dot = td * rstd_x * rstd_k * rsqrtf((float)H);
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float signed_mag = (dot < 0.0f) ? -mag : mag;
        float gate = 1.0f / (1.0f + expf(-signed_mag));
        const float tvt = tau[t];
        const float stv = smooth[t];
        if (stv > 0.0f) {
            const float z = (gate - tvt) / stv;
            const float sig = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z)))
                                          : (expf(z) / (1.0f + expf(z)));
            const float ind = fminf(fmaxf(1.03019738f * sig - 0.03019738f, 0.0f), 1.0f);
            gate = fminf(fmaxf(gate * ind, 0.0f), 1.0f);
        } else {
            gate = fminf(fmaxf(gate - tvt, 0.0f), 1.0f);
        }
        s_gate = gate * sm * keep[t] * alpha[t];
    }
    __syncthreads();
    const float g = s_gate;
    if (g != 0.0f) {
        for (int h = threadIdx.x; h < H; h += blockDim.x) {
            x[h] = fmaf(g, val[h], x[h]);
        }
    }
}

void nc_engram_inject_f32(float* streams, const float* kv, const float* gate_w,
                          const float* alpha, const float* tau, const float* smooth,
                          const float* keep, const float stream_mask[3],
                          int T, int H, float eps, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    dim3 grid(3, (unsigned)T);
    k_engram_inject_f32<<<grid, 256, 0, stream>>>(
            streams, kv, gate_w, alpha, tau, smooth, keep,
            stream_mask[0], stream_mask[1], stream_mask[2], H, eps);
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr && t == 0) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    k_rmsnorm_tmpl<__nv_bfloat16><<<T, 256, 0, stream>>>(in, w, out, H, eps, nullptr, 0);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr && t == 0) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(i >> 5), (int)(i & 31), out_act_q8, (int)n, dsz);
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && (n & 31) == 0);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz((int)n) : 0);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(v, (int)(i >> 5), (int)(i & 31), out_act_q8, (int)n, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && (n & 31) == 0);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz((int)n) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_3_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2, int T) {
    const int tot = d0 + d1 + d2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    o2[(int64_t)t * d2 + c] = v;
}

void nc_split_3_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2);
    k_split_3_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 BF16 <-> FP16 conversion helpers for FP16 Tensor Core cuBLAS fallback ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 fast path + M<=4) + Multi-SM cuBLAS TC GEMM
// ============================================================================
// Vectorized 1-row, 2-row, and 4-row BF16 GEMV (amortizes A loads 4x for LM head & dense M=1!)
template <typename OutT>
__global__ void __launch_bounds__(128, 8)
k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
               const __nv_bfloat16* __restrict__ W,
               OutT* __restrict__ C,
               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
              fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
              fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
              fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

__device__ __forceinline__ float bf16_dot8_f32(
    const uint4& wv,
    const float2& a0, const float2& a1, const float2& a2, const float2& a3,
    float acc) {
    float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
    float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
    float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
    float2 w3 = nc_bf162_to_f32x2_dev(wv.w);
    return fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
           fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
           fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
           fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
}

template <typename OutT>
__global__ void __launch_bounds__(128, 6)
k_bf16_gemv_m1_4r(const __nv_bfloat16* __restrict__ A,
                  const __nv_bfloat16* __restrict__ W,
                  OutT* __restrict__ C,
                  int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 4;
    if (row0 >= N) return;

    const int K8 = K >> 3;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W + (int64_t)row0 * K);
    const uint4* w_r1 = w_r0 + K8;
    const uint4* w_r2 = w_r1 + K8;
    const uint4* w_r3 = w_r2 + K8;
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 av = __ldg(a_row + j);
        uint4 wv0 = maya::cuda_hint::ld_evict_first_u4(w_r0 + j, l2pol);
        uint4 wv1 = maya::cuda_hint::ld_evict_first_u4(w_r1 + j, l2pol);
        uint4 wv2 = maya::cuda_hint::ld_evict_first_u4(w_r2 + j, l2pol);
        uint4 wv3 = maya::cuda_hint::ld_evict_first_u4(w_r3 + j, l2pol);
        float2 a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = bf16_dot8_f32(wv0, a0, a1, a2, a3, acc0);
        acc1 = bf16_dot8_f32(wv1, a0, a1, a2, a3, acc1);
        acc2 = bf16_dot8_f32(wv2, a0, a1, a2, a3, acc2);
        acc3 = bf16_dot8_f32(wv3, a0, a1, a2, a3, acc3);
    }
    float s0 = warp_reduce_sum(acc0);
    float s1 = warp_reduce_sum(acc1);
    float s2 = warp_reduce_sum(acc2);
    float s3 = warp_reduce_sum(acc3);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            C[row0 + 0] = nc_f32_to_bf16_dev(s0);
            C[row0 + 1] = nc_f32_to_bf16_dev(s1);
            C[row0 + 2] = nc_f32_to_bf16_dev(s2);
            C[row0 + 3] = nc_f32_to_bf16_dev(s3);
        } else {
            C[row0 + 0] = s0;
            C[row0 + 1] = s1;
            C[row0 + 2] = s2;
            C[row0 + 3] = s3;
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 8)
k_bf16_gemv_m1_2r(const __nv_bfloat16* __restrict__ A,
                  const __nv_bfloat16* __restrict__ W,
                  OutT* __restrict__ C,
                  int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 2;
    if (row0 >= N) return;

    const int K8 = K >> 3;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W + (int64_t)row0 * K);
    const uint4* w_r1 = w_r0 + K8;
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 av = __ldg(a_row + j);
        uint4 wv0 = __ldg(w_r0 + j);
        uint4 wv1 = __ldg(w_r1 + j);
        float2 a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = bf16_dot8_f32(wv0, a0, a1, a2, a3, acc0);
        acc1 = bf16_dot8_f32(wv1, a0, a1, a2, a3, acc1);
    }
    float s0 = warp_reduce_sum(acc0);
    float s1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            C[row0 + 0] = nc_f32_to_bf16_dev(s0);
            C[row0 + 1] = nc_f32_to_bf16_dev(s1);
        } else {
            C[row0 + 0] = s0;
            C[row0 + 1] = s1;
        }
    }
}

template <typename OutT, int MAX_M = 8>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                const __nv_bfloat16* __restrict__ W,
                OutT* __restrict__ C,
                int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                     fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                     fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[m]))))))));
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

template <typename OutT, int M_EXACT, int R_ROWS>
__global__ void __launch_bounds__(128, (M_EXACT == 2 && R_ROWS <= 2) ? 8 : 6)
k_bf16_gemv_exact_m(const __nv_bfloat16* __restrict__ A,
                    const __nv_bfloat16* __restrict__ W,
                    OutT* __restrict__ C,
                    int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * R_ROWS;
    if (row0 >= N) return;

    const int K8 = K >> 3;
    const uint4* w_base = reinterpret_cast<const uint4*>(W + (int64_t)row0 * K);

    float acc[R_ROWS][M_EXACT];
    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) acc[r][m] = 0.0f;
    }

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    for (int j = lane; j < K8; j += 32) {
        uint4 wv[R_ROWS];
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            wv[r] = maya::cuda_hint::ld_evict_first_u4(w_base + (int64_t)r * K8 + j, l2pol);
        }
        float2 a0[M_EXACT], a1[M_EXACT], a2[M_EXACT], a3[M_EXACT];
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            a0[m] = nc_bf162_to_f32x2_dev(av.x);
            a1[m] = nc_bf162_to_f32x2_dev(av.y);
            a2[m] = nc_bf162_to_f32x2_dev(av.z);
            a3[m] = nc_bf162_to_f32x2_dev(av.w);
        }
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r) {
            const float2 w0 = nc_bf162_to_f32x2_dev(wv[r].x);
            const float2 w1 = nc_bf162_to_f32x2_dev(wv[r].y);
            const float2 w2 = nc_bf162_to_f32x2_dev(wv[r].z);
            const float2 w3 = nc_bf162_to_f32x2_dev(wv[r].w);
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                acc[r][m] = fmaf(w0.x, a0[m].x, fmaf(w0.y, a0[m].y,
                            fmaf(w1.x, a1[m].x, fmaf(w1.y, a1[m].y,
                            fmaf(w2.x, a2[m].x, fmaf(w2.y, a2[m].y,
                            fmaf(w3.x, a3[m].x, fmaf(w3.y, a3[m].y, acc[r][m]))))))));
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            float s = warp_reduce_sum(acc[r][m]);
            if (lane == 0) {
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                    C[(int64_t)m * N + row0 + r] = nc_f32_to_bf16_dev(s);
                else
                    C[(int64_t)m * N + row0 + r] = s;
            }
        }
    }
}

template <typename OutT>
static inline void launch_bf16_gemv_small_m(const __nv_bfloat16* A, const __nv_bfloat16* W,
                                            OutT* C, int M, int N, int K, cudaStream_t stream) {
    if (M == 2) {
        if ((N & 3) == 0 && N >= 2048) {
            k_bf16_gemv_exact_m<OutT, 2, 4><<<(N + 15) / 16, 128, 0, stream>>>(A, W, C, N, K);
        } else if ((N & 1) == 0 && N >= 256) {
            k_bf16_gemv_exact_m<OutT, 2, 2><<<(N + 7) / 8, 128, 0, stream>>>(A, W, C, N, K);
        } else {
            k_bf16_gemv_exact_m<OutT, 2, 1><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        }
        return;
    }
    if (M == 3) {
        if ((N & 3) == 0 && N >= 2048) {
            k_bf16_gemv_exact_m<OutT, 3, 4><<<(N + 15) / 16, 128, 0, stream>>>(A, W, C, N, K);
        } else if ((N & 1) == 0 && N >= 512) {
            k_bf16_gemv_exact_m<OutT, 3, 2><<<(N + 7) / 8, 128, 0, stream>>>(A, W, C, N, K);
        } else {
            k_bf16_gemv_exact_m<OutT, 3, 1><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        }
        return;
    }
    if (M == 4) {
        if ((N & 1) == 0 && N >= 512) {
            k_bf16_gemv_exact_m<OutT, 4, 2><<<(N + 7) / 8, 128, 0, stream>>>(A, W, C, N, K);
        } else {
            k_bf16_gemv_exact_m<OutT, 4, 1><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        }
        return;
    }
    if (M <= 8) {
        k_bf16_gemv_vec<OutT, 8><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
    } else {
        k_bf16_gemv_vec<OutT, 16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
    }
}

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        if ((N & 3) == 0 && N >= 2048) {
            k_bf16_gemv_m1_4r<__nv_bfloat16><<<(N + 15) / 16, 128, 0, stream>>>(A, W, C, N, K);
        } else if ((N & 1) == 0 && N >= 256) {
            k_bf16_gemv_m1_2r<__nv_bfloat16><<<(N + 7) / 8, 128, 0, stream>>>(A, W, C, N, K);
        } else {
            k_bf16_gemv_m1<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        }
        return;
    }
    if (M <= 4 && (K & 7) == 0) {
        launch_bf16_gemv_small_m<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    if (M <= 16 && (K & 7) == 0 && (handle == nullptr || current_device_sm() < 80)) {
        launch_bf16_gemv_small_m<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            k_bf16_gemv_vec<__nv_bfloat16, 8><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        if ((N & 3) == 0 && N >= 2048) {
            k_bf16_gemv_m1_4r<float><<<(N + 15) / 16, 128, 0, stream>>>(A, W, C, N, K);
        } else if ((N & 1) == 0 && N >= 256) {
            k_bf16_gemv_m1_2r<float><<<(N + 7) / 8, 128, 0, stream>>>(A, W, C, N, K);
        } else {
            k_bf16_gemv_m1<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        }
        return;
    }
    if (M <= 4 && (K & 7) == 0) {
        launch_bf16_gemv_small_m<float>(A, W, C, M, N, K, stream);
        return;
    }
    if (M <= 16 && (K & 7) == 0 && (handle == nullptr || current_device_sm() < 80)) {
        launch_bf16_gemv_small_m<float>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        for (int m = 0; m < M; m += 8) {
            int mc = (M - m < 8) ? (M - m) : 8;
            k_bf16_gemv_vec<float, 8><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    uint32_t s = (uint32_t)(b & 0x80u) << 24;
    uint32_t norm_bits = s | ((e + 120u) << 23) | (m << 20);
    float sub_v = __uint_as_float(__float_as_uint((float)m * (1.0f / 512.0f)) | s);
    return (e == 0u) ? sub_v : __uint_as_float(norm_bits);
}

__device__ __forceinline__ uint8_t d_f32_to_fp8_e4m3(float x) {
    uint32_t fbits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((fbits >> 24) & 0x80u);
    uint32_t abits = fbits & 0x7FFFFFFFu;
    float ax = __uint_as_float(abits);
    if (!(ax < 448.0f)) return (uint8_t)(sign | 0x7Eu);
    if (ax < (1.0f / 64.0f)) {
        int m = __float2int_rn(ax * 512.0f);
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t exp_e4 = ((abits >> 23) & 0xFFu) - 120u;
    uint32_t m      = (abits >> 20) & 0x7u;
    uint32_t rem    = abits & 0xFFFFFu;
    uint32_t code   = (exp_e4 << 3) | m;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) code += 1u;
    if (code > 0x7Eu) code = 0x7Eu;
    return (uint8_t)(sign | (uint8_t)code);
}

__global__ void k_fp8_roundtrip_test(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_fp8_e4m3_to_f32(d_f32_to_fp8_e4m3(in[i]));
}

void nc_fp8_roundtrip_test(const float* d_in, float* d_out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_fp8_roundtrip_test<<<(n + 255) / 256, 256, 0, stream>>>(d_in, d_out, n);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

// Bit-exact zero-smem FP8-E4M3FN pair -> float2 scaled by 2^-8 (caller multiplies reduced dot by 256.0f).
// Exact for all 254 non-NaN E4M3FN encodings (normal, subnormal, and signed zero) with 0 bank conflicts!
__device__ __forceinline__ float2 d_fp8x2_e4m3_to_f32x2_div256(uint32_t w32, bool hi) {
    uint32_t h = hi ? __byte_perm(w32, 0u, 0x4342u) : __byte_perm(w32, 0u, 0x4140u);
    h = ((h & 0x00800080u) << 8) | ((h & 0x007F007Fu) << 7);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ float2 d_fp8x2_e4m3_to_f32x2(uint16_t b2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(b2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return make_float2(d_fp8_e4m3_to_f32((uint8_t)(b2 & 0xFFu)),
                       d_fp8_e4m3_to_f32((uint8_t)(b2 >> 8)));
#endif
}

// Returns dot16(w, a) on sm>=89 (exact) or dot16(w, a) * 2^-8 on sm<89 (caller multiplies reduced dot by 256.0f).
__device__ __forceinline__ float fp8_dot16_reg(
    const uint4& wv,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float a8, float a9, float aa, float ab, float ac, float ad, float ae, float af) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
    float b = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    float2 p0 = d_fp8x2_e4m3_to_f32x2((uint16_t)w32[0]);
    float2 p1 = d_fp8x2_e4m3_to_f32x2((uint16_t)(w32[0] >> 16));
    b = fmaf(p0.x, a0, fmaf(p0.y, a1, fmaf(p1.x, a2, fmaf(p1.y, a3, b))));
    float2 p2 = d_fp8x2_e4m3_to_f32x2((uint16_t)w32[1]);
    float2 p3 = d_fp8x2_e4m3_to_f32x2((uint16_t)(w32[1] >> 16));
    b = fmaf(p2.x, a4, fmaf(p2.y, a5, fmaf(p3.x, a6, fmaf(p3.y, a7, b))));
    float2 p4 = d_fp8x2_e4m3_to_f32x2((uint16_t)w32[2]);
    float2 p5 = d_fp8x2_e4m3_to_f32x2((uint16_t)(w32[2] >> 16));
    b = fmaf(p4.x, a8, fmaf(p4.y, a9, fmaf(p5.x, aa, fmaf(p5.y, ab, b))));
    float2 p6 = d_fp8x2_e4m3_to_f32x2((uint16_t)w32[3]);
    float2 p7 = d_fp8x2_e4m3_to_f32x2((uint16_t)(w32[3] >> 16));
    b = fmaf(p6.x, ac, fmaf(p6.y, ad, fmaf(p7.x, ae, fmaf(p7.y, af, b))));
#else
    float2 p0 = d_fp8x2_e4m3_to_f32x2_div256(w32[0], false);
    float2 p1 = d_fp8x2_e4m3_to_f32x2_div256(w32[0], true);
    b = fmaf(p0.x, a0, fmaf(p0.y, a1, fmaf(p1.x, a2, fmaf(p1.y, a3, b))));
    float2 p2 = d_fp8x2_e4m3_to_f32x2_div256(w32[1], false);
    float2 p3 = d_fp8x2_e4m3_to_f32x2_div256(w32[1], true);
    b = fmaf(p2.x, a4, fmaf(p2.y, a5, fmaf(p3.x, a6, fmaf(p3.y, a7, b))));
    float2 p4 = d_fp8x2_e4m3_to_f32x2_div256(w32[2], false);
    float2 p5 = d_fp8x2_e4m3_to_f32x2_div256(w32[2], true);
    b = fmaf(p4.x, a8, fmaf(p4.y, a9, fmaf(p5.x, aa, fmaf(p5.y, ab, b))));
    float2 p6 = d_fp8x2_e4m3_to_f32x2_div256(w32[3], false);
    float2 p7 = d_fp8x2_e4m3_to_f32x2_div256(w32[3], true);
    b = fmaf(p6.x, ac, fmaf(p6.y, ad, fmaf(p7.x, ae, fmaf(p7.y, af, b))));
#endif
    return b;
}

template <typename OutT>
__global__ void __launch_bounds__(128, 8)
k_fp8_block32_gemv_m1_2r(const __nv_bfloat16* __restrict__ A,
                           const uint8_t* __restrict__ W_fp8,
                           const uint8_t* __restrict__ W_e8m0,
                           OutT* __restrict__ C,
                           int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 2;
    if (row0 >= N) return;
    const int row1        = row0 + 1;

    const int K16 = K >> 4;
    const int S_stride = K >> 5;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row0 * K);
    const uint8_t* s_r0 = W_e8m0 + (int64_t)row0 * S_stride;
    const uint4* w_r1 = w_r0 + K16;
    const uint8_t* s_r1 = s_r0 + S_stride;
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        uint4 wv0 = __ldg(w_r0 + j);
        float sc0 = d_e8m0_to_f32(__ldg(s_r0 + (j >> 1)));
        uint4 wv1 = __ldg(w_r1 + j);
        float sc1 = d_e8m0_to_f32(__ldg(s_r1 + (j >> 1)));

        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);
        float2 f0 = nc_bf162_to_f32x2_dev(a32_0[0]), f1 = nc_bf162_to_f32x2_dev(a32_0[1]);
        float2 f2 = nc_bf162_to_f32x2_dev(a32_0[2]), f3 = nc_bf162_to_f32x2_dev(a32_0[3]);
        float2 f4 = nc_bf162_to_f32x2_dev(a32_1[0]), f5 = nc_bf162_to_f32x2_dev(a32_1[1]);
        float2 f6 = nc_bf162_to_f32x2_dev(a32_1[2]), f7 = nc_bf162_to_f32x2_dev(a32_1[3]);

        acc0 = fmaf(fp8_dot16_reg(wv0, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc0, acc0);
        acc1 = fmaf(fp8_dot16_reg(wv1, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc1, acc1);
    }
    float s0 = warp_reduce_sum(acc0);
    float s1 = warp_reduce_sum(acc1);
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
    s0 *= 256.0f;
    s1 *= 256.0f;
#endif
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            C[row0] = nc_f32_to_bf16_dev(s0);
            C[row1] = nc_f32_to_bf16_dev(s1);
        } else {
            C[row0] = s0;
            C[row1] = s1;
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 6)
k_fp8_block32_gemv_m1_4r(const __nv_bfloat16* __restrict__ A,
                           const uint8_t* __restrict__ W_fp8,
                           const uint8_t* __restrict__ W_e8m0,
                           OutT* __restrict__ C,
                           int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 4;
    if (row0 >= N) return;

    const int K16 = K >> 4;
    const int S_stride = K >> 5;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row0 * K);
    const uint8_t* s_r0 = W_e8m0 + (int64_t)row0 * S_stride;
    const uint4* w_r1 = w_r0 + K16;
    const uint4* w_r2 = w_r1 + K16;
    const uint4* w_r3 = w_r2 + K16;
    const uint8_t* s_r1 = s_r0 + S_stride;
    const uint8_t* s_r2 = s_r1 + S_stride;
    const uint8_t* s_r3 = s_r2 + S_stride;
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        uint4 wv0 = maya::cuda_hint::ld_evict_first_u4(w_r0 + j, l2pol);
        uint4 wv1 = maya::cuda_hint::ld_evict_first_u4(w_r1 + j, l2pol);
        uint4 wv2 = maya::cuda_hint::ld_evict_first_u4(w_r2 + j, l2pol);
        uint4 wv3 = maya::cuda_hint::ld_evict_first_u4(w_r3 + j, l2pol);
        const int sj = j >> 1;
        float sc0 = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s_r0 + sj, l2pol));
        float sc1 = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s_r1 + sj, l2pol));
        float sc2 = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s_r2 + sj, l2pol));
        float sc3 = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s_r3 + sj, l2pol));

        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);
        float2 f0 = nc_bf162_to_f32x2_dev(a32_0[0]), f1 = nc_bf162_to_f32x2_dev(a32_0[1]);
        float2 f2 = nc_bf162_to_f32x2_dev(a32_0[2]), f3 = nc_bf162_to_f32x2_dev(a32_0[3]);
        float2 f4 = nc_bf162_to_f32x2_dev(a32_1[0]), f5 = nc_bf162_to_f32x2_dev(a32_1[1]);
        float2 f6 = nc_bf162_to_f32x2_dev(a32_1[2]), f7 = nc_bf162_to_f32x2_dev(a32_1[3]);

        acc0 = fmaf(fp8_dot16_reg(wv0, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc0, acc0);
        acc1 = fmaf(fp8_dot16_reg(wv1, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc1, acc1);
        acc2 = fmaf(fp8_dot16_reg(wv2, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc2, acc2);
        acc3 = fmaf(fp8_dot16_reg(wv3, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                                  f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y), sc3, acc3);
    }
    float s0 = warp_reduce_sum(acc0);
    float s1 = warp_reduce_sum(acc1);
    float s2 = warp_reduce_sum(acc2);
    float s3 = warp_reduce_sum(acc3);
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
    s0 *= 256.0f;
    s1 *= 256.0f;
    s2 *= 256.0f;
    s3 *= 256.0f;
#endif
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            C[row0 + 0] = nc_f32_to_bf16_dev(s0);
            C[row0 + 1] = nc_f32_to_bf16_dev(s1);
            C[row0 + 2] = nc_f32_to_bf16_dev(s2);
            C[row0 + 3] = nc_f32_to_bf16_dev(s3);
        } else {
            C[row0 + 0] = s0;
            C[row0 + 1] = s1;
            C[row0 + 2] = s2;
            C[row0 + 3] = s3;
        }
    }
}

template <typename OutT, int MAX_M = 8>
__global__ void __launch_bounds__(128, (MAX_M <= 4) ? 6 : 4)
k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                       const uint8_t* __restrict__ W_fp8,
                       const uint8_t* __restrict__ W_e8m0,
                       OutT* __restrict__ C,
                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        float2 wf[8];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            wf[2 * u + 0] = d_fp8x2_e4m3_to_f32x2((uint16_t)w32[u]);
            wf[2 * u + 1] = d_fp8x2_e4m3_to_f32x2((uint16_t)(w32[u] >> 16));
        }
#else
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            wf[2 * u + 0] = d_fp8x2_e4m3_to_f32x2_div256(w32[u], false);
            wf[2 * u + 1] = d_fp8x2_e4m3_to_f32x2_div256(w32[u], true);
        }
#endif

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            float b = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                b = fmaf(wf[u].x, af.x, fmaf(wf[u].y, af.y, b));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                b = fmaf(wf[4 + u].x, af.x, fmaf(wf[4 + u].y, af.y, b));
            }
            acc[m] = fmaf(b, sc, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890))
        s *= 256.0f;
#endif
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_bf16_vec8(const uint8_t* __restrict__ W_fp8,
                                                const uint8_t* __restrict__ W_e8m0,
                                                __nv_bfloat16* __restrict__ W_bf16,
                                                int64_t n_vec8) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vec8) return;
    const uint2 packed = reinterpret_cast<const uint2*>(W_fp8)[v];
    const float sc = d_e8m0_to_f32(W_e8m0[v >> 2]);
    uint8_t b[8];
    b[0] = (uint8_t)(packed.x);
    b[1] = (uint8_t)(packed.x >> 8);
    b[2] = (uint8_t)(packed.x >> 16);
    b[3] = (uint8_t)(packed.x >> 24);
    b[4] = (uint8_t)(packed.y);
    b[5] = (uint8_t)(packed.y >> 8);
    b[6] = (uint8_t)(packed.y >> 16);
    b[7] = (uint8_t)(packed.y >> 24);
    __nv_bfloat16 out[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = nc_f32_to_bf16_dev(d_fp8_e4m3_to_f32(b[i]) * sc);
    }
    uint4 u4;
    memcpy(&u4, out, sizeof(u4));
    reinterpret_cast<uint4*>(W_bf16)[v] = u4;
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

// ---- RHT-128 Blackwell NVFP4 (E2M1 block-16 FP8-E4M3 scales + global tensor scale) ----
__device__ __forceinline__ float d_nvfp4_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float d_nvfp4_dot16(uint2 wp, const float a[16]) {
    float acc = 0.0f;
    uint32_t w0 = wp.x;
    acc = fmaf(d_nvfp4_e2m1_to_f32(w0 & 0xFu),        a[0], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 4) & 0xFu), a[1], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 8) & 0xFu), a[2], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 12) & 0xFu),a[3], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 16) & 0xFu),a[4], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 20) & 0xFu),a[5], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 24) & 0xFu),a[6], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w0 >> 28) & 0xFu),a[7], acc);
    uint32_t w1 = wp.y;
    acc = fmaf(d_nvfp4_e2m1_to_f32(w1 & 0xFu),        a[8], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 4) & 0xFu), a[9], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 8) & 0xFu), a[10], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 12) & 0xFu),a[11], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 16) & 0xFu),a[12], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 20) & 0xFu),a[13], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 24) & 0xFu),a[14], acc);
    acc = fmaf(d_nvfp4_e2m1_to_f32((w1 >> 28) & 0xFu),a[15], acc);
    return acc;
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_nvfp4_b16_gemv_m1_4r(const __nv_bfloat16* __restrict__ A,
                       const uint8_t* __restrict__ W_packed,
                       const uint8_t* __restrict__ W_e4m3,
                       float tensor_scale,
                       OutT* __restrict__ C,
                       int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0   = blockIdx.x * 16 + wid * 4;
    if (r0 >= N) return;
    const int K16 = K >> 4;
    const uint64_t l2p = maya::cuda_hint::l2_evict_first_policy();

    const uint4* a_row = reinterpret_cast<const uint4*>(A);
    const uint2* w_base = reinterpret_cast<const uint2*>(W_packed);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const bool has1 = (r0 + 1 < N);
    const bool has2 = (r0 + 2 < N);
    const bool has3 = (r0 + 3 < N);
    const uint2* wr0 = w_base + (int64_t)(r0 + 0) * K16;
    const uint2* wr1 = has1 ? (w_base + (int64_t)(r0 + 1) * K16) : wr0;
    const uint2* wr2 = has2 ? (w_base + (int64_t)(r0 + 2) * K16) : wr0;
    const uint2* wr3 = has3 ? (w_base + (int64_t)(r0 + 3) * K16) : wr0;

    const uint8_t* sr0 = W_e4m3 + (int64_t)(r0 + 0) * K16;
    const uint8_t* sr1 = has1 ? (W_e4m3 + (int64_t)(r0 + 1) * K16) : sr0;
    const uint8_t* sr2 = has2 ? (W_e4m3 + (int64_t)(r0 + 2) * K16) : sr0;
    const uint8_t* sr3 = has3 ? (W_e4m3 + (int64_t)(r0 + 3) * K16) : sr0;

    for (int b = lane; b < K16; b += 32) {
        uint4 a0 = __ldg(a_row + (b << 1));
        uint4 a1 = __ldg(a_row + (b << 1) + 1);
        float af[16];
        float2 p0 = nc_bf162_to_f32x2_dev(a0.x); af[0]  = p0.x; af[1]  = p0.y;
        float2 p1 = nc_bf162_to_f32x2_dev(a0.y); af[2]  = p1.x; af[3]  = p1.y;
        float2 p2 = nc_bf162_to_f32x2_dev(a0.z); af[4]  = p2.x; af[5]  = p2.y;
        float2 p3 = nc_bf162_to_f32x2_dev(a0.w); af[6]  = p3.x; af[7]  = p3.y;
        float2 p4 = nc_bf162_to_f32x2_dev(a1.x); af[8]  = p4.x; af[9]  = p4.y;
        float2 p5 = nc_bf162_to_f32x2_dev(a1.y); af[10] = p5.x; af[11] = p5.y;
        float2 p6 = nc_bf162_to_f32x2_dev(a1.z); af[12] = p6.x; af[13] = p6.y;
        float2 p7 = nc_bf162_to_f32x2_dev(a1.w); af[14] = p7.x; af[15] = p7.y;

        uint2 w0 = maya::cuda_hint::ld_evict_first_u2(wr0 + b, l2p);
        float s0 = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(sr0 + b, l2p));
        acc0 = fmaf(d_nvfp4_dot16(w0, af), s0, acc0);

        if (has1) {
            uint2 w1 = maya::cuda_hint::ld_evict_first_u2(wr1 + b, l2p);
            float s1 = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(sr1 + b, l2p));
            acc1 = fmaf(d_nvfp4_dot16(w1, af), s1, acc1);
        }
        if (has2) {
            uint2 w2 = maya::cuda_hint::ld_evict_first_u2(wr2 + b, l2p);
            float s2 = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(sr2 + b, l2p));
            acc2 = fmaf(d_nvfp4_dot16(w2, af), s2, acc2);
        }
        if (has3) {
            uint2 w3 = maya::cuda_hint::ld_evict_first_u2(wr3 + b, l2p);
            float s3 = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(sr3 + b, l2p));
            acc3 = fmaf(d_nvfp4_dot16(w3, af), s3, acc3);
        }
    }
    acc0 = warp_reduce_sum(acc0) * tensor_scale;
    acc1 = warp_reduce_sum(acc1) * tensor_scale;
    acc2 = warp_reduce_sum(acc2) * tensor_scale;
    acc3 = warp_reduce_sum(acc3) * tensor_scale;
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            C[r0 + 0] = nc_f32_to_bf16_dev(acc0);
            if (has1) C[r0 + 1] = nc_f32_to_bf16_dev(acc1);
            if (has2) C[r0 + 2] = nc_f32_to_bf16_dev(acc2);
            if (has3) C[r0 + 3] = nc_f32_to_bf16_dev(acc3);
        } else {
            C[r0 + 0] = acc0;
            if (has1) C[r0 + 1] = acc1;
            if (has2) C[r0 + 2] = acc2;
            if (has3) C[r0 + 3] = acc3;
        }
    }
}

template <typename OutT, int MAX_M>
__global__ void __launch_bounds__(128, 4)
k_nvfp4_b16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                     const uint8_t* __restrict__ W_packed,
                     const uint8_t* __restrict__ W_e4m3,
                     float tensor_scale,
                     OutT* __restrict__ C,
                     int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;
    const int K16 = K >> 4;
    const uint64_t l2p = maya::cuda_hint::l2_evict_first_policy();
    const uint2* wr = reinterpret_cast<const uint2*>(W_packed) + (int64_t)row * K16;
    const uint8_t* sr = W_e4m3 + (int64_t)row * K16;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = lane; b < K16; b += 32) {
        uint2 wp = maya::cuda_hint::ld_evict_first_u2(wr + b, l2p);
        float sc = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(sr + b, l2p));
        float wf[16];
        uint32_t w0 = wp.x, w1 = wp.y;
        wf[0]  = d_nvfp4_e2m1_to_f32(w0 & 0xFu);
        wf[1]  = d_nvfp4_e2m1_to_f32((w0 >> 4) & 0xFu);
        wf[2]  = d_nvfp4_e2m1_to_f32((w0 >> 8) & 0xFu);
        wf[3]  = d_nvfp4_e2m1_to_f32((w0 >> 12) & 0xFu);
        wf[4]  = d_nvfp4_e2m1_to_f32((w0 >> 16) & 0xFu);
        wf[5]  = d_nvfp4_e2m1_to_f32((w0 >> 20) & 0xFu);
        wf[6]  = d_nvfp4_e2m1_to_f32((w0 >> 24) & 0xFu);
        wf[7]  = d_nvfp4_e2m1_to_f32((w0 >> 28) & 0xFu);
        wf[8]  = d_nvfp4_e2m1_to_f32(w1 & 0xFu);
        wf[9]  = d_nvfp4_e2m1_to_f32((w1 >> 4) & 0xFu);
        wf[10] = d_nvfp4_e2m1_to_f32((w1 >> 8) & 0xFu);
        wf[11] = d_nvfp4_e2m1_to_f32((w1 >> 12) & 0xFu);
        wf[12] = d_nvfp4_e2m1_to_f32((w1 >> 16) & 0xFu);
        wf[13] = d_nvfp4_e2m1_to_f32((w1 >> 20) & 0xFu);
        wf[14] = d_nvfp4_e2m1_to_f32((w1 >> 24) & 0xFu);
        wf[15] = d_nvfp4_e2m1_to_f32((w1 >> 28) & 0xFu);

        for (int m = 0; m < M; ++m) {
            const uint4* am = reinterpret_cast<const uint4*>(A + (int64_t)m * K);
            uint4 a0 = __ldg(am + (b << 1));
            uint4 a1 = __ldg(am + (b << 1) + 1);
            float bacc = 0.0f;
            float2 p0 = nc_bf162_to_f32x2_dev(a0.x); bacc = fmaf(wf[0],  p0.x, fmaf(wf[1],  p0.y, bacc));
            float2 p1 = nc_bf162_to_f32x2_dev(a0.y); bacc = fmaf(wf[2],  p1.x, fmaf(wf[3],  p1.y, bacc));
            float2 p2 = nc_bf162_to_f32x2_dev(a0.z); bacc = fmaf(wf[4],  p2.x, fmaf(wf[5],  p2.y, bacc));
            float2 p3 = nc_bf162_to_f32x2_dev(a0.w); bacc = fmaf(wf[6],  p3.x, fmaf(wf[7],  p3.y, bacc));
            float2 p4 = nc_bf162_to_f32x2_dev(a1.x); bacc = fmaf(wf[8],  p4.x, fmaf(wf[9],  p4.y, bacc));
            float2 p5 = nc_bf162_to_f32x2_dev(a1.y); bacc = fmaf(wf[10], p5.x, fmaf(wf[11], p5.y, bacc));
            float2 p6 = nc_bf162_to_f32x2_dev(a1.z); bacc = fmaf(wf[12], p6.x, fmaf(wf[13], p6.y, bacc));
            float2 p7 = nc_bf162_to_f32x2_dev(a1.w); bacc = fmaf(wf[14], p7.x, fmaf(wf[15], p7.y, bacc));
            acc[m] = fmaf(bacc, sc, acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = warp_reduce_sum(acc[m]) * tensor_scale;
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_nvfp4_b16_dequant_bf16(const uint8_t* __restrict__ W_packed,
                                         const uint8_t* __restrict__ W_e4m3,
                                         float tensor_scale,
                                         __nv_bfloat16* __restrict__ W_bf16,
                                         int64_t n_blocks16) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks16) return;
    const uint64_t l2p = maya::cuda_hint::l2_evict_first_policy();
    const uint2 wp = maya::cuda_hint::ld_evict_first_u2(reinterpret_cast<const uint2*>(W_packed) + b, l2p);
    const float sc = d_fp8_e4m3_to_f32(maya::cuda_hint::ld_evict_first_u8(W_e4m3 + b, l2p)) * tensor_scale;
    __nv_bfloat16 out0[8], out1[8];
    uint32_t w0 = wp.x, w1 = wp.y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out0[i] = nc_f32_to_bf16_dev(d_nvfp4_e2m1_to_f32((w0 >> (i * 4)) & 0xFu) * sc);
        out1[i] = nc_f32_to_bf16_dev(d_nvfp4_e2m1_to_f32((w1 >> (i * 4)) & 0xFu) * sc);
    }
    uint4 u0, u1;
    memcpy(&u0, out0, sizeof(u0));
    memcpy(&u1, out1, sizeof(u1));
    uint4* dst = reinterpret_cast<uint4*>(W_bf16);
    dst[b * 2 + 0] = u0;
    dst[b * 2 + 1] = u1;
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch) {
    if (W.qtype == NcQuantType::NVFP4_B16) {
        if (W.hadamard_block > 1) {
            __nv_bfloat16* hs = W.had_scratch_pp ? *W.had_scratch_pp : W.had_scratch;
            if (hs != nullptr) {
                nc_hadamard_transform_bf16(A, hs, M, W.K, W.hadamard_block, W.d_hadamard_signs, stream);
                A = hs;
            }
        }
        if (M == 1 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_m1_4r<__nv_bfloat16><<<(W.N + 15) / 16, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, W.N, W.K);
            return;
        }
        if (M <= 4 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<__nv_bfloat16, 4><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        if (M <= 8 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<__nv_bfloat16, 8><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        if (M <= 16 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<__nv_bfloat16, 16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        int64_t nblk = ((int64_t)W.N * (int64_t)W.K) >> 4;
        k_nvfp4_b16_dequant_bf16<<<(int)((nblk + 255) / 256), 256, 0, stream>>>(
            W.raw, W.e8m0, W.nvfp4_tensor_scale, scratch, nblk);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        if ((W.N & 3) == 0 && W.N >= 2048) {
            k_fp8_block32_gemv_m1_4r<__nv_bfloat16><<<(W.N + 15) / 16, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        } else if ((W.N & 1) == 0 && W.N >= 256) {
            k_fp8_block32_gemv_m1_2r<__nv_bfloat16><<<(W.N + 7) / 8, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        } else {
            k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        }
        return;
    }
    if (M <= 4 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16, 4><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    if (M <= 8 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16, 8><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    if (M <= 16 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16, 16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    int64_t total = (int64_t)W.N * W.K;
    if (current_device_sm() >= 80) {
        if ((W.K & 31) == 0) {
            int64_t n_vec8 = total >> 3;
            k_fp8_block32_dequant_bf16_vec8<<<(int)((n_vec8 + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, n_vec8);
        } else {
            k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        }
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch) {
    if (W.head2 && W.head2->valid()) {
        maya::head2::launch_full_bf16(*W.head2, reinterpret_cast<const uint16_t*>(A), C, M, W.N, stream);
        return;
    }
    if (W.qtype == NcQuantType::NVFP4_B16) {
        if (W.hadamard_block > 1) {
            __nv_bfloat16* hs = W.had_scratch_pp ? *W.had_scratch_pp : W.had_scratch;
            if (hs != nullptr) {
                nc_hadamard_transform_bf16(A, hs, M, W.K, W.hadamard_block, W.d_hadamard_signs, stream);
                A = hs;
            }
        }
        if (M == 1 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_m1_4r<float><<<(W.N + 15) / 16, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, W.N, W.K);
            return;
        }
        if (M <= 4 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<float, 4><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        if (M <= 8 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<float, 8><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        if (M <= 16 && (W.K & 15) == 0) {
            k_nvfp4_b16_gemv_vec<float, 16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                A, W.raw, W.e8m0, W.nvfp4_tensor_scale, C, M, W.N, W.K);
            return;
        }
        int64_t nblk = ((int64_t)W.N * (int64_t)W.K) >> 4;
        k_nvfp4_b16_dequant_bf16<<<(int)((nblk + 255) / 256), 256, 0, stream>>>(
            W.raw, W.e8m0, W.nvfp4_tensor_scale, scratch, nblk);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        if ((W.N & 3) == 0 && W.N >= 2048) {
            k_fp8_block32_gemv_m1_4r<float><<<(W.N + 15) / 16, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        } else if ((W.N & 1) == 0 && W.N >= 256) {
            k_fp8_block32_gemv_m1_2r<float><<<(W.N + 7) / 8, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        } else {
            k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        }
        return;
    }
    if (M <= 4 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float, 4><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    if (M <= 8 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float, 8><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    if (M <= 16 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float, 16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    int64_t total = (int64_t)W.N * W.K;
    if (current_device_sm() >= 80) {
        if ((W.K & 31) == 0) {
            int64_t n_vec8 = total >> 3;
            k_fp8_block32_dequant_bf16_vec8<<<(int)((n_vec8 + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, n_vec8);
        } else {
            k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        }
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist,
    const int32_t* __restrict__ batch_slots) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const int b = batch_slots ? (int)blockIdx.y : 0;
    const int slot = batch_slots ? __ldg(batch_slots + b) : 0;
    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + ((int64_t)slot * (int64_t)C + c) * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    const int t0 = batch_slots ? b : 0;
    const int t1 = batch_slots ? (b + 1) : T;
    for (int t = t0; t < t1; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            const int64_t hidx = batch_slots ? (int64_t)slot : (int64_t)t;
            __nv_bfloat16* ht = conv_hist + (hidx * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    k_gdp_conv1d_silu_qkv<<<(tot + 255) / 256, 256, 0, stream>>>(
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist, nullptr);
}

void nc_gdp_conv1d_silu_qkv_batch(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st_base, const __nv_bfloat16* q_w, int dq,
                                  const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st_base, const __nv_bfloat16* k_w, int dk,
                                  const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st_base, const __nv_bfloat16* v_w, int dv,
                                  const int32_t* d_batch_slots, int B, cudaStream_t stream,
                                  __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    if (B <= 0) return;
    int tot = dq + dk + dv;
    dim3 grid((tot + 255) / 256, B);
    k_gdp_conv1d_silu_qkv<<<grid, 256, 0, stream>>>(
        q_in, q_out, q_st_base, q_w, dq,
        k_in, k_out, k_st_base, k_w, dk,
        v_in, v_out, v_st_base, v_w, dv,
        B, q_hist, k_hist, v_hist, d_batch_slots);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128] (or [slots, H, 64, 128])
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer,
    const int32_t* __restrict__ batch_slots, int64_t slot_ssm_stride) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int b       = batch_slots ? (int)blockIdx.z : 0;
    const int slot    = batch_slots ? __ldg(batch_slots + b) : 0;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)slot * slot_ssm_stride + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    const int t0 = batch_slots ? b : 0;
    const int t1 = batch_slots ? (b + 1) : T;
    for (int t = t0; t < t1; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            const int64_t hidx = batch_slots ? (int64_t)slot : (int64_t)t;
            float* hist_h = ssm_hist + ((hidx * H + h) * 64 * 128);
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Zero-barrier 1-warp-per-tile GDP recurrence (dk=128, dv=64, 0 __syncthreads__, coalesced uint2/float4,
// supports all T>=1, speculative rollback ssm_hist [writing only t < T-1 in single-slot mode], and batched multi-slot!).
__global__ void __launch_bounds__(128, 8) k_gdp_recurrence_warp(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128] (or [slots, H, 64, 128])
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer,
    const int32_t* __restrict__ batch_slots, int64_t slot_ssm_stride) {

    const int h       = blockIdx.x;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int dv_base = (blockIdx.y * 4 + wid) * 4;
    if (dv_base >= 64) return;
    const int b       = batch_slots ? (int)blockIdx.z : 0;
    const int slot    = batch_slots ? __ldg(batch_slots + b) : 0;

    float* head_state = ssm_state + (int64_t)slot * slot_ssm_stride + (int64_t)h * 64 * 128;
    float s[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4 st = *reinterpret_cast<const float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4);
        s[r][0] = st.x; s[r][1] = st.y; s[r][2] = st.z; s[r][3] = st.w;
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    const int t0 = batch_slots ? b : 0;
    const int t1 = batch_slots ? (b + 1) : T;
    for (int t = t0; t < t1; ++t) {
        float d_in = nc_bf16_to_f32_dev(__ldg(decay_raw + (int64_t)t * H + h)) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] *= decay_f; s[r][1] *= decay_f;
            s[r][2] *= decay_f; s[r][3] *= decay_f;
        }

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
            const float2 k01 = nc_bf162_to_f32x2_dev(kv.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kv.y);
            float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            float inv_k = rsqrtf(ksq + 1e-6f);
            float k0 = k01.x * inv_k, k1 = k01.y * inv_k, k2 = k23.x * inv_k, k3 = k23.y * inv_k;

            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kh_idx * 64 + dv_base));
            const float2 v01 = nc_bf162_to_f32x2_dev(vv.x);
            const float2 v23 = nc_bf162_to_f32x2_dev(vv.y);
            const float vr[4] = {v01.x, v01.y, v23.x, v23.y};
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float p = warp_reduce_sum(s[r][0] * k0 + s[r][1] * k1 + s[r][2] * k2 + s[r][3] * k3);
                float delta = (vr[r] - p) * beta_f;
                s[r][0] = fmaf(delta, k0, s[r][0]);
                s[r][1] = fmaf(delta, k1, s[r][1]);
                s[r][2] = fmaf(delta, k2, s[r][2]);
                s[r][3] = fmaf(delta, k3, s[r][3]);
            }
        }

        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
        const float2 q01 = nc_bf162_to_f32x2_dev(qv.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qv.y);
        float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        float inv_q = rsqrtf(qsq + 1e-6f) * q_scale;
        float q0 = q01.x * inv_q, q1 = q01.y * inv_q, q2 = q23.x * inv_q, q3 = q23.y * inv_q;

        float o_val[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            o_val[r] = warp_reduce_sum(s[r][0] * q0 + s[r][1] * q1 + s[r][2] * q2 + s[r][3] * q3);
        }
        if (lane < 4) {
            out[((int64_t)t * H + h) * 64 + dv_base + lane] = nc_f32_to_bf16_dev(o_val[lane]);
        }
        if (ssm_hist != nullptr && (batch_slots != nullptr || t + 1 < T)) {
            const int64_t hidx = batch_slots ? (int64_t)slot : (int64_t)t;
            float* hist_h = ssm_hist + ((hidx * H + h) * 64 * 128);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *reinterpret_cast<float4*>(hist_h + (int64_t)(dv_base + r) * 128 + lane * 4) =
                    make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        *reinterpret_cast<float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4) =
            make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
}

// Parallel preprocessing of per-(t, h) GDP scalars & inverse norms across all T (removes SFU & norm reductions from sequential scan).
__global__ void __launch_bounds__(128, 8) k_gdp_prep_scalars(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ prep,                     // [T, H, 2 + 2*n_hh]: [decay_f, inv_q, beta[n_hh], inv_k[n_hh]]
    int T, int H, int n_hh, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t    = blockIdx.y * 4 + wid;
    if (t >= T) return;

    const int stride = 2 + 2 * n_hh;
    float* dst = prep + ((int64_t)t * H + h) * stride;

    if (lane == 0) {
        const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
        const float d_in = nc_bf16_to_f32_dev(__ldg(decay_raw + (int64_t)t * H + h)) + dt_bias[h];
        const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        dst[0] = expf(g_log);
    }

    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qv.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qv.y);
    const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
    if (lane == 0) {
        dst[1] = rsqrtf(qsq + 1e-6f) * rsqrtf(128.0f);
    }

    for (int hh = 0; hh < n_hh; ++hh) {
        const int64_t kh_idx = hh_outer
            ? (((int64_t)t * n_hh + hh) * H + h)
            : ((((int64_t)t * H + h) * n_hh) + hh);
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
        const float2 k01 = nc_bf162_to_f32x2_dev(kv.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kv.y);
        const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
        if (lane == 0) {
            dst[2 + hh] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));
            dst[2 + n_hh + hh] = rsqrtf(ksq + 1e-6f);
        }
    }
}

// Fast precomputed-scalar GDP recurrence (keeps 96 blocks across all SMs, zero SFU or norm warp-reduces in serial loop).
__global__ void __launch_bounds__(128, 8) k_gdp_recurrence_warp_pre(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const float* __restrict__ prep,               // [T, H, 2 + 2*n_hh]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, bool hh_outer) {

    const int h       = blockIdx.x;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int dv_base = (blockIdx.y * 4 + wid) * 4;
    if (dv_base >= 64) return;

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4 st = *reinterpret_cast<const float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4);
        s[r][0] = st.x; s[r][1] = st.y; s[r][2] = st.z; s[r][3] = st.w;
    }

    const int stride = 2 + 2 * n_hh;
    for (int t = 0; t < T; ++t) {
        const float* pr = prep + ((int64_t)t * H + h) * stride;
        const float decay_f = __ldg(pr + 0);
        const float inv_q   = __ldg(pr + 1);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] *= decay_f; s[r][1] *= decay_f;
            s[r][2] *= decay_f; s[r][3] *= decay_f;
        }

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128) + lane);
            const float2 k01 = nc_bf162_to_f32x2_dev(kv.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kv.y);
            const float beta_f = __ldg(pr + 2 + hh);
            const float inv_k  = __ldg(pr + 2 + n_hh + hh);
            const float k0 = k01.x * inv_k, k1 = k01.y * inv_k, k2 = k23.x * inv_k, k3 = k23.y * inv_k;

            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v + kh_idx * 64 + dv_base));
            const float2 v01 = nc_bf162_to_f32x2_dev(vv.x);
            const float2 v23 = nc_bf162_to_f32x2_dev(vv.y);
            const float vr[4] = {v01.x, v01.y, v23.x, v23.y};

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float p = warp_reduce_sum(s[r][0] * k0 + s[r][1] * k1 + s[r][2] * k2 + s[r][3] * k3);
                float delta = (vr[r] - p) * beta_f;
                s[r][0] = fmaf(delta, k0, s[r][0]);
                s[r][1] = fmaf(delta, k1, s[r][1]);
                s[r][2] = fmaf(delta, k2, s[r][2]);
                s[r][3] = fmaf(delta, k3, s[r][3]);
            }
        }

        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128) + lane);
        const float2 q01 = nc_bf162_to_f32x2_dev(qv.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qv.y);
        const float q0 = q01.x * inv_q, q1 = q01.y * inv_q, q2 = q23.x * inv_q, q3 = q23.y * inv_q;

        float o_val[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            o_val[r] = warp_reduce_sum(s[r][0] * q0 + s[r][1] * q1 + s[r][2] * q2 + s[r][3] * q3);
        }
        if (lane < 4) {
            out[((int64_t)t * H + h) * 64 + dv_base + lane] = nc_f32_to_bf16_dev(o_val[lane]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        *reinterpret_cast<float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4) =
            make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer,
                       float* prep_scratch) {
    if (dk == 128 && dv == 64) {
        if (T >= 8 && ssm_hist == nullptr && prep_scratch != nullptr && n_hh >= 1 && n_hh <= 4) {
            dim3 pgrid(n_heads, (T + 3) / 4);
            k_gdp_prep_scalars<<<pgrid, 128, 0, stream>>>(
                q, k, decay_raw, beta_raw, A_log, dt_bias, prep_scratch,
                T, n_heads, n_hh, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
            dim3 grid(n_heads, dv / 16);
            k_gdp_recurrence_warp_pre<<<grid, 128, 0, stream>>>(
                q, k, v, prep_scratch, ssm_state, out, T, n_heads, n_hh, hh_outer);
            return;
        }
        dim3 grid(n_heads, dv / 16);
        k_gdp_recurrence_warp<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, nullptr, 0);
        return;
    }
    (void)dk;
    dim3 grid(n_heads, dv / 8);
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, nullptr, 0);
}

void nc_gdp_recurrence_batch(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                             const float* A_log, const float* dt_bias,
                             float* ssm_base, int64_t slot_ssm_stride, __nv_bfloat16* out,
                             const int32_t* d_batch_slots, int B, int n_heads, int dk, int dv, int n_hh,
                             float decay_lower_bound, cudaStream_t stream,
                             bool neg_exp_a_prebaked, bool hh_outer, float* ssm_hist) {
    if (B <= 0) return;
    if (dk == 128 && dv == 64) {
        dim3 grid(n_heads, dv / 16, B);
        k_gdp_recurrence_warp<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_base, out, B, n_heads, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, d_batch_slots, slot_ssm_stride);
        return;
    }
    (void)dk;
    dim3 grid(n_heads, dv / 8, B);
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_base, out, B, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, d_batch_slots, slot_ssm_stride);
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    int th  = blockIdx.x;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr && th < n_heads) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), tid & 31, out_act_q8, K_tot, dsz);
    }
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_v_dim & 31) == 0);
    k_gdp_o_norm_gated<<<T * n_heads, head_v_dim, 0, stream>>>(
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// Single-launch batched GDP rollback across all GDP layers on one GPU (vectorized uint4/float4).
__global__ void k_gdp_rollback_layers(const NcGdpRollbackLayer* __restrict__ layers,
                                      int slot_id, int hist_idx,
                                      int q_elems, int k_elems, int v_elems, int ssm_elems) {
    const NcGdpRollbackLayer ly = layers[blockIdx.y];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if ((ssm_elems & 3) == 0) {
        const int s4 = ssm_elems >> 2;
        float4* dst = reinterpret_cast<float4*>(ly.ssm_all + (size_t)slot_id * (size_t)ssm_elems);
        const float4* src = reinterpret_cast<const float4*>(ly.ssm_hist + (size_t)hist_idx * (size_t)ssm_elems);
        for (int i = tid; i < s4; i += stride) dst[i] = src[i];
    } else {
        float* dst = ly.ssm_all + (size_t)slot_id * (size_t)ssm_elems;
        const float* src = ly.ssm_hist + (size_t)hist_idx * (size_t)ssm_elems;
        for (int i = tid; i < ssm_elems; i += stride) dst[i] = src[i];
    }
    auto copy_bf16 = [&](__nv_bfloat16* dbase, const __nv_bfloat16* sbase, int n) {
        if ((n & 7) == 0) {
            const int n8 = n >> 3;
            uint4* dst = reinterpret_cast<uint4*>(dbase + (size_t)slot_id * (size_t)n);
            const uint4* src = reinterpret_cast<const uint4*>(sbase + (size_t)hist_idx * (size_t)n);
            for (int i = tid; i < n8; i += stride) dst[i] = src[i];
        } else {
            __nv_bfloat16* dst = dbase + (size_t)slot_id * (size_t)n;
            const __nv_bfloat16* src = sbase + (size_t)hist_idx * (size_t)n;
            for (int i = tid; i < n; i += stride) dst[i] = src[i];
        }
    };
    copy_bf16(ly.q_all, ly.q_hist, q_elems);
    copy_bf16(ly.k_all, ly.k_hist, k_elems);
    copy_bf16(ly.v_all, ly.v_hist, v_elems);
}

void nc_gdp_rollback_layers(const NcGdpRollbackLayer* d_layers, int n_layers,
                            int slot_id, int hist_idx,
                            int q_elems, int k_elems, int v_elems, int ssm_elems,
                            cudaStream_t stream) {
    if (!d_layers || n_layers <= 0) return;
    const int s4 = (ssm_elems + 3) >> 2;
    const int bx = std::min(64, std::max(1, (s4 + 255) / 256));
    dim3 grid((unsigned)bx, (unsigned)n_layers);
    k_gdp_rollback_layers<<<grid, 256, 0, stream>>>(
        d_layers, slot_id, hist_idx, q_elems, k_elems, v_elems, ssm_elems);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__device__ __forceinline__ int64_t nc_kv_phys_pos(int32_t pos, const int32_t* __restrict__ bt) {
    return bt ? ((((int64_t)__ldg(bt + (pos >> NC_KV_PAGE_SHIFT))) << NC_KV_PAGE_SHIFT) | (pos & NC_KV_PAGE_MASK))
              : (int64_t)pos;
}

__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D,
                                  const int32_t* __restrict__ bt,
                                  const int32_t* __restrict__ d_phys_pos) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t p_dst = d_phys_pos ? (int64_t)__ldg(d_phys_pos + t) : nc_kv_phys_pos(pos_start + t, bt);
    int64_t dst = p_dst * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        const int32_t* d_block_table, const int32_t* d_phys_pos) {
    int64_t total = (int64_t)T * head_dim;
    k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k, v, k_cache, v_cache, pos_start, T, head_dim, d_block_table, d_phys_pos);
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D,
                                     const int32_t* __restrict__ bt,
                                     const int32_t* __restrict__ d_phys_pos) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t p_dst = d_phys_pos ? (int64_t)__ldg(d_phys_pos + t) : nc_kv_phys_pos(pos_start + t, bt);
    idx_k_cache[p_dst * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           const int32_t* d_block_table, const int32_t* d_phys_pos) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, d_block_table, d_phys_pos);
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale,
                         const int32_t* __restrict__ d_bt,
                         const int32_t* __restrict__ d_block_tables, int max_pages,
                         const int32_t* __restrict__ d_batch_slots,
                         const int32_t* __restrict__ d_batch_pos) {
    const int t = blockIdx.y;
    const int q_pos = d_batch_pos ? __ldg(d_batch_pos + t) : (pos_start + t);
    if ((int)blockIdx.x * 8 > q_pos) return;
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const int64_t pj = valid ? nc_kv_phys_pos(j, bt) : 0;
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + pj * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk,
                                 const int32_t* __restrict__ d_bt,
                                 const int32_t* __restrict__ d_block_tables, int max_pages,
                                 const int32_t* __restrict__ d_batch_slots,
                                 const int32_t* __restrict__ d_batch_pos,
                                 int32_t* __restrict__ d_eff_kv_lens) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_len = d_batch_pos ? (__ldg(d_batch_pos + t) + 1) : (pos_start + t + 1);
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (tid == 0 && d_eff_kv_lens != nullptr) d_eff_kv_lens[t] = min(topk, kv_len);

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) {
            dst[i] = (i < kv_len) ? (int32_t)nc_kv_phys_pos(i, bt) : -1;
        }
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = (int32_t)nc_kv_phys_pos(j, bt);
        }
    }
    __syncthreads();
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = (int32_t)nc_kv_phys_pos(j, bt);
        }
    }
}

// Batched 2D multi-CTA 8-bit Radix Top-K (260 u32s/query: 256 hist + 4 meta, zero g_cand!)
// Supports both homogeneous sequential queries and heterogeneous multi-slot paged batching.
__global__ void k_dsa_hist8_batch(const float* __restrict__ scores, int score_stride,
                                  int32_t* __restrict__ topk_out, uint32_t* __restrict__ topk_scratch,
                                  int pos_start, int topk, int shift,
                                  const int32_t* __restrict__ d_bt,
                                  const int32_t* __restrict__ d_block_tables, int max_pages,
                                  const int32_t* __restrict__ d_batch_slots,
                                  const int32_t* __restrict__ d_batch_pos,
                                  int32_t* __restrict__ d_eff_kv_lens) {
    const int t = blockIdx.y;
    const int kv_t = d_batch_pos ? (__ldg(d_batch_pos + t) + 1) : (pos_start + t + 1);
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;
    uint32_t* g_hist = topk_scratch + (size_t)t * 260u;
    uint32_t* g_meta = g_hist + 256;
    const int tid = threadIdx.x;

    if (shift == 24 && blockIdx.x == 0 && tid == 0 && d_eff_kv_lens != nullptr) {
        d_eff_kv_lens[t] = min(topk, kv_t);
    }
    if (kv_t <= topk) {
        if (shift == 24 && blockIdx.x == 0) {
            int32_t* dst = topk_out + (int64_t)t * topk;
            for (int i = tid; i < topk; i += blockDim.x) {
                dst[i] = (i < kv_t) ? (int32_t)nc_kv_phys_pos(i, bt) : -1;
            }
            if (tid == 0) g_meta[3] = 999u;
        }
        return;
    }
    if (shift < 24 && g_meta[3] == 999u) return;

    __shared__ uint32_t s_h[256];
    s_h[tid] = 0u;
    __syncthreads();

    const float* s_row = scores + (int64_t)t * score_stride;
    const uint32_t pref = (shift == 24) ? 0u : g_meta[0];
    const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + tid; j < kv_t; j += stride) {
        const uint32_t key = float_to_ordered_u32(__ldg(s_row + j));
        if (shift == 24 || (key & mask) == pref) {
            atomicAdd(&s_h[(key >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    const uint32_t c = s_h[tid];
    if (c != 0u) atomicAdd(&g_hist[tid], c);
}

__global__ void k_dsa_find8_batch(uint32_t* __restrict__ topk_scratch, int topk, int shift) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* g_hist = topk_scratch + (size_t)t * 260u;
    uint32_t* g_meta = g_hist + 256;
    if (g_meta[3] == 999u) return;

    __shared__ uint32_t s_h[256];
    s_h[tid] = g_hist[tid];
    g_hist[tid] = 0u;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem  = (shift == 24) ? (uint32_t)topk : g_meta[1];
        const uint32_t pref = g_meta[0];
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = s_h[b];
            if (c >= rem) { chosen = (uint32_t)b; break; }
            rem -= c;
        }
        g_meta[0] = pref | (chosen << shift);
        g_meta[1] = rem;
    }
}

__global__ void k_dsa_emit_gt_batch(const float* __restrict__ scores, int score_stride,
                                    int32_t* __restrict__ topk_out, uint32_t* __restrict__ topk_scratch,
                                    int pos_start, int topk,
                                    const int32_t* __restrict__ d_bt,
                                    const int32_t* __restrict__ d_block_tables, int max_pages,
                                    const int32_t* __restrict__ d_batch_slots,
                                    const int32_t* __restrict__ d_batch_pos) {
    const int t = blockIdx.y;
    const int kv_t = d_batch_pos ? (__ldg(d_batch_pos + t) + 1) : (pos_start + t + 1);
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;
    uint32_t* g_meta = topk_scratch + (size_t)t * 260u + 256u;
    if (g_meta[3] == 999u) return;

    const uint32_t thresh = g_meta[0];
    const float* s_row = scores + (int64_t)t * score_stride;
    int32_t* dst = topk_out + (int64_t)t * topk;
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_t; j += stride) {
        if (float_to_ordered_u32(__ldg(s_row + j)) > thresh) {
            const uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) dst[pos] = (int32_t)nc_kv_phys_pos(j, bt);
        }
    }
}

__global__ void k_dsa_emit_eq_batch(const float* __restrict__ scores, int score_stride,
                                    int32_t* __restrict__ topk_out, uint32_t* __restrict__ topk_scratch,
                                    int pos_start, int topk,
                                    const int32_t* __restrict__ d_bt,
                                    const int32_t* __restrict__ d_block_tables, int max_pages,
                                    const int32_t* __restrict__ d_batch_slots,
                                    const int32_t* __restrict__ d_batch_pos) {
    const int t = blockIdx.y;
    const int kv_t = d_batch_pos ? (__ldg(d_batch_pos + t) + 1) : (pos_start + t + 1);
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;
    uint32_t* g_meta = topk_scratch + (size_t)t * 260u + 256u;
    if (g_meta[3] == 999u) return;
    if (g_meta[2] >= (uint32_t)topk) return;

    const uint32_t thresh = g_meta[0];
    const float* s_row = scores + (int64_t)t * score_stride;
    int32_t* dst = topk_out + (int64_t)t * topk;
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_t; j += stride) {
        if (g_meta[2] >= (uint32_t)topk) break;
        if (float_to_ordered_u32(__ldg(s_row + j)) == thresh) {
            const uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) dst[pos] = (int32_t)nc_kv_phys_pos(j, bt);
            else break;
        }
    }
}

static inline void launch_hist8_radix_batch(const float* scores, int max_kv_all, int32_t* topk_out,
                                            uint32_t* topk_scratch, int pos_start, int T, int topk,
                                            const int32_t* d_bt, const int32_t* d_block_tables, int max_pages,
                                            const int32_t* d_batch_slots, const int32_t* d_batch_pos,
                                            int32_t* d_eff_kv_lens, cudaStream_t stream) {
    int nb = (max_kv_all + 4095) / 4096;
    if (nb < 1) nb = 1;
    if (nb > 82) nb = 82;
    cudaMemsetAsync(topk_scratch, 0, (size_t)T * 260u * sizeof(uint32_t), stream);
    dim3 g2d(nb, T);
    for (int shift : {24, 16, 8, 0}) {
        k_dsa_hist8_batch<<<g2d, 256, 0, stream>>>(
            scores, max_kv_all, topk_out, topk_scratch, pos_start, topk, shift,
            d_bt, d_block_tables, max_pages, d_batch_slots, d_batch_pos, d_eff_kv_lens);
        k_dsa_find8_batch<<<T, 256, 0, stream>>>(topk_scratch, topk, shift);
    }
    k_dsa_emit_gt_batch<<<g2d, 256, 0, stream>>>(
        scores, max_kv_all, topk_out, topk_scratch, pos_start, topk,
        d_bt, d_block_tables, max_pages, d_batch_slots, d_batch_pos);
    k_dsa_emit_eq_batch<<<g2d, 256, 0, stream>>>(
        scores, max_kv_all, topk_out, topk_scratch, pos_start, topk,
        d_bt, d_block_tables, max_pages, d_batch_slots, d_batch_pos);
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand,
             const int32_t* __restrict__ d_bt) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)nc_kv_phys_pos(j, d_bt);
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand,
                               const int32_t* __restrict__ d_bt) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)nc_kv_phys_pos((int32_t)j, d_bt);
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)nc_kv_phys_pos((int32_t)j, d_bt);
        }
    }
}

template <int M_Q>
__global__ void __launch_bounds__(128, 2)
k_dsa_indexer_scores_bf16_tc(const __nv_bfloat16* __restrict__ q_idx,
                             const __nv_bfloat16* __restrict__ w_idx,
                             const __nv_bfloat16* __restrict__ idx_k_cache,
                             float* __restrict__ scores,
                             int pos_start, int T, int score_stride, int idx_heads, float w_scale,
                             const int32_t* __restrict__ d_bt) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int N_MT = M_Q >> 4;
    const int t0 = blockIdx.y * M_Q;
    const int j0 = blockIdx.x * 64;
    const int q_pos_max = pos_start + min(T, t0 + M_Q) - 1;
    if (j0 > q_pos_max) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int max_kv = pos_start + T;

    __shared__ __nv_bfloat16 s_k[64][136];
    __shared__ __nv_bfloat16 s_q[M_Q][136];
    __shared__ float s_dot[4][16][20];
    __shared__ float s_w[M_Q][8];

    for (int i = tid; i < M_Q * idx_heads; i += 128) {
        const int rq = i / idx_heads;
        const int h  = i % idx_heads;
        const int t_abs = t0 + rq;
        s_w[rq][h] = (t_abs < T) ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)t_abs * idx_heads + h)) * w_scale) : 0.0f;
    }

    // Load 64 x 128 native BF16 keys (1024 uint4s = 8 per thread) directly into shared memory
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int q8 = u * 128 + tid;
        const int rk = q8 >> 4;
        const int ck8 = q8 & 15;
        const int j_abs = j0 + rk;
        const int64_t pj = (j_abs < max_kv) ? nc_kv_phys_pos(j_abs, d_bt) : 0;
        *reinterpret_cast<uint4*>(&s_k[rk][ck8 * 8]) = (j_abs < max_kv)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + pj * 128) + ck8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc_sum[N_MT][8];
    #pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_sum[mt][i] = 0.0f;
    }

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int u = 0; u < (2 * N_MT); ++u) {
            const int q4 = u * 128 + tid;
            const int rq = q4 >> 4;
            const int cq8 = q4 & 15;
            const int t_abs = t0 + rq;
            *reinterpret_cast<uint4*>(&s_q[rq][cq8 * 8]) = (t_abs < T)
                ? __ldg(reinterpret_cast<const uint4*>(q_idx + ((int64_t)t_abs * idx_heads + h) * 128) + cq8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_d[N_MT];
        #pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) wmma::fill_fragment(frag_d[mt], 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_k[wid * 16][kk * 16], 136);
            #pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &s_q[mt * 16][kk * 16], 136);
                wmma::mma_sync(frag_d[mt], fa, fb, frag_d[mt]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) {
            wmma::store_matrix_sync(&s_dot[wid][0][0], frag_d[mt], 20, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int r_in = u * 8 + (lane >> 2);
                const float wh = s_w[mt * 16 + r_in][h];
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int c = (lane & 3) * 4 + c4;
                    acc_sum[mt][u * 4 + c4] = fmaf(wh, fmaxf(0.0f, s_dot[wid][r_in][c]), acc_sum[mt][u * 4 + c4]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int r = mt * 16 + u * 8 + (lane >> 2);
            const int t_abs = t0 + r;
            if (t_abs < T) {
                const int q_pos = pos_start + t_abs;
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int lk = wid * 16 + (lane & 3) * 4 + c4;
                    const int j_abs = j0 + lk;
                    if (j_abs <= q_pos) {
                        scores[(int64_t)t_abs * score_stride + j_abs] = acc_sum[mt][u * 4 + c4];
                    }
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale; (void)d_bt;
#endif
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch,
                         const int32_t* d_block_table) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    if (T >= 32 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 8 && current_device_sm() >= 80) {
        dim3 grid((max_kv + 63) / 64, (T + 31) / 32);
        k_dsa_indexer_scores_bf16_tc<32><<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, d_block_table);
    } else if (T >= 8 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 8 && current_device_sm() >= 80) {
        dim3 grid((max_kv + 63) / 64, (T + 15) / 16);
        k_dsa_indexer_scores_bf16_tc<16><<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, d_block_table);
    } else {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale,
            d_block_table, nullptr, 0, nullptr, nullptr);
    }

    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand, d_block_table);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand, d_block_table);
    } else if (T > 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int T_sl = std::min(16, T - t0);
            launch_hist8_radix_batch(
                score_scratch + (int64_t)t0 * max_kv, max_kv,
                topk_out + (int64_t)t0 * topk, topk_scratch,
                pos_start + t0, T_sl, topk,
                d_block_table, nullptr, 0, nullptr, nullptr, nullptr, stream);
        }
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk,
            d_block_table, nullptr, 0, nullptr, nullptr, nullptr);
    }
}

void nc_dsa_indexer_topk_batch_paged(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                     const __nv_bfloat16* idx_k_cache,
                                     const int32_t* d_block_tables, int max_pages,
                                     const int32_t* d_batch_slots, const int32_t* d_batch_pos,
                                     int max_kv_all, int32_t* d_eff_kv_lens,
                                     float* score_scratch, int32_t* topk_out,
                                     int B, int idx_heads, int idx_dim, int topk,
                                     cudaStream_t stream, uint32_t* topk_scratch) {
    if (B <= 0 || max_kv_all <= 0) return;
    if (max_kv_all > topk) {
        float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((max_kv_all + 7) / 8, B);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, 0, max_kv_all, idx_heads, w_scale,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos);
    }

    if (max_kv_all > 8192 && max_kv_all > topk && topk_scratch != nullptr) {
        launch_hist8_radix_batch(
            score_scratch, max_kv_all, topk_out, topk_scratch,
            0, B, topk,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos, d_eff_kv_lens, stream);
    } else {
        k_dsa_radix_topk<<<B, 256, 0, stream>>>(
            score_scratch, max_kv_all, topk_out, 0, topk,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos, d_eff_kv_lens);
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 BF16s = 256 head_dim; 8 KV vectors per tile in 8 KiB smem!
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const __nv_bfloat16* __restrict__ k_cache,
                 const __nv_bfloat16* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits,
                 const int32_t* __restrict__ d_bt,
                 const int32_t* __restrict__ d_kv_lens) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int64_t kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? (int64_t)__ldg(sp_row + base + ld_tk) : nc_kv_phys_pos(base + ld_tk, d_bt);
        }
        if (kv_pos >= 0) {
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_pos * 256) + ld_d8);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_pos * 256) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            const uint4 kb = s_k[tk][lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
            const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
            float dot = q0 * k01.x + q1 * k01.y
                      + q2 * k23.x + q3 * k23.y
                      + q4 * k45.x + q5 * k45.y
                      + q6 * k67.x + q7 * k67.y;
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            const uint4 vb = s_v[tk][lane];
            const float2 v01 = nc_bf162_to_f32x2_dev(vb.x);
            const float2 v23 = nc_bf162_to_f32x2_dev(vb.y);
            const float2 v45 = nc_bf162_to_f32x2_dev(vb.z);
            const float2 v67 = nc_bf162_to_f32x2_dev(vb.w);

            a0 = fmaf(a0, alpha, p * v01.x);
            a1 = fmaf(a1, alpha, p * v01.y);
            a2 = fmaf(a2, alpha, p * v23.x);
            a3 = fmaf(a3, alpha, p * v23.y);
            a4 = fmaf(a4, alpha, p * v45.x);
            a5 = fmaf(a5, alpha, p * v45.y);
            a6 = fmaf(a6, alpha, p * v67.x);
            a7 = fmaf(a7, alpha, p * v67.y);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_cache,
                                 const __nv_bfloat16* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits,
                                 const int32_t* __restrict__ d_bt,
                                 const int32_t* __restrict__ d_kv_lens) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int64_t kv_pos = sp_row ? (int64_t)sp_row[i] : nc_kv_phys_pos(i, d_bt);
        if (kv_pos < 0) continue;
        float k_val = nc_bf16_to_f32_dev(k_cache[kv_pos * 256 + d]);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = nc_bf16_to_f32_dev(v_cache[kv_pos * 256 + d]);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

__global__ void __launch_bounds__(128, 2)
k_mqa_attn_mqa16_bf16_tc(const __nv_bfloat16* __restrict__ q,
                         const __nv_bfloat16* __restrict__ k_cache,
                         const __nv_bfloat16* __restrict__ v_cache,
                         const int32_t* __restrict__ sparse_idx, int topk,
                         __nv_bfloat16* __restrict__ direct_out,
                         float* __restrict__ partial_out, float* __restrict__ partial_ml,
                         int pos_start, int n_heads, int n_splits,
                         const int32_t* __restrict__ d_bt,
                         const int32_t* __restrict__ d_kv_lens) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const int n_hg  = n_heads >> 4;
    const int t     = blockIdx.x / n_hg;
    const int hg    = blockIdx.x % n_hg;
    const int sp    = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int row_t = tid >> 3;   // 0..15
    const int lane8 = tid & 7;    // 0..7 (32 cols/thread along D=256)

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ union {
        __nv_bfloat16 k[16][264];
        float         pv[16][128];
    } s_u;
    __shared__ __nv_bfloat16 s_q[16][264];
    __shared__ __nv_bfloat16 s_v[16][264];
    __shared__ float         s_part[4][16][16];
    __shared__ __nv_bfloat16 s_p[16][16];
    __shared__ int           s_pos[16];
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];

    const int64_t q_off = ((int64_t)t * n_heads + hg * 16 + row_t) * 256 + lane8 * 32;
    const uint4* q_src  = reinterpret_cast<const uint4*>(q + q_off);
    uint4* q_dst        = reinterpret_cast<uint4*>(&s_q[row_t][lane8 * 32]);
    #pragma unroll
    for (int u = 0; u < 4; ++u) q_dst[u] = __ldg(q_src + u);
    if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q[4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        wmma::load_matrix_sync(frag_q[kk], &s_q[0][wid * 64 + kk * 16], 264);
    }

    float acc_o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_o[i] = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const float qk_scale = 1.0f / 16.0f;

    for (int base = i0; base < i1; base += 16) {
        const int cnt = min(16, i1 - base);
        const int64_t p = (row_t < cnt) ? (sp_row ? (int64_t)__ldg(sp_row + base + row_t) : nc_kv_phys_pos(base + row_t, d_bt)) : -1;
        if (lane8 == 0) s_pos[row_t] = (int)p;
        uint4* kd = reinterpret_cast<uint4*>(&s_u.k[row_t][lane8 * 32]);
        uint4* vd = reinterpret_cast<uint4*>(&s_v[row_t][lane8 * 32]);
        if (p >= 0) {
            const uint4* ks_ptr = reinterpret_cast<const uint4*>(k_cache + p * 256) + lane8 * 4;
            const uint4* vs_ptr = reinterpret_cast<const uint4*>(v_cache + p * 256) + lane8 * 4;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kd[u] = __ldg(ks_ptr + u);
                vd[u] = __ldg(vs_ptr + u);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kd[u] = make_uint4(0u, 0u, 0u, 0u);
                vd[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_qk;
        wmma::fill_fragment(frag_qk, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_k;
            wmma::load_matrix_sync(frag_k, &s_u.k[0][wid * 64 + kk * 16], 264);
            wmma::mma_sync(frag_qk, frag_q[kk], frag_k, frag_qk);
        }
        wmma::store_matrix_sync(&s_part[wid][0][0], frag_qk, 16, wmma::mem_row_major);
        __syncthreads();

        {
            const int sr = tid >> 3;
            const int c0 = (tid & 7) << 1;
            float v0 = -1e30f, v1 = -1e30f;
            if (s_pos[c0] >= 0) {
                v0 = (s_part[0][sr][c0] + s_part[1][sr][c0] + s_part[2][sr][c0] + s_part[3][sr][c0]) * qk_scale;
            }
            if (s_pos[c0 + 1] >= 0) {
                v1 = (s_part[0][sr][c0 + 1] + s_part[1][sr][c0 + 1] + s_part[2][sr][c0 + 1] + s_part[3][sr][c0 + 1]) * qk_scale;
            }
            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            if (rmax <= -1e29f) {
                if ((tid & 7) == 0) s_alpha[sr] = 1.0f;
                s_p[sr][c0]     = nc_f32_to_bf16_dev(0.0f);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(0.0f);
            } else {
                const float old_m   = s_m[sr];
                const float new_max = fmaxf(old_m, rmax);
                const float alpha   = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_max);
                const float p0      = (s_pos[c0] >= 0)     ? __expf(v0 - new_max) : 0.0f;
                const float p1      = (s_pos[c0 + 1] >= 0) ? __expf(v1 - new_max) : 0.0f;
                float sp_row = p0 + p1;
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 4);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 2);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 1);
                s_p[sr][c0]     = nc_f32_to_bf16_dev(p0);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(p1);
                __syncwarp();
                if ((tid & 7) == 0) {
                    s_m[sr]     = new_max;
                    s_l[sr]     = fmaf(s_l[sr], alpha, sp_row);
                    s_alpha[sr] = alpha;
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p;
        wmma::load_matrix_sync(frag_p, &s_p[0][0], 16);

        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            #pragma unroll
            for (int tc = 0; tc < 2; ++tc) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v;
                wmma::load_matrix_sync(frag_v, &s_v[0][hd * 128 + wid * 32 + tc * 16], 264);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_pv;
                wmma::fill_fragment(frag_pv, 0.0f);
                wmma::mma_sync(frag_pv, frag_p, frag_v, frag_pv);
                wmma::store_matrix_sync(&s_u.pv[0][wid * 32 + tc * 16], frag_pv, 128, wmma::mem_row_major);
            }
            __syncthreads();
            const float al = s_alpha[row_t];
            const int c0 = lane8 * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_o[hd * 16 + i] = fmaf(acc_o[hd * 16 + i], al, s_u.pv[row_t][c0 + i]);
            }
            __syncthreads();
        }
    }

    const int h = hg * 16 + row_t;
    const int th = t * n_heads + h;
    if (n_splits == 1) {
        const float ls = s_l[row_t];
        const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            uint4* dst = reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256 + hd * 128 + lane8 * 16);
            dst[0] = make_uint4(
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 0] * inv_l, acc_o[hd * 16 + 1] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 2] * inv_l, acc_o[hd * 16 + 3] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 4] * inv_l, acc_o[hd * 16 + 5] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 6] * inv_l, acc_o[hd * 16 + 7] * inv_l));
            dst[1] = make_uint4(
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 8]  * inv_l, acc_o[hd * 16 + 9]  * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 10] * inv_l, acc_o[hd * 16 + 11] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 12] * inv_l, acc_o[hd * 16 + 13] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 14] * inv_l, acc_o[hd * 16 + 15] * inv_l));
        }
    } else {
        const int64_t out_base = ((int64_t)th * n_splits + sp) * 256;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            float4* dst = reinterpret_cast<float4*>(partial_out + out_base + hd * 128 + lane8 * 16);
            dst[0] = make_float4(acc_o[hd * 16 + 0],  acc_o[hd * 16 + 1],  acc_o[hd * 16 + 2],  acc_o[hd * 16 + 3]);
            dst[1] = make_float4(acc_o[hd * 16 + 4],  acc_o[hd * 16 + 5],  acc_o[hd * 16 + 6],  acc_o[hd * 16 + 7]);
            dst[2] = make_float4(acc_o[hd * 16 + 8],  acc_o[hd * 16 + 9],  acc_o[hd * 16 + 10], acc_o[hd * 16 + 11]);
            dst[3] = make_float4(acc_o[hd * 16 + 12], acc_o[hd * 16 + 13], acc_o[hd * 16 + 14], acc_o[hd * 16 + 15]);
        }
        if (lane8 == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = s_m[row_t];
            partial_ml[ml_idx + 1] = s_l[row_t];
        }
    }
#endif
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      const int32_t* d_block_table,
                      const int32_t* d_kv_lens,
                      int max_kv_hint) {
    int max_kv = (max_kv_hint > 0) ? max_kv_hint : (d_kv_lens ? topk : (sparse_idx ? topk : (pos_start + T)));
    const int K_tot = n_heads * head_dim;
    if (head_dim == 256 && (n_heads & 15) == 0) {
        if (T >= 8 && current_device_sm() >= 80) {
            int n_splits = (T <= 16 && max_kv >= 512) ? 4 : 1;
            dim3 grid(T * (n_heads >> 4), n_splits);
            k_mqa_attn_mqa16_bf16_tc<<<grid, 128, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
                d_block_table, d_kv_lens);
            if (n_splits > 1) {
                k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                    split_out_scratch, split_ml_scratch, out, n_splits, nullptr, K_tot, 0);
            }
            return;
        }
        int n_splits = 1;
        if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        k_mqa_attn_mqa16<<<grid, 512, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
            d_block_table, d_kv_lens);
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    k_mqa_attn_split<<<grid, head_dim, 0, stream>>>(
        q, k_cache, v_cache, sparse_idx, topk,
        split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
        d_block_table, d_kv_lens);
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ---- Scaled FP8-E4M3 KV + Indexer Kernels ----
__global__ void k_vec_bf16_to_fp8_e4m3(const __nv_bfloat16* __restrict__ src_a,
                                       const __nv_bfloat16* __restrict__ src_b,
                                       uint8_t* __restrict__ dst_a, float* __restrict__ scale_a,
                                       uint8_t* __restrict__ dst_b, float* __restrict__ scale_b,
                                       int pos_start, int D,
                                       const int32_t* __restrict__ d_bt,
                                       const int32_t* __restrict__ d_phys_pos) {
    const int t = blockIdx.x;
    const int is_b = blockIdx.y;
    const int64_t p_dst = d_phys_pos ? (int64_t)__ldg(d_phys_pos + t) : nc_kv_phys_pos(pos_start + t, d_bt);
    const __nv_bfloat16* src = (is_b ? src_b : src_a) + (int64_t)t * D;
    uint8_t* dst             = (is_b ? dst_b : dst_a) + p_dst * D;
    float* scale_out         = (is_b ? scale_b : scale_a) + p_dst;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wmax[8];
    __shared__ float s_inv_sc;

    float amax = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        amax = fmaxf(amax, fabsf(nc_bf16_to_f32_dev(src[d])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();

    if (tid == 0) {
        float gmax = s_wmax[0];
        const int nwarps = blockDim.x >> 5;
        for (int w = 1; w < nwarps; ++w) gmax = fmaxf(gmax, s_wmax[w]);
        float sc = fmaxf(gmax * (1.0f / 448.0f), 1e-12f);
        *scale_out = sc;
        s_inv_sc = 1.0f / sc;
    }
    __syncthreads();

    const float inv_sc = s_inv_sc;
    for (int d = tid; d < D; d += blockDim.x) {
        dst[d] = d_f32_to_fp8_e4m3(nc_bf16_to_f32_dev(src[d]) * inv_sc);
    }
}

void nc_kv_cache_append_fp8(const __nv_bfloat16* k, const __nv_bfloat16* v,
                            uint8_t* k_cache, float* k_scale,
                            uint8_t* v_cache, float* v_scale,
                            int pos_start, int T, int head_dim, cudaStream_t stream,
                            const int32_t* d_block_table, const int32_t* d_phys_pos) {
    if (T <= 0) return;
    int threads = (head_dim <= 128) ? 128 : 256;
    dim3 grid(T, 2);
    k_vec_bf16_to_fp8_e4m3<<<grid, threads, 0, stream>>>(
        k, v, k_cache, k_scale, v_cache, v_scale, pos_start, head_dim, d_block_table, d_phys_pos);
}

void nc_idx_k_cache_append_fp8(const __nv_bfloat16* k_idx,
                               uint8_t* idx_k_cache, float* idx_k_scale,
                               int pos_start, int T, int idx_dim, cudaStream_t stream,
                               const int32_t* d_block_table, const int32_t* d_phys_pos) {
    if (T <= 0) return;
    int threads = (idx_dim <= 128) ? 128 : 256;
    dim3 grid(T, 1);
    k_vec_bf16_to_fp8_e4m3<<<grid, threads, 0, stream>>>(
        k_idx, nullptr, idx_k_cache, idx_k_scale, nullptr, nullptr, pos_start, idx_dim, d_block_table, d_phys_pos);
}

// BF16 WMMA TensorCore DSA Lightning Indexer FP8 scorer (M_Q=16 or 32 queries x N_K=64 keys, 128 dim, up to 8 heads)
// Loads FP8 idx_k_cache ONCE for M_Q queries (2x-32x K reuse) and runs ReLU(q @ k^T) via 16x16x16 BF16 Tensor Cores.
template <int M_Q>
__global__ void __launch_bounds__(128, 3)
k_dsa_indexer_scores_fp8_tc(const __nv_bfloat16* __restrict__ q_idx,
                            const __nv_bfloat16* __restrict__ w_idx,
                            const uint8_t* __restrict__ idx_k_cache,
                            const float* __restrict__ idx_k_scale,
                            float* __restrict__ scores,
                            int pos_start, int T, int score_stride, int idx_heads, float w_scale,
                            const int32_t* __restrict__ d_bt) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int N_MT = M_Q >> 4;
    const int t0 = blockIdx.y * M_Q;
    const int j0 = blockIdx.x * 64;
    const int q_pos_max = pos_start + min(T, t0 + M_Q) - 1;
    if (j0 > q_pos_max) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int max_kv = pos_start + T;

    __shared__ __nv_bfloat16 s_k[64][136];
    __shared__ __nv_bfloat16 s_q[M_Q][136];
    __shared__ float s_dot[4][16][20];
    __shared__ float s_w[M_Q][8];
    __shared__ float s_ks[64];

    if (tid < 64) {
        const int j_abs = j0 + tid;
        const int64_t pj = (j_abs < max_kv) ? nc_kv_phys_pos(j_abs, d_bt) : 0;
        s_ks[tid] = (j_abs < max_kv) ? __ldg(idx_k_scale + pj) : 0.0f;
    }
    for (int i = tid; i < M_Q * idx_heads; i += 128) {
        const int rq = i / idx_heads;
        const int h  = i % idx_heads;
        const int t_abs = t0 + rq;
        s_w[rq][h] = (t_abs < T) ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)t_abs * idx_heads + h)) * w_scale) : 0.0f;
    }

    auto fp8x4_to_bf162x2 = [](uint32_t w) -> uint2 {
        return make_uint2(
            nc_f32x2_to_bf162_bits(d_fp8_e4m3_to_f32(w & 0xFFu), d_fp8_e4m3_to_f32((w >> 8) & 0xFFu)),
            nc_f32x2_to_bf162_bits(d_fp8_e4m3_to_f32((w >> 16) & 0xFFu), d_fp8_e4m3_to_f32(w >> 24)));
    };

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int q4 = u * 128 + tid;
        const int rk = q4 >> 3;
        const int ck8 = q4 & 7;
        const int j_abs = j0 + rk;
        const int64_t pj = (j_abs < max_kv) ? nc_kv_phys_pos(j_abs, d_bt) : 0;
        const uint4 raw = (j_abs < max_kv)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + pj * 128) + ck8)
            : make_uint4(0u, 0u, 0u, 0u);
        const uint2 b0 = fp8x4_to_bf162x2(raw.x);
        const uint2 b1 = fp8x4_to_bf162x2(raw.y);
        const uint2 b2 = fp8x4_to_bf162x2(raw.z);
        const uint2 b3 = fp8x4_to_bf162x2(raw.w);
        *reinterpret_cast<uint4*>(&s_k[rk][ck8 * 16])     = make_uint4(b0.x, b0.y, b1.x, b1.y);
        *reinterpret_cast<uint4*>(&s_k[rk][ck8 * 16 + 8]) = make_uint4(b2.x, b2.y, b3.x, b3.y);
    }
    __syncthreads();

    float acc_sum[N_MT][8];
    #pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_sum[mt][i] = 0.0f;
    }

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int u = 0; u < (2 * N_MT); ++u) {
            const int q4 = u * 128 + tid;
            const int rq = q4 >> 4;
            const int cq8 = q4 & 15;
            const int t_abs = t0 + rq;
            *reinterpret_cast<uint4*>(&s_q[rq][cq8 * 8]) = (t_abs < T)
                ? __ldg(reinterpret_cast<const uint4*>(q_idx + ((int64_t)t_abs * idx_heads + h) * 128) + cq8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_d[N_MT];
        #pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) wmma::fill_fragment(frag_d[mt], 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_k[wid * 16][kk * 16], 136);
            #pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &s_q[mt * 16][kk * 16], 136);
                wmma::mma_sync(frag_d[mt], fa, fb, frag_d[mt]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < N_MT; ++mt) {
            wmma::store_matrix_sync(&s_dot[wid][0][0], frag_d[mt], 20, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int r_in = u * 8 + (lane >> 2);
                const float wh = s_w[mt * 16 + r_in][h];
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int c = (lane & 3) * 4 + c4;
                    acc_sum[mt][u * 4 + c4] = fmaf(wh, fmaxf(0.0f, s_dot[wid][r_in][c]), acc_sum[mt][u * 4 + c4]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int r = mt * 16 + u * 8 + (lane >> 2);
            const int t_abs = t0 + r;
            if (t_abs < T) {
                const int q_pos = pos_start + t_abs;
                #pragma unroll
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int lk = wid * 16 + (lane & 3) * 4 + c4;
                    const int j_abs = j0 + lk;
                    if (j_abs <= q_pos) {
                        scores[(int64_t)t_abs * score_stride + j_abs] = acc_sum[mt][u * 4 + c4] * s_ks[lk];
                    }
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)idx_k_scale; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale; (void)d_bt;
#endif
}

__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_fp8(const __nv_bfloat16* __restrict__ q_idx,
                             const __nv_bfloat16* __restrict__ w_idx,
                             const uint8_t* __restrict__ idx_k_cache,
                             const float* __restrict__ idx_k_scale,
                             float* __restrict__ scores,
                             int pos_start, int score_stride, int idx_heads, float w_scale,
                             const int32_t* __restrict__ d_bt,
                             const int32_t* __restrict__ d_block_tables, int max_pages,
                             const int32_t* __restrict__ d_batch_slots,
                             const int32_t* __restrict__ d_batch_pos) {
    const int t = blockIdx.y;
    const int q_pos = d_batch_pos ? __ldg(d_batch_pos + t) : (pos_start + t);
    if ((int)blockIdx.x * 8 > q_pos) return;
    const int slot = d_batch_slots ? __ldg(d_batch_slots + t) : 0;
    const int32_t* bt = d_block_tables ? (d_block_tables + (int64_t)slot * max_pages) : d_bt;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        s_q[tid >> 4][tid & 15] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)(tid >> 4) * 128) + (tid & 15));
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const int64_t pj = valid ? nc_kv_phys_pos(j, bt) : 0;
    const uint2 kb = valid
        ? __ldg(reinterpret_cast<const uint2*>(idx_k_cache + pj * 128) + slane)
        : make_uint2(0u, 0u);
    const uint32_t k03 = kb.x;
    const uint32_t k47 = kb.y;
    const float k0 = d_fp8_e4m3_to_f32(k03 & 0xFFu);
    const float k1 = d_fp8_e4m3_to_f32((k03 >> 8) & 0xFFu);
    const float k2 = d_fp8_e4m3_to_f32((k03 >> 16) & 0xFFu);
    const float k3 = d_fp8_e4m3_to_f32(k03 >> 24);
    const float k4 = d_fp8_e4m3_to_f32(k47 & 0xFFu);
    const float k5 = d_fp8_e4m3_to_f32((k47 >> 8) & 0xFFu);
    const float k6 = d_fp8_e4m3_to_f32((k47 >> 16) & 0xFFu);
    const float k7 = d_fp8_e4m3_to_f32(k47 >> 24);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k0 + q01.y * k1 + q23.x * k2 + q23.y * k3
                  + q45.x * k4 + q45.y * k5 + q67.x * k6 + q67.y * k7;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total * __ldg(idx_k_scale + pj);
    }
}

__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_tile8_fp8(const __nv_bfloat16* __restrict__ q_idx,
                               const __nv_bfloat16* __restrict__ w_idx,
                               const uint8_t* __restrict__ idx_k_cache,
                               const float* __restrict__ idx_k_scale,
                               float* __restrict__ scores,
                               int pos_start, int T, int score_stride, int idx_heads, float w_scale,
                               const int32_t* __restrict__ d_bt) {
    const int t0 = blockIdx.y * 8;
    const int nq = min(8, T - t0);
    if (nq <= 0) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;

    __shared__ uint4 s_q[8][8][16];
    __shared__ float s_w[8][8];
    __shared__ float s_lut[256];

    for (int i = tid; i < 256; i += blockDim.x) {
        s_lut[i] = d_fp8_e4m3_to_f32((uint8_t)i);
    }
    const int total_q_vecs = nq * idx_heads * 16;
    for (int idx = tid; idx < total_q_vecs; idx += blockDim.x) {
        int qt = idx / (idx_heads * 16);
        int rem = idx % (idx_heads * 16);
        int h = rem >> 4;
        int sl = rem & 15;
        const __nv_bfloat16* qt_ptr = q_idx + ((int64_t)(t0 + qt) * idx_heads + h) * 128;
        s_q[qt][h][sl] = __ldg(reinterpret_cast<const uint4*>(qt_ptr) + sl);
    }
    const int total_w = nq * idx_heads;
    if (tid < total_w) {
        int qt = tid / idx_heads;
        int h = tid % idx_heads;
        s_w[qt][h] = nc_bf16_to_f32_dev(w_idx[(int64_t)(t0 + qt) * idx_heads + h]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const int max_q_pos = pos_start + t0 + nq - 1;
    if (j > max_q_pos) return;

    const int64_t pj = nc_kv_phys_pos(j, d_bt);
    const uint2 kb = __ldg(reinterpret_cast<const uint2*>(idx_k_cache + pj * 128) + slane);
    const float sc_j = __ldg(idx_k_scale + pj);
    const uint32_t k03 = kb.x, k47 = kb.y;
    const float k0 = s_lut[k03 & 0xFFu] * sc_j;
    const float k1 = s_lut[(k03 >> 8) & 0xFFu] * sc_j;
    const float k2 = s_lut[(k03 >> 16) & 0xFFu] * sc_j;
    const float k3 = s_lut[k03 >> 24] * sc_j;
    const float k4 = s_lut[k47 & 0xFFu] * sc_j;
    const float k5 = s_lut[(k47 >> 8) & 0xFFu] * sc_j;
    const float k6 = s_lut[(k47 >> 16) & 0xFFu] * sc_j;
    const float k7 = s_lut[k47 >> 24] * sc_j;

    for (int qt = 0; qt < nq; ++qt) {
        if (j > pos_start + t0 + qt) continue;
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4 qb = s_q[qt][h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k0 + q01.y * k1 + q23.x * k2 + q23.y * k3
                      + q45.x * k4 + q45.y * k5 + q67.x * k6 + q67.y * k7;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) total = fmaf(s_w[qt][h], fmaxf(0.0f, dot), total);
        }
        if (slane == 0) {
            scores[(int64_t)(t0 + qt) * score_stride + j] = total;
        }
    }
}

void nc_dsa_indexer_topk_fp8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                             const uint8_t* idx_k_cache, const float* idx_k_scale,
                             float* score_scratch, int32_t* topk_out,
                             int pos_start, int T, int idx_heads, int idx_dim, int topk,
                             cudaStream_t stream, uint32_t* topk_scratch,
                             const int32_t* d_block_table) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    if (T >= 32 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 8 && current_device_sm() >= 80) {
        dim3 grid((max_kv + 63) / 64, (T + 31) / 32);
        k_dsa_indexer_scores_fp8_tc<32><<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, d_block_table);
    } else if (T >= 8 && idx_dim == 128 && idx_heads >= 1 && idx_heads <= 8 && current_device_sm() >= 80) {
        dim3 grid((max_kv + 63) / 64, (T + 15) / 16);
        k_dsa_indexer_scores_fp8_tc<16><<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, d_block_table);
    } else if (T >= 4 && idx_heads <= 8) {
        dim3 grid((max_kv + 7) / 8, (T + 7) / 8);
        k_dsa_indexer_scores_tile8_fp8<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, T, max_kv, idx_heads, w_scale, d_block_table);
    } else {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec_fp8<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, pos_start, max_kv, idx_heads, w_scale,
            d_block_table, nullptr, 0, nullptr, nullptr);
    }

    if (T == 1 && pos_start > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        const int kv_t = pos_start + 1;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (kv_t + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, kv_t, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, kv_t, topk, g_meta, topk_out, g_cand, d_block_table);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand, d_block_table);
    } else if (T > 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int T_sl = std::min(16, T - t0);
            launch_hist8_radix_batch(
                score_scratch + (int64_t)t0 * max_kv, max_kv,
                topk_out + (int64_t)t0 * topk, topk_scratch,
                pos_start + t0, T_sl, topk,
                d_block_table, nullptr, 0, nullptr, nullptr, nullptr, stream);
        }
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk_out, pos_start, topk,
            d_block_table, nullptr, 0, nullptr, nullptr, nullptr);
    }
}

void nc_dsa_indexer_topk_batch_paged_fp8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                         const uint8_t* idx_k_cache, const float* idx_k_scale,
                                         const int32_t* d_block_tables, int max_pages,
                                         const int32_t* d_batch_slots, const int32_t* d_batch_pos,
                                         int max_kv_all, int32_t* d_eff_kv_lens,
                                         float* score_scratch, int32_t* topk_out,
                                         int B, int idx_heads, int idx_dim, int topk,
                                         cudaStream_t stream, uint32_t* topk_scratch) {
    if (B <= 0 || max_kv_all <= 0) return;
    if (max_kv_all > topk) {
        float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((max_kv_all + 7) / 8, B);
        k_dsa_indexer_scores_vec_fp8<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, idx_k_scale, score_scratch, 0, max_kv_all, idx_heads, w_scale,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos);
    }

    if (max_kv_all > 8192 && max_kv_all > topk && topk_scratch != nullptr) {
        launch_hist8_radix_batch(
            score_scratch, max_kv_all, topk_out, topk_scratch,
            0, B, topk,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos, d_eff_kv_lens, stream);
    } else {
        k_dsa_radix_topk<<<B, 256, 0, stream>>>(
            score_scratch, max_kv_all, topk_out, 0, topk,
            nullptr, d_block_tables, max_pages, d_batch_slots, d_batch_pos, d_eff_kv_lens);
    }
}

__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16_fp8(const __nv_bfloat16* __restrict__ q,
                     const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
                     const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
                     const int32_t* __restrict__ sparse_idx, int topk,
                     __nv_bfloat16* __restrict__ direct_out,
                     float* __restrict__ partial_out, float* __restrict__ partial_ml,
                     int pos_start, int n_heads, int n_splits,
                     const int32_t* __restrict__ d_bt,
                     const int32_t* __restrict__ d_kv_lens) {
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ uint2 s_k[8][32];
    __shared__ uint2 s_v[8][32];
    __shared__ float s_ks[8];
    __shared__ float s_vs[8];

    const float scale = 1.0f / 16.0f;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;
    const int ld_tk       = (tid >> 5) & 7;
    const int ld_d8       = tid & 31;

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int64_t kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? (int64_t)__ldg(sp_row + base + ld_tk) : nc_kv_phys_pos(base + ld_tk, d_bt);
        if (kv_pos >= 0) {
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_pos * 256) + ld_d8);
                if (ld_d8 == 0) s_ks[ld_tk] = __ldg(k_scale + kv_pos);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_pos * 256) + ld_d8);
                if (ld_d8 == 0) s_vs[ld_tk] = __ldg(v_scale + kv_pos);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            const uint2 kb = s_k[tk][lane];
            const uint32_t k03 = kb.x, k47 = kb.y;
            float dot = q0 * d_fp8_e4m3_to_f32(k03 & 0xFFu)
                      + q1 * d_fp8_e4m3_to_f32((k03 >> 8) & 0xFFu)
                      + q2 * d_fp8_e4m3_to_f32((k03 >> 16) & 0xFFu)
                      + q3 * d_fp8_e4m3_to_f32(k03 >> 24)
                      + q4 * d_fp8_e4m3_to_f32(k47 & 0xFFu)
                      + q5 * d_fp8_e4m3_to_f32((k47 >> 8) & 0xFFu)
                      + q6 * d_fp8_e4m3_to_f32((k47 >> 16) & 0xFFu)
                      + q7 * d_fp8_e4m3_to_f32(k47 >> 24);
            float qk = warp_reduce_sum(dot) * s_ks[tk];
            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);
            float ps      = p * s_vs[tk];

            const uint2 vb = s_v[tk][lane];
            const uint32_t v03 = vb.x, v47 = vb.y;
            a0 = fmaf(a0, alpha, ps * d_fp8_e4m3_to_f32(v03 & 0xFFu));
            a1 = fmaf(a1, alpha, ps * d_fp8_e4m3_to_f32((v03 >> 8) & 0xFFu));
            a2 = fmaf(a2, alpha, ps * d_fp8_e4m3_to_f32((v03 >> 16) & 0xFFu));
            a3 = fmaf(a3, alpha, ps * d_fp8_e4m3_to_f32(v03 >> 24));
            a4 = fmaf(a4, alpha, ps * d_fp8_e4m3_to_f32(v47 & 0xFFu));
            a5 = fmaf(a5, alpha, ps * d_fp8_e4m3_to_f32((v47 >> 8) & 0xFFu));
            a6 = fmaf(a6, alpha, ps * d_fp8_e4m3_to_f32((v47 >> 16) & 0xFFu));
            a7 = fmaf(a7, alpha, ps * d_fp8_e4m3_to_f32(v47 >> 24));
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

__global__ void k_mqa_attn_split_fp8(const __nv_bfloat16* __restrict__ q,
                                     const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
                                     const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
                                     const int32_t* __restrict__ sparse_idx, int topk,
                                     float* __restrict__ partial_out, float* __restrict__ partial_ml,
                                     int pos_start, int n_heads, int n_splits,
                                     const int32_t* __restrict__ d_bt,
                                     const int32_t* __restrict__ d_kv_lens) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x;
    const int lane  = d & 31;
    const int wid   = d >> 5;
    const int D     = blockDim.x;

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf((float)D);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * D + d]) * scale;

    float m_max = -FLT_MAX, l_sum = 0.0f, acc = 0.0f;
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int64_t kv_pos = sp_row ? (int64_t)sp_row[i] : nc_kv_phys_pos(i, d_bt);
        if (kv_pos < 0) continue;
        float k_val = d_fp8_e4m3_to_f32(k_cache[kv_pos * D + d]) * k_scale[kv_pos];
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = 0.0f;
        for (int w = 0; w < (D >> 5); ++w) qk += s_dot[w];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_fp8_e4m3_to_f32(v_cache[kv_pos * D + d]) * v_scale[kv_pos];
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }
    int64_t out_idx = ((int64_t)th * n_splits + sp) * D + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

// BF16 TensorCore (wmma 16x16x16) MQA-16 FP8 attention kernel for prefill T>=8 (10x faster than scalar FP8!)
__global__ void __launch_bounds__(128, 2)
k_mqa_attn_mqa16_fp8_tc(const __nv_bfloat16* __restrict__ q,
                        const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
                        const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
                        const int32_t* __restrict__ sparse_idx, int topk,
                        __nv_bfloat16* __restrict__ direct_out,
                        float* __restrict__ partial_out, float* __restrict__ partial_ml,
                        int pos_start, int n_heads, int n_splits,
                        const int32_t* __restrict__ d_bt,
                        const int32_t* __restrict__ d_kv_lens) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int row_t = tid >> 3;   // 0..15
    const int lane8 = tid & 7;    // 0..7 (32 cols/thread along D=256)

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ union {
        __nv_bfloat16 k[16][264];
        float         pv[16][128];
    } s_u;
    __shared__ __nv_bfloat16 s_q[16][264];
    __shared__ __nv_bfloat16 s_v[16][264];
    __shared__ float         s_part[4][16][16];
    __shared__ __nv_bfloat16 s_p[16][16];
    __shared__ float         s_lut[256];
    __shared__ uint16_t      s_lut16[256];
    __shared__ float         s_ks[16];
    __shared__ int           s_pos[16];
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];

    {
        float f0 = d_fp8_e4m3_to_f32((uint32_t)tid);
        float f1 = d_fp8_e4m3_to_f32((uint32_t)(tid + 128));
        s_lut[tid]       = f0;
        s_lut[tid + 128] = f1;
        __nv_bfloat16 b0 = nc_f32_to_bf16_dev(f0);
        __nv_bfloat16 b1 = nc_f32_to_bf16_dev(f1);
        uint16_t r0, r1;
        memcpy(&r0, &b0, 2);
        memcpy(&r1, &b1, 2);
        s_lut16[tid]       = r0;
        s_lut16[tid + 128] = r1;
    }

    const int64_t q_off = ((int64_t)t * n_heads + hg * 16 + row_t) * 256 + lane8 * 32;
    const uint4* q_src  = reinterpret_cast<const uint4*>(q + q_off);
    uint4* q_dst        = reinterpret_cast<uint4*>(&s_q[row_t][lane8 * 32]);
    #pragma unroll
    for (int u = 0; u < 4; ++u) q_dst[u] = __ldg(q_src + u);
    if (tid < 16) { s_m[tid] = -FLT_MAX; s_l[tid] = 0.0f; }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q[4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        wmma::load_matrix_sync(frag_q[kk], &s_q[0][wid * 64 + kk * 16], 264);
    }

    float acc_o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_o[i] = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const float qk_scale = 1.0f / 16.0f;

    for (int base = i0; base < i1; base += 16) {
        const int cnt = min(16, i1 - base);
        const int64_t p = (row_t < cnt) ? (sp_row ? (int64_t)__ldg(sp_row + base + row_t) : nc_kv_phys_pos(base + row_t, d_bt)) : -1;
        const float vs = (p >= 0) ? __ldg(v_scale + p) : 0.0f;
        if (lane8 == 0) {
            s_pos[row_t] = (int)p;
            s_ks[row_t]  = (p >= 0) ? (__ldg(k_scale + p) * qk_scale) : 0.0f;
        }
        uint4* kd = reinterpret_cast<uint4*>(&s_u.k[row_t][lane8 * 32]);
        uint4* vd = reinterpret_cast<uint4*>(&s_v[row_t][lane8 * 32]);
        if (p >= 0) {
            const uint2* ks_ptr = reinterpret_cast<const uint2*>(k_cache + p * 256) + lane8 * 4;
            const uint2* vs_ptr = reinterpret_cast<const uint2*>(v_cache + p * 256) + lane8 * 4;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint2 kb = __ldg(ks_ptr + u);
                kd[u] = make_uint4(
                    (uint32_t)s_lut16[kb.x & 0xFFu]         | ((uint32_t)s_lut16[(kb.x >> 8) & 0xFFu] << 16),
                    (uint32_t)s_lut16[(kb.x >> 16) & 0xFFu] | ((uint32_t)s_lut16[kb.x >> 24] << 16),
                    (uint32_t)s_lut16[kb.y & 0xFFu]         | ((uint32_t)s_lut16[(kb.y >> 8) & 0xFFu] << 16),
                    (uint32_t)s_lut16[(kb.y >> 16) & 0xFFu] | ((uint32_t)s_lut16[kb.y >> 24] << 16));
                uint2 vb = __ldg(vs_ptr + u);
                vd[u] = make_uint4(
                    nc_f32x2_to_bf162_bits(s_lut[vb.x & 0xFFu] * vs,         s_lut[(vb.x >> 8) & 0xFFu] * vs),
                    nc_f32x2_to_bf162_bits(s_lut[(vb.x >> 16) & 0xFFu] * vs, s_lut[vb.x >> 24] * vs),
                    nc_f32x2_to_bf162_bits(s_lut[vb.y & 0xFFu] * vs,         s_lut[(vb.y >> 8) & 0xFFu] * vs),
                    nc_f32x2_to_bf162_bits(s_lut[(vb.y >> 16) & 0xFFu] * vs, s_lut[vb.y >> 24] * vs));
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kd[u] = make_uint4(0u, 0u, 0u, 0u);
                vd[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_qk;
        wmma::fill_fragment(frag_qk, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_k;
            wmma::load_matrix_sync(frag_k, &s_u.k[0][wid * 64 + kk * 16], 264);
            wmma::mma_sync(frag_qk, frag_q[kk], frag_k, frag_qk);
        }
        wmma::store_matrix_sync(&s_part[wid][0][0], frag_qk, 16, wmma::mem_row_major);
        __syncthreads();

        {
            const int sr = tid >> 3;
            const int c0 = (tid & 7) << 1;
            float v0 = -1e30f, v1 = -1e30f;
            if (s_pos[c0] >= 0) {
                v0 = (s_part[0][sr][c0] + s_part[1][sr][c0] + s_part[2][sr][c0] + s_part[3][sr][c0]) * s_ks[c0];
            }
            if (s_pos[c0 + 1] >= 0) {
                v1 = (s_part[0][sr][c0 + 1] + s_part[1][sr][c0 + 1] + s_part[2][sr][c0 + 1] + s_part[3][sr][c0 + 1]) * s_ks[c0 + 1];
            }
            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            if (rmax <= -1e29f) {
                if ((tid & 7) == 0) s_alpha[sr] = 1.0f;
                s_p[sr][c0]     = nc_f32_to_bf16_dev(0.0f);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(0.0f);
            } else {
                const float old_m   = s_m[sr];
                const float new_max = fmaxf(old_m, rmax);
                const float alpha   = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_max);
                const float p0      = (s_pos[c0] >= 0)     ? __expf(v0 - new_max) : 0.0f;
                const float p1      = (s_pos[c0 + 1] >= 0) ? __expf(v1 - new_max) : 0.0f;
                float sp_row = p0 + p1;
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 4);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 2);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 1);
                s_p[sr][c0]     = nc_f32_to_bf16_dev(p0);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(p1);
                __syncwarp();
                if ((tid & 7) == 0) {
                    s_m[sr]     = new_max;
                    s_l[sr]     = fmaf(s_l[sr], alpha, sp_row);
                    s_alpha[sr] = alpha;
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p;
        wmma::load_matrix_sync(frag_p, &s_p[0][0], 16);

        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            #pragma unroll
            for (int tc = 0; tc < 2; ++tc) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v;
                wmma::load_matrix_sync(frag_v, &s_v[0][hd * 128 + wid * 32 + tc * 16], 264);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_pv;
                wmma::fill_fragment(frag_pv, 0.0f);
                wmma::mma_sync(frag_pv, frag_p, frag_v, frag_pv);
                wmma::store_matrix_sync(&s_u.pv[0][wid * 32 + tc * 16], frag_pv, 128, wmma::mem_row_major);
            }
            __syncthreads();
            const float al = s_alpha[row_t];
            const int c0 = lane8 * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_o[hd * 16 + i] = fmaf(acc_o[hd * 16 + i], al, s_u.pv[row_t][c0 + i]);
            }
            __syncthreads();
        }
    }

    const int h = hg * 16 + row_t;
    const int th = t * n_heads + h;
    if (n_splits == 1) {
        const float ls = s_l[row_t];
        const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            uint4* dst = reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256 + hd * 128 + lane8 * 16);
            dst[0] = make_uint4(
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 0] * inv_l, acc_o[hd * 16 + 1] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 2] * inv_l, acc_o[hd * 16 + 3] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 4] * inv_l, acc_o[hd * 16 + 5] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 6] * inv_l, acc_o[hd * 16 + 7] * inv_l));
            dst[1] = make_uint4(
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 8]  * inv_l, acc_o[hd * 16 + 9]  * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 10] * inv_l, acc_o[hd * 16 + 11] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 12] * inv_l, acc_o[hd * 16 + 13] * inv_l),
                nc_f32x2_to_bf162_bits(acc_o[hd * 16 + 14] * inv_l, acc_o[hd * 16 + 15] * inv_l));
        }
    } else {
        const int64_t out_base = ((int64_t)th * n_splits + sp) * 256;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            float4* dst = reinterpret_cast<float4*>(partial_out + out_base + hd * 128 + lane8 * 16);
            dst[0] = make_float4(acc_o[hd * 16 + 0],  acc_o[hd * 16 + 1],  acc_o[hd * 16 + 2],  acc_o[hd * 16 + 3]);
            dst[1] = make_float4(acc_o[hd * 16 + 4],  acc_o[hd * 16 + 5],  acc_o[hd * 16 + 6],  acc_o[hd * 16 + 7]);
            dst[2] = make_float4(acc_o[hd * 16 + 8],  acc_o[hd * 16 + 9],  acc_o[hd * 16 + 10], acc_o[hd * 16 + 11]);
            dst[3] = make_float4(acc_o[hd * 16 + 12], acc_o[hd * 16 + 13], acc_o[hd * 16 + 14], acc_o[hd * 16 + 15]);
        }
        if (lane8 == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = s_m[row_t];
            partial_ml[ml_idx + 1] = s_l[row_t];
        }
    }
#endif
}

void nc_mqa_attention_fp8(const __nv_bfloat16* q,
                          const uint8_t* k_cache, const float* k_scale,
                          const uint8_t* v_cache, const float* v_scale,
                          const int32_t* sparse_idx, int topk,
                          __nv_bfloat16* out,
                          float* split_out_scratch, float* split_ml_scratch,
                          int pos_start, int T, int n_heads, int head_dim,
                          cudaStream_t stream, uint8_t* out_act_q8,
                          const int32_t* d_block_table,
                          const int32_t* d_kv_lens,
                          int max_kv_hint) {
    int max_kv = (max_kv_hint > 0) ? max_kv_hint : (d_kv_lens ? topk : (sparse_idx ? topk : (pos_start + T)));
    const int K_tot = n_heads * head_dim;
    if (head_dim == 256 && (n_heads & 15) == 0) {
        if (T >= 8 && current_device_sm() >= 80) {
            int n_splits = (T <= 16 && max_kv >= 512) ? 4 : 1;
            dim3 grid(T * (n_heads >> 4), n_splits);
            k_mqa_attn_mqa16_fp8_tc<<<grid, 128, 0, stream>>>(
                q, k_cache, k_scale, v_cache, v_scale, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
                d_block_table, d_kv_lens);
            if (n_splits > 1) {
                k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                    split_out_scratch, split_ml_scratch, out, n_splits, nullptr, K_tot, 0);
            }
            return;
        }
        int n_splits = 1;
        if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        k_mqa_attn_mqa16_fp8<<<grid, 512, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
            d_block_table, d_kv_lens);
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    k_mqa_attn_split_fp8<<<grid, head_dim, 0, stream>>>(
        q, k_cache, k_scale, v_cache, v_scale, sparse_idx, topk,
        split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
        d_block_table, d_kv_lens);
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 5b. HorizonKV-inspired WHT-4 Lloyd-Max KV Cache Kernels (head_dim = 256)
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Adapted under MIT License from HorizonKV (Copyright (c) 2026 Ash Hart — https://github.com/ashhart/HKV)
// ============================================================================
__global__ void k_vec_bf16_to_wht4_256(const __nv_bfloat16* __restrict__ src_a,
                                       const __nv_bfloat16* __restrict__ src_b,
                                       uint8_t* __restrict__ dst_a, float* __restrict__ scale_a,
                                       uint8_t* __restrict__ dst_b, float* __restrict__ scale_b,
                                       int pos_start,
                                       const int32_t* __restrict__ d_bt,
                                       const int32_t* __restrict__ d_phys_pos) {
    const int t = blockIdx.x;
    const int is_b = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 8 dims each = 256
    const int64_t p_dst = d_phys_pos ? (int64_t)__ldg(d_phys_pos + t) : nc_kv_phys_pos(pos_start + t, d_bt);
    const __nv_bfloat16* src = (is_b ? src_b : src_a) + (int64_t)t * 256;
    uint8_t* dst             = (is_b ? dst_b : dst_a) + p_dst * 128;
    float* scale_out         = (is_b ? scale_b : scale_a) + p_dst;

    const uint4 sb = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float2 f01 = nc_bf162_to_f32x2_dev(sb.x);
    const float2 f23 = nc_bf162_to_f32x2_dev(sb.y);
    const float2 f45 = nc_bf162_to_f32x2_dev(sb.z);
    const float2 f67 = nc_bf162_to_f32x2_dev(sb.w);
    float v[8] = {f01.x, f01.y, f23.x, f23.y, f45.x, f45.y, f67.x, f67.y};

    maya::hkv::forward_rht256_warp(v, lane);

    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
             + v[4] * v[4] + v[5] * v[5] + v[6] * v[6] + v[7] * v[7];
    float tot = warp_reduce_sum(ss);
    float sc = fmaxf(sqrtf(tot * (1.0f / 256.0f)), 1e-12f);
    float inv_sc = 1.0f / sc;

    uint32_t packed = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        packed |= (maya::hkv::lloyd4_quantize(v[j] * inv_sc) << (j * 4));
    }
    reinterpret_cast<uint32_t*>(dst)[lane] = packed;
    if (lane == 0) *scale_out = sc;
}

void nc_kv_cache_append_wht4(const __nv_bfloat16* k, const __nv_bfloat16* v,
                             uint8_t* k_cache, float* k_scale,
                             uint8_t* v_cache, float* v_scale,
                             int pos_start, int T, int head_dim, cudaStream_t stream,
                             const int32_t* d_block_table, const int32_t* d_phys_pos) {
    if (T <= 0 || head_dim != 256) return;
    dim3 grid(T, 2);
    k_vec_bf16_to_wht4_256<<<grid, 32, 0, stream>>>(
        k, v, k_cache, k_scale, v_cache, v_scale, pos_start, d_block_table, d_phys_pos);
}

__global__ void k_mqa_attn_merge_wht4(const float* __restrict__ partial_out,
                                      const float* __restrict__ partial_ml,
                                      __nv_bfloat16* __restrict__ out,
                                      int n_splits,
                                      uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;
    __shared__ float s_buf[256];

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    s_buf[d] = (g_sum > 0.0f) ? (g_acc / g_sum) : 0.0f;
    __syncthreads();

    if (d < 32) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = s_buf[d * 8 + j];
        maya::hkv::inverse_rht256_warp(v, d);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_buf[d * 8 + j] = v[j];
    }
    __syncthreads();

    __nv_bfloat16 ob = nc_f32_to_bf16_dev(s_buf[d]);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16_wht4(const __nv_bfloat16* __restrict__ q,
                      const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
                      const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
                      const int32_t* __restrict__ sparse_idx, int topk,
                      __nv_bfloat16* __restrict__ direct_out,
                      float* __restrict__ partial_out, float* __restrict__ partial_ml,
                      int pos_start, int n_heads, int n_splits,
                      const int32_t* __restrict__ d_bt,
                      const int32_t* __restrict__ d_kv_lens) {
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ uint32_t s_k[8][32];
    __shared__ uint32_t s_v[8][32];
    __shared__ float s_ks[8];
    __shared__ float s_vs[8];
    __shared__ float s_lloyd[16];

    if (tid < 16) s_lloyd[tid] = maya::hkv::lloyd4_centroid(tid);

    const float scale = 1.0f / 16.0f;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    float qv[8] = {
        q01.x * scale, q01.y * scale, q23.x * scale, q23.y * scale,
        q45.x * scale, q45.y * scale, q67.x * scale, q67.y * scale
    };
    maya::hkv::forward_rht256_warp(qv, lane);

    float m_max = -FLT_MAX, l_sum = 0.0f;
    float av[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;
    const int ld_tk       = (tid >> 5) & 7;
    const int ld_d8       = tid & 31;

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int64_t kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? (int64_t)__ldg(sp_row + base + ld_tk) : nc_kv_phys_pos(base + ld_tk, d_bt);
        if (kv_pos >= 0) {
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint32_t*>(k_cache + kv_pos * 128) + ld_d8);
                if (ld_d8 == 0) s_ks[ld_tk] = __ldg(k_scale + kv_pos);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint32_t*>(v_cache + kv_pos * 128) + ld_d8);
                if (ld_d8 == 0) s_vs[ld_tk] = __ldg(v_scale + kv_pos);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            const uint32_t kb = s_k[tk][lane];
            float dot = qv[0] * s_lloyd[kb & 0xFu]
                      + qv[1] * s_lloyd[(kb >> 4) & 0xFu]
                      + qv[2] * s_lloyd[(kb >> 8) & 0xFu]
                      + qv[3] * s_lloyd[(kb >> 12) & 0xFu]
                      + qv[4] * s_lloyd[(kb >> 16) & 0xFu]
                      + qv[5] * s_lloyd[(kb >> 20) & 0xFu]
                      + qv[6] * s_lloyd[(kb >> 24) & 0xFu]
                      + qv[7] * s_lloyd[(kb >> 28) & 0xFu];
            float qk = warp_reduce_sum(dot) * s_ks[tk];
            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);
            float ps      = p * s_vs[tk];

            const uint32_t vb = s_v[tk][lane];
            av[0] = fmaf(av[0], alpha, ps * s_lloyd[vb & 0xFu]);
            av[1] = fmaf(av[1], alpha, ps * s_lloyd[(vb >> 4) & 0xFu]);
            av[2] = fmaf(av[2], alpha, ps * s_lloyd[(vb >> 8) & 0xFu]);
            av[3] = fmaf(av[3], alpha, ps * s_lloyd[(vb >> 12) & 0xFu]);
            av[4] = fmaf(av[4], alpha, ps * s_lloyd[(vb >> 16) & 0xFu]);
            av[5] = fmaf(av[5], alpha, ps * s_lloyd[(vb >> 20) & 0xFu]);
            av[6] = fmaf(av[6], alpha, ps * s_lloyd[(vb >> 24) & 0xFu]);
            av[7] = fmaf(av[7], alpha, ps * s_lloyd[(vb >> 28) & 0xFu]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) av[j] *= inv_l;
        maya::hkv::inverse_rht256_warp(av, lane);
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(av[0], av[1]);
        ob.y = nc_f32x2_to_bf162_bits(av[2], av[3]);
        ob.z = nc_f32x2_to_bf162_bits(av[4], av[5]);
        ob.w = nc_f32x2_to_bf162_bits(av[6], av[7]);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(av[0], av[1], av[2], av[3]);
        reinterpret_cast<float4*>(po)[1] = make_float4(av[4], av[5], av[6], av[7]);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

// BF16 TensorCore (wmma 16x16x16) MQA-16 WHT-4 attention kernel for prefill T>=8
__global__ void __launch_bounds__(128, 2)
k_mqa_attn_mqa16_wht4_tc(const __nv_bfloat16* __restrict__ q,
                         const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
                         const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
                         const int32_t* __restrict__ sparse_idx, int topk,
                         __nv_bfloat16* __restrict__ direct_out,
                         float* __restrict__ partial_out, float* __restrict__ partial_ml,
                         int pos_start, int n_heads, int n_splits,
                         const int32_t* __restrict__ d_bt,
                         const int32_t* __restrict__ d_kv_lens) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const int n_hg  = n_heads >> 4;
    const int t     = blockIdx.x / n_hg;
    const int hg    = blockIdx.x % n_hg;
    const int sp    = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int row_t = tid >> 3;   // 0..15
    const int lane8 = tid & 7;    // 0..7 (32 cols/thread along D=256)

    const int kv_len = d_kv_lens ? __ldg(d_kv_lens + t) : (sparse_idx ? topk : (pos_start + t + 1));
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ union {
        __nv_bfloat16 k[16][264];
        float         pv[16][128];
        float         out_rot[16][256];
    } s_u;
    __shared__ __nv_bfloat16 s_q[16][264];
    __shared__ __nv_bfloat16 s_v[16][264];
    __shared__ float         s_part[4][16][16];
    __shared__ __nv_bfloat16 s_p[16][16];
    __shared__ float         s_lut[16];
    __shared__ uint16_t      s_lut16[16];
    __shared__ float         s_ks[16];
    __shared__ int           s_pos[16];
    __shared__ float         s_m[16];
    __shared__ float         s_l[16];
    __shared__ float         s_alpha[16];

    if (tid < 16) {
        float c = maya::hkv::lloyd4_centroid(tid);
        s_lut[tid] = c;
        __nv_bfloat16 b = nc_f32_to_bf16_dev(c);
        uint16_t rb;
        memcpy(&rb, &b, 2);
        s_lut16[tid] = rb;
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }

    // Load 16 query heads into s_q, then apply warp-parallel forward_rht256_warp to each row in-place
    const int64_t q_off = ((int64_t)t * n_heads + hg * 16 + row_t) * 256 + lane8 * 32;
    const uint4* q_src  = reinterpret_cast<const uint4*>(q + q_off);
    uint4* q_dst        = reinterpret_cast<uint4*>(&s_q[row_t][lane8 * 32]);
    #pragma unroll
    for (int u = 0; u < 4; ++u) q_dst[u] = __ldg(q_src + u);
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int qrow = wid * 4 + r;
        const uint4 qb = reinterpret_cast<const uint4*>(&s_q[qrow][0])[lane];
        const float2 f01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 f23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 f45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 f67 = nc_bf162_to_f32x2_dev(qb.w);
        float qv[8] = {f01.x, f01.y, f23.x, f23.y, f45.x, f45.y, f67.x, f67.y};
        maya::hkv::forward_rht256_warp(qv, lane);
        uint4 qr;
        qr.x = nc_f32x2_to_bf162_bits(qv[0], qv[1]);
        qr.y = nc_f32x2_to_bf162_bits(qv[2], qv[3]);
        qr.z = nc_f32x2_to_bf162_bits(qv[4], qv[5]);
        qr.w = nc_f32x2_to_bf162_bits(qv[6], qv[7]);
        reinterpret_cast<uint4*>(&s_q[qrow][0])[lane] = qr;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q[4];
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        wmma::load_matrix_sync(frag_q[kk], &s_q[0][wid * 64 + kk * 16], 264);
    }

    float acc_o[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_o[i] = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const float qk_scale = 1.0f / 16.0f;

    auto unpack_k8 = [&](uint32_t w) -> uint4 {
        return make_uint4(
            (uint32_t)s_lut16[w & 0xFu]         | ((uint32_t)s_lut16[(w >> 4) & 0xFu] << 16),
            (uint32_t)s_lut16[(w >> 8) & 0xFu]  | ((uint32_t)s_lut16[(w >> 12) & 0xFu] << 16),
            (uint32_t)s_lut16[(w >> 16) & 0xFu] | ((uint32_t)s_lut16[(w >> 20) & 0xFu] << 16),
            (uint32_t)s_lut16[(w >> 24) & 0xFu] | ((uint32_t)s_lut16[(w >> 28) & 0xFu] << 16));
    };
    auto unpack_v8 = [&](uint32_t w, float vs) -> uint4 {
        return make_uint4(
            nc_f32x2_to_bf162_bits(s_lut[w & 0xFu] * vs,         s_lut[(w >> 4) & 0xFu] * vs),
            nc_f32x2_to_bf162_bits(s_lut[(w >> 8) & 0xFu] * vs,  s_lut[(w >> 12) & 0xFu] * vs),
            nc_f32x2_to_bf162_bits(s_lut[(w >> 16) & 0xFu] * vs, s_lut[(w >> 20) & 0xFu] * vs),
            nc_f32x2_to_bf162_bits(s_lut[(w >> 24) & 0xFu] * vs, s_lut[(w >> 28) & 0xFu] * vs));
    };

    for (int base = i0; base < i1; base += 16) {
        const int cnt = min(16, i1 - base);
        const int64_t p = (row_t < cnt) ? (sp_row ? (int64_t)__ldg(sp_row + base + row_t) : nc_kv_phys_pos(base + row_t, d_bt)) : -1;
        const float vs = (p >= 0) ? __ldg(v_scale + p) : 0.0f;
        if (lane8 == 0) {
            s_pos[row_t] = (int)p;
            s_ks[row_t]  = (p >= 0) ? (__ldg(k_scale + p) * qk_scale) : 0.0f;
        }
        uint4* kd = reinterpret_cast<uint4*>(&s_u.k[row_t][lane8 * 32]);
        uint4* vd = reinterpret_cast<uint4*>(&s_v[row_t][lane8 * 32]);
        if (p >= 0) {
            const uint4 kb = __ldg(reinterpret_cast<const uint4*>(k_cache + p * 128) + lane8);
            const uint4 vb = __ldg(reinterpret_cast<const uint4*>(v_cache + p * 128) + lane8);
            kd[0] = unpack_k8(kb.x); kd[1] = unpack_k8(kb.y);
            kd[2] = unpack_k8(kb.z); kd[3] = unpack_k8(kb.w);
            vd[0] = unpack_v8(vb.x, vs); vd[1] = unpack_v8(vb.y, vs);
            vd[2] = unpack_v8(vb.z, vs); vd[3] = unpack_v8(vb.w, vs);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                kd[u] = make_uint4(0u, 0u, 0u, 0u);
                vd[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_qk;
        wmma::fill_fragment(frag_qk, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_k;
            wmma::load_matrix_sync(frag_k, &s_u.k[0][wid * 64 + kk * 16], 264);
            wmma::mma_sync(frag_qk, frag_q[kk], frag_k, frag_qk);
        }
        wmma::store_matrix_sync(&s_part[wid][0][0], frag_qk, 16, wmma::mem_row_major);
        __syncthreads();

        {
            const int sr = tid >> 3;
            const int c0 = (tid & 7) << 1;
            float v0 = -1e30f, v1 = -1e30f;
            if (s_pos[c0] >= 0) {
                v0 = (s_part[0][sr][c0] + s_part[1][sr][c0] + s_part[2][sr][c0] + s_part[3][sr][c0]) * s_ks[c0];
            }
            if (s_pos[c0 + 1] >= 0) {
                v1 = (s_part[0][sr][c0 + 1] + s_part[1][sr][c0 + 1] + s_part[2][sr][c0 + 1] + s_part[3][sr][c0 + 1]) * s_ks[c0 + 1];
            }
            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            if (rmax <= -1e29f) {
                if ((tid & 7) == 0) s_alpha[sr] = 1.0f;
                s_p[sr][c0]     = nc_f32_to_bf16_dev(0.0f);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(0.0f);
            } else {
                const float old_m   = s_m[sr];
                const float new_max = fmaxf(old_m, rmax);
                const float alpha   = (old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_max);
                const float p0      = (s_pos[c0] >= 0)     ? __expf(v0 - new_max) : 0.0f;
                const float p1      = (s_pos[c0 + 1] >= 0) ? __expf(v1 - new_max) : 0.0f;
                float sp_row = p0 + p1;
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 4);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 2);
                sp_row += __shfl_xor_sync(0xFFFFFFFFu, sp_row, 1);
                s_p[sr][c0]     = nc_f32_to_bf16_dev(p0);
                s_p[sr][c0 + 1] = nc_f32_to_bf16_dev(p1);
                __syncwarp();
                if ((tid & 7) == 0) {
                    s_m[sr]     = new_max;
                    s_l[sr]     = fmaf(s_l[sr], alpha, sp_row);
                    s_alpha[sr] = alpha;
                }
            }
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p;
        wmma::load_matrix_sync(frag_p, &s_p[0][0], 16);

        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            #pragma unroll
            for (int tc = 0; tc < 2; ++tc) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v;
                wmma::load_matrix_sync(frag_v, &s_v[0][hd * 128 + wid * 32 + tc * 16], 264);
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_pv;
                wmma::fill_fragment(frag_pv, 0.0f);
                wmma::mma_sync(frag_pv, frag_p, frag_v, frag_pv);
                wmma::store_matrix_sync(&s_u.pv[0][wid * 32 + tc * 16], frag_pv, 128, wmma::mem_row_major);
            }
            __syncthreads();
            const float al = s_alpha[row_t];
            const int c0 = lane8 * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc_o[hd * 16 + i] = fmaf(acc_o[hd * 16 + i], al, s_u.pv[row_t][c0 + i]);
            }
            __syncthreads();
        }
    }

    if (n_splits == 1) {
        const float ls = s_l[row_t];
        const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_u.out_rot[row_t][hd * 128 + lane8 * 16 + i] = acc_o[hd * 16 + i] * inv_l;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int orow = wid * 4 + r;
            float ov[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = s_u.out_rot[orow][lane * 8 + j];
            maya::hkv::inverse_rht256_warp(ov, lane);
            uint4 ob;
            ob.x = nc_f32x2_to_bf162_bits(ov[0], ov[1]);
            ob.y = nc_f32x2_to_bf162_bits(ov[2], ov[3]);
            ob.z = nc_f32x2_to_bf162_bits(ov[4], ov[5]);
            ob.w = nc_f32x2_to_bf162_bits(ov[6], ov[7]);
            const int th = t * n_heads + hg * 16 + orow;
            reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
        }
    } else {
        const int h = hg * 16 + row_t;
        const int th = t * n_heads + h;
        const int64_t out_base = ((int64_t)th * n_splits + sp) * 256;
        #pragma unroll
        for (int hd = 0; hd < 2; ++hd) {
            float4* dst = reinterpret_cast<float4*>(partial_out + out_base + hd * 128 + lane8 * 16);
            dst[0] = make_float4(acc_o[hd * 16 + 0],  acc_o[hd * 16 + 1],  acc_o[hd * 16 + 2],  acc_o[hd * 16 + 3]);
            dst[1] = make_float4(acc_o[hd * 16 + 4],  acc_o[hd * 16 + 5],  acc_o[hd * 16 + 6],  acc_o[hd * 16 + 7]);
            dst[2] = make_float4(acc_o[hd * 16 + 8],  acc_o[hd * 16 + 9],  acc_o[hd * 16 + 10], acc_o[hd * 16 + 11]);
            dst[3] = make_float4(acc_o[hd * 16 + 12], acc_o[hd * 16 + 13], acc_o[hd * 16 + 14], acc_o[hd * 16 + 15]);
        }
        if (lane8 == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = s_m[row_t];
            partial_ml[ml_idx + 1] = s_l[row_t];
        }
    }
#endif
}

void nc_mqa_attention_wht4(const __nv_bfloat16* q,
                           const uint8_t* k_cache, const float* k_scale,
                           const uint8_t* v_cache, const float* v_scale,
                           const int32_t* sparse_idx, int topk,
                           __nv_bfloat16* out,
                           float* split_out_scratch, float* split_ml_scratch,
                           int pos_start, int T, int n_heads, int head_dim,
                           cudaStream_t stream, uint8_t* out_act_q8,
                           const int32_t* d_block_table,
                           const int32_t* d_kv_lens,
                           int max_kv_hint) {
    if (T <= 0 || head_dim != 256 || (n_heads & 15) != 0) return;
    int max_kv = (max_kv_hint > 0) ? max_kv_hint : (d_kv_lens ? topk : (sparse_idx ? topk : (pos_start + T)));
    const int K_tot = n_heads * head_dim;
    if (T >= 8 && current_device_sm() >= 80) {
        int n_splits = (T <= 16 && max_kv >= 512) ? 4 : 1;
        dim3 grid(T * (n_heads >> 4), n_splits);
        k_mqa_attn_mqa16_wht4_tc<<<grid, 128, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, sparse_idx, topk,
            out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
            d_block_table, d_kv_lens);
        if (n_splits > 1) {
            k_mqa_attn_merge_wht4<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits, nullptr, K_tot, 0);
        }
        return;
    }
    int n_splits = 1;
    if (T == 1 && max_kv >= 512) n_splits = 32;
    else if (T <= 4 && max_kv >= 256) n_splits = 16;
    else if (T <= 6 && max_kv >= 256) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;
    dim3 grid(T * (n_heads >> 4), n_splits);
    k_mqa_attn_mqa16_wht4<<<grid, 512, 0, stream>>>(
        q, k_cache, k_scale, v_cache, v_scale, sparse_idx, topk,
        out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits,
        d_block_table, d_kv_lens);
    if (n_splits > 1) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
        k_mqa_attn_merge_wht4<<<T * n_heads, 256, 0, stream>>>(
            split_out_scratch, split_ml_scratch, out, n_splits,
            fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
    }
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = d_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        ky0 = bias_in_score_space ? (sc0 + b) : (lg + b);
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = d_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        ky1 = bias_in_score_space ? (sc1 + b) : (lg + b);
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = e0;
        float   bs = sc0;
        if (better_pair(ky1, e1, bv, bi)) { bv = ky1; bi = e1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        __syncthreads();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                ids[k] = wi;
                s_out_w[k] = ws;
                sum_w += ws;
            }
        }
        __syncthreads();

        int32_t win = s_win;
        if (e0 == win) ky0 = -FLT_MAX;
        if (e1 == win) ky1 = -FLT_MAX;
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    k_moe_router_topk_par<<<T, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ============================================================================
// 6b. Roofline Exact-FP32 MXFP4 Native CUDA Experts (sm_75..sm_120, 0 spills)
//     - Zero-I2F __byte_perm E2M1x2 -> half2 -> float2 256-entry smem LUT (2 KiB)
//     - Eliminates 256 ALU/I2F ops per 16B load -> 80-88% L2-cold GDDR BW on sm_86 & sm_120
//     - W1 (L=768/1536): 8 lanes/row, R=4 rows/sub-warp (64 rows/CTA), s_x smem
//     - W2 (I=4096/7168): 32 lanes/row, R=4 rows/warp (16 rows/CTA)
// ============================================================================
// Bit-exact zero-smem shift-to-FP16 E2M1x8 decode scaled by 2^-14 (4x fewer ALU ops than PRMT/LUT;
// exact for all 16 E2M1 values including +/-0.5 subnormal; caller multiplies reduced dot by 16384.0f).
__device__ __forceinline__ void d_e2m1x8_decode_div16384(
    uint32_t p, float2& w04, float2& w15, float2& w26, float2& w37) {
    uint32_t h04 = ((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9);
    uint32_t h15 = ((p & 0x00800080u) << 8)  | ((p & 0x00700070u) << 5);
    uint32_t h26 = ((p & 0x08000800u) << 4)  | ((p & 0x07000700u) << 1);
    uint32_t h37 = (p & 0x80008000u)         | ((p & 0x70007000u) >> 3);
    w04 = __half22float2(*reinterpret_cast<const __half2*>(&h04));
    w15 = __half22float2(*reinterpret_cast<const __half2*>(&h15));
    w26 = __half22float2(*reinterpret_cast<const __half2*>(&h26));
    w37 = __half22float2(*reinterpret_cast<const __half2*>(&h37));
}

__device__ __forceinline__ float d_e2m1x8_dot_div16384(
    uint32_t p, float2 x01, float2 x23, float2 x45, float2 x67, float acc) {
    float2 w04, w15, w26, w37;
    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
    return fmaf(w04.x, x01.x, fmaf(w04.y, x45.x, fmaf(w15.x, x01.y, fmaf(w15.y, x45.y,
           fmaf(w26.x, x23.x, fmaf(w26.y, x67.x, fmaf(w37.x, x23.y, fmaf(w37.y, x67.y, acc))))))));
}

__device__ __forceinline__ float dot8_mxfp4_div16384_bf16x8(uint32_t packed, uint4 xv) {
    float2 x01 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x23 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x45 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x67 = nc_bf162_to_f32x2_dev(xv.w);
    return d_e2m1x8_dot_div16384(packed, x01, x23, x45, x67, 0.0f);
}

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15
    const int sub_lane = threadIdx.x & 7;   // 0..7 (128B coalesced line)
    const int row0     = (blockIdx.x * 16 + sub_wid) * 4;
    if (row0 >= inter_dim) return;

    __shared__ uint4 s_x[192]; // fits latent_dim <= 1536 BF16 (3 KiB)

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const int pk_stride = latent_dim >> 1;
    const uint8_t* w1_base = w1_ptrs[task_i];
    const uint8_t* s1_base = s1_ptrs[task_i];
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    const bool use_sx = (latent_dim <= 1536);
    if (use_sx) {
        const int n_u4 = latent_dim >> 3;
        for (int i = threadIdx.x; i < n_u4; i += 128) s_x[i] = __ldg(xp + i);
        __syncthreads();
    }

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv[4];
        float sc[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = (row0 + r < inter_dim) ? (row0 + r) : row0;
            wv[r] = maya::cuda_hint::ld_evict_first_u4(reinterpret_cast<const uint4*>(w1_base + (int64_t)rr * pk_stride) + blk, l2pol);
            sc[r] = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s1_base + (int64_t)rr * n_blocks + blk, l2pol));
        }
        const uint4* xptr = use_sx ? (s_x + (blk << 2)) : (xp + (blk << 2));
        float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 xv = use_sx ? xptr[u] : __ldg(xptr + u);
            float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
            float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
            float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
            float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                bsum[r] = d_e2m1x8_dot_div16384(p, x0, x1, x2, x3, bsum[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = fmaf(bsum[r], sc[r], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = acc[r];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        s *= 16384.0f;
        if (sub_lane == 0 && row0 + r < inter_dim) {
            inter_out[(int64_t)task_i * inter_dim + row0 + r] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row0   = (blockIdx.x * 4 + wid) * 4;
    if (row0 >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int pk_stride = inter_dim >> 1;
    const uint8_t* w2_base = w2_ptrs[task_i];
    const uint8_t* s2_base = s2_ptrs[task_i];
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv[4];
        float sc[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int rr = (row0 + r < latent_dim) ? (row0 + r) : row0;
            wv[r] = maya::cuda_hint::ld_evict_first_u4(reinterpret_cast<const uint4*>(w2_base + (int64_t)rr * pk_stride) + blk, l2pol);
            sc[r] = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s2_base + (int64_t)rr * n_blocks + blk, l2pol));
        }
        float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint4 xv = __ldg(xp + (blk << 2) + u);
            float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
            float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
            float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
            float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                bsum[r] = d_e2m1x8_dot_div16384(p, x0, x1, x2, x3, bsum[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = fmaf(bsum[r], sc[r], acc[r]);
    }
    const int tok = tok_idx[task_i];
    const float wt = weights[task_i] * 16384.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = warp_reduce_sum(acc[r]);
        if (lane == 0 && row0 + r < latent_dim) {
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row0 + r], s * wt);
        }
    }
}

// Fused T=1 decode W2: loops over all n_tasks active experts per 4 rows in registers and emits 1 atomicAdd/row.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_weighted_sum_t1(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int n_tasks, int latent_dim, int inter_dim) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + wid) * 4;
    if (row0 >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int pk_stride = inter_dim >> 1;
    const uint64_t l2pol = maya::cuda_hint::l2_evict_first_policy();
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = 0; t < n_tasks; ++t) {
        const uint8_t* w2_base = w2_ptrs[t];
        const uint8_t* s2_base = s2_ptrs[t];
        const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)t * inter_dim);
        const float wt = weights[t];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv[4];
            float sc[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int rr = (row0 + r < latent_dim) ? (row0 + r) : row0;
                wv[r] = maya::cuda_hint::ld_evict_first_u4(reinterpret_cast<const uint4*>(w2_base + (int64_t)rr * pk_stride) + blk, l2pol);
                sc[r] = d_e8m0_to_f32(maya::cuda_hint::ld_evict_first_u8(s2_base + (int64_t)rr * n_blocks + blk, l2pol));
            }
            float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xv = __ldg(xp + (blk << 2) + u);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    bsum[r] = d_e2m1x8_dot_div16384(p, x0, x1, x2, x3, bsum[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[r] = fmaf(bsum[r], sc[r], acc[r]);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) total[r] = fmaf(acc[r], wt, total[r]);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = warp_reduce_sum(total[r]) * 16384.0f;
        if (lane == 0 && row0 + r < latent_dim) {
            atomicAdd(&latent_accum[row0 + r], s);
        }
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool single_tok,
    int w2_fused_override) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 63) / 64, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    static const int w2_fused_env = []() {
        const char* e = std::getenv("STRATA_NC_W2_FUSED");
        return e ? std::atoi(e) : 0;
    }();
    const int w2_fused = (w2_fused_override >= 0) ? w2_fused_override : w2_fused_env;
    if (single_tok && w2_fused != 0) {
        dim3 g2((latent_dim + 15) / 16, 1);
        k_mxfp4_w2_weighted_sum_t1<<<g2, 128, 0, stream>>>(
            inter_scratch, d_w2_ptrs, d_s2_ptrs, d_weights, latent_accum,
            n_tasks, latent_dim, inter_dim);
    } else {
        dim3 g2((latent_dim + 15) / 16, n_tasks);
        k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
            inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
            latent_dim, inter_dim);
    }
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;
    if (row >= inter_dim) return;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

// Roofline exact-FP32 grouped W1: 256-entry float2 E2M1x2 smem LUT (2 KiB) + factored E8M0 scale +
// optional s_x smem staging + R_SW rows per 8-lane sub-warp + cnt==1 fast path (84-88% L2-cold GDDR BW!).
template <int MAX_CNT, int R_SW, bool USE_SX>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped_sm(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    extern __shared__ uint4 s_x[];
    __shared__ int32_t s_toks[MAX_CNT];

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt  = grp.count;
    const int L_u4 = latent_dim >> 3;
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    if constexpr (USE_SX) {
        #pragma unroll
        for (int m = 0; m < MAX_CNT; ++m) {
            if (m >= cnt) break;
            const uint4* src = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim);
            uint4* dst = s_x + (size_t)m * (size_t)L_u4;
            for (int c = threadIdx.x; c < L_u4; c += 128) dst[c] = __ldg(src + c);
        }
        __syncthreads();
    }

    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row0     = (blockIdx.x * 16 + sub_wid) * R_SW;
    if (row0 >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const int pk_stride = latent_dim >> 1;

    if (cnt == 1) {
        const uint4* xp0 = USE_SX ? s_x : reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[0] * latent_dim);
        float acc[R_SW] = {};
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            uint4 wv[R_SW];
            float sc[R_SW];
            #pragma unroll
            for (int r = 0; r < R_SW; ++r) {
                int rr = (row0 + r < inter_dim) ? (row0 + r) : row0;
                wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)rr * pk_stride) + blk);
                sc[r] = d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)rr * n_blocks + blk));
            }
            float bsum[R_SW] = {};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xv = USE_SX ? xp0[(blk << 2) + u] : __ldg(xp0 + (blk << 2) + u);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    bsum[r] = d_e2m1x8_dot_div16384(p, x0, x1, x2, x3, bsum[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R_SW; ++r) acc[r] = fmaf(bsum[r], sc[r], acc[r]);
        }
        #pragma unroll
        for (int r = 0; r < R_SW; ++r) {
            float s = acc[r];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s *= 16384.0f;
            if (sub_lane == 0 && row0 + r < inter_dim) {
                inter_out[(int64_t)grp.tok_offset * inter_dim + row0 + r] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
            }
        }
        return;
    }

    if constexpr (MAX_CNT > 2) {
        if (cnt == 2) {
            float acc2[R_SW][2] = {};
            for (int blk = sub_lane; blk < n_blocks; blk += 8) {
                uint4 wv[R_SW];
                float sc[R_SW];
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    int rr = (row0 + r < inter_dim) ? (row0 + r) : row0;
                    wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)rr * pk_stride) + blk);
                    sc[r] = d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)rr * n_blocks + blk));
                }
                float bsum[R_SW][2] = {};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int xoff = (blk << 2) + u;
                    uint4 xv0 = USE_SX ? s_x[xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[0] * latent_dim) + xoff);
                    uint4 xv1 = USE_SX ? s_x[L_u4 + xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[1] * latent_dim) + xoff);
                    float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                    float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                    float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                    float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                    #pragma unroll
                    for (int r = 0; r < R_SW; ++r) {
                        uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                        float2 w04, w15, w26, w37;
                        d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                        bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                     fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                        bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                     fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                    }
                }
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    acc2[r][0] = fmaf(bsum[r][0], sc[r], acc2[r][0]);
                    acc2[r][1] = fmaf(bsum[r][1], sc[r], acc2[r][1]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    float s = acc2[r][m];
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    s *= 16384.0f;
                    if (sub_lane == 0 && row0 + r < inter_dim) {
                        inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row0 + r] =
                            nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
                    }
                }
            }
            return;
        }
    }

    float acc[R_SW][MAX_CNT] = {};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv[R_SW];
        float sc[R_SW];
        #pragma unroll
        for (int r = 0; r < R_SW; ++r) {
            int rr = (row0 + r < inter_dim) ? (row0 + r) : row0;
            wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)rr * pk_stride) + blk);
            sc[r] = d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)rr * n_blocks + blk));
        }
        float bsum[R_SW][MAX_CNT] = {};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff = (blk << 2) + u;
            if constexpr (MAX_CNT == 2) {
                uint4 xv0 = USE_SX ? s_x[xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[0] * latent_dim) + xoff);
                uint4 xv1 = USE_SX ? s_x[L_u4 + xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[1] * latent_dim) + xoff);
                float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                 fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                    bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                 fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                }
            } else if constexpr (MAX_CNT == 3) {
                uint4 xv0 = USE_SX ? s_x[xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[0] * latent_dim) + xoff);
                uint4 xv1 = USE_SX ? s_x[L_u4 + xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[1] * latent_dim) + xoff);
                uint4 xv2 = USE_SX ? s_x[2 * L_u4 + xoff] : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[2] * latent_dim) + xoff);
                float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                float2 c0 = nc_bf162_to_f32x2_dev(xv2.x), c1 = nc_bf162_to_f32x2_dev(xv2.y);
                float2 c2 = nc_bf162_to_f32x2_dev(xv2.z), c3 = nc_bf162_to_f32x2_dev(xv2.w);
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                 fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                    bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                 fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                    bsum[r][2] = fmaf(w04.x, c0.x, fmaf(w04.y, c2.x, fmaf(w15.x, c0.y, fmaf(w15.y, c2.y,
                                 fmaf(w26.x, c1.x, fmaf(w26.y, c3.x, fmaf(w37.x, c1.y, fmaf(w37.y, c3.y, bsum[r][2]))))))));
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R_SW; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m >= cnt) break;
                        uint4 xv = USE_SX
                            ? s_x[(size_t)m * (size_t)L_u4 + xoff]
                            : __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                        float2 x0 = nc_bf162_to_f32x2_dev(xv.x), x1 = nc_bf162_to_f32x2_dev(xv.y);
                        float2 x2 = nc_bf162_to_f32x2_dev(xv.z), x3 = nc_bf162_to_f32x2_dev(xv.w);
                        bsum[r][m] = fmaf(w04.x, x0.x, fmaf(w04.y, x2.x, fmaf(w15.x, x0.y, fmaf(w15.y, x2.y,
                                     fmaf(w26.x, x1.x, fmaf(w26.y, x3.x, fmaf(w37.x, x1.y, fmaf(w37.y, x3.y, bsum[r][m]))))))));
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R_SW; ++r)
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) if (m < cnt) acc[r][m] = fmaf(bsum[r][m], sc[r], acc[r][m]);
    }
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m >= cnt) break;
        #pragma unroll
        for (int r = 0; r < R_SW; ++r) {
            float s = acc[r][m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s *= 16384.0f;
            if (sub_lane == 0 && row0 + r < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row0 + r] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
            }
        }
    }
}

template <int MAX_CNT, int R_W>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped_sm(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    __shared__ int32_t s_toks[MAX_CNT];
    __shared__ float   s_wts[MAX_CNT];

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        s_wts[threadIdx.x]  = group_weights[grp.tok_offset + threadIdx.x];
    }
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + wid) * R_W;
    if (row0 >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const int pk_stride = inter_dim >> 1;

    if (cnt == 1) {
        const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)grp.tok_offset * inter_dim);
        float acc[R_W] = {};
        for (int blk = lane; blk < n_blocks; blk += 32) {
            uint4 wv[R_W];
            float sc[R_W];
            #pragma unroll
            for (int r = 0; r < R_W; ++r) {
                int rr = (row0 + r < latent_dim) ? (row0 + r) : row0;
                wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)rr * pk_stride) + blk);
                sc[r] = d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)rr * n_blocks + blk));
            }
            float bsum[R_W] = {};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 xv = __ldg(xp + (blk << 2) + u);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    bsum[r] = d_e2m1x8_dot_div16384(p, x0, x1, x2, x3, bsum[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R_W; ++r) acc[r] = fmaf(bsum[r], sc[r], acc[r]);
        }
        const float wt0 = s_wts[0] * 16384.0f;
        #pragma unroll
        for (int r = 0; r < R_W; ++r) {
            float s = warp_reduce_sum(acc[r]);
            if (lane == 0 && row0 + r < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[0] * latent_dim + row0 + r], s * wt0);
            }
        }
        return;
    }

    if constexpr (MAX_CNT > 2) {
        if (cnt == 2) {
            float acc2[R_W][2] = {};
            for (int blk = lane; blk < n_blocks; blk += 32) {
                uint4 wv[R_W];
                float sc[R_W];
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    int rr = (row0 + r < latent_dim) ? (row0 + r) : row0;
                    wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)rr * pk_stride) + blk);
                    sc[r] = d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)rr * n_blocks + blk));
                }
                float bsum[R_W][2] = {};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int xoff = (blk << 2) + u;
                    uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)grp.tok_offset * inter_dim) + xoff);
                    uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + 1) * inter_dim) + xoff);
                    float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                    float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                    float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                    float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                    #pragma unroll
                    for (int r = 0; r < R_W; ++r) {
                        uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                        float2 w04, w15, w26, w37;
                        d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                        bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                     fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                        bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                     fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                    }
                }
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    acc2[r][0] = fmaf(bsum[r][0], sc[r], acc2[r][0]);
                    acc2[r][1] = fmaf(bsum[r][1], sc[r], acc2[r][1]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float wtm = s_wts[m] * 16384.0f;
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    float s = warp_reduce_sum(acc2[r][m]);
                    if (lane == 0 && row0 + r < latent_dim) {
                        atomicAdd(&latent_accum[(int64_t)s_toks[m] * latent_dim + row0 + r], s * wtm);
                    }
                }
            }
            return;
        }
    }

    float acc[R_W][MAX_CNT] = {};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv[R_W];
        float sc[R_W];
        #pragma unroll
        for (int r = 0; r < R_W; ++r) {
            int rr = (row0 + r < latent_dim) ? (row0 + r) : row0;
            wv[r] = __ldg(reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)rr * pk_stride) + blk);
            sc[r] = d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)rr * n_blocks + blk));
        }
        float bsum[R_W][MAX_CNT] = {};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int xoff = (blk << 2) + u;
            if constexpr (MAX_CNT == 2) {
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)grp.tok_offset * inter_dim) + xoff);
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + 1) * inter_dim) + xoff);
                float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                 fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                    bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                 fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                }
            } else if constexpr (MAX_CNT == 3) {
                uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)grp.tok_offset * inter_dim) + xoff);
                uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + 1) * inter_dim) + xoff);
                uint4 xv2 = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + 2) * inter_dim) + xoff);
                float2 a0 = nc_bf162_to_f32x2_dev(xv0.x), a1 = nc_bf162_to_f32x2_dev(xv0.y);
                float2 a2 = nc_bf162_to_f32x2_dev(xv0.z), a3 = nc_bf162_to_f32x2_dev(xv0.w);
                float2 b0 = nc_bf162_to_f32x2_dev(xv1.x), b1 = nc_bf162_to_f32x2_dev(xv1.y);
                float2 b2 = nc_bf162_to_f32x2_dev(xv1.z), b3 = nc_bf162_to_f32x2_dev(xv1.w);
                float2 c0 = nc_bf162_to_f32x2_dev(xv2.x), c1 = nc_bf162_to_f32x2_dev(xv2.y);
                float2 c2 = nc_bf162_to_f32x2_dev(xv2.z), c3 = nc_bf162_to_f32x2_dev(xv2.w);
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    bsum[r][0] = fmaf(w04.x, a0.x, fmaf(w04.y, a2.x, fmaf(w15.x, a0.y, fmaf(w15.y, a2.y,
                                 fmaf(w26.x, a1.x, fmaf(w26.y, a3.x, fmaf(w37.x, a1.y, fmaf(w37.y, a3.y, bsum[r][0]))))))));
                    bsum[r][1] = fmaf(w04.x, b0.x, fmaf(w04.y, b2.x, fmaf(w15.x, b0.y, fmaf(w15.y, b2.y,
                                 fmaf(w26.x, b1.x, fmaf(w26.y, b3.x, fmaf(w37.x, b1.y, fmaf(w37.y, b3.y, bsum[r][1]))))))));
                    bsum[r][2] = fmaf(w04.x, c0.x, fmaf(w04.y, c2.x, fmaf(w15.x, c0.y, fmaf(w15.y, c2.y,
                                 fmaf(w26.x, c1.x, fmaf(w26.y, c3.x, fmaf(w37.x, c1.y, fmaf(w37.y, c3.y, bsum[r][2]))))))));
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R_W; ++r) {
                    uint32_t p = reinterpret_cast<const uint32_t*>(&wv[r])[u];
                    float2 w04, w15, w26, w37;
                    d_e2m1x8_decode_div16384(p, w04, w15, w26, w37);
                    #pragma unroll
                    for (int m = 0; m < MAX_CNT; ++m) {
                        if (m >= cnt) break;
                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                        float2 x0 = nc_bf162_to_f32x2_dev(xv.x), x1 = nc_bf162_to_f32x2_dev(xv.y);
                        float2 x2 = nc_bf162_to_f32x2_dev(xv.z), x3 = nc_bf162_to_f32x2_dev(xv.w);
                        bsum[r][m] = fmaf(w04.x, x0.x, fmaf(w04.y, x2.x, fmaf(w15.x, x0.y, fmaf(w15.y, x2.y,
                                     fmaf(w26.x, x1.x, fmaf(w26.y, x3.x, fmaf(w37.x, x1.y, fmaf(w37.y, x3.y, bsum[r][m]))))))));
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R_W; ++r)
            #pragma unroll
            for (int m = 0; m < MAX_CNT; ++m) if (m < cnt) acc[r][m] = fmaf(bsum[r][m], sc[r], acc[r][m]);
    }
    #pragma unroll
    for (int m = 0; m < MAX_CNT; ++m) {
        if (m >= cnt) break;
        const float wtm = s_wts[m] * 16384.0f;
        #pragma unroll
        for (int r = 0; r < R_W; ++r) {
            float s = warp_reduce_sum(acc[r][m]);
            if (lane == 0 && row0 + r < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[m] * latent_dim + row0 + r], s * wtm);
            }
        }
    }
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    int max_group_cnt,
    int grp_opt_override) {
    if (n_groups <= 0) return;
    static const int grp_opt_env = []() {
        const char* e = std::getenv("STRATA_NC_GRP_OPT");
        return e ? std::atoi(e) : 1; // Roofline exact-FP32 smem-LUT grouped path enabled by default
    }();
    const int grp_opt = (grp_opt_override >= 0) ? grp_opt_override : grp_opt_env;
    if (grp_opt != 0 && max_group_cnt <= 2 && (latent_dim & 7) == 0 && latent_dim <= 1536) {
        const size_t smem = (size_t)2 * (size_t)(latent_dim >> 3) * sizeof(uint4);
        dim3 g1((inter_dim + 63) / 64, n_groups);
        dim3 g2((latent_dim + 15) / 16, n_groups);
        k_mxfp4_w1_act_grouped_sm<2, 4, true><<<g1, 128, smem, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped_sm<2, 4><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    } else if (grp_opt != 0 && max_group_cnt <= 3 && (latent_dim & 7) == 0 && latent_dim <= 1536) {
        const size_t smem = (size_t)3 * (size_t)(latent_dim >> 3) * sizeof(uint4);
        dim3 g1((inter_dim + 31) / 32, n_groups);
        dim3 g2((latent_dim + 7) / 8, n_groups);
        k_mxfp4_w1_act_grouped_sm<3, 2, true><<<g1, 128, smem, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped_sm<3, 2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    } else if (grp_opt != 0 && max_group_cnt <= 4 && (latent_dim & 7) == 0 && latent_dim <= 1536) {
        const size_t smem = (size_t)4 * (size_t)(latent_dim >> 3) * sizeof(uint4);
        dim3 g1((inter_dim + 31) / 32, n_groups);
        dim3 g2((latent_dim + 7) / 8, n_groups);
        k_mxfp4_w1_act_grouped_sm<4, 2, true><<<g1, 128, smem, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped_sm<4, 2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    } else if (grp_opt != 0 && max_group_cnt <= 8) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        dim3 g2((latent_dim + 7) / 8, n_groups);
        k_mxfp4_w1_act_grouped_sm<8, 2, false><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped_sm<8, 2><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    } else {
        dim3 g1((inter_dim + 15) / 16, n_groups);
        dim3 g2((latent_dim + 3) / 4, n_groups);
        k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
    }
}

// ============================================================================
// 6b-TC. Batched BF16 Tensor Core MXFP4 MoE for Fast Parallel Prefill
// ============================================================================
__global__ void k_moe_gather_bf16_rows(const __nv_bfloat16* __restrict__ src,
                                       const int32_t* __restrict__ tok_idx,
                                       __nv_bfloat16* __restrict__ dst,
                                       int total_tasks, int L) {
    const int task = blockIdx.y;
    if (task >= total_tasks) return;
    const int tok = tok_idx[task];
    const int L8 = L >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < L8) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src + (int64_t)tok * L);
        uint4* d4 = reinterpret_cast<uint4*>(dst + (int64_t)task * L);
        d4[idx] = __ldg(s4 + idx);
    }
}

__global__ void __launch_bounds__(256, 4)
k_mxfp4_dequant_batch_bf16(const uint8_t* const* __restrict__ w_ptrs,
                           const uint8_t* const* __restrict__ s_ptrs,
                           __nv_bfloat16* __restrict__ dst,
                           int rows, int cols, int batch_cnt) {
    const int b = blockIdx.y;
    if (b >= batch_cnt) return;
    const int64_t mat_elems = (int64_t)rows * cols;
    const int64_t n_words = mat_elems >> 3;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_ptrs[b]);
    const uint8_t*  sp = s_ptrs[b];
    const uint32_t p = __ldg(wp + idx);
    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + (idx >> 2)));

    uint4 out;
    out.x = nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p) * sc_half,       d_e2m1_2x_reg(p >> 4) * sc_half);
    out.y = nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 8) * sc_half,  d_e2m1_2x_reg(p >> 12) * sc_half);
    out.z = nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 16) * sc_half, d_e2m1_2x_reg(p >> 20) * sc_half);
    out.w = nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p >> 24) * sc_half, d_e2m1_2x_reg(p >> 28) * sc_half);
    reinterpret_cast<uint4*>(dst + (int64_t)b * mat_elems)[idx] = out;
}

__global__ void k_moe_weighted_scatter_add(const __nv_bfloat16* __restrict__ src,
                                           const int32_t* __restrict__ tok_idx,
                                           const float* __restrict__ weights,
                                           float* __restrict__ latent_accum,
                                           int total_tasks, int L) {
    const int task = blockIdx.y;
    if (task >= total_tasks) return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= L) return;
    const int tok = tok_idx[task];
    const float wt = weights[task];
    const float v = nc_bf16_to_f32_dev(src[(int64_t)task * L + col]);
    atomicAdd(&latent_accum[(int64_t)tok * L + col], v * wt);
}

// Direct fused MXFP4 -> BF16 WMMA (M_tile=64, 16x16x16) W1 + clamped ReLU^2 across ALL experts/tiles in ONE grid!
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_tc(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int L, int I, float clamp_scale, float inv_clamp) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt = (cnt + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ __nv_bfloat16 s_x[64][40];
    __shared__ __nv_bfloat16 s_w[4][16][40];
    __shared__ float         s_out[4][16][16];
    __shared__ int32_t       s_tok[64];

    if (tid < 64) s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(frag_c[mt], 0.0f);

    const int n_blocks = L >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    for (int k0 = 0; k0 < L; k0 += 32) {
        for (int mt = 0; mt < n_mt; ++mt) {
            const int rr = (mt << 4) + r_ld;
            const int tok = s_tok[rr];
            *reinterpret_cast<uint2*>(&s_x[rr][k8_ld]) = (tok >= 0)
                ? __ldg(reinterpret_cast<const uint2*>(latent_in + (int64_t)tok * L + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }

        if (gr < I) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w1_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w1_packed + (int64_t)gr * (L >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c[mt], fa, fb, frag_c[mt]);
                }
            }
        }
        __syncthreads();
    }

    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    for (int mt = 0; mt < n_mt; ++mt) {
        wmma::store_matrix_sync(&s_out[wid][0][0], frag_c[mt], 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = (mt << 4) + r_st;
        if (r_abs < cnt && (n0 + c8_st) < I) {
            const float* sp = &s_out[wid][r_st][c8_st];
            uint4* dst = reinterpret_cast<uint4*>(inter_out + (int64_t)(tile.tok_offset + r_abs) * I + n0 + c8_st);
            *dst = make_uint4(
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[0], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[1], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[2], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[3], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[4], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[5], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[6], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[7], clamp_scale, inv_clamp)));
        }
        __syncwarp();
    }
#endif
}

// Direct fused MXFP4 -> BF16 WMMA (M_tile=64, 16x16x16) W2 + weighted atomic scatter add across ALL experts/tiles!
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_tc(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int L, int I) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt = (cnt + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ __nv_bfloat16 s_x[64][40];
    __shared__ __nv_bfloat16 s_w[4][16][40];
    __shared__ float         s_out[4][16][16];
    __shared__ int32_t       s_tok[64];
    __shared__ float         s_wt[64];

    if (tid < 64) {
        s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
        s_wt[tid]  = (tid < cnt) ? weights[tile.tok_offset + tid] : 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(frag_c[mt], 0.0f);

    const int n_blocks = I >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    for (int k0 = 0; k0 < I; k0 += 32) {
        for (int mt = 0; mt < n_mt; ++mt) {
            const int rr = (mt << 4) + r_ld;
            *reinterpret_cast<uint2*>(&s_x[rr][k8_ld]) = (rr < cnt)
                ? __ldg(reinterpret_cast<const uint2*>(inter_in + (int64_t)(tile.tok_offset + rr) * I + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }

        if (gr < L) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w2_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w2_packed + (int64_t)gr * (I >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c[mt], fa, fb, frag_c[mt]);
                }
            }
        }
        __syncthreads();
    }

    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    for (int mt = 0; mt < n_mt; ++mt) {
        wmma::store_matrix_sync(&s_out[wid][0][0], frag_c[mt], 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = (mt << 4) + r_st;
        if (r_abs < cnt && (n0 + c8_st) < L) {
            const int tok = s_tok[r_abs];
            const float wt = s_wt[r_abs];
            const float* sp = &s_out[wid][r_st][c8_st];
            float* dst = latent_accum + (int64_t)tok * L + n0 + c8_st;
            #pragma unroll
            for (int u = 0; u < 8; ++u) atomicAdd(dst + u, sp[u] * wt);
        }
        __syncwarp();
    }
#endif
}

// Double-buffered fused MXFP4 -> BF16 WMMA (M_tile=64, 16x16x16) W1 + clamped ReLU^2.
// Cuts __syncthreads() in half (1/K-step) and overlaps next-tile H2S load+dequant with TensorCore MMA.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_tc_db(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int L, int I, float clamp_scale, float inv_clamp) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt = (cnt + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ alignas(16) __nv_bfloat16 s_x[2][64][40];
    __shared__ alignas(16) __nv_bfloat16 s_w[2][4][16][40];
    __shared__ int32_t       s_tok[64];

    if (tid < 64) s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(frag_c[mt], 0.0f);

    const int n_blocks = L >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    auto load_stage = [&](int k0, int b) {
        for (int mt = 0; mt < n_mt; ++mt) {
            const int rr = (mt << 4) + r_ld;
            const int tok = s_tok[rr];
            *reinterpret_cast<uint2*>(&s_x[b][rr][k8_ld]) = (tok >= 0)
                ? __ldg(reinterpret_cast<const uint2*>(latent_in + (int64_t)tok * L + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
        if (gr < I) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w1_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w1_packed + (int64_t)gr * (L >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[b][wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
    };

    load_stage(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < L; k0 += 32) {
        const int next_buf = buf ^ 1;
        if (k0 + 32 < L) load_stage(k0 + 32, next_buf);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[buf][wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[buf][mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c[mt], fa, fb, frag_c[mt]);
                }
            }
        }
        __syncthreads();
        buf = next_buf;
    }

    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&s_x[0][0][0]);
    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    for (int mt = 0; mt < n_mt; ++mt) {
        wmma::store_matrix_sync(&s_out[wid][0][0], frag_c[mt], 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = (mt << 4) + r_st;
        if (r_abs < cnt && (n0 + c8_st) < I) {
            const float* sp = &s_out[wid][r_st][c8_st];
            uint4* dst = reinterpret_cast<uint4*>(inter_out + (int64_t)(tile.tok_offset + r_abs) * I + n0 + c8_st);
            *dst = make_uint4(
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[0], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[1], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[2], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[3], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[4], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[5], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[6], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[7], clamp_scale, inv_clamp)));
        }
        __syncwarp();
    }
#endif
}

// Double-buffered fused MXFP4 -> BF16 WMMA (M_tile=64, 16x16x16) W2 + weighted atomic scatter add.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_tc_db(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int L, int I) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt = (cnt + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ alignas(16) __nv_bfloat16 s_x[2][64][40];
    __shared__ alignas(16) __nv_bfloat16 s_w[2][4][16][40];
    __shared__ int32_t       s_tok[64];
    __shared__ float         s_wt[64];

    if (tid < 64) {
        s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
        s_wt[tid]  = (tid < cnt) ? weights[tile.tok_offset + tid] : 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) wmma::fill_fragment(frag_c[mt], 0.0f);

    const int n_blocks = I >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    auto load_stage = [&](int k0, int b) {
        for (int mt = 0; mt < n_mt; ++mt) {
            const int rr = (mt << 4) + r_ld;
            *reinterpret_cast<uint2*>(&s_x[b][rr][k8_ld]) = (rr < cnt)
                ? __ldg(reinterpret_cast<const uint2*>(inter_in + (int64_t)(tile.tok_offset + rr) * I + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
        if (gr < L) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w2_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w2_packed + (int64_t)gr * (I >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[b][wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
    };

    load_stage(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < I; k0 += 32) {
        const int next_buf = buf ^ 1;
        if (k0 + 32 < I) load_stage(k0 + 32, next_buf);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[buf][wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[buf][mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c[mt], fa, fb, frag_c[mt]);
                }
            }
        }
        __syncthreads();
        buf = next_buf;
    }

    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&s_x[0][0][0]);
    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    for (int mt = 0; mt < n_mt; ++mt) {
        wmma::store_matrix_sync(&s_out[wid][0][0], frag_c[mt], 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = (mt << 4) + r_st;
        if (r_abs < cnt && (n0 + c8_st) < L) {
            const int tok = s_tok[r_abs];
            const float wt = s_wt[r_abs];
            const float* sp = &s_out[wid][r_st][c8_st];
            float* dst = latent_accum + (int64_t)tok * L + n0 + c8_st;
            #pragma unroll
            for (int u = 0; u < 8; ++u) atomicAdd(dst + u, sp[u] * wt);
        }
        __syncwarp();
    }
#endif
}

__device__ __forceinline__ void red_add_f32_nz(float* addr, float val) {
    if (val != 0.0f) {
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
    }
}

// M_tile=128 (2x64) fused MXFP4 -> BF16 WMMA W1: reuses double-buffered s_w[2] across both 64-token halves
// (halves weight HBM reads & dequantization for experts with 65..128 tokens) with identical ~20.5 KiB SMEM.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_tc_m128(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int L, int I, float clamp_scale, float inv_clamp) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt1 = ((cnt - 64) + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ alignas(16) __nv_bfloat16 s_x[2][64][40];
    __shared__ alignas(16) __nv_bfloat16 s_w[2][4][16][40];
    __shared__ int32_t       s_tok[128];

    s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c0[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c1[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        wmma::fill_fragment(frag_c0[mt], 0.0f);
        wmma::fill_fragment(frag_c1[mt], 0.0f);
    }

    const int n_blocks = L >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    auto load_x = [&](int k0) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int rr = (mt << 4) + r_ld;
            const int tok = s_tok[rr];
            *reinterpret_cast<uint2*>(&s_x[0][rr][k8_ld]) = (tok >= 0)
                ? __ldg(reinterpret_cast<const uint2*>(latent_in + (int64_t)tok * L + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
        for (int mt = 0; mt < n_mt1; ++mt) {
            const int rr = (mt << 4) + r_ld;
            const int tok = s_tok[64 + rr];
            *reinterpret_cast<uint2*>(&s_x[1][rr][k8_ld]) = (tok >= 0)
                ? __ldg(reinterpret_cast<const uint2*>(latent_in + (int64_t)tok * L + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
    };
    auto load_w = [&](int k0, int b) {
        if (gr < I) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w1_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w1_packed + (int64_t)gr * (L >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[b][wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
    };

    load_x(0);
    load_w(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < L; k0 += 32) {
        const int next_buf = buf ^ 1;
        if (k0 + 32 < L) load_w(k0 + 32, next_buf);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[buf][wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &s_x[0][mt * 16][sub * 16], 40);
                wmma::mma_sync(frag_c0[mt], fa, fb, frag_c0[mt]);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt1) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[1][mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c1[mt], fa, fb, frag_c1[mt]);
                }
            }
        }
        __syncthreads();
        if (k0 + 32 < L) {
            load_x(k0 + 32);
            __syncthreads();
        }
        buf = next_buf;
    }

    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&s_x[0][0][0]);
    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    auto store_frag = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float>& fc, int r_base) {
        wmma::store_matrix_sync(&s_out[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = r_base + r_st;
        if (r_abs < cnt && (n0 + c8_st) < I) {
            const float* sp = &s_out[wid][r_st][c8_st];
            uint4* dst = reinterpret_cast<uint4*>(inter_out + (int64_t)(tile.tok_offset + r_abs) * I + n0 + c8_st);
            *dst = make_uint4(
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[0], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[1], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[2], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[3], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[4], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[5], clamp_scale, inv_clamp)),
                nc_f32x2_to_bf162_bits(d_clamped_relu2(sp[6], clamp_scale, inv_clamp),
                                       d_clamped_relu2(sp[7], clamp_scale, inv_clamp)));
        }
        __syncwarp();
    };
    for (int mt = 0; mt < 4; ++mt) store_frag(frag_c0[mt], mt << 4);
    for (int mt = 0; mt < n_mt1; ++mt) store_frag(frag_c1[mt], 64 + (mt << 4));
#endif
}

// M_tile=128 (2x64) fused MXFP4 -> BF16 WMMA W2: reuses s_w[2] + zero-skipping PTX red.global.add.f32.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_tc_m128(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuTcExpertDesc* __restrict__ tiles,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int L, int I) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    const GpuTcExpertDesc tile = tiles[blockIdx.y];
    const int cnt = tile.count;
    const int n_mt1 = ((cnt - 64) + 15) >> 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 64 + wid * 16;

    __shared__ alignas(16) __nv_bfloat16 s_x[2][64][40];
    __shared__ alignas(16) __nv_bfloat16 s_w[2][4][16][40];
    __shared__ int32_t       s_tok[128];
    __shared__ float         s_wt[128];

    s_tok[tid] = (tid < cnt) ? tok_idx[tile.tok_offset + tid] : -1;
    s_wt[tid]  = (tid < cnt) ? weights[tile.tok_offset + tid] : 0.0f;
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c0[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c1[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        wmma::fill_fragment(frag_c0[mt], 0.0f);
        wmma::fill_fragment(frag_c1[mt], 0.0f);
    }

    const int n_blocks = I >> 5;
    const int r_ld = tid >> 3;
    const int k8_ld = (tid & 7) << 2;
    const int wn = lane >> 1;
    const int half16 = lane & 1;
    const int gr = n0 + wn;

    auto load_x = [&](int k0) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int rr = (mt << 4) + r_ld;
            *reinterpret_cast<uint2*>(&s_x[0][rr][k8_ld]) = (rr < cnt)
                ? __ldg(reinterpret_cast<const uint2*>(inter_in + (int64_t)(tile.tok_offset + rr) * I + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
        for (int mt = 0; mt < n_mt1; ++mt) {
            const int rr = (mt << 4) + r_ld;
            const int ra = 64 + rr;
            *reinterpret_cast<uint2*>(&s_x[1][rr][k8_ld]) = (ra < cnt)
                ? __ldg(reinterpret_cast<const uint2*>(inter_in + (int64_t)(tile.tok_offset + ra) * I + k0 + k8_ld))
                : make_uint2(0u, 0u);
        }
    };
    auto load_w = [&](int k0, int b) {
        if (gr < L) {
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(tile.w2_scale + (int64_t)gr * n_blocks + (k0 >> 5)));
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(tile.w2_packed + (int64_t)gr * (I >> 1) + (k0 >> 1)) + half16);
            const uint32_t p0 = w2.x, p1 = w2.y;
            uint4* wd = reinterpret_cast<uint4*>(&s_w[b][wid][wn][half16 * 16]);
            wd[0] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0)       * sc_half, d_e2m1_2x_reg(p0 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 8)  * sc_half, d_e2m1_2x_reg(p0 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 16) * sc_half, d_e2m1_2x_reg(p0 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p0 >> 24) * sc_half, d_e2m1_2x_reg(p0 >> 28) * sc_half));
            wd[1] = make_uint4(
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1)       * sc_half, d_e2m1_2x_reg(p1 >> 4)  * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 8)  * sc_half, d_e2m1_2x_reg(p1 >> 12) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 16) * sc_half, d_e2m1_2x_reg(p1 >> 20) * sc_half),
                nc_f32x2_to_bf162_bits(d_e2m1_2x_reg(p1 >> 24) * sc_half, d_e2m1_2x_reg(p1 >> 28) * sc_half));
        }
    };

    load_x(0);
    load_w(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < I; k0 += 32) {
        const int next_buf = buf ^ 1;
        if (k0 + 32 < I) load_w(k0 + 32, next_buf);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &s_w[buf][wid][0][sub * 16], 40);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &s_x[0][mt * 16][sub * 16], 40);
                wmma::mma_sync(frag_c0[mt], fa, fb, frag_c0[mt]);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mt1) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, &s_x[1][mt * 16][sub * 16], 40);
                    wmma::mma_sync(frag_c1[mt], fa, fb, frag_c1[mt]);
                }
            }
        }
        __syncthreads();
        if (k0 + 32 < I) {
            load_x(k0 + 32);
            __syncthreads();
        }
        buf = next_buf;
    }

    float (*s_out)[16][16] = reinterpret_cast<float (*)[16][16]>(&s_x[0][0][0]);
    const int r_st = lane >> 1;
    const int c8_st = (lane & 1) << 3;
    auto store_frag = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float>& fc, int r_base) {
        wmma::store_matrix_sync(&s_out[wid][0][0], fc, 16, wmma::mem_row_major);
        __syncwarp();
        const int r_abs = r_base + r_st;
        if (r_abs < cnt && (n0 + c8_st) < L) {
            const int tok = s_tok[r_abs];
            const float wt = s_wt[r_abs];
            const float* sp = &s_out[wid][r_st][c8_st];
            float* dst = latent_accum + (int64_t)tok * L + n0 + c8_st;
            #pragma unroll
            for (int u = 0; u < 8; ++u) red_add_f32_nz(dst + u, sp[u] * wt);
        }
        __syncwarp();
    };
    for (int mt = 0; mt < 4; ++mt) store_frag(frag_c0[mt], mt << 4);
    for (int mt = 0; mt < n_mt1; ++mt) store_frag(frag_c1[mt], 64 + (mt << 4));
#endif
}

void nc_mxfp4_experts_gpu_tc(
    cublasHandle_t cublas,
    const __nv_bfloat16* latent_in,
    const GpuTcExpertDesc* h_exps, int n_exps,
    const int32_t* d_tok_idx, const float* d_weights, int total_tasks,
    __nv_bfloat16* d_gather_lat, __nv_bfloat16* d_inter,
    __nv_bfloat16* d_deq_w, size_t deq_w_elems,
    const uint8_t** h_w1_ptrs, const uint8_t** h_s1_ptrs,
    const uint8_t** h_w2_ptrs, const uint8_t** h_s2_ptrs,
    const uint8_t** d_w1_ptrs, const uint8_t** d_s1_ptrs,
    const uint8_t** d_w2_ptrs, const uint8_t** d_s2_ptrs,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    int tc_mode_override) {
    if (n_exps <= 0 || total_tasks <= 0) return;

    if (current_device_sm() >= 80 && (latent_dim & 63) == 0 && (inter_dim & 63) == 0 &&
        d_deq_w != nullptr) {
        static const int tc_mode_env = []() {
            const char* e = std::getenv("STRATA_NC_TC_MODE");
            return e ? std::atoi(e) : 2;
        }();
        const int tc_mode = (tc_mode_override >= 0) ? tc_mode_override : tc_mode_env;
        if (tc_mode == 2) {
            std::vector<GpuTcExpertDesc> h_tiles;
            std::vector<GpuTcExpertDesc> h_tiles_128;
            h_tiles.reserve((size_t)n_exps * 2u);
            h_tiles_128.reserve((size_t)n_exps);
            for (int i = 0; i < n_exps; ++i) {
                const auto& e = h_exps[i];
                int off = 0;
                while (e.count - off > 64) {
                    GpuTcExpertDesc t = e;
                    t.tok_offset = e.tok_offset + off;
                    t.count = std::min(128, e.count - off);
                    h_tiles_128.push_back(t);
                    off += t.count;
                }
                if (off < e.count) {
                    GpuTcExpertDesc t = e;
                    t.tok_offset = e.tok_offset + off;
                    t.count = e.count - off;
                    h_tiles.push_back(t);
                }
            }
            const int n64 = (int)h_tiles.size();
            const int n128 = (int)h_tiles_128.size();
            h_tiles.insert(h_tiles.end(), h_tiles_128.begin(), h_tiles_128.end());
            const size_t tile_bytes = h_tiles.size() * sizeof(GpuTcExpertDesc);
            if (!h_tiles.empty() && tile_bytes <= deq_w_elems * sizeof(__nv_bfloat16)) {
                GpuTcExpertDesc* d_tiles = reinterpret_cast<GpuTcExpertDesc*>(d_deq_w);
                cudaMemcpyAsync(d_tiles, h_tiles.data(), tile_bytes, cudaMemcpyHostToDevice, stream);
                if (n64 > 0) {
                    dim3 g1((inter_dim + 63) / 64, n64);
                    dim3 g2((latent_dim + 63) / 64, n64);
                    k_mxfp4_w1_act_tc_db<<<g1, 128, 0, stream>>>(
                        latent_in, d_tiles, d_tok_idx, d_inter,
                        latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
                    k_mxfp4_w2_accum_tc_db<<<g2, 128, 0, stream>>>(
                        d_inter, d_tiles, d_tok_idx, d_weights, latent_accum,
                        latent_dim, inter_dim);
                }
                if (n128 > 0) {
                    GpuTcExpertDesc* d_tiles_128 = d_tiles + n64;
                    dim3 g1((inter_dim + 63) / 64, n128);
                    dim3 g2((latent_dim + 63) / 64, n128);
                    k_mxfp4_w1_act_tc_m128<<<g1, 128, 0, stream>>>(
                        latent_in, d_tiles_128, d_tok_idx, d_inter,
                        latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
                    k_mxfp4_w2_accum_tc_m128<<<g2, 128, 0, stream>>>(
                        d_inter, d_tiles_128, d_tok_idx, d_weights, latent_accum,
                        latent_dim, inter_dim);
                }
                return;
            }
        } else {
            std::vector<GpuTcExpertDesc> h_tiles;
            h_tiles.reserve((size_t)n_exps * 4u);
            for (int i = 0; i < n_exps; ++i) {
                const auto& e = h_exps[i];
                for (int off = 0; off < e.count; off += 64) {
                    GpuTcExpertDesc t = e;
                    t.tok_offset = e.tok_offset + off;
                    t.count = std::min(64, e.count - off);
                    h_tiles.push_back(t);
                }
            }
            const size_t tile_bytes = h_tiles.size() * sizeof(GpuTcExpertDesc);
            if (!h_tiles.empty() && tile_bytes <= deq_w_elems * sizeof(__nv_bfloat16)) {
                GpuTcExpertDesc* d_tiles = reinterpret_cast<GpuTcExpertDesc*>(d_deq_w);
                cudaMemcpyAsync(d_tiles, h_tiles.data(), tile_bytes, cudaMemcpyHostToDevice, stream);
                const int n_tiles = (int)h_tiles.size();
                dim3 g1((inter_dim + 63) / 64, n_tiles);
                dim3 g2((latent_dim + 63) / 64, n_tiles);
                if (tc_mode != 0) {
                    k_mxfp4_w1_act_tc_db<<<g1, 128, 0, stream>>>(
                        latent_in, d_tiles, d_tok_idx, d_inter,
                        latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
                    k_mxfp4_w2_accum_tc_db<<<g2, 128, 0, stream>>>(
                        d_inter, d_tiles, d_tok_idx, d_weights, latent_accum,
                        latent_dim, inter_dim);
                } else {
                    k_mxfp4_w1_act_tc<<<g1, 128, 0, stream>>>(
                        latent_in, d_tiles, d_tok_idx, d_inter,
                        latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale);
                    k_mxfp4_w2_accum_tc<<<g2, 128, 0, stream>>>(
                        d_inter, d_tiles, d_tok_idx, d_weights, latent_accum,
                        latent_dim, inter_dim);
                }
                return;
            }
        }
    }

    const size_t w1_elems = (size_t)inter_dim * (size_t)latent_dim;
    const size_t w2_elems = w1_elems;
    const int batch_max = std::max(1, (int)(deq_w_elems / std::max(w1_elems, w2_elems)));

    for (int i = 0; i < n_exps; ++i) {
        h_w1_ptrs[i] = h_exps[i].w1_packed;
        h_s1_ptrs[i] = h_exps[i].w1_scale;
        h_w2_ptrs[i] = h_exps[i].w2_packed;
        h_s2_ptrs[i] = h_exps[i].w2_scale;
    }
    cudaMemcpyAsync(const_cast<const uint8_t**>(d_w1_ptrs), h_w1_ptrs, (size_t)n_exps * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(const_cast<const uint8_t**>(d_s1_ptrs), h_s1_ptrs, (size_t)n_exps * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(const_cast<const uint8_t**>(d_w2_ptrs), h_w2_ptrs, (size_t)n_exps * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(const_cast<const uint8_t**>(d_s2_ptrs), h_s2_ptrs, (size_t)n_exps * sizeof(void*), cudaMemcpyHostToDevice, stream);

    const int L8 = latent_dim >> 3;
    dim3 g_gather((L8 + 127) / 128, total_tasks);
    k_moe_gather_bf16_rows<<<g_gather, 128, 0, stream>>>(latent_in, d_tok_idx, d_gather_lat, total_tasks, latent_dim);

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int n_words1 = (int)(w1_elems >> 3);

    for (int e0 = 0; e0 < n_exps; e0 += batch_max) {
        const int cnt = std::min(batch_max, n_exps - e0);
        dim3 g_deq((n_words1 + 255) / 256, cnt);
        k_mxfp4_dequant_batch_bf16<<<g_deq, 256, 0, stream>>>(
            d_w1_ptrs + e0, d_s1_ptrs + e0, d_deq_w, inter_dim, latent_dim, cnt);
        for (int j = 0; j < cnt; ++j) {
            const auto& ed = h_exps[e0 + j];
            cublasGemmEx(cublas,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         inter_dim, ed.count, latent_dim,
                         &alpha,
                         d_deq_w + (size_t)j * w1_elems, CUDA_R_16BF, latent_dim,
                         d_gather_lat + (size_t)ed.tok_offset * latent_dim, CUDA_R_16BF, latent_dim,
                         &beta,
                         d_inter + (size_t)ed.tok_offset * inter_dim, CUDA_R_16BF, inter_dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    nc_clamped_relu2_inplace(d_inter, (int64_t)total_tasks * inter_dim, clamp_scale, stream);

    const int n_words2 = (int)(w2_elems >> 3);
    for (int e0 = 0; e0 < n_exps; e0 += batch_max) {
        const int cnt = std::min(batch_max, n_exps - e0);
        dim3 g_deq((n_words2 + 255) / 256, cnt);
        k_mxfp4_dequant_batch_bf16<<<g_deq, 256, 0, stream>>>(
            d_w2_ptrs + e0, d_s2_ptrs + e0, d_deq_w, latent_dim, inter_dim, cnt);
        for (int j = 0; j < cnt; ++j) {
            const auto& ed = h_exps[e0 + j];
            cublasGemmEx(cublas,
                         CUBLAS_OP_T, CUBLAS_OP_N,
                         latent_dim, ed.count, inter_dim,
                         &alpha,
                         d_deq_w + (size_t)j * w2_elems, CUDA_R_16BF, inter_dim,
                         d_inter + (size_t)ed.tok_offset * inter_dim, CUDA_R_16BF, inter_dim,
                         &beta,
                         d_gather_lat + (size_t)ed.tok_offset * latent_dim, CUDA_R_16BF, latent_dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    }

    dim3 g_scat((latent_dim + 255) / 256, total_tasks);
    k_moe_weighted_scatter_add<<<g_scat, 256, 0, stream>>>(
        d_gather_lat, d_tok_idx, d_weights, latent_accum, total_tasks, latent_dim);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void __launch_bounds__(512, 2) k_extract_candidates_f32(
    const float* __restrict__ logits,
    int V,
    float cut_delta,
    int max_cands,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_cnt,
    float* __restrict__ out_max_l) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* row = logits + (size_t)r * (size_t)V;

    float lm = -3.402823466e+38f;
    for (int i = tid; i < V; i += 512) {
        float v = row[i];
        if (v > lm) lm = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, lm, off);
        if (ov > lm) lm = ov;
    }
    __shared__ float smem[16];
    __shared__ float sh_max;
    __shared__ int32_t sh_cnt;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = lm;
    __syncthreads();
    if (warp == 0) {
        float vm = (lane < 16) ? smem[lane] : -3.402823466e+38f;
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, vm, off);
            if (ov > vm) vm = ov;
        }
        if (lane == 0) {
            sh_max = vm;
            sh_cnt = 0;
            out_max_l[r] = vm;
        }
    }
    __syncthreads();

    const float max_l = sh_max;
    const float cut = (cut_delta > -1e29f) ? (max_l + cut_delta) : -1e29f;
    int32_t* dst_i = out_ids  + (size_t)r * (size_t)max_cands;
    float*   dst_v = out_vals + (size_t)r * (size_t)max_cands;

    for (int i = tid; i < V; i += 512) {
        float v = row[i];
        if (v >= cut) {
            int pos = atomicAdd(&sh_cnt, 1);
            if (pos < max_cands) {
                dst_i[pos] = i;
                dst_v[pos] = v;
            }
        }
    }
    __syncthreads();
    if (tid == 0) out_cnt[r] = sh_cnt;
}

void nc_extract_candidates_f32(const float* logits, int rows, int V, float cut_delta, int max_cands,
                               int32_t* d_out_ids, float* d_out_vals, int32_t* d_out_cnt, float* d_out_max_l,
                               cudaStream_t stream) {
    if (rows <= 0 || V <= 0) return;
    k_extract_candidates_f32<<<rows, 512, 0, stream>>>(
        logits, V, cut_delta, max_cands, d_out_ids, d_out_vals, d_out_cnt, d_out_max_l);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling ----
__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        *d_blocks_finished = 0;
        *(volatile uint32_t*)d_flag_dev = val;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val) {
    while (*d_flag_dev < want_val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

// ============================================================================
// Draft-only MXFP4-E2M1 block-32 LM head (for lossless MTP drafting only; trunk
// verification/sampling remains exact FP8/BF16).
// ============================================================================
__device__ __forceinline__ uint32_t d_f32_to_e2m1_nib(float x) {
    const uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint32_t mag = 0u;
    if (a >= 5.0f)      mag = 7u; // 6.0
    else if (a >= 3.5f) mag = 6u; // 4.0
    else if (a >= 2.5f) mag = 5u; // 3.0
    else if (a >= 1.75f) mag = 4u; // 2.0
    else if (a >= 1.25f) mag = 3u; // 1.5
    else if (a >= 0.75f) mag = 2u; // 1.0
    else if (a >= 0.25f) mag = 1u; // 0.5
    return sign | mag;
}

template <bool FROM_FP8>
__global__ void __launch_bounds__(128, 4) k_quant_to_mxfp4_blk32(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_e8m0,
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ out_packed,
    uint8_t* __restrict__ out_scale,
    int64_t total_blocks) {

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int64_t blk     = (int64_t)blockIdx.x * 4 + warp_in_blk;
    if (blk >= total_blocks) return;

    const int64_t idx = (blk << 5) + lane;
    float v;
    if constexpr (FROM_FP8) {
        v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    } else {
        v = nc_bf16_to_f32_dev(W_bf16[idx]);
    }
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    uint8_t e = 0;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        int exp_i = (int)ceilf(log2f(fmaxf(amax, 1e-30f) / 6.0f)) + 127;
        if (exp_i < 1) exp_i = 1;
        if (exp_i > 254) exp_i = 254;
        e = (uint8_t)exp_i;
        inv_s = ldexpf(1.0f, 127 - exp_i);
    }
    const uint32_t nib = d_f32_to_e2m1_nib(v * inv_s);
    const uint32_t nib_hi = __shfl_down_sync(0xFFFFFFFFu, nib, 1);
    if ((lane & 1) == 0) {
        out_packed[(blk << 4) + (lane >> 1)] = (uint8_t)(nib | (nib_hi << 4));
    }
    if (lane == 0) {
        out_scale[blk] = e;
    }
}

void nc_quant_to_mxfp4_blk32(const NcLinearWeight& W, uint8_t* out_packed, uint8_t* out_scale,
                             cudaStream_t stream) {
    if (!out_packed || !out_scale || (W.K & 31) != 0 || W.N <= 0 || W.K <= 0) return;
    const int64_t total_blocks = (int64_t)W.N * (W.K >> 5);
    const int grid = (int)((total_blocks + 3) / 4);
    if (W.is_fp8 && W.fp8 && W.e8m0) {
        k_quant_to_mxfp4_blk32<true><<<grid, 128, 0, stream>>>(
            W.fp8, W.e8m0, nullptr, out_packed, out_scale, total_blocks);
    } else if (W.bf16) {
        k_quant_to_mxfp4_blk32<false><<<grid, 128, 0, stream>>>(
            nullptr, nullptr, W.bf16, out_packed, out_scale, total_blocks);
    }
}

// M=1 fast path: 4 rows per warp + zero-smem shift-to-FP16 E2M1x8 decode (100% exact FP32, 0 bank conflicts).
__global__ void __launch_bounds__(128, 6) k_mxfp4_head_gemv_m1_4r(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float* __restrict__ C,
    int N, int K) {

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 4;
    if (row0 >= N) return;

    const int n_blocks = K >> 5;
    const uint4* xp = reinterpret_cast<const uint4*>(A);
    const uint4* w0 = reinterpret_cast<const uint4*>(W_packed + (int64_t)row0 * (K >> 1));
    const uint8_t* s0 = W_scale + (int64_t)row0 * n_blocks;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        const uint4* x4 = xp + (blk << 2);
        const uint4 x0 = __ldg(x4 + 0);
        const uint4 x1 = __ldg(x4 + 1);
        const uint4 x2 = __ldg(x4 + 2);
        const uint4 x3 = __ldg(x4 + 3);

        auto dot_row = [&](int r_off) {
            const uint4 wv = __ldg(w0 + (int64_t)r_off * n_blocks + blk);
            const float sc = d_e8m0_to_f32(__ldg(s0 + (int64_t)r_off * n_blocks + blk));
            float b = dot8_mxfp4_div16384_bf16x8(wv.x, x0)
                    + dot8_mxfp4_div16384_bf16x8(wv.y, x1)
                    + dot8_mxfp4_div16384_bf16x8(wv.z, x2)
                    + dot8_mxfp4_div16384_bf16x8(wv.w, x3);
            return b * sc;
        };
        acc0 += dot_row(0);
        if (row0 + 1 < N) acc1 += dot_row(1);
        if (row0 + 2 < N) acc2 += dot_row(2);
        if (row0 + 3 < N) acc3 += dot_row(3);
    }
    acc0 = warp_reduce_sum(acc0) * 16384.0f;
    acc1 = warp_reduce_sum(acc1) * 16384.0f;
    acc2 = warp_reduce_sum(acc2) * 16384.0f;
    acc3 = warp_reduce_sum(acc3) * 16384.0f;
    if (lane == 0) {
        C[row0] = acc0;
        if (row0 + 1 < N) C[row0 + 1] = acc1;
        if (row0 + 2 < N) C[row0 + 2] = acc2;
        if (row0 + 3 < N) C[row0 + 3] = acc3;
    }
}

// Multi-row path (M=1..16): 1 row per warp + zero-smem shift-to-FP16 E2M1x8 decode.
template <typename OutT, int MAX_M, int MIN_BLKS = 4>
__global__ void __launch_bounds__(128, MIN_BLKS) k_mxfp4_b32_gemv_vec(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    OutT* __restrict__ C,
    int M, int N, int K) {

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_packed + (int64_t)row * (K >> 1));
    const uint8_t* s_row = W_scale + (int64_t)row * n_blocks;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const uint4 wv = __ldg(w_row + blk);
        const float sc = d_e8m0_to_f32(__ldg(s_row + blk));
        const int x_off = blk << 2;
        float bsum[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.0f;

        const uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 w04, w15, w26, w37;
            d_e2m1x8_decode_div16384(wp[q], w04, w15, w26, w37);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + x_off + q);
                const float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                const float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                const float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                const float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bsum[m] = fmaf(w04.x, x0.x, fmaf(w04.y, x2.x, fmaf(w15.x, x0.y, fmaf(w15.y, x2.y,
                          fmaf(w26.x, x1.x, fmaf(w26.y, x3.x, fmaf(w37.x, x1.y, fmaf(w37.y, x3.y, bsum[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            acc[m] = fmaf(bsum[m], sc, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]) * 16384.0f;
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

// 2-row-per-warp fast path with zero-smem shift-to-FP16 E2M1x8 decode.
template <typename OutT, int MAX_M, int MIN_BLKS = 4>
__global__ void __launch_bounds__(128, MIN_BLKS) k_mxfp4_b32_gemv_vec_2r(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    OutT* __restrict__ C,
    int M, int N, int K) {

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row0        = (blockIdx.x * 4 + warp_in_blk) * 2;
    if (row0 >= N) return;
    const bool has_r1 = (row0 + 1 < N);

    const int n_blocks = K >> 5;
    const int pk_stride = K >> 1;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W_packed + (int64_t)row0 * pk_stride);
    const uint4* w_r1 = reinterpret_cast<const uint4*>(W_packed + (int64_t)(row0 + (has_r1 ? 1 : 0)) * pk_stride);
    const uint8_t* s_r0 = W_scale + (int64_t)row0 * n_blocks;
    const uint8_t* s_r1 = W_scale + (int64_t)(row0 + (has_r1 ? 1 : 0)) * n_blocks;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const uint4 wv0 = __ldg(w_r0 + blk);
        const uint4 wv1 = __ldg(w_r1 + blk);
        const float sc0 = d_e8m0_to_f32(__ldg(s_r0 + blk));
        const float sc1 = d_e8m0_to_f32(__ldg(s_r1 + blk));
        const int x_off = blk << 2;
        float b0[MAX_M], b1[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) { b0[m] = 0.0f; b1[m] = 0.0f; }

        const uint32_t wp0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
        const uint32_t wp1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 u04, u15, u26, u37;
            float2 v04, v15, v26, v37;
            d_e2m1x8_decode_div16384(wp0[q], u04, u15, u26, u37);
            d_e2m1x8_decode_div16384(wp1[q], v04, v15, v26, v37);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + x_off + q);
                const float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                const float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                const float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                const float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                b0[m] = fmaf(u04.x, x0.x, fmaf(u04.y, x2.x, fmaf(u15.x, x0.y, fmaf(u15.y, x2.y,
                        fmaf(u26.x, x1.x, fmaf(u26.y, x3.x, fmaf(u37.x, x1.y, fmaf(u37.y, x3.y, b0[m]))))))));
                b1[m] = fmaf(v04.x, x0.x, fmaf(v04.y, x2.x, fmaf(v15.x, x0.y, fmaf(v15.y, x2.y,
                        fmaf(v26.x, x1.x, fmaf(v26.y, x3.x, fmaf(v37.x, x1.y, fmaf(v37.y, x3.y, b1[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            acc0[m] = fmaf(b0[m], sc0, acc0[m]);
            acc1[m] = fmaf(b1[m], sc1, acc1[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = warp_reduce_sum(acc0[m]) * 16384.0f;
        float s1 = warp_reduce_sum(acc1[m]) * 16384.0f;
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                C[(int64_t)m * N + row0] = nc_f32_to_bf16_dev(s0);
                if (has_r1) C[(int64_t)m * N + row0 + 1] = nc_f32_to_bf16_dev(s1);
            } else {
                C[(int64_t)m * N + row0] = s0;
                if (has_r1) C[(int64_t)m * N + row0 + 1] = s1;
            }
        }
    }
}

// Fused MXFP4 gate+up+SwiGLU for DFlash2 MLP with zero-smem shift-to-FP16 E2M1x8 decode.
template <int MAX_M, int MIN_BLKS = 4>
__global__ void __launch_bounds__(128, MIN_BLKS) k_mxfp4_gate_up_swiglu_vec(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ Wg_pk, const uint8_t* __restrict__ Wg_sc,
    const uint8_t* __restrict__ Wu_pk, const uint8_t* __restrict__ Wu_sc,
    __nv_bfloat16* __restrict__ C, int M, int N, int K) {

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int n_blocks = K >> 5;
    const int pk_stride = K >> 1;
    const uint4* wg = reinterpret_cast<const uint4*>(Wg_pk + (int64_t)row * pk_stride);
    const uint4* wu = reinterpret_cast<const uint4*>(Wu_pk + (int64_t)row * pk_stride);
    const uint8_t* sg = Wg_sc + (int64_t)row * n_blocks;
    const uint8_t* su = Wu_sc + (int64_t)row * n_blocks;

    float ag[MAX_M], au[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const uint4 wvg = __ldg(wg + blk);
        const uint4 wvu = __ldg(wu + blk);
        const float scg = d_e8m0_to_f32(__ldg(sg + blk));
        const float scu = d_e8m0_to_f32(__ldg(su + blk));
        const int x_off = blk << 2;
        float bg[MAX_M], bu[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) { bg[m] = 0.0f; bu[m] = 0.0f; }

        const uint32_t pg[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
        const uint32_t pu[4] = {wvu.x, wvu.y, wvu.z, wvu.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 g04, g15, g26, g37;
            float2 u04, u15, u26, u37;
            d_e2m1x8_decode_div16384(pg[q], g04, g15, g26, g37);
            d_e2m1x8_decode_div16384(pu[q], u04, u15, u26, u37);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + x_off + q);
                const float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                const float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                const float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                const float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                bg[m] = fmaf(g04.x, x0.x, fmaf(g04.y, x2.x, fmaf(g15.x, x0.y, fmaf(g15.y, x2.y,
                        fmaf(g26.x, x1.x, fmaf(g26.y, x3.x, fmaf(g37.x, x1.y, fmaf(g37.y, x3.y, bg[m]))))))));
                bu[m] = fmaf(u04.x, x0.x, fmaf(u04.y, x2.x, fmaf(u15.x, x0.y, fmaf(u15.y, x2.y,
                        fmaf(u26.x, x1.x, fmaf(u26.y, x3.x, fmaf(u37.x, x1.y, fmaf(u37.y, x3.y, bu[m]))))))));
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            ag[m] = fmaf(bg[m], scg, ag[m]);
            au[m] = fmaf(bu[m], scu, au[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float g = warp_reduce_sum(ag[m]) * 16384.0f;
        float u = warp_reduce_sum(au[m]) * 16384.0f;
        if (lane == 0) {
            C[(int64_t)m * N + row] = nc_f32_to_bf16_dev((g / (1.0f + __expf(-g))) * u);
        }
    }
}

void nc_mxfp4_head_gemv_f32(const __nv_bfloat16* A,
                            const uint8_t* W_packed, const uint8_t* W_scale,
                            float* C, int M, int N, int K, cudaStream_t stream) {
    if (!A || !W_packed || !W_scale || !C || M <= 0 || N <= 0 || (K & 31) != 0) return;
    if (M == 1) {
        k_mxfp4_head_gemv_m1_4r<<<(N + 15) / 16, 128, 0, stream>>>(A, W_packed, W_scale, C, N, K);
    } else if (M == 2) {
        k_mxfp4_b32_gemv_vec_2r<float, 2, 6><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, 2, N, K);
    } else if (M == 3) {
        k_mxfp4_b32_gemv_vec_2r<float, 3, 6><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, 3, N, K);
    } else if (M == 4) {
        k_mxfp4_b32_gemv_vec_2r<float, 4, 4><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, 4, N, K);
    } else if (M <= 6) {
        k_mxfp4_b32_gemv_vec_2r<float, 6, 4><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, M, N, K);
    } else if (M <= 9) {
        k_mxfp4_b32_gemv_vec_2r<float, 9, 2><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, M, N, K);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = (M - m0 < 16) ? (M - m0) : 16;
            k_mxfp4_b32_gemv_vec<float, 16, 2><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m0 * K, W_packed, W_scale, C + (int64_t)m0 * N, mc, N, K);
        }
    }
}

void nc_mxfp4_linear_bf16(const __nv_bfloat16* A,
                          const uint8_t* W_packed, const uint8_t* W_scale,
                          __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream) {
    if (!A || !W_packed || !W_scale || !C || M <= 0 || N <= 0 || (K & 31) != 0) return;
    if (M == 2) {
        k_mxfp4_b32_gemv_vec_2r<__nv_bfloat16, 2, 6><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, 2, N, K);
    } else if (M <= 3) {
        k_mxfp4_b32_gemv_vec_2r<__nv_bfloat16, 3, 6><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, M, N, K);
    } else if (M == 4) {
        k_mxfp4_b32_gemv_vec_2r<__nv_bfloat16, 4, 4><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, 4, N, K);
    } else if (M <= 6) {
        k_mxfp4_b32_gemv_vec_2r<__nv_bfloat16, 6, 4><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, M, N, K);
    } else if (M <= 9) {
        k_mxfp4_b32_gemv_vec_2r<__nv_bfloat16, 9, 2><<<(N + 7) / 8, 128, 0, stream>>>(A, W_packed, W_scale, C, M, N, K);
    } else {
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = (M - m0 < 16) ? (M - m0) : 16;
            k_mxfp4_b32_gemv_vec<__nv_bfloat16, 16, 2><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m0 * K, W_packed, W_scale, C + (int64_t)m0 * N, mc, N, K);
        }
    }
}

void nc_mxfp4_gate_up_swiglu_bf16(const __nv_bfloat16* A,
                                  const uint8_t* Wg_packed, const uint8_t* Wg_scale,
                                  const uint8_t* Wu_packed, const uint8_t* Wu_scale,
                                  __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream) {
    if (!A || !Wg_packed || !Wg_scale || !Wu_packed || !Wu_scale || !C || M <= 0 || N <= 0 || (K & 31) != 0) return;
    if (M <= 2) {
        k_mxfp4_gate_up_swiglu_vec<2, 6><<<(N + 3) / 4, 128, 0, stream>>>(A, Wg_packed, Wg_scale, Wu_packed, Wu_scale, C, M, N, K);
    } else if (M <= 4) {
        k_mxfp4_gate_up_swiglu_vec<4, 4><<<(N + 3) / 4, 128, 0, stream>>>(A, Wg_packed, Wg_scale, Wu_packed, Wu_scale, C, M, N, K);
    } else if (M <= 6) {
        k_mxfp4_gate_up_swiglu_vec<6, 4><<<(N + 3) / 4, 128, 0, stream>>>(A, Wg_packed, Wg_scale, Wu_packed, Wu_scale, C, M, N, K);
    } else {
        for (int m0 = 0; m0 < M; m0 += 6) {
            const int mc = (M - m0 < 6) ? (M - m0) : 6;
            k_mxfp4_gate_up_swiglu_vec<6, 4><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m0 * K, Wg_packed, Wg_scale, Wu_packed, Wu_scale, C + (int64_t)m0 * N, mc, N, K);
        }
    }
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val);
}

// ---- Prism Hadamard input transform: y = H_block(signs .* x) (Sylvester-Walsh-Hadamard, normalized) ----
template <typename InT, typename OutT>
__global__ void k_hadamard_transform(const InT* __restrict__ x, OutT* __restrict__ out,
                                     int M, int K, int block, const float* __restrict__ signs) {
    const int nblk = K / block;
    const int rb = blockIdx.x;
    if (rb >= M * nblk) return;
    const int row = rb / nblk;
    const int bi  = rb - row * nblk;
    const size_t base = (size_t)row * (size_t)K + (size_t)bi * (size_t)block;
    __shared__ float s[1024];
    if (block >= 32 && (block & 31) == 0 && (blockDim.x & 31) == 0) {
        const int warp_id = threadIdx.x >> 5;
        const int lane    = threadIdx.x & 31;
        const int nwarps  = blockDim.x >> 5;
        const int nsub    = block >> 5;
        for (int sub = warp_id; sub < nsub; sub += nwarps) {
            const int pos = (sub << 5) + lane;
            float v;
            if constexpr (sizeof(InT) == 2) v = nc_bf16_to_f32_dev(x[base + pos]);
            else v = x[base + pos];
            if (signs) v *= signs[(size_t)bi * (size_t)block + (size_t)pos];
            #pragma unroll
            for (int len = 1; len < 32; len <<= 1) {
                const float o = __shfl_xor_sync(0xFFFFFFFFu, v, len);
                v = (lane & len) ? (o - v) : (v + o);
            }
            s[pos] = v;
        }
        __syncthreads();
        const int half = block >> 1;
        for (int len = 32; len < block; len <<= 1) {
            const int mask = ~(len - 1);
            for (int idx = threadIdx.x; idx < half; idx += blockDim.x) {
                const int i = idx + (idx & mask);
                const float u = s[i];
                const float v = s[i + len];
                s[i]       = u + v;
                s[i + len] = u - v;
            }
            __syncthreads();
        }
    } else {
        for (int i = threadIdx.x; i < block; i += blockDim.x) {
            float v;
            if constexpr (sizeof(InT) == 2) v = nc_bf16_to_f32_dev(x[base + i]);
            else v = x[base + i];
            if (signs) v *= signs[(size_t)bi * (size_t)block + (size_t)i];
            s[i] = v;
        }
        __syncthreads();
        for (int len = 1; len < block; len <<= 1) {
            const int half = block >> 1;
            for (int idx = threadIdx.x; idx < half; idx += blockDim.x) {
                const int i = idx + (idx / len) * len;
                const float u = s[i];
                const float v = s[i + len];
                s[i]       = u + v;
                s[i + len] = u - v;
            }
            __syncthreads();
        }
    }
    const float scale = rsqrtf((float)block);
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        const float v = s[i] * scale;
        if constexpr (sizeof(OutT) == 2) out[base + i] = nc_f32_to_bf16_dev(v);
        else out[base + i] = v;
    }
}

void nc_hadamard_transform_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int M, int K,
                                int block_size, const float* d_signs, cudaStream_t stream) {
    if (!x || !out || M <= 0 || K <= 0 || block_size <= 1 || block_size > 1024 || (K % block_size) != 0) return;
    const int nblk = K / block_size;
    const int grid = M * nblk;
    const int threads = (block_size < 256) ? ((block_size + 31) & ~31) : 256;
    k_hadamard_transform<__nv_bfloat16, __nv_bfloat16><<<grid, threads, 0, stream>>>(
        x, out, M, K, block_size, d_signs);
}

void nc_hadamard_transform_f32_inplace(float* x, int M, int K, int block_size,
                                       const float* d_signs, cudaStream_t stream) {
    if (!x || M <= 0 || K <= 0 || block_size <= 1 || block_size > 1024 || (K % block_size) != 0) return;
    const int nblk = K / block_size;
    const int grid = M * nblk;
    const int threads = (block_size < 256) ? ((block_size + 31) & ~31) : 256;
    k_hadamard_transform<float, float><<<grid, threads, 0, stream>>>(
        x, x, M, K, block_size, d_signs);
}


// ---- Native BF16 routed experts (standalone MTP GGUF BF16 variant) ----
__global__ void __launch_bounds__(128, 4) k_bf16_moe_w1_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int n_tasks, int L, int I, float clamp_scale) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= I) return;
    const int tok = tok_idx[task];
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w1_ptrs[task]) + (size_t)row * L;
    const __nv_bfloat16* xr = latent_in + (size_t)tok * L;
    float acc = 0.0f;
    for (int k = lane; k < L; k += 32) {
        acc = fmaf(nc_bf16_to_f32_dev(wr[k]), nc_bf16_to_f32_dev(xr[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        inter_out[(size_t)task * I + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, 1.0f / clamp_scale));
    }
}

__global__ void __launch_bounds__(128, 4) k_bf16_moe_w2_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int n_tasks, int L, int I) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= L) return;
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(w2_ptrs[task]) + (size_t)row * I;
    const __nv_bfloat16* xr = inter_in + (size_t)task * I;
    float acc = 0.0f;
    for (int k = lane; k < I; k += 32) {
        acc = fmaf(nc_bf16_to_f32_dev(wr[k]), nc_bf16_to_f32_dev(xr[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const int tok = tok_idx[task];
        atomicAdd(&latent_accum[(size_t)tok * L + row], acc * weights[task]);
    }
}

__global__ void __launch_bounds__(128, 4) k_bf16_moe_w1_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int n_groups, int L, int I, float clamp_scale) {
    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= I) return;
    const GpuExpertGroup grp = groups[g];
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(grp.w1_packed) + (size_t)row * L;
    const int cnt = grp.count;
    for (int m = 0; m < cnt; ++m) {
        const int tok = group_tok_ids[grp.tok_offset + m];
        const __nv_bfloat16* xr = latent_in + (size_t)tok * L;
        float acc = 0.0f;
        for (int k = lane; k < L; k += 32) {
            acc = fmaf(nc_bf16_to_f32_dev(wr[k]), nc_bf16_to_f32_dev(xr[k]), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            inter_out[(size_t)(grp.tok_offset + m) * I + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, 1.0f / clamp_scale));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_bf16_moe_w2_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int n_groups, int L, int I) {
    const int g = blockIdx.y;
    if (g >= n_groups) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= L) return;
    const GpuExpertGroup grp = groups[g];
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(grp.w2_packed) + (size_t)row * I;
    const int cnt = grp.count;
    for (int m = 0; m < cnt; ++m) {
        const __nv_bfloat16* xr = inter_in + (size_t)(grp.tok_offset + m) * I;
        float acc = 0.0f;
        for (int k = lane; k < I; k += 32) {
            acc = fmaf(nc_bf16_to_f32_dev(wr[k]), nc_bf16_to_f32_dev(xr[k]), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            const int tok = group_tok_ids[grp.tok_offset + m];
            atomicAdd(&latent_accum[(size_t)tok * L + row], acc * group_weights[grp.tok_offset + m]);
        }
    }
}

void nc_bf16_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 3) / 4, n_tasks);
    k_bf16_moe_w1_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, clamp_scale);
    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_bf16_moe_w2_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim);
}

void nc_bf16_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    dim3 g1((inter_dim + 3) / 4, n_groups);
    k_bf16_moe_w1_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch, n_groups, latent_dim, inter_dim, clamp_scale);
    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_bf16_moe_w2_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum, n_groups, latent_dim, inter_dim);
}

}  // namespace strata::nemochonk
