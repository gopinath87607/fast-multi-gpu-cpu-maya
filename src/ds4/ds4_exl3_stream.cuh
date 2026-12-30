// src/ds4/ds4_exl3_stream.cuh - opt-in PP=4 EXL3 decode streaming (DS4_EXL3_STREAM=1):
// The owning GPU pulls a share of its layer's missed EXL3 experts from the already-pinned
// host-RAM blob (l.hh[e][0], NH=1 contiguous layout matching l.lay) into a small VRAM staging
// buffer via SM uint4 loads (no CUDA API calls from the CPU service thread, zero deadlock risk),
// writes their device addresses into the window plan before moe_win_group, and runs them with
// the resident VRAM experts while the CPU lane computes the remaining misses in parallel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ds4_pdl.cuh"

namespace maya::ds4::x3s {

constexpr int kEnt = 16 * 8;   // kWin x kPicks
constexpr int kSlots = 8;      // max streamed experts per layer window
constexpr int kFlagCnt = 1;    // df[0]: broadcast pull seq; df[1]: done block counter
constexpr int kFlagTot = 2;
constexpr unsigned long long kWaitNs = 5000000000ull;

struct Pull {
    unsigned seq;
    unsigned done;
    unsigned dma_done;
    unsigned n;
    unsigned copy;   // 1: copy into vram staging slots; 0: write host-mapped ptr in place
    unsigned pf_n;   // [0 .. pf_n) already prefetched into dst[sl] (skip SM copy)
    unsigned long long src[kSlots];
    unsigned long long dst[kSlots]; // optional explicit VRAM device ptr per slot (0 -> vram + sl * stride)
    unsigned bytes[kSlots];
    unsigned pad[kSlots];
    signed char ent[kEnt];
    unsigned long long t_beg;
    unsigned long long t_end;
};

__device__ __forceinline__ unsigned long long clk_ns() {
#if !defined(MAYA_USE_HIP)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__GFX11__) || defined(__GFX12__)
    return (unsigned long long) wall_clock64() * 10ull;
#else
    return 0ull;
#endif
}

struct WaitClock {
    unsigned long long prev;
    unsigned long long elapsed;
    unsigned long long max_polls;
    unsigned long long wait_ns;

    __device__ __forceinline__ explicit WaitClock(unsigned long long w_ns)
        : prev(clk_ns()), elapsed(0ull), max_polls(w_ns / 256ull + 1ull), wait_ns(w_ns) {}

    __device__ __forceinline__ bool expired(unsigned long long it,
                                            unsigned long long* t_out = nullptr) {
        const unsigned long long t = clk_ns();
        if (t_out != nullptr) *t_out = t;
        // Ignore backward clock steps and single-poll forward jumps (>=500ms per ~1us nap).
        if (t > prev) {
            const unsigned long long dt = t - prev;
            if (dt < 500000000ull) elapsed += dt;
        }
        prev = t;
        return elapsed > wait_ns || it > max_polls;
    }
};

__device__ __forceinline__ void record_owner_dbg(unsigned* bad, unsigned seq, unsigned got,
                                                 unsigned long long elapsed, unsigned long long t,
                                                 unsigned long long it) {
    unsigned long long* dbg = (unsigned long long*) (bad + 8);
    dbg[0] = (unsigned long long) seq;
    dbg[1] = (unsigned long long) got;
    dbg[2] = elapsed;
    dbg[3] = t;
    dbg[4] = it;
}

__device__ __forceinline__ void nap() {
#if defined(MAYA_USE_HIP)
    __builtin_amdgcn_s_sleep(4);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
}

__global__ void __launch_bounds__(256) fetch_win_kernel(Pull* ring, int ring_n, unsigned seq,
                                                        unsigned* dflag, uint8_t* vram,
                                                        size_t stride, unsigned long long* wplan,
                                                        unsigned long long* oplan,
                                                        int went, unsigned* bad,
                                                        unsigned long long wait_ns) {
    __shared__ unsigned long long s_src[kSlots];
    __shared__ unsigned long long s_dst[kSlots];
    __shared__ unsigned s_bytes[kSlots];
    __shared__ unsigned s_n;
    __shared__ unsigned s_copy;
    __shared__ unsigned s_pf_n;
    __shared__ int s_ok;

    const int tid = threadIdx.x;
    Pull* p = ring + (seq % (unsigned) ring_n);
    volatile Pull* vp = (volatile Pull*) p;
    volatile unsigned* df = dflag;

    if (tid == 0) {
        s_ok = 1;
        if (blockIdx.x == 0) {
            WaitClock wc(wait_ns);
            for (unsigned long long it = 0; vp->seq != seq; ++it) {
                unsigned long long t = 0ull;
                if (wc.expired(it, &t)) {
                    s_ok = 0;
                    if (*bad == 0u) {
                        record_owner_dbg(bad, seq, vp->seq, wc.elapsed, t, it);
                        printf("ds4: fetch_win TIMEOUT expect=%u got=%u n=%u df0=%u elapsed=%llu t=%llu it=%llu\n",
                               seq, vp->seq, vp->n, df[0], wc.elapsed, t, it);
                    }
                    *(volatile unsigned*) bad = 1u;
                    __threadfence_system();
                    df[0] = ~seq;
                    __threadfence();
                    break;
                }
                nap();
            }
            if (s_ok) {
                __threadfence_system();
                vp->t_beg = clk_ns();
                df[0] = seq;
                __threadfence();
            }
        } else {
            while (df[0] != seq && df[0] != ~seq) nap();
            __threadfence();
            if (df[0] != seq) s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) {
        if (blockIdx.x == 0 && oplan != nullptr) {
            for (int e = tid; e < went; e += blockDim.x) oplan[e] = 0ull;
        }
        return;
    }

    if (tid == 0) {
        s_n = vp->n;
        s_copy = vp->copy;
        s_pf_n = vp->pf_n;
    }
    if (tid < kSlots) {
        s_src[tid] = vp->src[tid];
        s_dst[tid] = vp->dst[tid];
        s_bytes[tid] = vp->bytes[tid];
    }
    __syncthreads();

    const unsigned n = s_n <= (unsigned) kSlots ? s_n : (unsigned) kSlots;
    const unsigned pf_n = s_pf_n <= n ? s_pf_n : n;
    if (s_copy != 0u) {
        for (unsigned i = pf_n; i < n; ++i) {
            if (s_src[i] == 0ull || s_bytes[i] == 0u) continue;
            const uint4* src = (const uint4*) s_src[i];
            uint4* dst = (uint4*) (s_dst[i] != 0ull ? s_dst[i] : (unsigned long long) (vram + (size_t) i * stride));
            const size_t n16 = ((size_t) s_bytes[i] + 15u) >> 4;
            const size_t gid = (size_t) blockIdx.x * blockDim.x + tid;
            const size_t gstr = (size_t) gridDim.x * blockDim.x;
            size_t j = gid;
            // Four independent 16-byte loads in flight per thread: a single load per loop is latency-bound over PCIe.
            for (; j + 3 * gstr < n16; j += 4 * gstr) {
                const uint4 a = src[j], b = src[j + gstr], c = src[j + 2 * gstr], d = src[j + 3 * gstr];
                dst[j] = a;
                dst[j + gstr] = b;
                dst[j + 2 * gstr] = c;
                dst[j + 3 * gstr] = d;
            }
            for (; j < n16; j += gstr) dst[j] = src[j];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&dflag[kFlagCnt], 1u) == gridDim.x - 1) {
            dflag[kFlagCnt] = 0u;
            vp->t_end = clk_ns();
            __threadfence_system();
            vp->done = seq;
            __threadfence_system();
        }
    }
    if (blockIdx.x == 0) {
        if (oplan != nullptr) {
            for (int e = tid; e < went; e += blockDim.x) {
                unsigned long long ptr = 0ull;
                if (n > 0u) {
                    const int sl = (int) vp->ent[e];
                    if (sl >= 0 && sl < (int) n && (s_dst[sl] != 0ull || s_src[sl] != 0ull)) {
                        ptr = s_dst[sl] != 0ull
                                  ? s_dst[sl]
                                  : (s_copy != 0u ? (unsigned long long) (vram + (size_t) sl * stride) : s_src[sl]);
                        wplan[e] = ptr;
                    }
                }
                oplan[e] = ptr;
            }
        } else if (n > 0u) {
            for (int e = tid; e < went; e += blockDim.x) {
                const int sl = (int) vp->ent[e];
                if (sl >= 0 && sl < (int) n && (s_dst[sl] != 0ull || s_src[sl] != 0ull)) {
                    wplan[e] = s_dst[sl] != 0ull
                                   ? s_dst[sl]
                                   : (s_copy != 0u ? (unsigned long long) (vram + (size_t) sl * stride) : s_src[sl]);
                }
            }
        }
    }
}

inline void fetch_win(Pull* ring, int ring_n, unsigned seq, unsigned* dflag, uint8_t* vram,
                      size_t stride, unsigned long long* wplan, int T, int blocks,
                      unsigned* bad, cudaStream_t s, unsigned long long* oplan = nullptr,
                      unsigned long long wait_ns = kWaitNs) {
    graphs::Dyn dyn;
    raw_launch(fetch_win_kernel, blocks, 256, 0, s, ring, ring_n, seq, dflag, vram, stride,
               wplan, oplan, T * 8, bad, wait_ns);
}

// Lock-free enqueue-stream peer protocol for DS4_EXL3_STREAM=2:
// forward_layer enqueues peer_pull_ring -> moe_win_group -> win_experts -> peer_push_ring on each
// idle peer GPU's non-blocking stream (single-threaded CUDA API submission, zero deadlocks).
// serve_lane fills PeerPull[seq % kRing] (pure host memory writes + release fence) BEFORE running
// cpu_experts, and waits on *hdone == seq after cpu_experts finishes.
constexpr int kPeerSlots = 4;  // max streamed experts per peer GPU per layer window
constexpr int kPeerSegs = 12;  // max host segments per expert (3 matrices x up to NH=4 NUMA parts)

struct PeerPull {
    unsigned seq;
    unsigned dma_done;
    unsigned n_ex;
    unsigned bytes;
    unsigned T;
    unsigned n_seg;                                // <=1: contiguous src[slot]; >1: segmented NH>1 GGUF
    unsigned long long src[kPeerSlots];
    unsigned long long seg_src[kPeerSlots][kPeerSegs];
    unsigned seg_dst_off[kPeerSegs];
    unsigned seg_bytes[kPeerSegs];
    unsigned long long plan_h[kEnt];
    float rw_h[kEnt];
    const float* x_host;
    float tok_scale[16];                           // per-token FP16 dequant scale (DS4_EXL3_STREAM_FP16=1)
    unsigned long long t_beg;
    unsigned long long t_end;
};

__global__ void __launch_bounds__(256) peer_pull_ring_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                             unsigned* dflag, uint8_t* pvram,
                                                             size_t stride, float* x_dev,
                                                             int D, int max_dim,
                                                             unsigned long long* plan_dev,
                                                             float* rw_dev, unsigned* bad,
                                                             unsigned long long wait_ns) {
    __shared__ unsigned long long s_src[kPeerSlots];
    __shared__ unsigned long long s_seg_src[kPeerSegs];
    __shared__ unsigned s_seg_dst[kPeerSegs];
    __shared__ unsigned s_seg_bytes[kPeerSegs];
    __shared__ unsigned s_n, s_bytes, s_T, s_n_seg;
    __shared__ const float* s_x;
    __shared__ int s_ok;

    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    volatile unsigned* df = dflag;

    if (tid == 0) {
        s_ok = 1;
        if (blockIdx.x == 0) {
            WaitClock wc(wait_ns);
            for (unsigned long long it = 0; vp->seq != seq; ++it) {
                if (wc.expired(it)) {
                    s_ok = 0;
                    if (*bad == 0u)
                        *(volatile unsigned*) bad = (seq << 16) | (vp->seq & 0xFFFFu) | 0x80000000u;
                    __threadfence_system();
                    df[0] = ~seq;
                    __threadfence();
                    break;
                }
                nap();
            }
            if (s_ok) {
                __threadfence_system();
                vp->t_beg = clk_ns();
                df[0] = seq;
                __threadfence();
            }
        } else {
            while (df[0] != seq && df[0] != ~seq) nap();
            __threadfence();
            if (df[0] != seq) s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    if (tid == 0) {
        s_n = vp->n_ex;
        s_bytes = vp->bytes;
        s_T = vp->T;
        const unsigned ns = vp->n_seg;
        s_n_seg = ns <= (unsigned) kPeerSegs ? ns : (unsigned) kPeerSegs;
        for (int i = 0; i < kPeerSlots; ++i) s_src[i] = vp->src[i];
        s_x = (const float*) vp->x_host;
    }
    if (tid < kPeerSegs) {
        s_seg_dst[tid] = vp->seg_dst_off[tid];
        s_seg_bytes[tid] = vp->seg_bytes[tid];
    }
    __syncthreads();

    const size_t gid = (size_t) blockIdx.x * blockDim.x + tid;
    const size_t gstr = (size_t) gridDim.x * blockDim.x;
    const size_t ne = (size_t) s_T * 8u;
    if (s_n == 0u) {
        for (size_t j = gid; j < ne; j += gstr) plan_dev[j] = 0ull;
        return;
    }
    if (s_n_seg > 1u) {
        // Segmented NH>1 GGUF SM-pull: assemble 3 matrices x NH NUMA halves straight into contiguous peer VRAM
        for (unsigned i = 0; i < s_n && i < (unsigned) kPeerSlots; ++i) {
            if (tid < (int) s_n_seg) s_seg_src[tid] = vp->seg_src[i][tid];
            __syncthreads();
            uint8_t* dst_base = pvram + (size_t) i * stride;
            for (unsigned g = 0; g < s_n_seg; ++g) {
                const unsigned long long sp = s_seg_src[g];
                const unsigned sb = s_seg_bytes[g];
                if (sp == 0ull || sb == 0u) continue;
                const uint4* s4 = (const uint4*) sp;
                uint4* d4 = (uint4*) (dst_base + (size_t) s_seg_dst[g]);
                const size_t n16 = (size_t) sb >> 4;
                size_t j = gid;
                for (; j + 3 * gstr < n16; j += 4 * gstr) {
                    const uint4 a = s4[j], b = s4[j + gstr], c = s4[j + 2 * gstr], d = s4[j + 3 * gstr];
                    d4[j] = a;
                    d4[j + gstr] = b;
                    d4[j + 2 * gstr] = c;
                    d4[j + 3 * gstr] = d;
                }
                for (; j < n16; j += gstr) d4[j] = s4[j];
            }
            __syncthreads();
        }
    } else {
        for (unsigned i = 0; i < s_n && i < (unsigned) kPeerSlots; ++i) {
            if (s_src[i] == 0ull || s_bytes == 0u) continue;
            const uint4* s4 = (const uint4*) s_src[i];
            uint4* d4 = (uint4*) (pvram + (size_t) i * stride);
            const size_t n16 = ((size_t) s_bytes + 15u) >> 4;
            size_t j = gid;
            for (; j + 3 * gstr < n16; j += 4 * gstr) {
                const uint4 a = s4[j], b = s4[j + gstr], c = s4[j + 2 * gstr], d = s4[j + 3 * gstr];
                d4[j] = a;
                d4[j + gstr] = b;
                d4[j + 2 * gstr] = c;
                d4[j + 3 * gstr] = d;
            }
            for (; j < n16; j += gstr) d4[j] = s4[j];
        }
    }
    if (s_x != nullptr) {
        const size_t d4n = (size_t) D >> 2;
        for (unsigned t = 0; t < s_T; ++t) {
            const float4* sx = (const float4*) (s_x + (size_t) t * (size_t) max_dim);
            float4* dx = (float4*) (x_dev + (size_t) t * (size_t) D);
            for (size_t j = gid; j < d4n; j += gstr) dx[j] = sx[j];
        }
    }
    for (size_t j = gid; j < ne; j += gstr) {
        plan_dev[j] = vp->plan_h[j];
        rw_dev[j] = vp->rw_h[j];
    }
}

__global__ void __launch_bounds__(256) peer_push_ring_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                             const float* out_dev, float* out_pin,
                                                             int D, unsigned* hdone, unsigned* cnt) {
    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    const unsigned n_ex = vp->n_ex;
    const unsigned T = vp->T;
    if (n_ex > 0u) {
        const size_t n4 = ((size_t) T * (size_t) D) >> 2;
        const float4* s4 = (const float4*) out_dev;
        float4* d4 = (float4*) out_pin;
        for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < n4;
             j += (size_t) gridDim.x * blockDim.x) {
            d4[j] = s4[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            *cnt = 0u;
            vp->t_end = clk_ns();
            __threadfence_system();
            *(volatile unsigned*) hdone = seq;
            __threadfence_system();
        }
    }
}

// FP16 peer writeback variant (DS4_EXL3_STREAM_FP16=1): packs FP32 expert outputs into FP16 (half PCIe writeback bytes)
// with per-token dynamic outlier scaling (prevents FP16 >65504 overflow to +-Inf / NaN).
__global__ void __launch_bounds__(256) peer_push_ring_f16_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                                 const float* out_dev, uint16_t* out_pin_f16,
                                                                 int D, unsigned* hdone, unsigned* cnt) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    const unsigned n_ex = vp->n_ex;
    const unsigned T = vp->T;
    if (n_ex > 0u) {
        const size_t dim2 = (size_t) D >> 1;
        for (int t = (int) blockIdx.x; t < (int) T; t += (int) gridDim.x) {
            const float2* s2 = (const float2*) (out_dev + (size_t) t * (size_t) D);
            __half2* d2 = (__half2*) (out_pin_f16 + (size_t) t * (size_t) D);
            float lm = 0.0f;
            for (size_t j = (size_t) tid; j < dim2; j += (size_t) blockDim.x) {
                const float2 v = s2[j];
                lm = fmaxf(lm, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            s_max[tid] = lm;
            __syncthreads();
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) s_max[tid] = fmaxf(s_max[tid], s_max[tid + off]);
                __syncthreads();
            }
            const float amax = s_max[0];
            const float inv_sc = amax > 16384.0f ? (16384.0f / amax) : 1.0f;
            if (tid == 0 && t < 16) vp->tok_scale[t] = (inv_sc < 1.0f) ? (amax / 16384.0f) : 1.0f;
            if (inv_sc == 1.0f) {
                for (size_t j = (size_t) tid; j < dim2; j += (size_t) blockDim.x)
                    d2[j] = __float22half2_rn(s2[j]);
            } else {
                for (size_t j = (size_t) tid; j < dim2; j += (size_t) blockDim.x) {
                    const float2 v = s2[j];
                    d2[j] = __float22half2_rn(make_float2(v.x * inv_sc, v.y * inv_sc));
                }
            }
            __syncthreads();
        }
    } else if (blockIdx.x == 0 && tid < (int) T && tid < 16) {
        vp->tok_scale[tid] = 1.0f;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            *cnt = 0u;
            vp->t_end = clk_ns();
            __threadfence_system();
            *(volatile unsigned*) hdone = seq;
            __threadfence_system();
        }
    }
}

// 1-thread stamp queued on the Copy Engine stream right after cudaMemcpyAsync H2D completes.
// __threadfence_system() guarantees VRAM writes and dma_done are visible to the compute stream.
__global__ void __launch_bounds__(32) stamp_done_kernel(unsigned* flag, unsigned seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
        __threadfence_system();
    }
}

// CE-DMA owner wait kernel (DS4_EXL3_STREAM_CE=1|3 or pure prefetch): waits for serve_lane's seq and, if n > 0,
// waits for dma_done, then writes VRAM slot pointers into wplan (and optional oplan for split-pass overlap).
__global__ void __launch_bounds__(256) fetch_wait_dma_kernel(Pull* ring, int ring_n, unsigned seq,
                                                             uint8_t* vram, size_t stride,
                                                             unsigned long long* wplan,
                                                             unsigned long long* oplan, int went,
                                                             unsigned* bad,
                                                             unsigned long long wait_ns) {
    __shared__ unsigned s_n;
    __shared__ int s_ok;
    const int tid = threadIdx.x;
    Pull* p = ring + (seq % (unsigned) ring_n);
    volatile Pull* vp = (volatile Pull*) p;
    if (tid == 0) {
        s_ok = 1;
        WaitClock wc(wait_ns);
        for (unsigned long long it = 0; vp->seq != seq; ++it) {
            unsigned long long t = 0ull;
            if (wc.expired(it, &t)) {
                s_ok = 0;
                if (*bad == 0u) {
                    record_owner_dbg(bad, seq, vp->seq, wc.elapsed, t, it);
                    printf("ds4: fetch_wait_dma seq TIMEOUT expect=%u got=%u dma=%u elapsed=%llu t=%llu it=%llu\n",
                           seq, vp->seq, vp->dma_done, wc.elapsed, t, it);
                    *(volatile unsigned*) bad = 1u;
                }
                break;
            }
            nap();
        }
        if (s_ok) {
            __threadfence_system();
            s_n = vp->n;
            if (s_n > 0u) {
                vp->t_beg = clk_ns();
                WaitClock wcd(wait_ns);
                for (unsigned long long it = 0; vp->dma_done != seq; ++it) {
                    if (vp->dma_done == ~seq) {
                        s_ok = 0;
                        if (*bad == 0u) *(volatile unsigned*) bad = 2u;
                        break;
                    }
                    unsigned long long t = 0ull;
                    if (wcd.expired(it, &t)) {
                        s_ok = 0;
                        if (*bad == 0u) {
                            record_owner_dbg(bad, seq, vp->dma_done, wcd.elapsed, t, it);
                            printf("ds4: fetch_wait_dma dma TIMEOUT expect=%u got_dma=%u elapsed=%llu t=%llu it=%llu\n",
                                   seq, vp->dma_done, wcd.elapsed, t, it);
                            *(volatile unsigned*) bad = 3u;
                        }
                        break;
                    }
                    nap();
                }
                if (s_ok) {
                    __threadfence_system();
                    vp->t_end = clk_ns();
                    vp->done = seq;
                    __threadfence_system();
                }
            }
        }
    }
    __syncthreads();
    if (!s_ok || s_n == 0u) {
        if (oplan != nullptr) {
            for (int e = tid; e < went; e += blockDim.x) oplan[e] = 0ull;
        }
        return;
    }
    const unsigned n = s_n <= (unsigned) kSlots ? s_n : (unsigned) kSlots;
    for (int e = tid; e < went; e += blockDim.x) {
        unsigned long long ptr = 0ull;
        const int sl = (int) vp->ent[e];
        if (sl >= 0 && sl < (int) n && (vp->dst[sl] != 0ull || vp->src[sl] != 0ull)) {
            ptr = vp->dst[sl] != 0ull ? vp->dst[sl] : (unsigned long long) (vram + (size_t) sl * stride);
            wplan[e] = ptr;
        }
        if (oplan != nullptr) oplan[e] = ptr;
    }
}

inline void fetch_wait_dma(Pull* ring, int ring_n, unsigned seq, uint8_t* vram, size_t stride,
                           unsigned long long* wplan, int T, unsigned* bad, cudaStream_t s,
                           unsigned long long* oplan = nullptr,
                           unsigned long long wait_ns = kWaitNs) {
    graphs::Dyn dyn;
    raw_launch(fetch_wait_dma_kernel, 1, 256, 0, s, ring, ring_n, seq, vram, stride, wplan, oplan, T * 8,
               bad, wait_ns);
}

// CE-DMA peer wait kernel (DS4_EXL3_STREAM_CE=1|2): overlaps copying x_host/plan_h/rw_h on SMs
// with hardware Copy Engine cudaMemcpyAsync pulling the expert blobs into pvram.
__global__ void __launch_bounds__(256) peer_wait_dma_kernel(PeerPull* ring, int ring_n, unsigned seq,
                                                            float* x_dev, int D, int max_dim,
                                                            unsigned long long* plan_dev,
                                                            float* rw_dev, unsigned* bad,
                                                            unsigned long long wait_ns) {
    __shared__ unsigned s_n, s_T;
    __shared__ const float* s_x;
    __shared__ int s_ok;
    const int tid = threadIdx.x;
    PeerPull* p = ring + (seq % (unsigned) ring_n);
    volatile PeerPull* vp = (volatile PeerPull*) p;
    if (tid == 0) {
        s_ok = 1;
        WaitClock wc(wait_ns);
        for (unsigned long long it = 0; vp->seq != seq; ++it) {
            unsigned long long t = 0ull;
            if (wc.expired(it, &t)) {
                s_ok = 0;
                if (*bad == 0u) {
                    printf("ds4: peer_wait_dma seq TIMEOUT expect=%u got=%u dma=%u elapsed=%llu t=%llu it=%llu\n",
                           seq, vp->seq, vp->dma_done, wc.elapsed, t, it);
                    *(volatile unsigned*) bad = (seq << 16) | (vp->seq & 0xFFFFu) | 0x80000000u;
                }
                break;
            }
            nap();
        }
        if (s_ok) {
            __threadfence_system();
            s_n = vp->n_ex;
            s_T = vp->T;
            s_x = (const float*) vp->x_host;
        }
    }
    __syncthreads();
    if (!s_ok) return;
    const size_t ne = (size_t) s_T * 8u;
    if (s_n == 0u) {
        for (size_t j = tid; j < ne; j += blockDim.x) plan_dev[j] = 0ull;
        return;
    }
    // Copy x_host, plan_h, rw_h WHILE Copy Engine pulls the large expert blobs in parallel
    if (s_x != nullptr) {
        const size_t d4n = (size_t) D >> 2;
        for (unsigned t = 0; t < s_T; ++t) {
            const float4* sx = (const float4*) (s_x + (size_t) t * (size_t) max_dim);
            float4* dx = (float4*) (x_dev + (size_t) t * (size_t) D);
            for (size_t j = tid; j < d4n; j += blockDim.x) dx[j] = sx[j];
        }
    }
    for (size_t j = tid; j < ne; j += blockDim.x) {
        plan_dev[j] = vp->plan_h[j];
        rw_dev[j] = vp->rw_h[j];
    }
    __syncthreads();
    if (tid == 0) {
        WaitClock wcd(wait_ns);
        for (unsigned long long it = 0; vp->dma_done != seq; ++it) {
            if (vp->dma_done == ~seq) {
                s_ok = 0;
                if (*bad == 0u) *(volatile unsigned*) bad = 0x40000000u | (seq & 0xFFFFu);
                break;
            }
            unsigned long long t = 0ull;
            if (wcd.expired(it, &t)) {
                s_ok = 0;
                if (*bad == 0u) {
                    printf("ds4: peer_wait_dma dma TIMEOUT expect=%u got_dma=%u elapsed=%llu t=%llu it=%llu\n",
                           seq, vp->dma_done, wcd.elapsed, t, it);
                    *(volatile unsigned*) bad = 0x20000000u | (seq & 0xFFFFu);
                }
                break;
            }
            nap();
        }
        if (s_ok) {
            __threadfence_system();
            vp->t_beg = clk_ns();
        }
    }
    __syncthreads();
    if (!s_ok) {
        for (size_t j = tid; j < ne; j += blockDim.x) plan_dev[j] = 0ull;
    }
}

}  // namespace maya::ds4::x3s
