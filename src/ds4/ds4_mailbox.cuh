// src/ds4/ds4_mailbox.cuh - Single-submission GPU-CPU pinned-memory lock-free mailbox with scaled FP16 output cells.
// Eliminates host cudaStreamSynchronize across MoE layers (CUDA-Graph-safe) and halves CPU->GPU expert output
// transfer bytes via scaled FP16 (AVX2+F16C pack on CPU, __half22float2 unpack on GPU; per-token scale prevents
// FP16 overflow/underflow on extreme outlier activations).
//
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
// Protocol design inspired by LocalMaxxer (Copyright (c) 2026 LocalMaxxer, MIT License —
// https://github.com/LocalMaxxer/LocalMaxxer): ds_wait.comp / ds_say.comp / cells FP16 ring buffer.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ds4_exl3_stream.cuh"

namespace maya::ds4::mbox {

constexpr int kMaxLayers = 64;
constexpr int kMaxWin = 16;
constexpr int kMaxPicks = 8;
constexpr int kCellRing = 128;

// Pinned host-mapped control + routing descriptor for one layer step.
struct alignas(64) MailLayer {
    unsigned seq;                      // GPU stamps seq after writing x_f16 & picks; CPU spins on seq
    unsigned done_seq;                 // CPU stamps seq after writing FP16 expert sum to cell_idx
    unsigned layer_id;
    unsigned n_tok;
    unsigned n_miss;
    unsigned cell_idx;                 // index into CellRing [0 .. kCellRing-1]
    unsigned tok_mask;                 // bitmask of tokens receiving non-zero CPU output
    unsigned pad;
    float tok_scale[kMaxWin];          // per-token FP16 dequant scale (prevents overflow/underflow)
    int exp_id[kMaxWin * kMaxPicks];   // routed missed expert IDs
    float exp_w[kMaxWin * kMaxPicks];  // routed weights
};

struct alignas(64) CellHeader {
    unsigned seq;
    unsigned layer_id;
    unsigned tok_mask;
    unsigned n_tok;
};

struct MailboxState {
    MailLayer* layers = nullptr;       // [kRing] pinned host-mapped
    CellHeader* cell_hdr = nullptr;    // optional [kCellRing] pinned host-mapped
    uint16_t* cell_f16 = nullptr;      // [kRing][kMaxWin][dim] pinned host-mapped FP16 outputs
    unsigned* doom = nullptr;          // [4] pinned watchdog flag (0 = ok, >0 = timeout trip)
    int dim = 0;
    bool ready = false;
};

// GPU kernel: publishes token activations (packed to FP16 for 2x lower PCIe D2H) and stamps MailLayer::seq.
__global__ void __launch_bounds__(256)
mailbox_publish_f16_kernel(const float* __restrict__ x_dev, uint16_t* __restrict__ x_pin_f16,
                           MailLayer* __restrict__ ml, unsigned seq, int n_tok, int dim,
                           unsigned* __restrict__ cnt) {
    const size_t total2 = ((size_t) n_tok * (size_t) dim) >> 1;
    const float2* s2 = (const float2*) x_dev;
    __half2* d2 = (__half2*) x_pin_f16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total2;
         i += (size_t) gridDim.x * blockDim.x) {
        d2[i] = __float22half2_rn(s2[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            *cnt = 0u;
            __threadfence_system();
            *(volatile unsigned*) &ml->seq = seq;
            __threadfence_system();
        }
    }
}

// Kernel 1 (single-block wait): polls MailLayer::done_seq on host-mapped memory with WaitClock + nap().
// Separating wait from add across a stream kernel boundary guarantees L1/L2 coherency across all SMs
// when reading host-pinned cell_f16 on Ampere (sm_86) and Blackwell (sm_120).
__global__ void __launch_bounds__(32)
mailbox_wait_seq_kernel(const MailLayer* __restrict__ ml, unsigned seq, unsigned* __restrict__ doom,
                        unsigned long long wait_ns) {
    if (threadIdx.x == 0) {
        const volatile MailLayer* vml = (const volatile MailLayer*) ml;
        x3s::WaitClock wc(wait_ns);
        for (unsigned long long it = 0; vml->done_seq != seq; ++it) {
            if (*(volatile unsigned*) doom != 0u || wc.expired(it)) {
                *(volatile unsigned*) doom = seq;
                __threadfence_system();
                break;
            }
            x3s::nap();
        }
        __threadfence_system();
    }
}

// Kernel 2: unpacks scaled FP16 CPU expert sums from pinned host cell_f16 (2x smaller PCIe reads than FP32)
// and adds them into GPU residual `out_dev`.
__global__ void __launch_bounds__(256)
mailbox_add_f16_kernel(const MailLayer* __restrict__ ml, const uint16_t* __restrict__ cell_f16,
                       float* __restrict__ out_dev, int dim, const unsigned* __restrict__ doom) {
    pdl_wait();
    pdl_trigger();
    const int t = (int) blockIdx.y;
    __shared__ unsigned s_cell;
    __shared__ float s_scale;
    __shared__ int s_active;
    if (threadIdx.x == 0) {
        const volatile MailLayer* vml = (const volatile MailLayer*) ml;
        const unsigned mask = vml->tok_mask;
        s_active = (*(const volatile unsigned*) doom == 0u && ((mask >> t) & 1u) != 0u) ? 1 : 0;
        s_cell = vml->cell_idx % (unsigned) kCellRing;
        s_scale = vml->tok_scale[t];
    }
    __syncthreads();
    if (!s_active) return;

    const size_t dim2 = (size_t) dim >> 1;
    const uint16_t* cell_base = cell_f16 + ((size_t) s_cell * (size_t) kMaxWin + (size_t) t) * (size_t) dim;
    const uint32_t* src32 = (const uint32_t*) cell_base;
    float2* dst2 = (float2*) (out_dev + (size_t) t * (size_t) dim);
    const float sc = s_scale;
    for (size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x; j < dim2;
         j += (size_t) gridDim.x * blockDim.x) {
        const uint32_t raw = *(const volatile uint32_t*) (src32 + j);
        const __half2 hv = *reinterpret_cast<const __half2*>(&raw);
        const float2 addv = __half22float2(hv);
        float2 cur = dst2[j];
        cur.x = __fadd_rn(cur.x, addv.x * sc);
        cur.y = __fadd_rn(cur.y, addv.y * sc);
        dst2[j] = cur;
    }
}

inline void mailbox_wait_add_f16(const MailLayer* ml, const uint16_t* cell_f16, float* out_dev,
                                 unsigned seq, int n_tok, int dim, unsigned* /*dflag*/,
                                 unsigned* doom, cudaStream_t s, int /*blocks*/ = 16,
                                 unsigned long long wait_ns = x3s::kWaitNs) {
    graphs::Dyn dyn;
    raw_launch(mailbox_wait_seq_kernel, 1, 32, 0, s, ml, seq, doom, wait_ns);
    const int gx = std::max(1, ((dim / 2) + 255) / 256);
    pdl_launch(mailbox_add_f16_kernel, dim3(gx, n_tok), 256, 0, s, ml, cell_f16, out_dev, dim, doom);
}

}  // namespace maya::ds4::mbox
