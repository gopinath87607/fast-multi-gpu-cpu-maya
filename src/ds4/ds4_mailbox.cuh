// src/ds4/ds4_mailbox.cuh - Single-submission GPU-CPU pinned-memory lock-free mailbox with FP16 output cells.
// Eliminates per-layer cudaStreamSynchronize across MoE layers (enabling CUDA Graph capture around CPU-offloaded
// MoE layers) and halves CPU->GPU expert output transfer bytes via FP16 (F16C on CPU, __half22float2 on GPU).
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
    MailLayer* layers = nullptr;       // [kMaxLayers] pinned host-mapped
    CellHeader* cell_hdr = nullptr;    // [kCellRing] pinned host-mapped
    uint16_t* cell_f16 = nullptr;      // [kCellRing][kMaxWin][dim] pinned host-mapped FP16 outputs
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

// GPU kernel: polls MailLayer::done_seq (single-submission wait, zero host sync, CUDA-Graph-safe)
// and unpacks+adds the CPU's FP16 cell output directly into GPU residual `out_dev`.
__global__ void __launch_bounds__(256)
mailbox_wait_add_f16_kernel(const MailLayer* __restrict__ ml, const uint16_t* __restrict__ cell_f16,
                            float* __restrict__ out_dev, unsigned seq, int n_tok, int dim,
                            unsigned* __restrict__ dflag, unsigned* __restrict__ doom,
                            unsigned long long wait_ns) {
    __shared__ int s_ok;
    __shared__ unsigned s_cell;
    __shared__ unsigned s_mask;
    const int tid = threadIdx.x;
    const volatile MailLayer* vml = (const volatile MailLayer*) ml;
    volatile unsigned* df = dflag;

    if (tid == 0) {
        s_ok = 1;
        if (blockIdx.x == 0) {
            x3s::WaitClock wc(wait_ns);
            for (unsigned long long it = 0; vml->done_seq != seq; ++it) {
                if (*(volatile unsigned*) doom != 0u || wc.expired(it)) {
                    s_ok = 0;
                    *(volatile unsigned*) doom = seq;
                    __threadfence_system();
                    df[0] = ~seq;
                    __threadfence();
                    break;
                }
                x3s::nap();
            }
            if (s_ok) {
                __threadfence_system();
                df[0] = seq;
                __threadfence();
            }
        } else {
            while (df[0] != seq && df[0] != ~seq) x3s::nap();
            __threadfence();
            if (df[0] != seq) s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    if (tid == 0) {
        s_cell = vml->cell_idx % (unsigned) kCellRing;
        s_mask = vml->tok_mask;
    }
    __syncthreads();
    if (s_mask == 0u) return;

    const size_t dim2 = (size_t) dim >> 1;
    const uint16_t* cell_base = cell_f16 + (size_t) s_cell * (size_t) kMaxWin * (size_t) dim;
    for (int t = 0; t < n_tok; ++t) {
        if (!((s_mask >> t) & 1u)) continue;
        const __half2* src2 = (const __half2*) (cell_base + (size_t) t * (size_t) dim);
        float2* dst2 = (float2*) (out_dev + (size_t) t * (size_t) dim);
        for (size_t j = (size_t) blockIdx.x * blockDim.x + tid; j < dim2;
             j += (size_t) gridDim.x * blockDim.x) {
            const float2 addv = __half22float2(src2[j]);
            float2 cur = dst2[j];
            cur.x += addv.x;
            cur.y += addv.y;
            dst2[j] = cur;
        }
    }
}

inline void mailbox_wait_add_f16(const MailLayer* ml, const uint16_t* cell_f16, float* out_dev,
                                 unsigned seq, int n_tok, int dim, unsigned* dflag,
                                 unsigned* doom, cudaStream_t s, int blocks = 16,
                                 unsigned long long wait_ns = x3s::kWaitNs) {
    graphs::Dyn dyn;
    raw_launch(mailbox_wait_add_f16_kernel, blocks, 256, 0, s, ml, cell_f16, out_dev, seq, n_tok,
               dim, dflag, doom, wait_ns);
}

}  // namespace maya::ds4::mbox
