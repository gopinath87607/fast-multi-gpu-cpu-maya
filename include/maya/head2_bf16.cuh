// include/maya/head2_bf16.cuh - Certified Two-Plane Lossless 12.25 bpw BF16 Output Head (head2 / pack12).
//
// Splits any BF16 matrix [N, K] (K % 32 == 0) with ZERO precision loss (0 ULP, verified on pack):
//   - Plane H (8.25 bpw): per weight byte = sign(1) | hi_mant(3) | exp_delta(4), plus 1 shared exponent byte / 32 cols.
//   - Plane L (4.00 bpw): per weight low mantissa nibble (2 cols/byte).
//   - CSR exceptions: exact (col << 16 | bf16_bits) for rare weights with exp < 5 or exp_delta > 14 (zeros omitted).
//
// Two-pass certified greedy/candidate selection (head2_select_argmax / head2_select_cands):
//   Pass 1 reads ONLY Plane H (8.25 bpw, L2::evict_first, ~48% less VRAM traffic than BF16) to compute a mathematically
//   proven upper bound U_r >= exact_logit_r for every vocab row.
//   Pass 2 exact-rescores ONLY rows with U_r >= e* + delta - eps using Plane H + L + CSR.
//   Guarantees the exact same argmax / candidate set as full BF16 while saving ~23% LM-head VRAM!
//
// Inspired by NimbleChonk core/kernels/gpu/head2.{h,cpp} (BSD-3-Clause, hamb1y / Straull).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#else
#include <cuda_runtime_api.h>
#endif

namespace maya::head2 {

struct Head2HostPack {
    int rows = 0;
    int cols = 0;
    size_t hb = 0;             // Plane H row stride in bytes: aligned16(cols + cols/32)
    size_t lb = 0;             // Plane L row stride in bytes: aligned16(cols / 2)
    std::vector<uint8_t> H;    // [rows * hb]
    std::vector<uint8_t> L;    // [rows * lb]
    std::vector<uint32_t> rowptr;  // [rows + 1]
    std::vector<uint32_t> ent;     // [n_exc]: (col << 16) | bf16_bits
    size_t n_exc = 0;
    int max_exc = 0;
};

struct Head2DeviceMat {
    int rows = 0;
    int cols = 0;
    size_t hb = 0;
    size_t lb = 0;
    uint8_t* d_H = nullptr;
    uint8_t* d_L = nullptr;
    uint32_t* d_rowptr = nullptr;
    uint32_t* d_ent = nullptr;
    size_t n_exc = 0;
    int max_exc = 0;
    size_t vram_bytes = 0;
    int dev_id = -1;

    // Reusable per-device scratch for certified two-pass select
    float* d_U = nullptr;          // [rows] coarse upper bounds
    uint64_t* d_part = nullptr;    // [n_blocks] partial maxima (order_u32(U) << 32 | ~row)
    uint32_t* d_cand_ids = nullptr;// [cap_cands]
    float* d_cand_vals = nullptr;  // [cap_cands]
    uint32_t* d_meta = nullptr;    // [8]: {star_row, star_bits, cand_count, status, best_row, best_bits, 0, 0}
    int n_part = 0;
    int cap_cands = 4096;

    bool valid() const { return d_H != nullptr && rows > 0 && cols > 0; }
};

// CPU lossless packer + self-verification (0-bit error verified on every weight).
bool pack_bf16_host(const uint16_t* bf16_weights, int rows, int cols, Head2HostPack& out, std::string* err = nullptr);

// CPU bit-exact unpack (for verification & unit tests).
void unpack_bf16_host(const Head2HostPack& pack, uint16_t* out_bf16);

// CPU reference coarse upper bound + exact rescore (for unit testing the mathematical proof without requiring a GPU).
void cpu_full_dot_f32(const Head2HostPack& pack, const float* x, float* out_logits);
bool cpu_select_argmax(const Head2HostPack& pack, const float* x, int& out_row, float& out_val,
                       int* out_rescored = nullptr);

// GPU upload / release.
bool upload_device(const Head2HostPack& pack, int dev_id, Head2DeviceMat& dst, std::string* err = nullptr);
bool upload_bf16_device(const uint16_t* host_bf16, int rows, int cols, int dev_id, Head2DeviceMat& dst,
                        std::string* err = nullptr);
void release_device(Head2DeviceMat& mat);

// GPU exact full pass (H + L + CSR, 12.25 bpw, L2::evict_first) for FP32 inputs [M, cols] -> FP32 logits [M, rows].
void launch_full_f32(const Head2DeviceMat& mat, const float* d_x, float* d_logits, int M, int limit_rows,
                     cudaStream_t stream);

// GPU exact full pass for BF16 inputs [M, cols] -> FP32 logits [M, rows] (NemoChonk output_w path).
void launch_full_bf16(const Head2DeviceMat& mat, const uint16_t* d_x_bf16, float* d_logits, int M, int limit_rows,
                      cudaStream_t stream);

// GPU certified two-pass exact argmax (M=1, Plane H coarse UB + exact H+L+CSR rescore).
// Writes exact argmax token ID to d_out_id and exact logit to d_out_val. Automatically falls back to full pass if
// candidate count exceeds cap_cands or non-finite inputs appear (100% certified exact!).
void launch_certified_argmax_f32(const Head2DeviceMat& mat, const float* d_x, int32_t* d_out_id, float* d_out_val,
                                 cudaStream_t stream);
void launch_certified_argmax_bf16(const Head2DeviceMat& mat, const uint16_t* d_x_bf16, int32_t* d_out_id,
                                  float* d_out_val, cudaStream_t stream);

}  // namespace maya::head2
