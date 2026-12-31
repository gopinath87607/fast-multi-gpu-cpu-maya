// engine/src/nemochonk/nc_gguf.hpp - Clean-room multi-shard GGUF v2/v3 reader & K-quant geometry/dequant helpers.
// Strictly zero llama.cpp / zero external library dependencies. Thread-safe POSIX pread() / portable fallback.
#pragma once

#include "nc_t3_grid.hpp"
#include "nc_direct_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// Unified quantization type across BOTH Safetensors (BF16/FP8/MXFP4_OCP/S*_K) and GGUF (F32/F16/Q*_K/Q8_0/MXFP4_BLK).
enum class NcQuantType : uint8_t {
    BF16      = 0,
    FP8_B32   = 1,
    F32       = 2,
    F16       = 3,
    Q8_0      = 4,   // 32 elems, 34 B
    Q3_K      = 5,   // 256 elems, 110 B
    Q4_K      = 6,   // 256 elems, 144 B
    Q5_K      = 7,   // 256 elems, 176 B
    Q6_K      = 8,   // 256 elems, 210 B
    MXFP4_OCP = 9,   // Safetensors split OCP MXFP4: packed[K/2] (interleaved lo/hi) + e8m0[K/32]
    MXFP4_BLK = 10,  // GGUF type 39: 32 elems, 17 B (1B UE8M0 + 16B split lo=0..15 / hi=16..31)
    S4_K      = 11,  // Strata S4_K (256 elems, 134 B, fwht64)
    S3_K      = 12,  // Strata S3_K (256 elems, 102 B, fwht64)
    S2_K      = 13,  // Strata S2_K (256 elems, 70 B, fwht64)
    U27_1     = 14,  // TernaryNet GGUF type 66: 27-level dense, 128 elems, 80 B (fp16 block scale)
    T3_2      = 15,  // TernaryNet GGUF type 67: ternary expert stack, 512 elems, 108 B (grid scale per 128)
    U9_2      = 16,  // TernaryNet GGUF type 73: 9-level expert stack, 256 elems, 106 B (grid scale per 128)
    T3_2_D    = 17,  // Internal host/expert decoded T3_2: 512 elems, 144 B (4 float scales + 2-bit codes)
    U9_2_D    = 18,  // Internal host/expert decoded U9_2: 256 elems, 136 B (2 float scales + 4-bit codes)
    NVFP4_B16 = 19,  // RHT-128 Blackwell NVFP4: E2M1 nibbles [N,K/2] + FP8 E4M3 scales [N,K/16] + tensor_scale
    UNKNOWN   = 255
};

inline bool nc_qtype_from_gguf(uint32_t gid, NcQuantType& out) noexcept {
    switch (gid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        case 66: out = NcQuantType::U27_1;     return true;
        case 67: out = NcQuantType::T3_2;      return true;
        case 73: out = NcQuantType::U9_2;      return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

inline const char* nc_qtype_name(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::BF16:      return "BF16";
        case NcQuantType::FP8_B32:   return "FP8_B32";
        case NcQuantType::F32:       return "F32";
        case NcQuantType::F16:       return "F16";
        case NcQuantType::Q8_0:      return "Q8_0";
        case NcQuantType::Q3_K:      return "Q3_K";
        case NcQuantType::Q4_K:      return "Q4_K";
        case NcQuantType::Q5_K:      return "Q5_K";
        case NcQuantType::Q6_K:      return "Q6_K";
        case NcQuantType::MXFP4_OCP: return "MXFP4";
        case NcQuantType::MXFP4_BLK: return "MXFP4_BLK";
        case NcQuantType::S4_K:      return "S4_K";
        case NcQuantType::S3_K:      return "S3_K";
        case NcQuantType::S2_K:      return "S2_K";
        case NcQuantType::U27_1:     return "U27_1";
        case NcQuantType::T3_2:      return "T3_2";
        case NcQuantType::U9_2:      return "U9_2";
        case NcQuantType::T3_2_D:    return "T3_2_D";
        case NcQuantType::U9_2_D:    return "U9_2_D";
        case NcQuantType::NVFP4_B16: return "NVFP4_B16";
        default:                     return "UNKNOWN";
    }
}

inline int nc_qtype_block_elems(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 1;
        case NcQuantType::FP8_B32:
        case NcQuantType::Q8_0:
        case NcQuantType::MXFP4_OCP:
        case NcQuantType::MXFP4_BLK: return 32;
        case NcQuantType::Q3_K:
        case NcQuantType::Q4_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q6_K:
        case NcQuantType::S4_K:
        case NcQuantType::S3_K:
        case NcQuantType::S2_K:
        case NcQuantType::U9_2:      return 256;
        case NcQuantType::U27_1:     return 128;
        case NcQuantType::T3_2:      return 512;
        case NcQuantType::U9_2_D:    return 256;
        case NcQuantType::T3_2_D:    return 512;
        case NcQuantType::NVFP4_B16: return 16;
        default:                     return 0;
    }
}

inline size_t nc_qtype_block_bytes(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:       return 4;
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 2;
        case NcQuantType::FP8_B32:   return 33;   // 32B FP8 + 1B UE8M0
        case NcQuantType::Q8_0:      return 34;
        case NcQuantType::Q3_K:      return 110;
        case NcQuantType::Q4_K:      return 144;
        case NcQuantType::Q5_K:      return 176;
        case NcQuantType::Q6_K:      return 210;
        case NcQuantType::MXFP4_OCP: return 17;   // 16B packed + 1B UE8M0
        case NcQuantType::MXFP4_BLK: return 17;   // 1B UE8M0 + 16B split lo/hi
        case NcQuantType::S4_K:      return 134;
        case NcQuantType::S3_K:      return 102;
        case NcQuantType::S2_K:      return 70;
        case NcQuantType::U27_1:     return 80;
        case NcQuantType::T3_2:      return 108;
        case NcQuantType::U9_2:      return 106;
        case NcQuantType::T3_2_D:    return 144;  // 4 fp32 scales (folded row scale) + 128 B packed 2-bit codes
        case NcQuantType::U9_2_D:    return 136;  // 2 fp32 scales (folded row scale) + 128 B packed 4-bit codes
        case NcQuantType::NVFP4_B16: return 9;    // 8B E2M1 packed + 1B FP8 E4M3 scale
        default:                     return 0;
    }
}

inline size_t nc_qtype_row_bytes(NcQuantType qt, int64_t K) noexcept {
    const int be = nc_qtype_block_elems(qt);
    const size_t bb = nc_qtype_block_bytes(qt);
    if (be <= 0 || bb == 0 || (K % be) != 0) return 0;
    return (size_t)(K / be) * bb;
}

inline bool nc_qtype_is_kquant(NcQuantType qt) noexcept {
    return qt == NcQuantType::Q8_0 || qt == NcQuantType::Q3_K ||
           qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K ||
           qt == NcQuantType::Q6_K || qt == NcQuantType::U27_1 ||
           qt == NcQuantType::T3_2 || qt == NcQuantType::U9_2 ||
           qt == NcQuantType::T3_2_D || qt == NcQuantType::U9_2_D;
}

inline bool nc_qtype_is_sk(NcQuantType qt) noexcept {
    return qt == NcQuantType::S4_K || qt == NcQuantType::S3_K || qt == NcQuantType::S2_K;
}

// ---- Scalar IEEE FP16 / BF16 / UE8M0 / K-quant reference dequant helpers (CPU embedding lookup + small weights + tests) ----
namespace nc_dq {

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            // subnormal
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --shift; }
            mm &= 0x03FFu;
            u = s | ((uint32_t)(shift + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t u = (uint32_t)e << 23;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void dequant_q8_0_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    for (int i = 0; i < 32; ++i) out[i] = (float)(int8_t)b[2 + i] * d;
}

inline void dequant_q4_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g,     sc, sc0, m0);
        get_scale_min_k4(2 * g + 1, sc, sc1, m1);
        const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            const uint8_t v = qs[32 * g + l];
            out[64 * g + l]      = d0 * (float)(v & 15u) - n0;
            out[64 * g + 32 + l] = d1 * (float)(v >> 4)  - n1;
        }
    }
}

inline void dequant_q5_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g,     sc, sc0, m0);
        get_scale_min_k4(2 * g + 1, sc, sc1, m1);
        const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            const uint8_t v = qs[32 * g + l];
            const int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
            const int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
            out[64 * g + l]      = d0 * (float)q0 - n0;
            out[64 * g + 32 + l] = d1 * (float)q1 - n1;
        }
    }
}

inline void dequant_q6_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = fp16_to_f32(rd_u16(b + 208));
    for (int n = 0; n < 2; ++n) {
        const uint8_t* qln = ql + 64 * n;
        const uint8_t* qhn = qh + 32 * n;
        const int8_t*  scn = sc + 8 * n;
        float* y = out + 128 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q1 = (int)((qln[l] & 0x0Fu)      | (((qhn[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((qln[l] >> 4)         | (((qhn[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
            y[l +  0] = d * (float)scn[is + 0] * (float)q1;
            y[l + 32] = d * (float)scn[is + 2] * (float)q2;
            y[l + 64] = d * (float)scn[is + 4] * (float)q3;
            y[l + 96] = d * (float)scn[is + 6] * (float)q4;
        }
    }
}

inline void dequant_q3_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* hm = b;
    const uint8_t* qs = b + 32;
    const uint8_t* sc = b + 96;
    const float d = fp16_to_f32(rd_u16(b + 108));
    int u[16];
    for (int t = 0; t < 16; ++t) {
        const int lo4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
        const int hi2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        u[t] = lo4 + 16 * hi2;
    }
    for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                const int hb = (hm[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : (lo - 4);
                out[e] = d * (float)(u[e >> 4] - 32) * (float)q;
            }
        }
    }
}

// TernaryNet T3_2/U9_2/U27_1 shared trit-packed part layout (a 28-byte T3_1-style block's qs/qh).
// A byte of n trits t = code + 1 (digit 0 most significant) stores ceil(256 q / 3^n); digit j is
// ((b * 3^j) & 255) * 3 >> 8. Weight 32c + 4i + k (chunk c, int i, lane k): i <= 4: qs[4c+k]
// digit i; i = 5, 6: qs[16+2c], qs[17+2c] digit k; i = 7: k = 0,1: qs[16+2c+k] digit 4;
// k = 2,3: qh[c/2] digit 2(c%2)+k-2.
inline int nc_trit_digit(int b, int n) noexcept {
    static constexpr int pw[5] = {1, 3, 9, 27, 81};
    return (((b * pw[n]) & 0xFF) * 3) >> 8;
}

inline void nc_trit_part_chunk(const uint8_t* qs, const uint8_t* qh, int c, int* t) noexcept {
    const uint8_t* w = qs + 4 * c;
    const int x0 = qs[16 + 2 * c];
    const int x1 = qs[17 + 2 * c];
    const int sh = qh[c >> 1];
    const int p  = 2 * (c & 1);
    for (int i = 0; i < 5; ++i) {
        for (int k = 0; k < 4; ++k) t[4 * i + k] = nc_trit_digit(w[k], i);
    }
    for (int k = 0; k < 4; ++k) {
        t[20 + k] = nc_trit_digit(x0, k);
        t[24 + k] = nc_trit_digit(x1, k);
    }
    t[28] = nc_trit_digit(x0, 4);
    t[29] = nc_trit_digit(x1, 4);
    t[30] = nc_trit_digit(sh, p);
    t[31] = nc_trit_digit(sh, p + 1);
}

inline void dequant_u27_1_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const uint8_t* qha = b + 2;   // part a (weight 9)
    const uint8_t* qsa = b + 4;
    const uint8_t* qsb = b + 28;  // part b (weight 3)
    const uint8_t* qhb = b + 52;
    const uint8_t* qhc = b + 54;  // part c (weight 1)
    const uint8_t* qsc = b + 56;
    for (int c = 0; c < 4; ++c) {
        int ta[32], tb[32], tc[32];
        nc_trit_part_chunk(qsa, qha, c, ta);
        nc_trit_part_chunk(qsb, qhb, c, tb);
        nc_trit_part_chunk(qsc, qhc, c, tc);
        for (int r = 0; r < 32; ++r) {
            out[32 * c + r] = (float)(9 * ta[r] + 3 * tb[r] + tc[r] - 13) * d;
        }
    }
}

inline void dequant_t3_2_block(const uint8_t* b, float* out) noexcept {
    for (int s = 0; s < 4; ++s) {
        const float d = nc_t3_2_grid[b[s]];
        const uint8_t* qh = b + 4 + 2 * s;
        const uint8_t* qs = b + 12 + 24 * s;
        for (int c = 0; c < 4; ++c) {
            int t[32];
            nc_trit_part_chunk(qs, qh, c, t);
            for (int r = 0; r < 32; ++r) {
                out[128 * s + 32 * c + r] = (float)(t[r] - 1) * d;
            }
        }
    }
}

inline void dequant_u9_2_block(const uint8_t* b, float* out) noexcept {
    for (int s = 0; s < 2; ++s) {
        const float d = nc_t3_2_grid[b[s]];
        const uint8_t* sub = b + 2 + 52 * s;
        const uint8_t* qha = sub + 0;
        const uint8_t* qsa = sub + 2;
        const uint8_t* qsb = sub + 26;
        const uint8_t* qhb = sub + 50;
        for (int c = 0; c < 4; ++c) {
            int ta[32], tb[32];
            nc_trit_part_chunk(qsa, qha, c, ta);
            nc_trit_part_chunk(qsb, qhb, c, tb);
            for (int r = 0; r < 32; ++r) {
                out[128 * s + 32 * c + r] = (float)(3 * ta[r] + tb[r] - 4) * d;
            }
        }
    }
}

inline void dequant_mxfp4_blk(const uint8_t* b, float* out) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const float sc = e8m0_to_f32(b[0]);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[1 + j];
        out[j]      = sc * kLut[v & 0x0Fu];
        out[j + 16] = sc * kLut[v >> 4];
    }
}

inline bool dequant_row_f32(NcQuantType qt, const uint8_t* src, float* dst, int64_t K) noexcept {
    switch (qt) {
        case NcQuantType::F32:
            std::memcpy(dst, src, (size_t)K * 4);
            return true;
        case NcQuantType::F16:
            for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::BF16:
            for (int64_t i = 0; i < K; ++i) dst[i] = bf16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::Q8_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q8_0_block(src + b * 34, dst + b * 32);
            return true;
        case NcQuantType::Q4_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q4_k_block(src + b * 144, dst + b * 256);
            return true;
        case NcQuantType::Q5_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q5_k_block(src + b * 176, dst + b * 256);
            return true;
        case NcQuantType::Q6_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q6_k_block(src + b * 210, dst + b * 256);
            return true;
        case NcQuantType::Q3_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q3_k_block(src + b * 110, dst + b * 256);
            return true;
        case NcQuantType::MXFP4_BLK:
            for (int64_t b = 0; b < K / 32; ++b) dequant_mxfp4_blk(src + b * 17, dst + b * 32);
            return true;
        case NcQuantType::U27_1:
            for (int64_t b = 0; b < K / 128; ++b) dequant_u27_1_block(src + b * 80, dst + b * 128);
            return true;
        case NcQuantType::T3_2:
            for (int64_t b = 0; b < K / 512; ++b) dequant_t3_2_block(src + b * 108, dst + b * 512);
            return true;
        case NcQuantType::U9_2:
            for (int64_t b = 0; b < K / 256; ++b) dequant_u9_2_block(src + b * 106, dst + b * 256);
            return true;
        default:
            return false;
    }
}

// Convert GGUF type-39 MXFP4 blocks (17B: e + split lo[0..15]/hi[16..31]) to OCP MXFP4 (packed interleaved + separate UE8M0)
inline void convert_mxfp4_blk_to_ocp(const uint8_t* src, uint8_t* dst_packed, uint8_t* dst_scale,
                                     int64_t rows, int64_t K) noexcept {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + r * nb * 17;
        uint8_t* prow = dst_packed + r * (K / 2);
        uint8_t* erow = dst_scale + r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + b * 17;
            erow[b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) {
                nib[j]      = blk[1 + j] & 0x0Fu;
                nib[j + 16] = blk[1 + j] >> 4;
            }
            uint8_t* pb = prow + b * 16;
            for (int j = 0; j < 16; ++j) {
                pb[j] = (uint8_t)((nib[2 * j] & 0x0Fu) | ((nib[2 * j + 1] & 0x0Fu) << 4));
            }
        }
    }
}

}  // namespace nc_dq

// ---- Clean-room Multi-Shard GGUF v2/v3 Reader ----
struct GgufMetaVal {
    uint32_t type = 0;      // 0..12
    uint32_t elem_type = 0; // when type == 9 (array)
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<int64_t>     arr_i64;
    std::vector<double>      arr_f64;
    std::vector<std::string> arr_str;

    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type == 0 || type == 2 || type == 4 || type == 10) return (int64_t)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return i64;
        if (type == 6 || type == 12) return (int64_t)f64;
        if (type == 7) return b ? 1 : 0;
        return def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (type == 6 || type == 12) return f64;
        if (type == 0 || type == 2 || type == 4 || type == 10) return (double)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return (double)i64;
        return def;
    }
    bool as_bool(bool def = false) const noexcept {
        if (type == 7) return b;
        return as_i64(def ? 1 : 0) != 0;
    }
};

struct GgufTensorInfo {
    int shard_idx = 0;
    uint32_t gguf_type = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    std::vector<int64_t> dims; // GGUF order: dims[0] is fastest (K for 2D/3D weights), dims[1]=N, dims[2]=E
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

class NcGgufDir {
public:
    NcGgufDir() = default;
    ~NcGgufDir() { close(); }

    NcGgufDir(const NcGgufDir&) = delete;
    NcGgufDir& operator=(const NcGgufDir&) = delete;

    void close() {
#ifndef _WIN32
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
#endif
        fds_.clear();
        shard_sizes_.clear();
        shard_odirect_.clear();
        shard_paths_.clear();
        meta_.clear();
        tensors_.clear();
    }

    static bool is_gguf_path(const std::string& path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) return true;
        }
        if (fs::is_directory(path, ec)) {
            if (fs::exists(fs::path(path) / "params.json", ec)) return false;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto fn = entry.path().filename().string();
                if (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) return true;
            }
        }
        return false;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string seed_file;

        if (fs::is_directory(path, ec)) {
            std::vector<std::string> found;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto p = entry.path().string();
                if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                    found.push_back(p);
                }
            }
            std::sort(found.begin(), found.end());
            if (found.empty()) {
                err = "no .gguf files found in directory: " + path;
                return false;
            }
            seed_file = found[0];
        } else if (fs::is_regular_file(path, ec)) {
            seed_file = path;
        } else {
            err = "GGUF path does not exist: " + path;
            return false;
        }

        // Resolve multi-shard pattern `-NNNNN-of-MMMMM.gguf` (any shard -> shard 1..M in order)
        std::vector<std::string> shards;
        {
            const std::string tag = "-of-";
            size_t at = seed_file.rfind(tag);
            bool is_split = false;
            int n_shards = 1;
            if (at != std::string::npos && at >= 6 && seed_file[at - 6] == '-' &&
                seed_file.size() == at + 4 + 5 + 5 &&
                seed_file.compare(at + 9, 5, ".gguf") == 0) {
                bool digits_ok = true;
                int no = 0, n = 0;
                for (size_t i = 0; i < 5; ++i) {
                    char a = seed_file[at - 5 + i], b = seed_file[at + 4 + i];
                    if (a < '0' || a > '9' || b < '0' || b > '9') { digits_ok = false; break; }
                    no = no * 10 + (a - '0');
                    n  = n  * 10 + (b - '0');
                }
                if (digits_ok && n >= 1 && no >= 1 && no <= n) {
                    is_split = true;
                    n_shards = n;
                }
            }
            if (is_split) {
                for (int i = 1; i <= n_shards; ++i) {
                    char num[32];
                    std::snprintf(num, sizeof(num), "%05d", i);
                    std::string sp = seed_file;
                    sp.replace(at - 5, 5, num);
                    if (!fs::is_regular_file(sp, ec)) {
                        err = "missing GGUF shard " + std::to_string(i) + " of " + std::to_string(n_shards) + ": " + sp;
                        return false;
                    }
                    shards.push_back(std::move(sp));
                }
            } else {
                shards.push_back(seed_file);
            }
        }

        shard_paths_ = std::move(shards);
        fds_.assign(shard_paths_.size(), -1);
        shard_sizes_.assign(shard_paths_.size(), 0);
        shard_odirect_.assign(shard_paths_.size(), 0);
        const bool want_odirect = []() {
            const char* e = std::getenv("STRATA_NC_ODIRECT");
            return e != nullptr && std::atoi(e) != 0;
        }();
        for (size_t si = 0; si < shard_paths_.size(); ++si) {
            if (!parse_shard((int)si, shard_paths_[si], err)) {
                close();
                return false;
            }
            std::error_code sz_ec;
            uint64_t fsz = fs::file_size(shard_paths_[si], sz_ec);
            if (!sz_ec) shard_sizes_[si] = fsz;
#ifndef _WIN32
            bool is_od = false;
            int fd = nc_open_ro_maybe_direct(shard_paths_[si], want_odirect, is_od);
            if (fd < 0) {
                err = "failed to open GGUF shard for pread: " + shard_paths_[si];
                close();
                return false;
            }
            shard_odirect_[si] = is_od ? 1 : 0;
            fds_[si] = fd;
#endif
        }
        return true;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const GgufTensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const GgufMetaVal* get_meta(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }

    // Thread-safe exact byte read from any tensor (or sub-slice at byte_off)
    bool read_slice(const std::string& name, uint64_t byte_off, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (byte_off + nbytes > ti.nbytes) {
            err = "GGUF read_slice out of bounds for " + name + " (" +
                  std::to_string(byte_off + nbytes) + " > " + std::to_string(ti.nbytes) + ")";
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset + byte_off, dst, nbytes, err);
    }

    bool read_tensor(const std::string& name, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (nbytes != ti.nbytes) {
            err = "GGUF tensor byte-size mismatch for " + name + ": expected " +
                  std::to_string(nbytes) + ", got " + std::to_string(ti.nbytes);
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset, dst, nbytes, err);
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        int64_t total = 1;
        for (int64_t d : ti.dims) total *= d;
        out.resize((size_t)total);
        if (ti.qtype == NcQuantType::F32) {
            return read_raw(ti.shard_idx, ti.file_offset, out.data(), (size_t)total * 4, err);
        }
        std::vector<uint8_t> raw((size_t)ti.nbytes);
        if (!read_raw(ti.shard_idx, ti.file_offset, raw.data(), raw.size(), err)) return false;
        int64_t K = ti.dims.empty() ? total : ti.dims[0];
        int64_t rows = (K > 0) ? (total / K) : 1;
        size_t rb = nc_qtype_row_bytes(ti.qtype, K);
        if (rb == 0) { err = "unsupported GGUF dequant type for " + name; return false; }
        for (int64_t r = 0; r < rows; ++r) {
            if (!nc_dq::dequant_row_f32(ti.qtype, raw.data() + (size_t)r * rb, out.data() + (size_t)r * K, K)) {
                err = "failed dequant_row_f32 for " + name;
                return false;
            }
        }
        return true;
    }

private:
    std::vector<std::string> shard_paths_;
    std::vector<int> fds_;
    std::vector<uint64_t> shard_sizes_;
    std::vector<uint8_t> shard_odirect_;
    std::unordered_map<std::string, GgufMetaVal> meta_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;

    bool read_raw(int shard_idx, uint64_t offset, void* dst, size_t nbytes, std::string& err) const {
        if (shard_idx < 0 || shard_idx >= (int)shard_paths_.size()) {
            err = "invalid GGUF shard index";
            return false;
        }
#ifndef _WIN32
        int fd = fds_[(size_t)shard_idx];
        const bool is_od = ((size_t)shard_idx < shard_odirect_.size()) && (shard_odirect_[(size_t)shard_idx] != 0);
        const uint64_t fsz = ((size_t)shard_idx < shard_sizes_.size()) ? shard_sizes_[(size_t)shard_idx] : 0ULL;
        if (!nc_direct_pread_aligned(fd, fsz, offset, dst, nbytes, is_od, err)) {
            err = "GGUF shard " + shard_paths_[(size_t)shard_idx] + ": " + err;
            return false;
        }
        return true;
#else
        std::ifstream ifs(shard_paths_[(size_t)shard_idx], std::ios::binary);
        if (!ifs) { err = "open failed: " + shard_paths_[(size_t)shard_idx]; return false; }
        ifs.seekg((std::streamoff)offset);
        ifs.read(static_cast<char*>(dst), (std::streamsize)nbytes);
        if (!ifs) { err = "read failed: " + shard_paths_[(size_t)shard_idx]; return false; }
        return true;
#endif
    }

    template <typename T>
    static bool rd_pod(std::ifstream& ifs, T& out) {
        return (bool)ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
    }

    static bool rd_str(std::ifstream& ifs, std::string& out) {
        uint64_t n = 0;
        if (!rd_pod(ifs, n)) return false;
        if (n > (1ULL << 28)) return false;
        out.resize((size_t)n);
        if (n > 0 && !ifs.read(out.data(), (std::streamsize)n)) return false;
        return true;
    }

    static bool skip_or_read_scalar(std::ifstream& ifs, uint32_t vt, GgufMetaVal& v, bool keep) {
        if (keep) v.type = vt;
        switch (vt) {
            case 0: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 1: { int8_t   x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 2: { uint16_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 3: { int16_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 4: { uint32_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 5: { int32_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 6: { float    x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            case 7: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.b = (x != 0); return true; }
            case 8: { std::string s; if (!rd_str(ifs, s)) return false; if (keep) v.str = std::move(s); return true; }
            case 10:{ uint64_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 11:{ int64_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 12:{ double   x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            default: return false;
        }
    }

    static bool read_meta_val(std::ifstream& ifs, uint32_t vt, GgufMetaVal& out, bool keep_large_arrays) {
        out.type = vt;
        if (vt != 9) return skip_or_read_scalar(ifs, vt, out, true);
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_pod(ifs, et) || !rd_pod(ifs, cnt)) return false;
        out.elem_type = et;
        const bool keep = keep_large_arrays || cnt <= 4096;
        if (et == 8) {
            if (keep) out.arr_str.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                std::string s;
                if (!rd_str(ifs, s)) return false;
                if (keep) out.arr_str.push_back(std::move(s));
            }
            return true;
        }
        if (et == 6 || et == 12) {
            if (keep) out.arr_f64.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal elem;
                if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
                if (keep) out.arr_f64.push_back(elem.f64);
            }
            return true;
        }
        if (et == 9) {
            // nested arrays (rare)
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal sub;
                if (!read_meta_val(ifs, 9, sub, false)) return false;
            }
            return true;
        }
        if (keep) out.arr_i64.reserve((size_t)cnt);
        for (uint64_t i = 0; i < cnt; ++i) {
            GgufMetaVal elem;
            if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
            if (keep) out.arr_i64.push_back(elem.as_i64());
        }
        return true;
    }

    bool parse_shard(int shard_idx, const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "cannot open GGUF file: " + path; return false; }

        char magic[4] = {};
        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!ifs.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "invalid GGUF magic in " + path;
            return false;
        }
        if (!rd_pod(ifs, version) || (version != 2 && version != 3)) {
            err = "unsupported GGUF version " + std::to_string(version) + " in " + path;
            return false;
        }
        if (!rd_pod(ifs, n_tensors) || !rd_pod(ifs, n_kv)) {
            err = "truncated GGUF header in " + path;
            return false;
        }

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(ifs, key) || !rd_pod(ifs, vt)) {
                err = "truncated GGUF KV entry in " + path;
                return false;
            }
            // Keep tokenizer tokens & types in full; skip huge tokenizer.ggml.merges array (532K strings) since Tekken uses vocab rank order!
            // prism.hadamard.sign_values (47,616 ints) and prism.hadamard.weight_names/block_sizes are needed for folded weights.
            const bool keep_large = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.token_type" ||
                                     key.rfind("prism.hadamard.", 0) == 0);
            GgufMetaVal val;
            if (!read_meta_val(ifs, vt, val, keep_large)) {
                err = "failed parsing GGUF KV value for key " + key + " in " + path;
                return false;
            }
            if (key == "general.alignment") {
                uint64_t a = (uint64_t)val.as_i64(32);
                if (a >= 1 && (a & (a - 1)) == 0) alignment = a;
            }
            if (shard_idx == 0 || meta_.find(key) == meta_.end()) {
                meta_[std::move(key)] = std::move(val);
            }
        }

        struct RawDesc {
            std::string name;
            GgufTensorInfo info;
            uint64_t rel_off = 0;
        };
        std::vector<RawDesc> descs;
        descs.reserve((size_t)n_tensors);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawDesc d;
            uint32_t nd = 0;
            if (!rd_str(ifs, d.name) || !rd_pod(ifs, nd) || nd > 4) {
                err = "invalid GGUF tensor header in " + path;
                return false;
            }
            d.info.dims.resize(nd);
            for (uint32_t k = 0; k < nd; ++k) {
                uint64_t dim = 0;
                if (!rd_pod(ifs, dim)) { err = "truncated GGUF tensor dims in " + path; return false; }
                d.info.dims[k] = (int64_t)dim;
            }
            if (!rd_pod(ifs, d.info.gguf_type) || !rd_pod(ifs, d.rel_off)) {
                err = "truncated GGUF tensor footer in " + path;
                return false;
            }
            d.info.shard_idx = shard_idx;
            nc_qtype_from_gguf(d.info.gguf_type, d.info.qtype);

            int64_t K = nd >= 1 ? d.info.dims[0] : 1;
            int64_t rows = 1;
            for (uint32_t k = 1; k < nd; ++k) rows *= d.info.dims[k];
            size_t rb = nc_qtype_row_bytes(d.info.qtype, K);
            d.info.nbytes = (uint64_t)rows * (uint64_t)rb;
            descs.push_back(std::move(d));
        }

        uint64_t hdr_end = (uint64_t)ifs.tellg();
        uint64_t data_base = ((hdr_end + alignment - 1) / alignment) * alignment;

        for (auto& d : descs) {
            d.info.file_offset = data_base + d.rel_off;
            tensors_[std::move(d.name)] = std::move(d.info);
        }
        return true;
    }
};

}  // namespace strata::nemochonk
