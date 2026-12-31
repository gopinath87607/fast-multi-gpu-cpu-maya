// include/maya/cuda_l2_hint.cuh - Streaming-aware L1/L2::evict_first PTX load helpers (sm_80+, 100% bit-exact).
// Marks one-shot streamed expert / LM-head weight loads as L2::evict_first so hot KV cache, dense weights, and
// static VRAM experts stay resident in L2 (especially impactful on RTX 5060 sm_120 32 MB L2 & RTX 3080 sm_86).
//
// Technique inspired by NimbleChonk / ChonkStream (BSD-3-Clause / MIT).
// Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
#pragma once

#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace maya::cuda_hint {

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    (void) policy;
    return __ldcs(static_cast<const uint4*>(ptr));
#else
    (void) policy;
    return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr) {
    return ld_evict_first_u4(ptr, l2_evict_first_policy());
}

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(policy));
    return v;
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    (void) policy;
    return __ldcs(static_cast<const uint2*>(ptr));
#else
    (void) policy;
    return *static_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    (void) policy;
    return __ldcs(static_cast<const uint32_t*>(ptr));
#else
    (void) policy;
    return *static_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint16_t ld_evict_first_u16(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(policy));
    return v;
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    (void) policy;
    return __ldcs(static_cast<const uint16_t*>(ptr));
#else
    (void) policy;
    return *static_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ uint8_t ld_evict_first_u8(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return static_cast<uint8_t>(v);
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    (void) policy;
    return __ldcs(static_cast<const uint8_t*>(ptr));
#else
    (void) policy;
    return *static_cast<const uint8_t*>(ptr);
#endif
}

}  // namespace maya::cuda_hint
