cmake_minimum_required(VERSION 3.24)
project(fast_multi_gpu_cpu_maya VERSION 1.2.16 LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/maya_old_names.cmake)
add_compile_definitions(MAYA_VERSION="${PROJECT_VERSION}")

if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

option(MAYA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
if(MAYA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
  set(MAYA_CPU_X86 ON)
else()
  set(MAYA_CPU_X86 OFF)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64|powerpc|power")
  set(MAYA_CPU_PPC64 ON)
else()
  set(MAYA_CPU_PPC64 OFF)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  set(MAYA_CPU_ARM64 ON)
else()
  set(MAYA_CPU_ARM64 OFF)
endif()
if(NOT MAYA_CPU_X86 AND NOT MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()

option(MAYA_ENABLE_CUDA "Build the CUDA targets (DeepSeek-V4.1-Flash multi-GPU + CPU engine)" ON)
option(MAYA_ENABLE_HIP "Build the HIP targets for AMD GPUs" OFF)
option(MAYA_PREFILL_MMQ "Build the GGML MMQ prompt path for HIP" OFF)
option(MAYA_WERROR "Treat warnings as errors" OFF)
option(DS4_CUDA_PEER_AR "DeepSeek TP2: build peer-VRAM prompt all-reduce on CUDA" ON)
option(MAYA_NATIVE_EXPERTS "Native (IQ/GGUF) expert support through ggml-cpu" ON)
option(MAYA_DS4_COMPAT_SYMLINK "Create a strata-ds4 symlink next to maya-ds4 on POSIX" ON)
set(MAYA_GGML_DIR "" CACHE PATH "Local llama.cpp checkout for ggml (empty: fetch pinned commit)")
set(MAYA_BUILD_ID "" CACHE STRING "maya-ds4 --version build id")

if(DS4_CUDA_PEER_AR)
  add_compile_definitions(DS4_CUDA_PEER_AR=1)
endif()

if(MAYA_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()
  set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(_maya_archs STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_maya_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
  endif()
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base MATCHES "^6[0-9]$")
      string(APPEND CMAKE_CUDA_FLAGS " -Xptxas -dlcm=ca")
      message(STATUS "Maya: Pascal (sm_${_base}): global loads cached in L1 (-Xptxas -dlcm=ca)")
      break()
    endif()
  endforeach()
  if(WIN32)
    set(_maya_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_maya_gpu_runtime_target CUDA::cudart)
  endif()
  set(_maya_gpu_blas_target CUDA::cublas)
  set(_maya_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(MAYA_ENABLE_HIP)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/hip_backend.cmake)
  set(_maya_gpu_runtime_target maya_hip_runtime)
  set(_maya_gpu_blas_target roc::hipblas)
  set(_maya_gpu_include_directories ${MAYA_HIP_COMPAT_INCLUDE_DIR})
else()
  message(FATAL_ERROR "Enable either MAYA_ENABLE_CUDA=ON or MAYA_ENABLE_HIP=ON")
endif()

add_library(maya_warnings INTERFACE)
target_compile_options(maya_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(MAYA_WERROR)
  target_compile_options(maya_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

add_library(maya_artifact INTERFACE)
target_include_directories(maya_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_artifact INTERFACE maya_warnings)

add_library(maya_plan INTERFACE)
target_include_directories(maya_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_plan INTERFACE maya_warnings)

add_library(maya_core STATIC
  src/core/device.cu
  src/core/pinned.cu
  src/platform/memory.cpp
  src/core/graph.cpp
  src/core/weights.cpp
  src/core/layout.cpp)
target_include_directories(maya_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(maya_core PUBLIC maya_plan maya_warnings ${_maya_gpu_runtime_target})

set(_maya_kernel_sources
  src/kernels/cuda/dequant_s2.cu
  src/kernels/cuda/s2_gemv.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/s2_gemv_quads.cu
  src/kernels/cuda/s2_gemv_fast.cu
  src/kernels/cuda/router_top10.cu
  src/kernels/cuda/router_sigmoid.cu
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/s2_expert_grouped.cu
  src/kernels/cuda/shared_expert.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/glm_hc.cu
  src/kernels/cuda/glm_kda.cu
  src/kernels/cuda/glm_ffn.cu
  src/kernels/cuda/glm_dsa.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/bf16_gemv.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_router.cu
  src/kernels/cuda/native_gdn_preprocess.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_flash_attn.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_qsa_score.cu
  src/kernels/cuda/ple.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_stream.cu
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/cvec.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_prompt_attn.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/glm_fast.cu
  src/kernels/cuda/glm_batch.cu
  src/kernels/cuda/exl3.cu
  src/kernels/cuda/exl3_legacy.cu
  src/kernels/cuda/glm_kv_stream.cu
  src/kernels/ngram.cpp
  src/ngram/ple_reader.cpp
  src/platform/direct_file.cpp)
if(MAYA_ENABLE_HIP)
  list(APPEND _maya_kernel_sources
    src/kernels/cuda/glm_hip_rdna.cu
    src/kernels/cuda/glm_hip_mailbox.cu
    src/kernels/cuda/glm_hip_hc.cu
    src/kernels/cuda/glm_hip_down.cu
    src/kernels/cuda/glm_hip_kda.cu
    src/kernels/cuda/glm_hip_mla.cu)
endif()
add_library(maya_kernels STATIC ${_maya_kernel_sources})
target_include_directories(maya_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                           PRIVATE third_party/ggml)

set(_maya_has_sm70 OFF)
if(MAYA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  foreach(_a IN LISTS _maya_archs)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")
    if(_base STREQUAL "70" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      set(_maya_has_sm70 ON)
      break()
    endif()
  endforeach()
endif()
if(_maya_has_sm70)
  add_library(maya_glm_v100 STATIC src/kernels/cuda/glm_v100.cu)
  target_include_directories(maya_glm_v100 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             PRIVATE third_party/ggml src/kernels/cuda)
  target_link_libraries(maya_glm_v100 PUBLIC ${_maya_gpu_runtime_target} PRIVATE maya_kernels)
  set_target_properties(maya_glm_v100 PROPERTIES CUDA_ARCHITECTURES "70")
else()
  add_library(maya_glm_v100 STATIC src/kernels/cuda/glm_v100_stub.cpp)
  target_include_directories(maya_glm_v100 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()
target_link_libraries(maya_kernels PUBLIC maya_core maya_artifact maya_glm_v100)

add_library(maya_spec STATIC
  src/spec/suffix_drafter.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp)
target_include_directories(maya_spec PUBLIC include)

set(_maya_cpu_sources
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/exl3_ref.cpp)
if(MAYA_CPU_X86)
  list(APPEND _maya_cpu_sources
    src/kernels/cpu/expert.cpp
    src/kernels/cpu/q2_avx2.cpp
    src/kernels/cpu/exl3_cpu.cpp)
else()
  list(APPEND _maya_cpu_sources src/kernels/cpu/portable.cpp)
endif()
add_library(maya_kernels_cpu STATIC ${_maya_cpu_sources})
target_include_directories(maya_kernels_cpu PUBLIC include)

if(MAYA_CPU_X86 AND MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(MAYA_CPU_X86)
  option(MAYA_CPU_VNNI_EMULATE "CPU expert kernel: AVX512-BW in place of VNNI dot products" OFF)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mavxvnni")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_avx_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_TOOLCHAIN_AVXVNNI)
  unset(CMAKE_REQUIRED_FLAGS)
  if(NOT MAYA_TOOLCHAIN_AVXVNNI)
    message(STATUS "Maya: assembler has no AVX-VNNI - using AVX2 tier for GGUF CPU rows")
    add_compile_definitions(MAYA_NO_AVXVNNI)
  endif()
  set(CMAKE_REQUIRED_FLAGS "-mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mf16c -mfma")
  check_cxx_source_compiles([=[
#include <immintrin.h>
__m256i f(__m256i a, __m256i b, __m256i c) { return _mm256_dpbusd_epi32(a, b, c); }
__m512i g(__m512i a, __m512i b, __m512i c) { return _mm512_dpbusd_epi32(a, b, c); }
int main() { return 0; }
]=] MAYA_CPU_VNNI_ASM)
  unset(CMAKE_REQUIRED_FLAGS)
  if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
    set_source_files_properties(src/kernels/cpu/expert.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  else()
    set_source_files_properties(src/kernels/cpu/expert.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma"
                 COMPILE_DEFINITIONS "MAYA_CPU_DPBUSD_BW=1")
  endif()
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
find_package(Threads REQUIRED)
target_link_libraries(maya_kernels_cpu PUBLIC Threads::Threads)

if(MAYA_PREFILL_MMQ AND NOT MAYA_NATIVE_EXPERTS)
  message(FATAL_ERROR "MAYA_PREFILL_MMQ requires MAYA_NATIVE_EXPERTS=ON")
endif()
if(MAYA_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(MAYA_CPU_ARM64)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(NOT GGML_CPU_ARM_ARCH)
      set(GGML_CPU_ARM_ARCH "armv8.6-a+dotprod+i8mm+fp16" CACHE STRING "ggml-cpu ARM arch flags" FORCE)
    endif()
  elseif(MAYA_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
    if(MSVC AND MAYA_CPU_X86)
      include(cmake/win_cpu_guard.cmake)
      maya_win_cpu_guard_seed()
    endif()
  endif()
  if(MAYA_GGML_DIR)
    add_subdirectory(${MAYA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(strata_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(strata_llamacpp)
    if(NOT strata_llamacpp_POPULATED)
      FetchContent_Populate(strata_llamacpp)
    endif()
    add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  if(COMMAND maya_win_cpu_guard_check)
    maya_win_cpu_guard_check()
  endif()
  if(TARGET ggml-cpu AND NOT MSVC)
    set_target_properties(ggml-cpu PROPERTIES CXX_EXTENSIONS ON)
  endif()
  if(MAYA_CPU_X86)
    target_sources(maya_kernels_cpu PRIVATE
      src/kernels/cpu/native_expert.cpp
      src/kernels/cpu/iq_avx512.cpp
      src/kernels/cpu/iq_avx2.cpp
      src/kernels/cpu/kq_avx512.cpp
      src/kernels/cpu/iq_avx512_one.cpp
      src/kernels/cpu/iq2v_rows.cpp
      src/kernels/cpu/iq3v_rows.cpp
      src/kernels/cpu/iq1v_rows.cpp
      src/kernels/cpu/iq_avx1.cpp)
  else()
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp)
  endif()
  target_include_directories(maya_kernels_cpu PRIVATE third_party/ggml)
  if(MAYA_CPU_X86 AND MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/iq2v_rows_z.cpp src/kernels/cpu/iq3v_rows_z.cpp)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq2v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict"
                                COMPILE_DEFINITIONS "MAYA_IQV_SPLIT=1")
    set_source_files_properties(src/kernels/cpu/iq3v_rows_z.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
    set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
  elseif(MAYA_CPU_X86)
    set_source_files_properties(src/kernels/cpu/iq2v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq3v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    if(MAYA_CPU_VNNI_ASM AND NOT MAYA_CPU_VNNI_EMULATE)
      set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    else()
      set_source_files_properties(src/kernels/cpu/iq1v_rows.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
                                  COMPILE_DEFINITIONS "MAYA_NO_AVX512VNNI=1")
    endif()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-msse4.1;-mssse3;-mf16c;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  target_link_libraries(maya_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(maya_kernels_cpu PUBLIC MAYA_NATIVE_EXPERTS=1)

  option(MAYA_GLM_LANE_ROW4_KERNELS "Build x86-64 AVX2 4-row CPU GEMV hooks" ON)
  target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/glm_lane_row4.cpp)
  if(NOT MSVC)
    set_source_files_properties(src/kernels/cpu/glm_lane_row4.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  if(MAYA_CPU_X86 AND MAYA_GLM_LANE_ROW4_KERNELS)
    target_sources(maya_kernels_cpu PRIVATE src/kernels/cpu/glm_lane_row4_avx2.cpp)
    set_source_files_properties(src/kernels/cpu/glm_lane_row4.cpp src/kernels/cpu/glm_lane_row4_avx2.cpp
                                PROPERTIES COMPILE_DEFINITIONS MAYA_GLM_LANE_ROW4_KERNELS=1)
    if(MSVC)
      set_source_files_properties(src/kernels/cpu/glm_lane_row4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    else()
      set_source_files_properties(src/kernels/cpu/glm_lane_row4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    endif()
  endif()
endif()

add_executable(maya-ds4
  src/ds4/ds4_main.cpp
  src/ds4/ds4_model.cu
  src/ds4/ds4_kernels.cu
  src/core/head2_bf16.cu
  src/ds4/ds4_vision.cu
  src/ds4/ds4_gguf.cu
  src/ds4/ds4_gguf_cpu.cpp
  src/ds4/ds4_iq.cu
  src/ds4/ds4_iq_cpu.cpp
  src/ds4/ds4_lane_parity.cpp
  src/ds4/ds4_lt.cu
  src/ds4/ds4_host_ar.cpp
  src/ds4/ds4_packinfo.cpp
  src/ds4/ds4_part_net.cpp)

if(MSVC)
  set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
  set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/ds4/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  set_source_files_properties(src/ds4/ds4_gguf_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

target_include_directories(maya-ds4 PRIVATE ${_maya_gpu_include_directories} third_party/ggml)
add_custom_target(maya_build_id
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h -DID=${MAYA_BUILD_ID}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h
  VERBATIM)
add_dependencies(maya-ds4 maya_build_id)
target_include_directories(maya-ds4 PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(maya-ds4 PRIVATE maya_kernels maya_kernels_cpu maya_spec
                      ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target})

if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
  set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
  target_link_libraries(maya-ds4 PRIVATE roc::hipblaslt)
endif()
if(DS4_CUDA_PEER_AR AND NOT MAYA_ENABLE_HIP)
  target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
endif()
if(MAYA_ENABLE_HIP)
  target_sources(maya-ds4 PRIVATE src/ds4/ds4_peer_calibrate.cu)
  target_link_libraries(maya-ds4 PRIVATE maya_mmq)
endif()

if(NOT WIN32 AND MAYA_DS4_COMPAT_SYMLINK)
  add_custom_command(TARGET maya-ds4 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink maya-ds4 $<TARGET_FILE_DIR:maya-ds4>/strata-ds4
    COMMENT "Creating strata-ds4 compatibility symlink")
endif()

option(MAYA_BUILD_NEMOCHONK "Build strata-nemochonk (Mistral 5 NemoChonk engine)" OFF)
if(MAYA_BUILD_NEMOCHONK AND MAYA_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/src/nemochonk/CMakeLists.txt")
  add_subdirectory(src/nemochonk)
endif()

option(MAYA_BUILD_GLIMMER "Build strata-glimmer (Meta Muse-Glimmer 1.5 30B engine)" OFF)
if(MAYA_BUILD_GLIMMER AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/src/glimmer/CMakeLists.txt")
  add_subdirectory(src/glimmer)
endif()

option(MAYA_BUILD_HY4 "Build maya-hy4 (Tencent Hy4/Hy4.1-flash multi-GPU + CPU engine)" ON)
option(MAYA_BUILD_HY4_TESTS "Build maya-hy4 unit tests (hy4_kernels_test, hy4_experts_test)" OFF)
if(MAYA_BUILD_HY4 AND (MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP) AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/src/hy4/hy4_main.cpp")
  add_executable(maya-hy4
    src/hy4/hy4_main.cpp
    src/hy4/hy4_model.cu
    src/hy4/hy4_vision.cu
    src/hy4/hy4_kernels.cu
    src/hy4/hy4_lane.cpp
    src/hy4/hy4_lane_bf16.cpp
    src/hy4/hy4_tp.cpp
    src/ds4/ds4_iq.cu
    src/ds4/ds4_iq_cpu.cpp
    src/ds4/ds4_gguf_cpu.cpp
    src/ds4/ds4_lt.cu
    src/platform/memory.cpp)
  if(MAYA_CPU_X86 AND NOT MSVC)
    set_source_files_properties(src/hy4/hy4_lane_bf16.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  elseif(MAYA_CPU_X86 AND MSVC)
    set_source_files_properties(src/hy4/hy4_lane_bf16.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  endif()
  if(MAYA_ENABLE_HIP AND MAYA_HIPBLASLT_AVAILABLE)
    set_source_files_properties(src/ds4/ds4_lt.cu PROPERTIES COMPILE_DEFINITIONS MAYA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(maya-hy4 PRIVATE roc::hipblaslt)
  endif()
  target_include_directories(maya-hy4 PRIVATE ${_maya_gpu_include_directories} include src/hy4 src/mm3 third_party/ggml)
  target_link_libraries(maya-hy4 PRIVATE maya_kernels_cpu maya_spec ${_maya_gpu_runtime_target} ${_maya_gpu_blas_target}
                                         Threads::Threads)
  target_compile_definitions(maya-hy4 PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  file(GLOB _hy4_lane_src src/hy4/hy4_lane.cpp src/hy4/hy4_lane_bf16.cpp src/hy4/hy4_lane.hpp src/ds4/ds4_iq_cpu.*
       src/ds4/ds4_iq512_kern.inc src/kernels/cpu/iq*.cpp src/kernels/cpu/iq*.inc include/maya/kernels/cpu/iq*.hpp)
  list(SORT _hy4_lane_src)
  set(_hy4_lane_sum "")
  foreach(_f IN LISTS _hy4_lane_src)
    file(MD5 "${_f}" _h)
    string(APPEND _hy4_lane_sum "${_h}")
  endforeach()
  string(MD5 _hy4_lane_sum "${_hy4_lane_sum}")
  string(SUBSTRING "${_hy4_lane_sum}" 0 12 _hy4_lane_sum)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_hy4_lane_src})
  set_property(SOURCE src/hy4/hy4_lane.cpp APPEND PROPERTY COMPILE_DEFINITIONS HY4_LANE_KERNELS=k${_hy4_lane_sum})

  add_executable(hy4_lane_bench EXCLUDE_FROM_ALL
    tests/hy4_lane_bench.cpp
    src/hy4/hy4_lane.cpp
    src/hy4/hy4_lane_bf16.cpp
    src/ds4/ds4_iq_cpu.cpp
    src/ds4/ds4_gguf_cpu.cpp)
  target_include_directories(hy4_lane_bench PRIVATE include src/hy4 third_party/ggml)
  target_link_libraries(hy4_lane_bench PRIVATE maya_kernels_cpu Threads::Threads)
  target_compile_definitions(hy4_lane_bench PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)

  if(MAYA_BUILD_HY4_TESTS)
    add_executable(hy4_experts_test
      tests/hy4_experts_test.cu
      src/hy4/hy4_kernels.cu
      src/hy4/hy4_lane.cpp
      src/hy4/hy4_lane_bf16.cpp
      src/ds4/ds4_iq.cu
      src/ds4/ds4_iq_cpu.cpp
      src/ds4/ds4_gguf_cpu.cpp)
    target_include_directories(hy4_experts_test PRIVATE ${_maya_gpu_include_directories} include src/hy4 third_party/ggml)
    target_link_libraries(hy4_experts_test PRIVATE maya_kernels_cpu ${_maya_gpu_runtime_target} Threads::Threads)
    target_compile_definitions(hy4_experts_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)

    add_executable(hy4_kernels_test
      tests/hy4_kernels_test.cu
      src/hy4/hy4_kernels.cu)
    target_include_directories(hy4_kernels_test PRIVATE ${_maya_gpu_include_directories} include src/hy4)
    target_link_libraries(hy4_kernels_test PRIVATE ${_maya_gpu_runtime_target})

    add_executable(hy4_mix256g_cpu_test
      tests/hy4_mix256g_cpu_test.cpp
      src/hy4/hy4_lane.cpp
      src/hy4/hy4_lane_bf16.cpp
      src/ds4/ds4_iq_cpu.cpp
      src/ds4/ds4_gguf_cpu.cpp)
    target_include_directories(hy4_mix256g_cpu_test PRIVATE include src/hy4 third_party/ggml)
    target_link_libraries(hy4_mix256g_cpu_test PRIVATE maya_kernels_cpu Threads::Threads)
    target_compile_definitions(hy4_mix256g_cpu_test PRIVATE MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS)
  endif()
endif()
