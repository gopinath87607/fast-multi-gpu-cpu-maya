# src/glimmer/CMakeLists.txt - Muse-Glimmer 1.5 (Meta) GGUF + DFlash-2 engine.
# Ported from upstream Strata engine/src/glimmer.  Zero llama.cpp / GGML dependencies.
cmake_minimum_required(VERSION 3.24)

get_filename_component(_glimmer_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  project(strata-glimmer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_ENABLE_CUDA "Enable CUDA backend" ON)
  option(STRATA_ENABLE_HIP "Enable AMD HIP backend" OFF)
  find_package(Threads REQUIRED)
  if(STRATA_ENABLE_HIP)
    set(STRATA_ENABLE_CUDA OFF CACHE BOOL "" FORCE)
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    find_package(hip CONFIG REQUIRED)
  else()
    set(_glimmer_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_glimmer_cuda_arch_defaulted ON)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(_glimmer_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
  endif()
else()
  set(_glimmer_standalone OFF)
  if(NOT MAYA_ENABLE_CUDA AND NOT MAYA_ENABLE_HIP)
    return()
  endif()
  find_package(Threads REQUIRED)
endif()

set(GLIMMER_VERSION "" CACHE STRING "override strata-glimmer version")
if(NOT GLIMMER_VERSION)
  file(STRINGS "${_glimmer_engine_root}/CMakeLists.txt" _glimmer_ver_lines
    REGEX "^project\\([^)]*VERSION [0-9]+\\.[0-9]+(\\.[0-9]+)?")
  if(_glimmer_ver_lines)
    list(GET _glimmer_ver_lines 0 _glimmer_ver_line)
    if(_glimmer_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+(\\.[0-9]+)?)")
      set(GLIMMER_VERSION "${CMAKE_MATCH_1}")
    endif()
  endif()
  if(NOT GLIMMER_VERSION)
    set(GLIMMER_VERSION "0.1.90")
  endif()
endif()

set(_glimmer_cpu_ffn_srcs
  glimmer_cpu_ffn_base.cpp
  glimmer_cpu_ffn_avx2.cpp
  glimmer_cpu_ffn_avx512.cpp
  glimmer_vision_avx2.cpp
  glimmer_vision_avx512.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  if(MSVC)
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp glimmer_vision_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
    else()
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
  else()
    set_source_files_properties(glimmer_cpu_ffn_base.cpp glimmer_vision.cpp glimmer_main.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp glimmer_vision_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

set(_glimmer_include_dirs
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_glimmer_engine_root}/src/nemochonk/compat
  ${_glimmer_engine_root}/include
)

if(MAYA_ENABLE_HIP OR STRATA_ENABLE_HIP)
  set(_glimmer_libs hip::host Threads::Threads)
  set(_glimmer_gpu_srcs
    hip/glimmer_hip_engine.cu
    hip/glimmer_hip_quant.cu
    hip/glimmer_vision_hip.cu
  )
  set_source_files_properties(${_glimmer_gpu_srcs} PROPERTIES LANGUAGE HIP)
  set(_glimmer_hip ON)
else()
  set(_glimmer_libs
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
  set(_glimmer_gpu_srcs
    glimmer_engine.cu
    nc_kquant_kernels.cu
    glimmer_vision_cuda.cu
  )
  set(_glimmer_hip OFF)
endif()
if(UNIX AND NOT APPLE)
  list(APPEND _glimmer_libs ${CMAKE_DL_LIBS})
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_gpu_srcs}
  ${_glimmer_cpu_ffn_srcs}
)
target_include_directories(strata-glimmer PRIVATE ${_glimmer_include_dirs})
target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}")
if(_glimmer_hip)
  target_compile_definitions(strata-glimmer PRIVATE
    STRATA_GLIMMER_HIP=1
    STRATA_VISION_CUDA=1
    $<$<COMPILE_LANGUAGE:HIP>:STRATA_USE_HIP=1>
    STRATA_GLIMMER_HAS_HIPBLASLT=0
    $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-value>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off;-Wno-unused-value>
  )
else()
  target_compile_definitions(strata-glimmer PRIVATE STRATA_VISION_CUDA=1)
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
endif()
if(MSVC AND NOT _glimmer_hip)
  set_target_properties(strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
if(WIN32)
  if(MSVC)
    target_link_options(strata-glimmer PRIVATE /STACK:33554432)
  elseif(_glimmer_hip)
    target_link_options(strata-glimmer PRIVATE "LINKER:/STACK:33554432")
  endif()
endif()
target_link_libraries(strata-glimmer PRIVATE ${_glimmer_libs})
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

option(MAYA_GLIMMER_UNIT_TESTS "Build glimmer_unit_tests" OFF)
if(MAYA_GLIMMER_UNIT_TESTS AND NOT _glimmer_hip)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    glimmer_vision_cuda.cu
    nc_kquant_kernels.cu
    ${_glimmer_cpu_ffn_srcs}
  )
  target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_include_dirs})
  target_compile_definitions(glimmer_unit_tests PRIVATE
    GLIMMER_VERSION="${GLIMMER_VERSION}"
    STRATA_VISION_CUDA=1
  )
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_libs})
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
