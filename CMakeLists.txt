cmake_minimum_required(VERSION 3.24)

# Remember whether the caller explicitly supplied CMAKE_CUDA_ARCHITECTURES or ENV{CUDAARCHS}
# before enable_language(CUDA), because CMake populates an unset value with nvcc's default.
set(_nc_arch_user_set OFF)
if((DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "") OR DEFINED ENV{CUDAARCHS})
  set(_nc_arch_user_set ON)
endif()

if(NOT _nc_arch_user_set)
  # Default to Volta sm_70 (Quadro GV100 / Tesla V100); override with -DCMAKE_CUDA_ARCHITECTURES=...
  set(CMAKE_CUDA_ARCHITECTURES "70" CACHE STRING "CUDA SM architectures (e.g. 70 for GV100/V100)")
endif()

project(strata_nemochonk_exl3_v100 VERSION 0.1.89 LANGUAGES CXX CUDA)

set(NEMOCHONK_VERSION "0.1.89-exl3-v100" CACHE STRING "Engine version string")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

message(STATUS "strata-nemochonk (EXL3-V100): CUDA ${CMAKE_CUDA_COMPILER_VERSION}, architectures = ${CMAKE_CUDA_ARCHITECTURES}")

set(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/engine")
set(_nc_src "${_engine_root}/src/nemochonk")

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

set(_nc_core_srcs
  ${_nc_src}/nc_cpu_mxfp4.cpp
  ${_nc_src}/nc_kernels.cu
  ${_nc_src}/nc_kquant_kernels.cu
  ${_nc_src}/nc_exl3_kernels.cu
  ${_nc_src}/nc_engine.cu
  ${_engine_root}/src/spec/suffix_drafter.cpp
)

if(_nc_is_x86)
  list(APPEND _nc_core_srcs
    ${_nc_src}/nc_cpu_mxfp4_avx2.cpp
    ${_nc_src}/nc_cpu_exl3_avx2.cpp
    ${_nc_src}/nc_sk_dispatch.cpp
    ${_engine_root}/src/quant/sk_codecs_base.cpp
    ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_engine_root}/src/quant/sk_codecs.cpp)
endif()

add_library(nemochonk_core STATIC ${_nc_core_srcs})
target_include_directories(nemochonk_core PUBLIC
  ${_nc_src}
  ${_engine_root}/include
  ${_engine_root}
  PRIVATE
  ${_engine_root}/src/quant
)
target_link_libraries(nemochonk_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)

# Per-TU SIMD flags: keep baseline TUs portable and isolate AVX2+FMA+F16C to runtime-dispatched TUs
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
  if(MSVC)
    set_source_files_properties(
      ${_nc_src}/nc_cpu_mxfp4_avx2.cpp
      ${_nc_src}/nc_cpu_exl3_avx2.cpp
      ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
  else()
    set_source_files_properties(
      ${_nc_src}/nc_cpu_mxfp4_avx2.cpp
      ${_nc_src}/nc_cpu_exl3_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c"
    )
    set_source_files_properties(
      ${_engine_root}/src/quant/sk_codecs_base.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c"
    )
    set_source_files_properties(
      ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off"
    )
  endif()
endif()

option(NEMOCHONK_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc" OFF)
set(_nc_cuda_extra_flags "")
if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(61|70)([-;]|$)")
  list(APPEND _nc_cuda_extra_flags -Wno-deprecated-gpu-targets)
endif()

target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr ${_nc_cuda_extra_flags}>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O3>
)

if(MSVC)
  set_target_properties(nemochonk_core PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(strata-nemochonk ${_nc_src}/nc_main.cpp)
target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
if(WIN32)
  target_link_libraries(strata-nemochonk PRIVATE ws2_32)
endif()
if(MSVC)
  set_target_properties(strata-nemochonk PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(nc_unit_test ${_nc_src}/nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE nemochonk_core)
if(MSVC)
  set_target_properties(nc_unit_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

enable_testing()
add_test(NAME nc_unit_test COMMAND nc_unit_test)
