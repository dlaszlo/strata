# Mistral 5 Nano engine (plan strata/reviews/NANO-STRATA-PLAN-R4.md). Steps 1-2: the strict binding, memory
# accounting, queued loading, and the tests that tie Strata's routines to the reference ("oracle") library.
#
# Every file that defines an arithmetic result is compiled without fast-math and with floating-point contraction
# off (plan 4.3); fused multiply-adds are written out where the oracle has them.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "the Nano engine is Linux only")
endif()

add_library(nano-host INTERFACE)
target_include_directories(nano-host INTERFACE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_compile_features(nano-host INTERFACE cxx_std_20)
target_compile_options(nano-host INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off -fno-fast-math -mavx2 -mfma -mf16c>)
find_package(Threads REQUIRED)
target_link_libraries(nano-host INTERFACE Threads::Threads)

if(STRATA_BUILD_TESTS)
  add_executable(nano-load ../../tests/nano/load.cpp)
  target_link_libraries(nano-load PRIVATE nano-host)
  if(STRATA_ENABLE_CUDA)
    target_sources(nano-load PRIVATE upload.cu)
    target_compile_definitions(nano-load PRIVATE NANO_CUDA)
    target_link_libraries(nano-load PRIVATE CUDA::cudart)
  endif()
  add_executable(nano-unit ../../tests/nano/unit.cpp)
  target_link_libraries(nano-unit PRIVATE nano-host)
  add_test(NAME nano-unit COMMAND nano-unit)
  # step 10: the serve pipe (serve.hpp) against a fake session, before the forward pass exists
  add_executable(nano-serve-proto ../../tests/nano/serve_proto.cpp)
  target_link_libraries(nano-serve-proto PRIVATE nano-host)
  add_test(NAME nano-serve-proto COMMAND nano-serve-proto)
endif()

# Step 4: the attention mixer's card kernels (attn.cu, -fmad=false: every fused multiply-add is written out) and its
# tests: nano-attn-unit (synthetic, one card) and nano-attn-t1 (the recorded oracle rows; reads ROW.bin.zst with
# libzstd).
if(STRATA_ENABLE_CUDA)
  add_library(nano-attn STATIC attn.cu)
  target_link_libraries(nano-attn PUBLIC nano-host CUDA::cudart)
  set_source_files_properties(attn.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
  if(STRATA_BUILD_TESTS)
    add_executable(nano-attn-unit ../../tests/nano/attn_unit.cpp)
    target_link_libraries(nano-attn-unit PRIVATE nano-attn)
    find_library(STRATA_ZSTD_LIBRARY zstd)
    find_path(STRATA_ZSTD_INCLUDE zstd.h)
    if(STRATA_ZSTD_LIBRARY AND STRATA_ZSTD_INCLUDE)
      add_executable(nano-attn-t1 ../../tests/nano/attn_t1.cpp)
      target_include_directories(nano-attn-t1 PRIVATE ${STRATA_ZSTD_INCLUDE})
      target_link_libraries(nano-attn-t1 PRIVATE nano-attn ${STRATA_ZSTD_LIBRARY})
    endif()
  endif()
endif()

# Tests against the reference ("oracle"): they link the reference's own CPU library. Both locations are parameters
# (the reference source and its build folder); the binaries keep RUNPATH $ORIGIN and are run with LD_LIBRARY_PATH
# naming the reference's library folder.
set(STRATA_NANO_REFERENCE "" CACHE PATH "llama.cpp source tree of the Nano reference (b13456)")
set(STRATA_NANO_REFERENCE_BUILD "" CACHE PATH "build folder of that reference (holds bin/libggml-base.so, libggml-cpu.so)")
if(STRATA_BUILD_TESTS AND STRATA_NANO_REFERENCE AND STRATA_NANO_REFERENCE_BUILD)
  foreach(lib IN ITEMS ggml-base ggml-cpu)
    add_library(nano-ref-${lib} SHARED IMPORTED)
    set_target_properties(nano-ref-${lib} PROPERTIES IMPORTED_LOCATION ${STRATA_NANO_REFERENCE_BUILD}/bin/lib${lib}.so
      IMPORTED_NO_SONAME OFF INTERFACE_INCLUDE_DIRECTORIES ${STRATA_NANO_REFERENCE}/ggml/include)
  endforeach()
  foreach(lib IN ITEMS llama llama-common)
    add_library(nano-ref-${lib} SHARED IMPORTED)
    set_target_properties(nano-ref-${lib} PROPERTIES IMPORTED_LOCATION ${STRATA_NANO_REFERENCE_BUILD}/bin/lib${lib}.so
      INTERFACE_INCLUDE_DIRECTORIES "${STRATA_NANO_REFERENCE}/include;${STRATA_NANO_REFERENCE}/common;${STRATA_NANO_REFERENCE}/vendor;${STRATA_NANO_REFERENCE}/ggml/include")
  endforeach()
  add_executable(nano-tok-ref ../../tests/nano/tok_ref.cpp)
  target_link_libraries(nano-tok-ref PRIVATE nano-ref-llama-common nano-ref-llama nano-ref-ggml-base)
  # the reference's libraries need its CUDA backend's own dependencies at link time only (not written into the binary)
  target_link_options(nano-tok-ref PRIVATE "-Wl,-rpath-link,${STRATA_NANO_REFERENCE_BUILD}/bin")
  if(CUDAToolkit_LIBRARY_DIR)
    target_link_options(nano-tok-ref PRIVATE "-Wl,-rpath-link,${CUDAToolkit_LIBRARY_DIR}")
  endif()
  add_executable(nano-ties ../../tests/nano/ties.cpp)
  target_link_libraries(nano-ties PRIVATE nano-host nano-ref-ggml-base nano-ref-ggml-cpu)
  add_executable(nano-fn-oracle ../../tests/nano/fn_oracle.cpp)
  target_link_libraries(nano-fn-oracle PRIVATE nano-host nano-ref-ggml-base nano-ref-ggml-cpu)
  if(STRATA_ENABLE_CUDA)
    target_sources(nano-fn-oracle PRIVATE ../../tests/nano/fn_device.cu)
    target_compile_definitions(nano-fn-oracle PRIVATE NANO_FN_DEVICE)
    set_source_files_properties(../../tests/nano/fn_device.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
    target_link_libraries(nano-fn-oracle PRIVATE CUDA::cudart)
  endif()
endif()

# The whole-model oracle of step 1 runs on the reference's CPU-only build; the recorder links that build alone, and
# refuses at run time if any backend other than the CPU registers.
set(STRATA_NANO_REFERENCE_CPU_BUILD "" CACHE PATH "build folder of the reference's CPU-only build (bin/ holds its libraries)")
if(STRATA_BUILD_TESTS AND STRATA_NANO_REFERENCE AND STRATA_NANO_REFERENCE_CPU_BUILD)
  foreach(lib IN ITEMS llama ggml ggml-base ggml-cpu)
    add_library(nano-refcpu-${lib} SHARED IMPORTED)
    set_target_properties(nano-refcpu-${lib} PROPERTIES IMPORTED_LOCATION ${STRATA_NANO_REFERENCE_CPU_BUILD}/bin/lib${lib}.so
      INTERFACE_INCLUDE_DIRECTORIES "${STRATA_NANO_REFERENCE}/include;${STRATA_NANO_REFERENCE}/ggml/include")
  endforeach()
  add_executable(nano-oracle-rec ../../tests/nano/oracle_rec.cpp)
  target_link_libraries(nano-oracle-rec PRIVATE nano-refcpu-llama nano-refcpu-ggml nano-refcpu-ggml-base Threads::Threads)
  target_link_options(nano-oracle-rec PRIVATE "-Wl,-rpath-link,${STRATA_NANO_REFERENCE_CPU_BUILD}/bin")
  add_executable(nano-expert-oracle ../../tests/nano/expert_oracle.cpp)
  target_link_libraries(nano-expert-oracle PRIVATE nano-host nano-refcpu-ggml nano-refcpu-ggml-cpu nano-refcpu-ggml-base)
  target_link_options(nano-expert-oracle PRIVATE "-Wl,-rpath-link,${STRATA_NANO_REFERENCE_CPU_BUILD}/bin")
endif()

# Step 5: router and routed experts (experts.hpp, experts_cpu.hpp, router.hpp; card kernels experts_cuda.cuh with
# the host driver experts_card.cu). AVX-VNNI integer sums when the compiler targets them (STRATA_NANO_VNNI; the
# kernels fall back to the reference's signed form, with identical results, when it is off).
option(STRATA_NANO_VNNI "Nano expert kernels: AVX-VNNI integer sums" ON)
add_library(nano-experts INTERFACE)
target_link_libraries(nano-experts INTERFACE nano-host)
if(TARGET strata_quant)
  # Options::plain_avx2() uses the existing CPU oracle-order MXFP4 dot for T1/T2.
  target_link_libraries(nano-experts INTERFACE strata_quant)
endif()
if(STRATA_NANO_VNNI)
  target_compile_options(nano-experts INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-mavxvnni>)
endif()
if(STRATA_ENABLE_CUDA)
  add_library(nano-experts-card STATIC experts_card.cu)
  target_include_directories(nano-experts-card PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_features(nano-experts-card PUBLIC cxx_std_20)
  target_compile_options(nano-experts-card PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  target_link_libraries(nano-experts-card PUBLIC CUDA::cudart)
endif()
if(STRATA_BUILD_TESTS)
  add_executable(nano-experts-unit ../../tests/nano/experts_unit.cpp)
  target_link_libraries(nano-experts-unit PRIVATE nano-experts)
  add_test(NAME nano-experts-unit COMMAND nano-experts-unit)
  add_executable(nano-experts-t1 ../../tests/nano/experts_t1.cpp)
  target_link_libraries(nano-experts-t1 PRIVATE nano-experts)
  if(STRATA_ENABLE_CUDA)
    # Replay the same records without loading the CUDA runtime on host-only jobs.
    add_executable(nano-host-experts-t1 EXCLUDE_FROM_ALL ../../tests/nano/experts_t1.cpp)
    target_link_libraries(nano-host-experts-t1 PRIVATE nano-experts)
    target_compile_definitions(nano-experts-t1 PRIVATE NANO_CARD)
    target_link_libraries(nano-experts-t1 PRIVATE nano-experts-card)
    add_executable(nano-experts-t3 ../../tests/nano/experts_t3.cpp)
    target_link_libraries(nano-experts-t3 PRIVATE nano-experts nano-experts-card)
    # The plain card experts (experts_plain.cuh) against the CPU control's plain AVX2 dot. It needs a card and takes
    # gpu.lock, so it is not a ctest: run it by hand (--device D, --lock-fd FD).
    add_executable(nano-experts-plain ../../tests/nano/experts_plain_t.cpp ../../tests/nano/experts_plain_card.cu)
    target_include_directories(nano-experts-plain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(nano-experts-plain PRIVATE cxx_std_20)
    target_compile_options(nano-experts-plain PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
    target_link_libraries(nano-experts-plain PRIVATE nano-experts CUDA::cudart)
  endif()
  find_library(STRATA_NANO_ZSTD_LIBRARY NAMES zstd)
  find_path(STRATA_NANO_ZSTD_INCLUDE_DIR zstd.h)
  if(STRATA_NANO_ZSTD_LIBRARY AND STRATA_NANO_ZSTD_INCLUDE_DIR)
    add_executable(nano-router-t1 ../../tests/nano/router_t1.cpp)
    target_include_directories(nano-router-t1 PRIVATE ${STRATA_NANO_ZSTD_INCLUDE_DIR})
    target_link_libraries(nano-router-t1 PRIVATE nano-experts ${STRATA_NANO_ZSTD_LIBRARY})
    add_test(NAME nano-router-t1-self-test COMMAND nano-router-t1 --self-test)
    if(STRATA_ENABLE_CUDA)
      target_compile_definitions(nano-router-t1 PRIVATE NANO_CARD)
      target_link_libraries(nano-router-t1 PRIVATE nano-experts-card)
    endif()
  endif()
endif()

# Step 3: the trunk (recurrent mixer, stream reads/writes, dense FFN, head).
include(trunk.cmake)

# Step 6: the joined token.
include(join.cmake)

# Step 9: the prompt paths.
include(prompt.cmake)

# Step 8: verify rows and drafting from the context.
include(draft.cmake)
