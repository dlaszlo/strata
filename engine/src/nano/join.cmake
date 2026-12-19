# Step 6 of the Nano plan: the joined token (join.hpp: the unfused control path through all 40 blocks, host experts in
# the oracle's plain arithmetic), the engine program strata-nano on it, and the test nano-join-t2 (teacher forcing against a whole-model recording).
# Included from CMakeLists.txt after the trunk, the attention mixer and the experts. join_dev.cu owns the kernel
# definitions of experts_cuda.cuh for this target (nano-experts-card is not linked with it).
if(STRATA_ENABLE_CUDA)
  add_library(nano-filter STATIC card_filter.cu)
  target_link_libraries(nano-filter PUBLIC CUDA::cudart)
  target_include_directories(nano-filter PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(nano-filter PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  add_library(nano-join STATIC join.cpp join_dev.cu pools.cpp)
  target_link_libraries(nano-join PUBLIC nano-trunk nano-attn nano-experts nano-filter CUDA::cudart)
  target_compile_options(nano-join PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  # the engine program of the server kind (terminal/serve/nano_kind.py)
  add_executable(strata-nano serve_main.cpp)
  target_link_libraries(strata-nano PRIVATE nano-join)
  target_compile_options(strata-nano PRIVATE -ffp-contract=off -fno-fast-math)   # the sampler's arithmetic (sampler.hpp)
  if(STRATA_BUILD_TESTS)
    add_executable(nano-join-t2 ../../tests/nano/join_t2.cpp)
    target_link_libraries(nano-join-t2 PRIVATE nano-join)
    target_include_directories(nano-join-t2 PRIVATE ../../tests/nano)
    # step 7: T3 on whole tokens (placements, promotion, lending) in the block-sum arithmetic
    add_executable(nano-join-t3 ../../tests/nano/join_t3.cpp)
    target_link_libraries(nano-join-t3 PRIVATE nano-join)
    add_executable(nano-pools-unit ../../tests/nano/pools_unit.cpp)
    target_link_libraries(nano-pools-unit PRIVATE nano-join)
    add_executable(nano-place-bench ../../tests/nano/place_bench.cpp)
    target_link_libraries(nano-place-bench PRIVATE nano-join)
    # T11 on whole tokens: the session faults (short read, failed transfers, stale packets, loan take-back) against a
    # fresh engine; needs the model, both cards and the lock pair (not a CTest)
    add_executable(nano-join-t11 ../../tests/nano/join_t11.cpp)
    target_link_libraries(nano-join-t11 PRIVATE nano-join)
  endif()
endif()
# T9: the sampler (sampler.hpp, header only, CPU) against the reference library, loaded at run time from a path argument,
# on recorded result_output rows (read with trunk_rows.hpp, which runs the zstd program)
if(STRATA_BUILD_TESTS)
  add_executable(nano-sampler-t9 ../../tests/nano/sampler_t9.cpp)
  target_include_directories(nano-sampler-t9 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ../../tests/nano)
  target_compile_options(nano-sampler-t9 PRIVATE -ffp-contract=off -fno-fast-math)
  target_link_libraries(nano-sampler-t9 PRIVATE ${CMAKE_DL_LIBS})
endif()

# Step 11. Keep reference backends in separate processes. The reader and
# verify targets, when present, are declared after this include.
if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
  add_executable(nano-accept-session ../../tests/nano/accept_session.cpp)
  target_link_libraries(nano-accept-session PRIVATE nano-join)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/verify.hpp")
    target_link_libraries(nano-accept-session PRIVATE nano-verify)
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/prompt.hpp")
    target_link_libraries(nano-accept-session PRIVATE nano-prompt)
  endif()
  if(TARGET nano-refcpu-llama)
    add_executable(nano-accept-cpu ../../tests/nano/accept_ref.cpp)
    target_compile_definitions(nano-accept-cpu PRIVATE NANO_ACCEPT_CPU)
    target_link_libraries(nano-accept-cpu PRIVATE nano-host nano-refcpu-llama nano-refcpu-ggml
                          nano-refcpu-ggml-base nano-refcpu-ggml-cpu)
    target_link_options(nano-accept-cpu PRIVATE "-Wl,-rpath-link,${STRATA_NANO_REFERENCE_CPU_BUILD}/bin")
  endif()
  if(TARGET nano-ref-llama)
    add_executable(nano-accept-cuda ../../tests/nano/accept_ref.cpp)
    target_link_libraries(nano-accept-cuda PRIVATE nano-host nano-ref-llama nano-ref-ggml-base nano-ref-ggml-cpu
                          "${STRATA_NANO_REFERENCE_BUILD}/bin/libggml.so")
    target_link_options(nano-accept-cuda PRIVATE "-Wl,-rpath-link,${STRATA_NANO_REFERENCE_BUILD}/bin"
                        "-Wl,-rpath-link,${CUDAToolkit_LIBRARY_DIR}")
  endif()
endif()

if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
  add_executable(nano-filter-t9 ../../tests/nano/sampler_t9.cpp)
  target_compile_definitions(nano-filter-t9 PRIVATE NANO_FILTER_T9)
  target_compile_options(nano-filter-t9 PRIVATE -ffp-contract=off -fno-fast-math)
  target_link_libraries(nano-filter-t9 PRIVATE nano-filter nano-host ${CMAKE_DL_LIBS})
endif()
