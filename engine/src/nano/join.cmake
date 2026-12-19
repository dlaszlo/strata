# Step 6 of the Nano plan: the joined token (join.hpp: the unfused control path through all 40 blocks, host experts in
# the oracle's plain arithmetic), the engine program strata-nano on it, and the test nano-join-t2 (teacher forcing against a whole-model recording).
# Included from CMakeLists.txt after the trunk, the attention mixer and the experts. join_dev.cu owns the kernel
# definitions of experts_cuda.cuh for this target (nano-experts-card is not linked with it).
if(STRATA_ENABLE_CUDA)
  add_library(nano-join STATIC join.cpp join_dev.cu pools.cpp)
  target_link_libraries(nano-join PUBLIC nano-trunk nano-attn nano-experts CUDA::cudart)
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
