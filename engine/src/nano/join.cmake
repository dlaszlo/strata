# Step 6 of the Nano plan: the joined token (join.hpp: the unfused control path through all 40 blocks, host experts in
# the oracle's plain arithmetic), the engine program strata-nano on it, and the test nano-join-t2 (teacher forcing against a whole-model recording).
# Included from CMakeLists.txt after the trunk, the attention mixer and the experts. join_dev.cu owns the kernel
# definitions of experts_cuda.cuh for this target (nano-experts-card is not linked with it).
if(STRATA_ENABLE_CUDA)
  add_library(nano-join STATIC join.cpp join_dev.cu)
  target_link_libraries(nano-join PUBLIC nano-trunk nano-attn nano-experts CUDA::cudart)
  target_compile_options(nano-join PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  # the engine program of the server kind (terminal/serve/nano_kind.py)
  add_executable(strata-nano serve_main.cpp)
  target_link_libraries(strata-nano PRIVATE nano-join)
  if(STRATA_BUILD_TESTS)
    add_executable(nano-join-t2 ../../tests/nano/join_t2.cpp)
    target_link_libraries(nano-join-t2 PRIVATE nano-join)
    target_include_directories(nano-join-t2 PRIVATE ../../tests/nano)
  endif()
endif()
