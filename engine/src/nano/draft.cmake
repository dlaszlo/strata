# Step 8 of the Nano plan: verify rows (verify.hpp: a short pass with every row's logits and the rollback from per-row
# recurrent copies) and drafting from the context at a fixed depth (draft.hpp, with Strata's suffix lookup), in
# strata-nano behind --draft N (off by default). Included from CMakeLists.txt after prompt.cmake.
if(STRATA_ENABLE_CUDA)
  add_library(nano-verify STATIC verify.cpp)
  target_link_libraries(nano-verify PUBLIC nano-prompt)
  target_link_libraries(strata-nano PRIVATE nano-verify strata_spec)
  if(STRATA_BUILD_TESTS)
    # T4 of the verify rows against the token step, and T9 with drafting on the real session
    add_executable(nano-serve-t2 ../../tests/nano/serve_t2.cpp)
    target_link_libraries(nano-serve-t2 PRIVATE nano-verify strata_spec)
    target_compile_options(nano-serve-t2 PRIVATE -ffp-contract=off -fno-fast-math)
    add_executable(nano-verify-t4 ../../tests/nano/verify_t4.cpp)
    target_link_libraries(nano-verify-t4 PRIVATE nano-verify strata_spec)
    target_include_directories(nano-verify-t4 PRIVATE ../../tests/nano)
    target_compile_options(nano-verify-t4 PRIVATE -ffp-contract=off -fno-fast-math)   # the sampler's arithmetic
    # M11: drafting against plain decoding on one prompt, one arm per run
    add_executable(nano-draft-bench ../../tests/nano/draft_bench.cpp)
    target_link_libraries(nano-draft-bench PRIVATE nano-verify strata_spec)
    target_compile_options(nano-draft-bench PRIVATE -ffp-contract=off -fno-fast-math)
  endif()
endif()
# T9 with drafting on a fake forward pass (host only): plain and drafted generation through serve.hpp give the same tokens
if(STRATA_BUILD_TESTS)
  add_executable(nano-draft-unit ../../tests/nano/draft_unit.cpp)
  target_link_libraries(nano-draft-unit PRIVATE nano-host strata_spec)
  target_compile_options(nano-draft-unit PRIVATE -ffp-contract=off -fno-fast-math)
  add_test(NAME nano-draft-unit COMMAND nano-draft-unit)
endif()
