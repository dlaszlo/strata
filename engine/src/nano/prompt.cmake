# Step 9 of the Nano plan: the prompt paths (prompt.hpp: short, medium, long layer spans) on the joined session's parts
# (join_parts.hpp), and their test nano-prompt-t2 (T2 of the prompt paths against a whole-model recording, T4 against
# the token step). Included from CMakeLists.txt after join.cmake. Card files are compiled with -fmad=false and without
# fast math, like every file that defines an arithmetic result.
if(STRATA_ENABLE_CUDA)
  add_library(nano-prompt STATIC prompt.cpp prompt_dev.cu)
  target_link_libraries(nano-prompt PUBLIC nano-join)
  target_compile_options(nano-prompt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  if(STRATA_BUILD_TESTS)
    add_executable(nano-prompt-t2 ../../tests/nano/prompt_t2.cpp)
    target_link_libraries(nano-prompt-t2 PRIVATE nano-prompt)
    target_include_directories(nano-prompt-t2 PRIVATE ../../tests/nano)
    # the wide kernels against the token step's kernels on synthetic data (one card)
    add_executable(nano-prompt-unit ../../tests/nano/prompt_unit.cpp)
    target_link_libraries(nano-prompt-unit PRIVATE nano-prompt)
    target_include_directories(nano-prompt-unit PRIVATE ../../tests/nano)
    # M10: the first token's time of one prompt through a chosen path, with the logits' hash
    add_executable(nano-prompt-bench ../../tests/nano/prompt_bench.cpp)
    target_link_libraries(nano-prompt-bench PRIVATE nano-prompt)
    target_include_directories(nano-prompt-bench PRIVATE ../../tests/nano)
  endif()
endif()
