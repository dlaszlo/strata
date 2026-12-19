# Step 8 of the Nano plan: verify rows (verify.hpp: a short pass with every row's logits and the rollback from per-row
# recurrent copies). Included from CMakeLists.txt after prompt.cmake.
if(STRATA_ENABLE_CUDA)
  add_library(nano-verify STATIC verify.cpp)
  target_link_libraries(nano-verify PUBLIC nano-prompt)
endif()
