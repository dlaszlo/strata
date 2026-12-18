# Step 3 of the Nano plan: the trunk kernels on the card for a span of rows, and their tests (T1 for the trunk
# operators, T6, T3 for zero skipping, the output split and every kernel form). Included from CMakeLists.txt.
if(STRATA_BUILD_TESTS)
  add_executable(nano-trunk-t1 ../../tests/nano/trunk_t1.cpp)
  target_link_libraries(nano-trunk-t1 PRIVATE nano-host)
  target_include_directories(nano-trunk-t1 PRIVATE ../../tests/nano)
endif()
