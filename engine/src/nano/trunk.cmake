# Step 3 of the Nano plan: the trunk kernels on the card for a span of rows, and their tests (T1 for the trunk
# operators, T6, T3 for zero skipping, the output split and every kernel form). Included from CMakeLists.txt.
# Every file that defines an arithmetic result is compiled without fast-math and with contraction off (-fmad=false).
if(STRATA_ENABLE_CUDA)
  add_library(nano-trunk STATIC trunk_card.cu)
  target_link_libraries(nano-trunk PUBLIC nano-host CUDA::cudart)
  target_compile_options(nano-trunk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
  set_target_properties(nano-trunk PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
if(STRATA_BUILD_TESTS)
  add_executable(nano-trunk-t1 ../../tests/nano/trunk_t1.cpp)
  target_link_libraries(nano-trunk-t1 PRIVATE nano-host)
  target_include_directories(nano-trunk-t1 PRIVATE ../../tests/nano)
  if(STRATA_ENABLE_CUDA)
    target_link_libraries(nano-trunk-t1 PRIVATE nano-trunk)
    target_compile_definitions(nano-trunk-t1 PRIVATE NANO_CUDA)
  endif()
endif()
