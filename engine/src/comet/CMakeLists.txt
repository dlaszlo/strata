if(STRATA_BUILD_TESTS)
  add_executable(comet-inspect ../../tests/comet/inspect.cpp)
  target_include_directories(comet-inspect PRIVATE .)
  target_link_libraries(comet-inspect PRIVATE strata_artifact)
endif()

if(NOT STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Comet needs a Linux CUDA build")
endif()
add_executable(strata-comet main.cu)
set_target_properties(strata-comet PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(strata-comet PRIVATE ../../include)
set_source_files_properties(main.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
