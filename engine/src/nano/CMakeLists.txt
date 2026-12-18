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
target_compile_options(nano-host INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off -fno-fast-math>)
find_package(Threads REQUIRED)
target_link_libraries(nano-host INTERFACE Threads::Threads)

if(STRATA_BUILD_TESTS)
  add_executable(nano-load ../../tests/nano/load.cpp)
  target_link_libraries(nano-load PRIVATE nano-host)
  add_executable(nano-unit ../../tests/nano/unit.cpp)
  target_link_libraries(nano-unit PRIVATE nano-host)
  add_test(NAME nano-unit COMMAND nano-unit)
endif()
