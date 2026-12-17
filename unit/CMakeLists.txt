# Unit tests for each layer, checked against the PyTorch reference written by
# scripts/conv_reference.py. Generate it first, from the repo root:
#     python scripts/conv_reference.py
# Tests whose reference files are missing are skipped. Point CNN_REFERENCE_DIR at the
# dump to read it from somewhere other than data/reference/conv.

# The top-level CMakeLists defines bare Debug / Release macros. gtest.h has a method called
# Release (TestEventListeners::Release), which -DRelease turns into "1", so drop that one for
# this directory, before GoogleTest is fetched into it. Nothing in src/ reads Release (only Debug)
get_directory_property(UNIT_COMPILE_DEFINITIONS COMPILE_DEFINITIONS)
list(REMOVE_ITEM UNIT_COMPILE_DEFINITIONS Release)
set_directory_properties(PROPERTIES COMPILE_DEFINITIONS "${UNIT_COMPILE_DEFINITIONS}")

# GoogleTest: use an installed copy if there is one, otherwise fetch it
find_package(GTest CONFIG QUIET)
if (NOT GTest_FOUND)
  message(STATUS "GoogleTest not found, fetching it")
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK   OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

set(TARGET_NAME unit_tests)

add_executable(${TARGET_NAME}
  test_convolution.cu
  test_linear.cu
  test_relu.cu
  test_pool.cu
  test_loss.cu
  test_optimiser.cu
)

set_target_properties(${TARGET_NAME} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/unit
)

target_link_libraries(${TARGET_NAME} PRIVATE
  src_cpu
  src_cuda
  CUDA::cublas
  GTest::gtest_main
)

target_include_directories(${TARGET_NAME} PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

# where the tests look for the dump when CNN_REFERENCE_DIR isn't set
target_compile_definitions(${TARGET_NAME} PRIVATE
  CNN_DEFAULT_REFERENCE_DIR="${PROJECT_SOURCE_DIR}/data/reference/conv"
)

# PRE_TEST: list the tests when ctest runs, not at build time, so building doesn't need a GPU.
# Tests that call GTEST_SKIP (no reference data) show up in ctest as skipped
include(GoogleTest)
gtest_discover_tests(${TARGET_NAME}
  DISCOVERY_MODE PRE_TEST
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
)
