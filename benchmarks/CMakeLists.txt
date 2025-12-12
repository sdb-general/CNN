set(TARGET_NAME bench.exe)

add_executable(${TARGET_NAME} main.cu)

set_target_properties(${TARGET_NAME} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks
)

find_package(benchmark REQUIRED)

target_link_libraries(${TARGET_NAME} PRIVATE
  src_cpu
  src_cuda
  CUDA::cublas
  benchmark::benchmark
)

target_include_directories(${TARGET_NAME} PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src
)
