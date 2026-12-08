set(TARGET_NAMES
  test_cifar
  test_random
  pure_large_conv
  test_conv_back_pad_large
  test_alternate_conv
  test_matmul
  test_gemm
  test_linear_gemm
  test_linear_gemm_backward
  test_gemm_backward
  test_gemm_backprop
  test_conv_reference
  test_alexnet_reference
  train_imagenet
)

# Loop over each target name in the list
foreach(TARGET_NAME ${TARGET_NAMES})

  # Create executable for each target name
  add_executable(${TARGET_NAME} ${TARGET_NAME}.cu)

  # Set the output directory for the executable
  set_target_properties(${TARGET_NAME} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
  )

  # Find the benchmark package
  find_package(benchmark REQUIRED)

  # Link libraries to the target
  target_link_libraries(${TARGET_NAME} PRIVATE
    src_cpu
    src_cuda
    CUDA::cublas
    benchmark::benchmark
  )

  # Include directories for the target
  target_include_directories(${TARGET_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src
  )

endforeach()
