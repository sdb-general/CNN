cmake_minimum_required(VERSION 3.18)
project(Compression LANGUAGES CXX CUDA)

# Set C++ standard to C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA standard to C++17 as well
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Find all .cpp files recursively
file(GLOB_RECURSE CPP_SRC_FILES
  CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

# Find all .cu files recursively
file(GLOB_RECURSE CU_SRC_FILES
  CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
)

message(STATUS "CPP_SOURCES: ${CPP_SRC_FILES}")
message(STATUS "CU_SOURCES:  ${CU_SRC_FILES}")

# make sure cuda enabled
find_package(CUDAToolkit REQUIRED)

# Set default build type to Debug if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
  set(CMAKE_CXX_FLAGS_DEBUG  "${CMAKE_CXX_FLAGS_DEBUG} -g -O0" CACHE STRING "" FORCE)
  set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G -O0" CACHE STRING "" FORCE)  # -G enables device-level debug symbols for CUDA
endif()

# enable extended lambdas
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda" )

option(ENABLE_SAN "Enable AddressSanitizer" OFF)

if (ENABLE_SAN)
    message(STATUS "Sanitizer enabled")
    add_compile_options(-fsanitize=undefined,leak -fno-omit-frame-pointer)
    add_link_options(-fsanitize=undefined,leak)
endif()

# Add C++ library from .cpp files
add_library(src_cpu STATIC ${CPP_SRC_FILES})
target_include_directories(src_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(src_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(src_cpu PUBLIC ${CUDAToolkit_INCLUDE_DIRS})

# Add CUDA library from .cu files
add_library(src_cuda STATIC ${CU_SRC_FILES})
target_include_directories(src_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(src_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)


# Add example executable
add_executable(test_cifar.exe examples/main_cifar.cu)
add_executable(test_simple_conv.exe examples/main_simple_conv.cu)
add_executable(test_simple_conv_with_stride.exe examples/main_simple_conv_with_stride.cu)
add_executable(test_random.exe examples/main_test_random.cu)
add_executable(test_backward.exe examples/main_simple_backwards_pass.cu)
add_executable(test_conv_backward.exe examples/main_conv_backwards.cu)

# Set output directory to ${CMAKE_BINARY_DIR}/examples
set_target_properties(test_cifar.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

# Link the C++ and CUDA libraries
target_link_libraries(test_cifar.exe PRIVATE src_cpu src_cuda CUDA::cublas)

# Include directories for the executable (optional if covered by linked libs)
target_include_directories(test_cifar.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)

# ditto for the other example
# Set output directory to ${CMAKE_BINARY_DIR}/examples
set_target_properties(test_simple_conv.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

set_target_properties(test_simple_conv_with_stride.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

set_target_properties(test_random.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

set_target_properties(test_backward.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

set_target_properties(test_conv_backward.exe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

# Link the C++ and CUDA libraries
target_link_libraries(test_simple_conv.exe PRIVATE src_cpu src_cuda CUDA::cublas)
target_link_libraries(test_simple_conv_with_stride.exe PRIVATE src_cpu src_cuda CUDA::cublas)
target_link_libraries(test_random.exe PRIVATE src_cpu src_cuda CUDA::cublas)
target_link_libraries(test_backward.exe PRIVATE src_cpu src_cuda CUDA::cublas)
target_link_libraries(test_conv_backward.exe PRIVATE src_cpu src_cuda CUDA::cublas)

# Include directories for the executable (optional if covered by linked libs)
target_include_directories(test_simple_conv.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_include_directories(test_simple_conv_with_stride.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_include_directories(test_random.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)


target_include_directories(test_backward.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)


target_include_directories(test_conv_backward.exe PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CUDAToolkit_INCLUDE_DIRS}
)
