cmake_minimum_required(VERSION 3.18)
project(CNN LANGUAGES CXX CUDA)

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

# Set default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(CMAKE_CXX_FLAGS_DEBUG  "-g -O0")
  set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0")   # -G: device-side debug info
  message(STATUS "Debug build")
  add_compile_definitions(Debug)
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
  message(STATUS "Release build")
  add_compile_definitions(Release)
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

add_subdirectory(examples)
add_subdirectory(benchmarks)

# GoogleTest unit tests against the PyTorch reference (scripts/conv_reference.py). Run with ctest
enable_testing()
add_subdirectory(unit)
