#pragma once

#include <stdint.h>
#include <iostream>
#include <cassert>
#include <cstring>

#ifndef __CUDA_ARCH__
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

// forward declaration
struct Tensor;

// Returns the next int which is divisible by pad_size
inline int __host__ __device__ PadToBoundary(size_t array_size, int pad_size=32) {
  return (array_size%pad_size == 0) ? array_size : array_size + (pad_size-array_size%pad_size);
}

#define cudaErrorCheck(ans) { checkCudaError((ans), __FILE__, __LINE__); }

inline void checkCudaError( cudaError_t err, const char* file, int line) {
  #ifdef Debug
  if ( err != cudaSuccess ) {
    fprintf(stderr, "Found error %s at %s:%d\n", cudaGetErrorString(err), file, line);
    exit(err);
  }
  else
    printf("CudaSuccess at %s:%d\n", file, line);
  #endif
}

namespace Utils {
// fills a given array with randoms between -1 and 1
void RandomFill(float* device_array, int size, int seed=0);

void GetRemainingMemory();

// wrapper for cudamalloc. callee owns the pointer (and must destroy it!)
template<typename dtype>
inline dtype* GetDeviceArray(size_t size) {
  dtype* dev_array;
  cudaErrorCheck(cudaMalloc( (void**)&dev_array,    size*sizeof(dtype) ));
  cudaErrorCheck(cudaMemset( (void*)  dev_array, 0, size*sizeof(dtype) ));
  return dev_array;
}

template<typename dtype>
inline void CopyToHost(dtype* dst, dtype* src, size_t size) {
  cudaMemcpy((void*)dst, (void*)src, size*sizeof(dtype), cudaMemcpyDeviceToHost);
}

template<typename dtype>
inline void CopyToDev(dtype* dst, dtype* src, size_t size) {
  cudaMemcpy((void*)dst, (void*)src, size*sizeof(dtype), cudaMemcpyHostToDevice);
}

// Warning - the size must be number of the template object!!!
template <typename dtype>
void CopyDeviceToDevice(dtype* dst, dtype* src, size_t size) {
  cudaMemcpy( (void*)dst, (void*)src, size*sizeof(dtype), cudaMemcpyDeviceToDevice );
}

Tensor ReduceOverBatch(Tensor& input);

// Invoke lambda on device
template <typename Callable>
__global__ void LambdaKernel1D(Callable c, size_t max) {
  // hide blockIdx from the host compiler
  #ifdef __CUDA_ARCH__
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < max)
    c(idx);
  #endif
}

template <typename Callable>
void LambdaKernel1DWrapper(Callable c, size_t max) {
  // Hide this stuff from the host compiler
  #ifdef __NVCC__
  dim3 blocks(1 + max / 1024,1,1);
  dim3 threads(1024,1,1);
  LambdaKernel1D<<<blocks, threads>>>(c, max); cudaDeviceSynchronize();
  #endif
}

// Could template this but I'm too lazy
// Responsibilty is on the caller to make sure that the arrays
// are actually the same size!!!!
bool Compare(float* a, float* b, size_t size);

// N(0, stddev^2) into the real rows x cols block of a matrix with row stride ld; the rest is untouched
void RandomNormal2D(float* dev, unsigned rows, unsigned cols, unsigned ld, float stddev, unsigned long long seed);

} // namespace Utils
