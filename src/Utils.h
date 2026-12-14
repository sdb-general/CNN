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
  if ( err != cudaSuccess ) {
    fprintf(stderr, "Found error %s at %s:%d\n", cudaGetErrorString(err), file, line);
    std::abort();
  }
}

// Use after every kernel launch.
//   Release: only checks the launch itself (bad grid, too much smem), which is a host-side
//            query, so the CPU carries on queuing the next kernel while this one runs.
//   Debug:   also waits for the kernel, so a fault (illegal address, etc.) is reported at
//            the launch that caused it, not at whichever cudaMemcpy happens to sync next.
#ifdef Debug
  #define CUDA_LAUNCH_CHECK() do {                                \
      checkCudaError(cudaGetLastError(),      __FILE__, __LINE__); \
      checkCudaError(cudaDeviceSynchronize(), __FILE__, __LINE__); \
    } while (0)
#else
  #define CUDA_LAUNCH_CHECK() checkCudaError(cudaGetLastError(), __FILE__, __LINE__)
#endif

namespace Utils {

// hide this stuff from host compiler 
#ifdef __NVCC__

struct MaxOp { __device__ float operator()(float a, float b) const { return fmaxf(a, b); } };
struct SumOp { __device__ float operator()(float a, float b) const { return a + b; } };

// Block-wide reduction. We use shfl xor sync so that every thread gets the result,
// unlike shfl down which just serves it to lane 0
// BlockDim.x must be a multiple of 32 (i.e. use a whole number of warps) and <= 1024
// the default_val fills in the unused warp slots
//
// The callable is intended to be either 
template<typename Callable>
__device__ float BlockReduction(float value, Callable c, float default_val) {
  __shared__ float warp_vals[32];
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;

  /*
  Let's explain this loop. __shfl_xor_sync takes three arguments. The first is the global mask,
  which determines the threads that take part. We set to all 1s so that the whole warp is involved.

  All that we're doing is reading a value from another thread. But which thread?
  To calculate that, we xor our current lane_id with the final argument o.

  Threads swap in pairs, since (a ^ b) ^ b == a

  Crucially, passing this thread's value alongside its neighbours to the function we're reducing over
  is how we get each thread already having the broadcasted result

  We should just take it as read that this pattern is the way to reduce + broadcast in one loop
  */
  for (int o = 16; o > 0; o /= 2)
    value = c( value, __shfl_xor_sync(0xffffffff, value, o) );

  if (lane==0)
    warp_vals[warp] = value;

  __syncthreads();

  // Next, read the shared memory array so that each warp can independently
  // calculate the block reduction, i.e. we pick up the results that the
  // other warps have written, and do reduction again
  value = ( lane < blockDim.x / 32 ) ? warp_vals[lane] : default_val;
  for (int o = 16; o > 0; o /= 2)
    value = c( value, __shfl_xor_sync(0xffffffff, value, o) );

  __syncthreads(); // the static smem is resued by the next call!
  return value;
}

#endif // ifdef __NVCC__ for hiding from host compiler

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
