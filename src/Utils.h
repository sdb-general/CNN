#pragma once

#include <stdint.h>
#include <iostream>
#include <cassert>

#ifndef __CUDA_ARCH__
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif


template <typename dtype>
uint32_t PadToBoundary(uint32_t array_size, uint32_t desired_boundary) {
  assert(desired_boundary%4==0);
  return 0;
}


// fills a given array with randoms between -1 and 1
void RandomFill(float* device_array, int size, int seed=0);


#define cudaErrorCheck(ans) { checkCudaError((ans), __FILE__, __LINE__); }

// TODO: define a macro for debug, make this function a nullopt if it's not defined
inline void checkCudaError( cudaError_t err, const char* file, int line) {
  if ( err != cudaSuccess ) {
    fprintf(stderr, "Found error %s at %s:%d\n", cudaGetErrorString(err), file, line);
    exit(err);
  }
  else
    printf("CudaSuccess at %s:%d\n", file, line);
}
