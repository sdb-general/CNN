#include "Utils.h"
#include <curand_kernel.h>

namespace Kernels{
__global__ void RandomFill(float* dev_array, int size, int seed, curandState* states) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid<size) {
    // init first
    curand_init(seed, tid, 0, &states[tid]);
    dev_array[tid] = 2.0f * ( curand_uniform(&states[tid]) - 0.5f );
  }
}
}

void RandomFill(float* dev_array, int size, int seed) {
  // Setup
  curandState* dStates;
  cudaMalloc((void **)&dStates, sizeof(curandState) * size);

  dim3 blocks(size/64 + 1, 1, 1);
  dim3 threads(64, 1, 1);
  Kernels::RandomFill<<<blocks, threads>>>(dev_array, size, seed, dStates);
  cudaDeviceSynchronize();

  cudaFree(dStates);
}
