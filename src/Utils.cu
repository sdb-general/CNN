#include "Utils.h"
#include <curand_kernel.h>
#include "Tensor.h"

namespace Kernels{
__global__ void RandomFill(float* dev_array, int size, int seed, curandState* states) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid<size) {
    // init first
    curand_init(seed, tid, 0, &states[tid]);
    dev_array[tid] = 0.02f * ( curand_uniform(&states[tid]) - 0.5f );
  }
}

__global__ void ReduceOverBatch(Tensor<float> input, Tensor<float> output) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int tid = threadIdx.x;

  __shared__ float array[1024];

  if ( gid < input.channelSize() ) {
    array[tid] = 0.0;

    for (int i=0; i<input._num_images; i++) {
      array[tid] += *( input.imageStart(i) + gid );
    }

    *(output.imageStart(0) + gid) = array[tid];
  }

}

}

void Utils::RandomFill(float* dev_array, int size, int seed) {
  static int static_seed = 0;
  // hack to make sure that we get different stuff from supplying 0
  if (seed==0) seed += static_seed++;

  // Setup
  curandState* dStates;
  cudaMalloc((void **)&dStates, sizeof(curandState) * size);

  dim3 blocks(size/64 + 1, 1, 1);
  dim3 threads(64, 1, 1);
  Kernels::RandomFill<<<blocks, threads>>>(dev_array, size, seed, dStates);
  cudaDeviceSynchronize();

  cudaFree(dStates);
}

void Utils::GetRemainingMemory() {
  size_t freeBytes, totalBytes;

  cudaMemGetInfo(&freeBytes, &totalBytes);

  std::cout << "Free  memory (MB): " << freeBytes / (1024*1024) << "\n";
  std::cout << "Total memory (MB): " << totalBytes / (1024*1024) << "\n";
}


// For now, we do a sum reduction
template<>
Tensor<float> Utils::ReduceOverBatch(Tensor<float>& input) {
  assert(input._num_images > 1);
  Tensor<float> output(1, input._width, input._height, input._channels);

  // load enough blocks to get the one image
  dim3 blocks( input.channelSize() / 1024  + 1, 1, 1 );
  dim3 threads(1024, 1, 1);

  Kernels::ReduceOverBatch<<<blocks, threads>>>(input, output);
  cudaDeviceSynchronize();

  return output;
}


// template<>
// __global__ void Utils::SubtractWithOutBoundsChecking(float* a, float* b, size_t size) {
//   int gid = blockIdx.x * blockDim.x + threadIdx.x;
//   if (gid<size) a[gid] -= b[gid];
// }
