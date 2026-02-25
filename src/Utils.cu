#include "Utils.h"
#include <curand_kernel.h>
#include "Tensor.h"

namespace Kernels{
__global__ void RandomFill(float* dev_array, int size, int seed) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid<size) {
    // init first
    
    // Note there is a float4 version float4 r = curand_uniform4(&state);
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    dev_array[tid] = 0.02f * ( curand_uniform(&state) - 0.5f );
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

__global__ void Compare(float* a, float* b, bool* output, int total_size) {
  __shared__ bool array[1024];

  int bid_x = blockIdx.x;
  int tid_x = threadIdx.x;
  int global_id = blockDim.x * blockIdx.x + threadIdx.x;

  if ( global_id < total_size ) {
    bool val =  (abs( a[global_id] - b[global_id] ) < 1e-5);

    #ifdef Debug
    if (!val and global_id < 1024) printf("%f, %f, %d\n", a[global_id], b[global_id], global_id);
    #endif

    array[ tid_x ] = val;
  }
  else
    array[ tid_x ] = true; // default to true (this is for threads beyond the end of the array)

  __syncthreads();

  if (tid_x == 0) {
    bool lOutput = true;
    for (int i=0; i<1024; i++)
      lOutput &= array[i];

    output[bid_x] = lOutput;
  }
}

}

void Utils::RandomFill(float* dev_array, int size, int seed) {
  static int static_seed = 0;
  // hack to make sure that we get different stuff from supplying 0
  if (seed==0) seed += static_seed++;

  dim3 blocks(size/64 + 1, 1, 1);
  dim3 threads(64, 1, 1);
  Kernels::RandomFill<<<blocks, threads>>>(dev_array, size, seed);
  cudaDeviceSynchronize();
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
  Tensor<float> output(1, input._width, input._height, input._channels, true, input._pad);

  // load enough blocks to get the one image
  dim3 blocks( input.channelSize() / 1024  + 1, 1, 1 );
  dim3 threads(1024, 1, 1);

  Kernels::ReduceOverBatch<<<blocks, threads>>>(input, output);
  cudaDeviceSynchronize();

  return output;
}


bool Utils::Compare(float* a, float* b, size_t size) {
  int num_blocks = size / 1024 + 1;

  // host array for it
  bool* h_bool = new bool[num_blocks];

  // device version
  bool* d_bool = Utils::GetDeviceArray<bool>(num_blocks);

  Kernels::Compare<<<num_blocks, 1024>>>(a, b, d_bool, size); cudaDeviceSynchronize();

  cudaMemcpy((void*)h_bool, (void*)d_bool, num_blocks*sizeof(bool), cudaMemcpyDeviceToHost);

  bool output = true;
  for (int i=0; i<num_blocks; i++)
    output &= h_bool[i];

  cudaFree(d_bool);

  return output;
}
