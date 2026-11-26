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

// unused
template<bool use_float4>
__global__ void CopyDeviceToDevice(float* dst, float* src, size_t size);

template<>
__global__ void CopyDeviceToDevice<true>(float* dst, float* src, size_t size) {
  unsigned gid = blockIdx.x*blockDim.x + threadIdx.x;

  if ( 4*gid < size ) {
    *( reinterpret_cast<float4*>( dst + gid ) ) = *( reinterpret_cast<float4*>( src + gid ) );
  }
}

template<>
__global__ void CopyDeviceToDevice<false>(float* dst, float* src, size_t size) {
  unsigned gid = blockIdx.x*blockDim.x + threadIdx.x;

  if ( gid < size ) {
    dst[gid] = src[gid];
  }
}

// w[r*ld + c] ~ N(0, stddev^2) for r < rows, c < cols. Nothing else is written. Flat over
// rows*cols rather than one y block per row.
// This is padding aware; ld is the true row stride
__global__ void RandomNormal2D(float* w, unsigned rows, unsigned cols, unsigned ld,
                               float stddev, unsigned long long seed) {
  const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;

  const unsigned r = idx / cols;
  const unsigned c = idx % cols;

  curandStatePhilox4_32_10_t state;
  curand_init(seed, idx, 0, &state);              // one Philox subsequence per element
  w[(size_t)r * ld + c] = stddev * curand_normal(&state);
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

void Utils::RandomNormal2D(float* dev, unsigned rows, unsigned cols, unsigned ld,
                           float stddev, unsigned long long seed) {
  const unsigned n = rows * cols;
  const unsigned threads_per_block = 256;
  dim3 blocks( (n + threads_per_block - 1) / threads_per_block, 1, 1 );
  dim3 threads( threads_per_block, 1, 1 );
  Kernels::RandomNormal2D<<<blocks, threads>>>(dev, rows, cols, ld, stddev, seed);
  cudaDeviceSynchronize();
}


