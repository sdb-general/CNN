#include "Utils.h"
#include "MatMul.h"
#include <iostream>

/**
I wanna figure out how this guy's matmul works. So we just fill some arrays
and see it in action

AFAICT THE ROWS AND COLS NEED TO BE DIVISIBLE BY 4!!!!
*/

#define CEIL_DIV(M, N) ((M) + (N)-1) / (N)

__global__ void FillArrayWithOnes(float* array, size_t max_size) {
  const unsigned tid = blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned inc = gridDim.x*blockDim.x;
  for (int i=tid; i<max_size; i+=inc) {
    array[i] = 1.0;
  }
}

__global__ void CheckingKernel(float* f, float expected_val, unsigned rows, unsigned cols) {
  // float ff = f[0];
  unsigned row = blockIdx.y*blockDim.y + threadIdx.y;
  unsigned col = blockIdx.x*blockDim.x + threadIdx.x;

  if (row < rows and col < cols) {
    // check if the value we see matches the expected val
    if ( f[ row*cols + col ] != expected_val ) printf("Got wrong value at row %d col %d\n", row,col);
  }
}

int main() {
  const unsigned M = 128;     // out_channels
  const unsigned K = 152;     // common dimension - kernel_size^2 * in_channels
  const unsigned N = 3970*64; // out_image_size^2 * batch_size
  
  // get 3 arrays
  float* A = Utils::GetDeviceArray<float>(M*K);
  float* B = Utils::GetDeviceArray<float>(K*N);
  float* C = Utils::GetDeviceArray<float>(M*N);

  // if we fill both A and B with ones, then C should be full of 256 by the end...
  FillArrayWithOnes<<<32,1024>>>(A, M*K);
  FillArrayWithOnes<<<32,1024>>>(B, K*N);
  cudaDeviceSynchronize();

  const unsigned x_blocks = N % 128 == 0 ? N / 128 : 1 + N / 128;
  const unsigned y_blocks = M % 128 == 0 ? M / 128 : 1 + M / 128;
  
  // Next, let's call the matmul kernel
  printf("xblocks=%d, yblocks=%d\n", x_blocks, y_blocks);
  dim3 blocks(x_blocks,y_blocks,1);
  // dim3 blocks(1,1,1);
  dim3 threads(256,1,1);

  // Kernels::siboehm::MatMul<<<blocks, threads>>>(M, K, N, A, B, C);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<blocks, threads>>>(M, N, K, 1.0, A, B, 0.0, C);
  cudaDeviceSynchronize();

  dim3 checkBlocks(1+N/32, 1+M/32, 1);
  dim3 checkThreads(32,32,1);
  // CheckingKernel<<<checkBlocks, checkThreads>>>(C, (float)K, M, N);
  cudaDeviceSynchronize();

  cudaFree(A);
  cudaFree(B);
  cudaFree(C);
}