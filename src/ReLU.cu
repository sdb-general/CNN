#include "ReLU.h"
#include "Tensor.h"

namespace Kernels{

// obvious candidate for float4 loads! 
__global__ void ReLU(float* in_data, size_t size) {
  int bid = blockIdx.x * blockDim.x + threadIdx.x;
  if (bid<size) in_data[bid] = max( 0.0, in_data[bid] );
}

}

template<>
Tensor<float>& ReLU(Tensor<float>& input) {
  // lazily do everything with x blocks
  dim3 blocks(input._num_images/1024+1,1,1);
  dim3 threads(1024,1,1);
  Kernels::ReLU<<<blocks, threads>>>( input._dev_data, input._num_images );
  cudaDeviceSynchronize();

  return input;
}

