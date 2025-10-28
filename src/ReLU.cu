#include "ReLU.h"
#include "Tensor.h"

namespace Kernels{

// obvious candidate for float4 loads! 
__global__ void ReLU(float* in_data, size_t size) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid<size)
    in_data[gid] = max( 0.0, in_data[gid] );
}

}

template<>
Tensor<float>& ReLU(Tensor<float>& input) {
  // lazily do everything with x blocks
  dim3 blocks(input.totalSize()/1024+1,1,1);
  dim3 threads(1024,1,1);
  Kernels::ReLU<<<blocks, threads>>>( input._dev_data, input.totalSize() );
  cudaDeviceSynchronize();

  return input;
}

