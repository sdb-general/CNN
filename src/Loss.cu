#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"

namespace Kernels {

// this is brutally slow. But I promised myself performance comes strictly
// after correctness
__global__ void MSELoss(float* output, float* result, int size, float* sum) {
  __shared__ float array[1024];

  int tid = threadIdx.x;
  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  if (gid < size) {
    array[tid] = ( output[gid] - result[gid] ) * ( output[gid] - result[gid] );
  }

  __syncthreads();

  if (tid==0) {
    float s = 0;
    for (int i=0; i<1024; i++) s += array[i];
    sum[ blockIdx.x ] = s;
  }
}

__global__ void MSELossDeriv(Tensor<float> loss, Tensor<float> output, Tensor<float> truth, float scale_factor) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const float factor = 2.0 / scale_factor;

  if (gid < output.totalSize()) {
    loss._dev_data[gid] = factor * ( output._dev_data[gid] - truth._dev_data[gid] );
  }
}

}

// output is what the network outputs. Result is what we really wanted
// We won't use this one too much, since we'll need the derivative in tensor
// form anyhow
float MSELoss(const Tensor<float>& output, const Tensor<float>& result) {
  assert(result.totalSize() == output.totalSize());

  // probably wrong
  const int N = result.totalSize();

  // really naive: one summand per block, copy to host, final sum on host
  int num_blocks = 1 + result.totalSize() / 1024;

  float* h_sum = new float[num_blocks]; std::memset(h_sum, 0, num_blocks*sizeof(float));
  float* d_sum = Utils::GetDeviceArray<float>(num_blocks);

  // launch
  Kernels::MSELoss<<<num_blocks,1024>>>(output._dev_data, result._dev_data, N, d_sum);
  cudaDeviceSynchronize();

  Utils::CopyToHost<float>(h_sum, d_sum, num_blocks);

  float loss = 0;
  for (int i=0; i<num_blocks; i++) loss += h_sum[i];

  delete[] h_sum;
  cudaFree(d_sum);

  return loss / N;
}

Tensor<float> MSELossDeriv(const Tensor<float>& output, const Tensor<float>& truth) {
  assert(truth.totalSize() == output.totalSize());

  Tensor<float> loss = output.Like();

  dim3 blocks( 1 + truth.totalSize() / 1024,1,1);
  dim3 threads(1024,1,1);
  Kernels::MSELossDeriv<<<blocks, threads>>>(loss, output, truth, output.totalSize());

  return loss;
}

/*
On the fly loss calculation for the relu layer. If the input to this
layer was <= 0, then set this gradient to 0.
*/
void ReLULoss(Tensor<float>& input, Tensor<float>& loss){
  assert(input.totalSize() == loss.totalSize());
  float* input_ptr = input._dev_data;
  float* loss_ptr  = loss._dev_data;
  auto fcn = [input_ptr, loss_ptr] __device__ (int idx) { loss_ptr[idx] = ( input_ptr[idx] <= 0.0f ) ? 0.0f : loss_ptr[idx]; };
  Utils::LambdaKernel1DWrapper(fcn, input.totalSize());
}
