#include "Convolution.h"
#include "Utils.h"
#include "Tensor.h"
#include "MatMul.h"

__global__ void DummyKernelToCheckOurWorking(Tensor<float> tensor1, Tensor<float> tensor2) {
  int i = 1;
  i++;
}

__global__ void DummyKernelToCheckOurWorkingConv(Convolution2D<float> c1) {
  int i = 1;
  i++;
}

int main() {
  Convolution2D<float> k1(6,128,5,false,1, true);
  k1.RandomFill();

  Tensor<float> input(64, 67, 67, 6, true, false, 1);
  input.RandomFill();
  
  k1.CreateIm2ColMatrices(input);
  DummyKernelToCheckOurWorkingConv<<<1,1>>>(k1);
  DummyKernelToCheckOurWorking<<<1,1>>>(input, input);
  cudaDeviceSynchronize();

  // takes around 3ms with 64*6*67*67, as well as stride 1 and no padding accordinb to ncu
  Tensor<float> output = k1(input);

  // we need a tensor to write into
  Tensor<float> output_matmul = output.Like();
  output_matmul.Clear();
  
  // k1._N is the total number of pixels in each image
  const unsigned channels = output._channels;
  output_matmul._dev_data = Utils::GetDeviceArray<float>(k1._N*channels*input._num_images);

  // assuming M and N are divisible by 128
  const unsigned x_blocks = k1._N*64 / 128;
  const unsigned y_blocks = k1._M / 128;

  dim3 blocks(x_blocks,y_blocks,1);
  dim3 threads(256,1,1);
  Kernels::wangzyon::mysgemm_v7<128,128,8,8,8><<<blocks, threads>>>(k1._M, k1._N*64, k1._K, 1.0, k1._im2col_matrix, input._im2col, 0.0, output_matmul._dev_data);
  cudaDeviceSynchronize();

  DummyKernelToCheckOurWorking<<<1,1>>>(output, output_matmul);
  cudaDeviceSynchronize();


  input.Clear();
  k1.Clear();
  output_matmul.Clear();
  output.Clear();
}