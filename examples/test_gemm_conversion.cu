#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Tensor.h"
#include "TensorGEMM.h"

const int tensor_size  = 76;
const int kernel_size  = 5;
const int stride       = 2;
const int padding      = 0;
const int in_channels  = 6;
const int out_channels = 128;

__global__ void CheckingKernel(Convolution2D c, Convolution2DGEMM c_gemm) {
  int i=1; i++;
}

int main() {
  // Make a normal convolution
  Convolution2D conv(in_channels, out_channels, kernel_size, false, stride);
  conv.RandomFill();

  // Now the new type...
  Convolution2DGEMM conv_gemm(kernel_size, stride, padding, tensor_size, in_channels, out_channels);

  conv_gemm.ConvertFromConvolution2D(conv);

  CheckingKernel<<<1,1>>>(conv, conv_gemm);

  Tensor input(64, 76, 76, 6, true, false, 1);
  input.RandomFill();

  // next, check the output of each sort of convolution on the same test tensor
  TensorGEMM output_gemm = conv_gemm(input);
  Tensor output_regular  = conv(input);

  Tensor output_converted = output_gemm.ToTensor();

  assert(output_converted == output_regular);

  conv.Clear();
  conv_gemm.Clear();
  input.Clear();
  output_gemm.Clear();
  output_converted.Clear();
  output_regular.Clear();
}