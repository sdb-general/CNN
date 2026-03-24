#include "Convolution.h"
#include "ConvolutionGEMM.h"

const int tensor_size  = 64;
const int kernel_size  = 5;
const int stride       = 1;
const int padding      = 0;
const int in_channels  = 6;
const int out_channels = 80;
using Conv2DGEMM = Convolution2DGEMM<kernel_size, stride, padding, tensor_size>;

__global__ void CheckingKernel(Convolution2D c, Conv2DGEMM c_gemm) {
  int i=1; i++;
}

int main() {
  // Make a normal convolution
  Convolution2D conv(in_channels, out_channels, kernel_size, false);
  conv.RandomFill();

  // Now the new type...
  Conv2DGEMM conv_gemm(in_channels, out_channels);

  conv_gemm.ConvertFromConvolution2D(conv);

  CheckingKernel<<<1,1>>>(conv, conv_gemm);

  conv.Clear();
  conv_gemm.Clear();
}