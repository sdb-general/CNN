#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include "Pool.h"

#include <cassert>
#include <iostream>

const int tensor_size  = 76;
const int filter_size  = 5;
const int stride       = 1;   // kernel is hardcoded to 1
const int padding      = 0;   // kernel is hardcoded to 0
const int in_channels  = 6;
const int out_channels = 128;
const int batch_size   = 64;

int main() {
  // the fused kernel only handles these cases so far
  static_assert(stride == 1,  "fused kernel is stride-1 only");
  static_assert(padding == 0, "fused kernel is padding-0 only");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");

  // reference convolution. with_relu MUST be false - the fused kernel has no relu
  Convolution2D conv(in_channels, out_channels, filter_size, false, stride, true, padding);
  conv.RandomFill();

  // the fused version, sharing the same weights
  Convolution2DGEMM conv_gemm(filter_size, stride, padding, tensor_size, in_channels, out_channels);
  conv_gemm.ConvertFromConvolution2D(conv);

  // pad_size 4 so the row stride stays float4-friendly
  Tensor input(batch_size, tensor_size, tensor_size, in_channels, true, true, 4);
  input.RandomFill();

  TensorGEMM output_gemm    = conv_gemm(input);
  Tensor     output_regular = conv(input);

  TensorGEMM pooled_gemm(batch_size, 1 + (output_gemm._width - 3) / 2, out_channels);
  MaxPool2D(output_gemm, pooled_gemm);
  Tensor pooled_regular = MaxPool2D(output_regular);

  Tensor output_converted = pooled_gemm.ToTensor();

  const bool match = (output_converted == pooled_regular);
  std::cout << (match ? "PASS" : "FAIL") << "\n";
  assert(match);

  conv.Clear();
  conv_gemm.Clear();
  input.Clear();
  output_gemm.Clear();
  output_converted.Clear();
  output_regular.Clear();
  pooled_gemm.Clear();
  pooled_regular.Clear();

  return match ? 0 : 1;
}
