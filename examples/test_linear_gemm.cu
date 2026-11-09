#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Linear.h"
#include "Tensor.h"
#include "TensorGEMM.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

const int tensor_size  = 20;
const int filter_size  = 5;
const int stride       = 1;   // kernel is hardcoded to 1
const int padding      = 0;   // kernel is hardcoded to 0
const int in_channels  = 6;
const int out_channels = 128;
const int batch_size   = 160; // not a multiple of 128, so the last image tile is partial
const int linear_out   = 512;

const int out_width = 1 + (tensor_size + 2*padding - filter_size) / stride; // 16
const int linear_in = out_channels * out_width * out_width;                 // 32768

int main() {
  static_assert(stride == 1,  "fused kernel is stride-1 only");
  static_assert(padding == 0, "fused kernel is padding-0 only");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert((out_width * out_width) % 4 == 0, "linear weights aren't padded yet, so TensorGEMM images must need no padding");
  static_assert(linear_out % 128 == 0, "linear A loader has no row bounds check yet");

  // conv layers sharing weights. with_relu MUST be false - the fused kernel has no relu
  Convolution2D conv(in_channels, out_channels, filter_size, false, stride, true, padding);
  conv.RandomFill();
  Convolution2DGEMM conv_gemm(filter_size, stride, padding, tensor_size, in_channels, out_channels);
  conv_gemm.ConvertFromConvolution2D(conv);

  // one linear layer, used by both paths
  Linear2D linear(linear_in, linear_out, false);
  linear.RandomFill();

  // pad_size 4 so the row stride stays float4-friendly
  Tensor input(batch_size, tensor_size, tensor_size, in_channels, true, true, 4);
  input.RandomFill();

  // GEMM path: Tensor -> TensorGEMM -> Tensor (one image per row)
  TensorGEMM conv_out_gemm   = conv_gemm(input);
  Tensor     linear_out_gemm = linear(conv_out_gemm);

  // regular path: the cuBLAS linear wants an unpadded input
  Tensor conv_out_regular = conv(input);
  conv_out_regular.Unpad();
  Tensor linear_out_regular = linear(conv_out_regular);

  const bool match = (linear_out_gemm == linear_out_regular);

  // Compare uses a fixed 1e-5 absolute tolerance, so report the relative error too
  linear_out_gemm.CopyToHost();
  linear_out_regular.CopyToHost();

  std::cout << (match ? "PASS" : "FAIL") << "\n";
  assert(match);

  conv.Clear();
  conv_gemm.Clear();
  linear.Clear();
  input.Clear();
  conv_out_gemm.Clear();
  conv_out_regular.Clear();
  linear_out_gemm.Clear();
  linear_out_regular.Clear();

  return match ? 0 : 1;
}
