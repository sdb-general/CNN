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

const int linear_out_width = 64; // image "width" after linear layer
// this makes sure that the feature vector at the end is 4096 pixels long, i.e. an image
// that's 64*64
const int linear_out       = linear_out_width * linear_out_width;

const int out_width = 1 + (tensor_size + 2*padding - filter_size) / stride; // 16
const int linear_in = out_channels * out_width * out_width;                 // 32768

// second linear layer: 1-channel TensorGEMM input, so it goes through cuBLAS
const int linear2_out_width = 32;
const int linear2_out       = linear2_out_width * linear2_out_width;   // 1024

int main() {
  static_assert(stride == 1,  "fused kernel is stride-1 only");
  static_assert(padding == 0, "fused kernel is padding-0 only");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert((out_width * out_width) % 4 == 0, "linear weights aren't padded yet, so TensorGEMM images must need no padding");
  static_assert(linear_out % 128 == 0, "linear A loader has no row bounds check yet");
  static_assert(linear_out_width % 4 == 0 && linear2_out_width % 4 == 0,
                "ToTensor pads rows to 4; this keeps its memory identical to the reference");

  // conv layers sharing weights. with_relu MUST be false - the fused kernel has no relu
  Convolution2D conv(in_channels, out_channels, filter_size, false, stride, true, padding);
  conv.RandomFill();
  Convolution2DGEMM conv_gemm(filter_size, stride, padding, tensor_size, in_channels, out_channels);
  conv_gemm.ConvertFromConvolution2D(conv);

  // two linear layers, each used by both paths
  Linear2D linear(linear_in, linear_out, false);
  linear.RandomFill();
  Linear2D linear2(linear_out, linear2_out, false);
  linear2.RandomFill();

  // pad_size 4 so the row stride stays float4-friendly
  Tensor input(batch_size, tensor_size, tensor_size, in_channels, true, true, 4);
  input.RandomFill();

  // GEMM path: Tensor -> TensorGEMM -> (custom kernel) -> TensorGEMM -> (cuBLAS) -> TensorGEMM
  TensorGEMM conv_out_gemm = conv_gemm(input);

  // outputs allocated up front: 1 channel, one square "image" per row
  TensorGEMM linear_out_gemm(batch_size, linear_out_width, 1, 1);
  linear(conv_out_gemm, linear_out_gemm);            // 128 channels -> LinearGEMM kernel

  TensorGEMM linear2_out_gemm(batch_size, linear2_out_width, 1, 1);
  linear2(linear_out_gemm, linear2_out_gemm);        // 1 channel    -> cublasSgemm

  Tensor linear_out_converted  = linear_out_gemm.ToTensor();    // (N, 64, 64, 1), rows padded to 4
  Tensor linear2_out_converted = linear2_out_gemm.ToTensor();   // (N, 32, 32, 1), rows padded to 4

  // regular path: the cuBLAS linear wants an unpadded input
  Tensor conv_out_regular = conv(input);
  conv_out_regular.Unpad();
  Tensor linear_out_regular  = linear(conv_out_regular);
  Tensor linear2_out_regular = linear2(linear_out_regular);

  // shapes differ (e.g. 64x64 vs 4096x1) so operator== would refuse, but the memory
  // layouts are identical: compare the buffers directly
  assert(linear_out_converted.imageSize()  == linear_out);
  assert(linear2_out_converted.imageSize() == linear2_out);

  const bool match1 = Utils::Compare(linear_out_converted._dev_data, linear_out_regular._dev_data,
                                     linear_out_regular.totalSize());
  const bool match2 = Utils::Compare(linear2_out_converted._dev_data, linear2_out_regular._dev_data,
                                     linear2_out_regular.totalSize());

  std::cout << "linear 1 (custom kernel): " << (match1 ? "PASS" : "FAIL") << "\n";
  std::cout << "linear 2 (cuBLAS):        " << (match2 ? "PASS" : "FAIL") << "\n";
  const bool match = match1 && match2;
  assert(match);

  conv.Clear();
  conv_gemm.Clear();
  linear.Clear();
  linear2.Clear();
  input.Clear();
  conv_out_gemm.Clear();
  conv_out_regular.Clear();
  linear_out_gemm.Clear();
  linear2_out_gemm.Clear();
  linear_out_converted.Clear();
  linear2_out_converted.Clear();
  linear_out_regular.Clear();
  linear2_out_regular.Clear();

  return match ? 0 : 1;
}