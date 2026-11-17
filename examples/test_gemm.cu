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
const int mid_channels = 128; // layer 1 out == layer 2 in
const int out_channels = 128;
const int batch_size   = 64;

// widths through the network: 76 -conv5-> 72 -pool-> 35 -conv5-> 31 -pool-> 15
constexpr int ConvWidth(int w) { return 1 + (w + 2*padding - filter_size) / stride; }
constexpr int PoolWidth(int w) { return 1 + (w - 3) / 2; }

const int conv1_width = ConvWidth(tensor_size);
const int pool1_width = PoolWidth(conv1_width);
const int conv2_width = ConvWidth(pool1_width);
const int pool2_width = PoolWidth(conv2_width);

bool Check(const char* label, TensorGEMM& gemm, Tensor& regular) {
  Tensor converted = gemm.ToTensor();
  const bool match = (converted == regular);
  std::cout << label << ": " << (match ? "PASS" : "FAIL") << "\n";
  converted.Clear();
  return match;
}

int main() {
  // the fused kernel only handles these cases so far
  static_assert(stride == 1,  "fused kernel is stride-1 only");
  static_assert(padding == 0, "fused kernel is padding-0 only");
  static_assert(mid_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");

  // reference convolutions. with_relu MUST be false - the fused kernel has no relu
  Convolution2D conv1(in_channels,  mid_channels, filter_size, false, stride, true, padding);
  Convolution2D conv2(mid_channels, out_channels, filter_size, false, stride, true, padding);
  conv1.RandomFill();
  conv2.RandomFill();

  // the fused versions, sharing the same weights
  Convolution2DGEMM conv1_gemm(filter_size, stride, padding, tensor_size, in_channels,  mid_channels);
  Convolution2DGEMM conv2_gemm(filter_size, stride, padding, pool1_width, mid_channels, out_channels);
  conv1_gemm.ConvertFromConvolution2D(conv1);
  conv2_gemm.ConvertFromConvolution2D(conv2);

  // pad_size 4 so the row stride stays float4-friendly
  Tensor input(batch_size, tensor_size, tensor_size, in_channels, true, true, 4);
  input.RandomFill();

  // ---- layer 1: Tensor -> TensorGEMM, then pool ----
  TensorGEMM conv1_out_gemm    = conv1_gemm(input);
  Tensor     conv1_out_regular = conv1(input);

  TensorGEMM pool1_out_gemm(batch_size, pool1_width, mid_channels);
  MaxPool2D(conv1_out_gemm, pool1_out_gemm);
  Tensor pool1_out_regular = MaxPool2D(conv1_out_regular);

  // ---- layer 2: TensorGEMM -> TensorGEMM, then pool ----
  TensorGEMM conv2_out_gemm    = conv2_gemm(pool1_out_gemm);
  Tensor     conv2_out_regular = conv2(pool1_out_regular);

  TensorGEMM pool2_out_gemm(batch_size, pool2_width, out_channels);
  MaxPool2D(conv2_out_gemm, pool2_out_gemm);
  Tensor pool2_out_regular = MaxPool2D(conv2_out_regular);

  // compare after each layer, so a failure says which kernel broke
  bool match = true;
  match &= Check("layer 1 (Tensor -> TensorGEMM)",     pool1_out_gemm, pool1_out_regular);
  match &= Check("layer 2 (TensorGEMM -> TensorGEMM)", pool2_out_gemm, pool2_out_regular);
  std::cout << (match ? "PASS" : "FAIL") << "\n";
  assert(match);

  conv1.Clear();
  conv2.Clear();
  conv1_gemm.Clear();
  conv2_gemm.Clear();
  input.Clear();
  conv1_out_gemm.Clear();
  conv1_out_regular.Clear();
  pool1_out_gemm.Clear();
  pool1_out_regular.Clear();
  conv2_out_gemm.Clear();
  conv2_out_regular.Clear();
  pool2_out_gemm.Clear();
  pool2_out_regular.Clear();

  return match ? 0 : 1;
}
