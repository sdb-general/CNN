#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Linear.h"
#include "Loss.h"
#include "Tensor.h"
#include "TensorGEMM.h"

#include <cassert>
#include <iostream>

/*
  Two linear layers, TensorGEMM path vs regular Tensor path:

    conv -> [128-channel TensorGEMM] -> linear1 -> [1-channel TensorGEMM] -> linear2 -> MSE vs random target

  linear1.Backward gets a 128-channel TensorGEMM  -> strided-batched branch
  linear2.Backward gets a 1-channel TensorGEMM    -> plain sgemm branch

  Every forward output and every gradient is checked against the regular path.
  No activations between layers.
*/

const int tensor_size  = 20;
const int filter_size  = 5;
const int stride       = 1;   // fused conv kernel is hardcoded to 1
const int padding      = 0;   // fused conv kernel is hardcoded to 0
const int in_channels  = 6;
const int out_channels = 128; // channels of the TensorGEMM fed to linear1
const int batch_size   = 160; // not a multiple of 128, so the last image tile is partial

// linear(TensorGEMM&) returns a square 1-channel TensorGEMM, so every linear output must be a perfect square
const int out_width     = 1 + (tensor_size + 2*padding - filter_size) / stride; // 16
const int linear1_in    = out_channels * out_width * out_width;                 // 32768
const int hidden_width  = 64;
const int linear1_out   = hidden_width * hidden_width;                          // 4096
const int output_width  = 32;
const int linear2_out   = output_width * output_width;                          // 1024

bool Check(const char* name, bool ok) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  return ok;
}

// TensorGEMM [c][n][p] -> padded Tensor [n][c][p] -> unpadded -> flat (N, C*w*w, 1, 1),
// i.e. the same kind of Tensor the regular linear path produces and consumes
Tensor ToFlatTensor(TensorGEMM& t) {
  Tensor out = t.ToTensor();
  out.Unpad();
  out.Resize(t._channels * t._width * t._width, 1, 1);
  return out;
}

int main() {
  static_assert(stride == 1,  "fused kernel is stride-1 only");
  static_assert(padding == 0, "fused kernel is padding-0 only");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert((out_width * out_width) % 4 == 0, "conv TensorGEMM images must need no padding");
  static_assert(linear1_out % 4 == 0 && linear2_out % 4 == 0, "linear output TensorGEMMs must need no padding");
  static_assert(linear1_out % 128 == 0, "multi-channel linear kernel's A loader has no row bounds check yet");

  // conv layers sharing weights. with_relu MUST be false - the fused kernel has no relu
  Convolution2D conv(in_channels, out_channels, filter_size, false, stride, true, padding);
  conv.RandomFill();
  Convolution2DGEMM conv_gemm(filter_size, stride, padding, tensor_size, in_channels, out_channels);
  conv_gemm.ConvertFromConvolution2D(conv);

  // linear layers, each shared by both paths
  Linear2D linear1(linear1_in,  linear1_out, false);
  Linear2D linear2(linear1_out, linear2_out, false);
  linear1.RandomFill();
  linear2.RandomFill();

  // pad_size 4 so the row stride stays float4-friendly
  Tensor input(batch_size, tensor_size, tensor_size, in_channels, true, true, 4);
  input.RandomFill();

  // the arbitrary vector we measure the error against
  Tensor target(batch_size, linear2_out, 1, 1, true, false);
  target.RandomFill();

  // ================= forward =================
  // GEMM path
  TensorGEMM x_gemm = conv_gemm(input);   // 128 channels, 16x16
  TensorGEMM h_gemm = linear1(x_gemm);    // 1 channel, 64x64
  TensorGEMM y_gemm = linear2(h_gemm);    // 1 channel, 32x32

  Tensor h_converted = ToFlatTensor(h_gemm);   // (N, 4096, 1, 1)
  Tensor y_converted = ToFlatTensor(y_gemm);   // (N, 1024, 1, 1)

  // regular path: unpad, then flatten so Backward's width == in_size assert holds
  Tensor x_reg = conv(input);
  x_reg.Unpad();
  x_reg.Resize(linear1_in, 1, 1);
  Tensor h_reg = linear1(x_reg);
  Tensor y_reg = linear2(h_reg);

  // ================= loss =================
  Tensor dy_gemm = MSELossDeriv(y_converted, target);
  Tensor dy_reg  = MSELossDeriv(y_reg,       target);

  // ================= backward: linear2 (single channel) =================
  // gradients accumulate (beta = 1), and GetDeviceArray zeroes them
  Tensor dw2_gemm(1, linear1_out, linear2_out, 1, true, false);
  Tensor dw2_reg (1, linear1_out, linear2_out, 1, true, false);

  TensorGEMM dh_gemm = linear2.Backward(h_gemm, dy_gemm, dw2_gemm);
  Tensor     dh_reg  = linear2.Backward(h_reg,  dy_reg,  dw2_reg);

  // used both for the comparison and as linear1's output derivative
  Tensor dh_converted = ToFlatTensor(dh_gemm);   // (N, 4096, 1, 1)

  // ================= backward: linear1 (128 channels) =================
  Tensor dw1_gemm(1, linear1_in, linear1_out, 1, true, false);
  Tensor dw1_reg (1, linear1_in, linear1_out, 1, true, false);

  TensorGEMM dx_gemm = linear1.Backward(x_gemm, dh_converted, dw1_gemm);
  Tensor     dx_reg  = linear1.Backward(x_reg,  dh_reg,       dw1_reg);
  cudaDeviceSynchronize();

  Tensor dx_converted = ToFlatTensor(dx_gemm);   // (N, 32768, 1, 1)

  // ================= compare, in the order things were computed =================
  bool ok = true;
  ok &= Check("linear1 forward output          ", h_converted  == h_reg);
  ok &= Check("linear2 forward output          ", y_converted  == y_reg);
  ok &= Check("loss derivative                 ", dy_gemm      == dy_reg);
  ok &= Check("linear2 weight gradient   (1 ch)", dw2_gemm     == dw2_reg);
  ok &= Check("linear2 input gradient    (1 ch)", dh_converted == dh_reg);
  ok &= Check("linear1 weight gradient (128 ch)", dw1_gemm     == dw1_reg);
  ok &= Check("linear1 input gradient  (128 ch)", dx_converted == dx_reg);

  std::cout << (ok ? "PASS" : "FAIL") << "\n";
  assert(ok);

  conv.Clear();
  conv_gemm.Clear();
  linear1.Clear();
  linear2.Clear();
  input.Clear();
  target.Clear();
  x_gemm.Clear();
  x_reg.Clear();
  h_gemm.Clear();
  h_converted.Clear();
  h_reg.Clear();
  y_gemm.Clear();
  y_converted.Clear();
  y_reg.Clear();
  dy_gemm.Clear();
  dy_reg.Clear();
  dw2_gemm.Clear();
  dw2_reg.Clear();
  dh_gemm.Clear();
  dh_converted.Clear();
  dh_reg.Clear();
  dw1_gemm.Clear();
  dw1_reg.Clear();
  dx_gemm.Clear();
  dx_converted.Clear();
  dx_reg.Clear();

  return ok ? 0 : 1;
}
