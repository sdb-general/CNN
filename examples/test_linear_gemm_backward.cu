#include "Linear.h"
#include "Loss.h"
#include "Tensor.h"
#include "TensorGEMM.h"
#include "Utils.h"

#include <cassert>
#include <iostream>

/*
  Two linear layers, TensorGEMM path vs regular Tensor path, forward and backward:

    x [128-channel TensorGEMM] -> linear1 -> h [1-channel TensorGEMM] -> linear2 -> y -> MSE vs random target

  forward:   linear1 gets 128 channels -> LinearGEMM kernel
             linear2 gets 1 channel    -> cublasSgemm
  backward:  linear2 gets 1 channel    -> plain sgemm branch
             linear1 gets 128 channels -> strided-batched branch

  Weight gradients accumulate into each layer's _gradient, so each path zeroes the layers,
  runs backward, and snapshots the gradients. No activations between layers.
*/

const int batch_size   = 288; // 2*128 + 32: the last 128-image tile of the forward kernel is partial
const int in_width     = 16;
const int in_channels  = 128;
const int linear1_in   = in_channels * in_width * in_width;   // 32768

// TensorGEMM outputs are square 1-channel "images", so each linear output must be a perfect square
const int hidden_width = 32;
const int linear1_out  = hidden_width * hidden_width;          // 1024
const int output_width = 16;
const int linear2_out  = output_width * output_width;          // 256

bool Check(const char* name, bool ok) {
  std::cout << name << (ok ? "PASS" : "FAIL") << "\n";
  return ok;
}

// TensorGEMM [c][n][p] -> padded Tensor [n][c][p] -> unpadded -> flat (N, C*w*w, 1, 1)
Tensor ToFlatTensor(TensorGEMM& t) {
  Tensor out = t.ToTensor();
  out.Unpad();
  out.Resize(t._channels * t._width * t._width, 1, 1);
  return out;
}

// flat (N, w*w, 1, 1) Tensor -> 1-channel TensorGEMM. With w*w a multiple of 4 there's no
// padding, so both are the same row-major N x w*w matrix and a straight copy does it
TensorGEMM ToTensorGEMM(const Tensor& t, int width) {
  assert(!t._pad && t._width == width * width && t._height == 1 && t._channels == 1);
  TensorGEMM out(t._num_images, width, 1, 1);
  assert(out.imageSize() == width * width);
  cudaMemcpy(out._dev_data, t._dev_data, t.totalSize() * sizeof(float), cudaMemcpyDeviceToDevice);
  return out;
}

// copy a layer's accumulated weight gradient into a Tensor shaped like the weights
Tensor SnapshotGradient(const Linear2D& layer) {
  Tensor out(1, layer._in_size, layer._out_size, 1, true, false);
  cudaMemcpy(out._dev_data, layer._gradient, layer.totalSize() * sizeof(float), cudaMemcpyDeviceToDevice);
  return out;
}

int main() {
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert((in_width * in_width) % 4 == 0, "linear weights aren't padded, so input TensorGEMM images must need no padding");
  static_assert(linear1_out % 4 == 0 && linear2_out % 4 == 0, "linear output TensorGEMMs must need no padding");
  static_assert(linear1_in % 8 == 0, "multi-channel linear kernel needs whole BK tiles");
  static_assert(linear1_out % 128 == 0, "multi-channel linear kernel's A loader has no row bounds check yet");

  // linear layers, each shared by both paths
  Linear2D linear1(linear1_in,  linear1_out, false);
  Linear2D linear2(linear1_out, linear2_out, false);
  linear1.RandomFill();
  linear2.RandomFill();

  // the large input, built as a TensorGEMM and converted for the regular path
  TensorGEMM x_gemm(batch_size, in_width, in_channels);
  Utils::RandomFill(x_gemm._dev_data, x_gemm.totalSize());
  Tensor x_reg = ToFlatTensor(x_gemm);   // (N, 32768, 1, 1)

  // the arbitrary vector we measure the error against
  Tensor target(batch_size, linear2_out, 1, 1, true, false);
  target.RandomFill();

  // ================= forward =================
  TensorGEMM h_gemm(batch_size, hidden_width, 1, 1);
  TensorGEMM y_gemm(batch_size, output_width, 1, 1);
  linear1(x_gemm, h_gemm);   // 128 channels -> LinearGEMM kernel
  linear2(h_gemm, y_gemm);   // 1 channel    -> cublasSgemm

  Tensor h_reg = linear1(x_reg);
  Tensor y_reg = linear2(h_reg);

  Tensor h_converted = ToFlatTensor(h_gemm);   // (N, 1024, 1, 1)
  Tensor y_converted = ToFlatTensor(y_gemm);   // (N, 256, 1, 1)

  // ================= loss =================
  Tensor dy_converted = MSELossDeriv(y_converted, target);
  Tensor dy_reg       = MSELossDeriv(y_reg,       target);
  TensorGEMM dy_gemm  = ToTensorGEMM(dy_converted, output_width);

  // ================= backward: GEMM path =================
  linear1.ZeroGrad();
  linear2.ZeroGrad();

  TensorGEMM dh_gemm(batch_size, hidden_width, 1, 1);        // shaped like h_gemm
  TensorGEMM dx_gemm(batch_size, in_width, in_channels);     // shaped like x_gemm
  linear2.Backward(h_gemm, y_gemm, dy_gemm, dh_gemm);        // 1 channel    -> sgemm
  linear1.Backward(x_gemm, h_gemm, dh_gemm, dx_gemm);        // 128 channels -> strided batched
  cudaDeviceSynchronize();

  Tensor dw1_gemm = SnapshotGradient(linear1);
  Tensor dw2_gemm = SnapshotGradient(linear2);

  // ================= backward: regular path =================
  linear1.ZeroGrad();
  linear2.ZeroGrad();

  Tensor dh_reg(batch_size, linear1_out, 1, 1, true, false);
  Tensor dx_reg(batch_size, linear1_in,  1, 1, true, false);
  linear2.Backward(h_reg, y_reg, dy_reg, dh_reg);
  linear1.Backward(x_reg, h_reg, dh_reg, dx_reg);
  cudaDeviceSynchronize();

  Tensor dw1_reg = SnapshotGradient(linear1);
  Tensor dw2_reg = SnapshotGradient(linear2);

  Tensor dh_converted = ToFlatTensor(dh_gemm);   // (N, 1024, 1, 1)
  Tensor dx_converted = ToFlatTensor(dx_gemm);   // (N, 32768, 1, 1)

  // ================= compare, in the order things were computed =================
  bool ok = true;
  ok &= Check("linear1 forward output:            ", h_converted  == h_reg);
  ok &= Check("linear2 forward output:            ", y_converted  == y_reg);
  ok &= Check("loss derivative:                   ", dy_converted == dy_reg);
  ok &= Check("linear2 weight gradient   (1 ch):  ", dw2_gemm     == dw2_reg);
  ok &= Check("linear2 passed backwards  (1 ch):  ", dh_converted == dh_reg);
  ok &= Check("linear1 weight gradient (128 ch):  ", dw1_gemm     == dw1_reg);
  ok &= Check("linear1 passed backwards (128 ch): ", dx_converted == dx_reg);

  std::cout << "overall:                           " << (ok ? "PASS" : "FAIL") << "\n";
  assert(ok);

  linear1.Clear();      linear2.Clear();
  x_gemm.Clear();       x_reg.Clear();        target.Clear();
  h_gemm.Clear();       h_reg.Clear();        h_converted.Clear();
  y_gemm.Clear();       y_reg.Clear();        y_converted.Clear();
  dy_converted.Clear(); dy_reg.Clear();       dy_gemm.Clear();
  dh_gemm.Clear();      dh_reg.Clear();       dh_converted.Clear();
  dx_gemm.Clear();      dx_reg.Clear();       dx_converted.Clear();
  dw1_gemm.Clear();     dw1_reg.Clear();
  dw2_gemm.Clear();     dw2_reg.Clear();

  return ok ? 0 : 1;
}
