#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Linear.h"
#include "Loss.h"
#include "Tensor.h"
#include "TensorGEMM.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

/*
  Backward test: two convolutions, then one linear layer, then MSE loss. No relu, no pooling.

    x -> conv1 -> conv2 -> linear -> y -> MSE vs random target

  Both paths start from the same random input and target and use the same weights. The loss
  gradient is pushed back through the linear layer on each path, giving the linear weight
  gradient and the passback into conv2 (dY2). Each path then feeds its own dY2 into conv2's
  weight gradient, so the conv2 comparison now also carries the small float differences from
  the linear passback.

  Layer 1's output gradient is still the reference passback from layer 2 (the GEMM path has no
  conv dX kernel yet), converted into a TensorGEMM, so the conv1 dW comparison sees identical
  inputs on both sides.
*/

const int tensor_size  = 76;
const int filter_size  = 5;   // the reference gradient kernel launches 32 threads, so size^2 <= 32
const int in_channels  = 6;   // 6*5*5 = 150 taps -> padded to 152, exercises the partial last block in N
const int mid_channels = 128; // layer 1 out == layer 2 in
const int out_channels = 128;
const int batch_size   = 32;
const int stride1 = 1, padding1 = 2;   // 76 -> 76
const int stride2 = 2, padding2 = 2;   // 76 -> 38 (even, so 38^2 needs no float4 padding)

constexpr int ConvWidth(int w, int s, int p) { return 1 + (w + 2*p - filter_size) / s; }

const int conv1_width = ConvWidth(tensor_size, stride1, padding1);
const int conv2_width = ConvWidth(conv1_width, stride2, padding2);

// linear layer: flattened conv2 output -> a square 1-channel "image" (TensorGEMM is square-only)
const int linear_in    = out_channels * conv2_width * conv2_width;   // 128 * 1444 = 184832
const int output_width = 16;
const int linear_out   = output_width * output_width;                // 256

// summation order differs between the two kernels, so compare relative to the
// largest reference value rather than with a fixed absolute tolerance
const float rel_tol = 1e-4f;

std::vector<float> ToHost(const float* dev, size_t size) {
  std::vector<float> host(size);
  cudaMemcpy(host.data(), dev, size*sizeof(float), cudaMemcpyDeviceToHost);
  return host;
}

// TensorGEMM -> unpadded Tensor (the reference kernels want unpadded inputs)
Tensor ToReference(TensorGEMM& gemm) {
  Tensor t = gemm.ToTensor();
  t.Unpad();
  return t;
}

// unpadded Tensor -> TensorGEMM. Host side, since TensorGEMM::FromTensor isn't written yet
void ToGEMM(Tensor& t, TensorGEMM& gemm) {
  assert(!t._pad);
  assert(t._num_images == gemm._num_images);
  assert(t._channels   == gemm._channels);
  assert(t._width      == gemm._width and t._height == gemm._width);

  const size_t pixels = t._width * t._width;
  const size_t slot   = gemm.imageSize();
  const size_t ld     = slot * gemm._num_images;

  std::vector<float> src = ToHost(t._dev_data, t.totalSize());
  std::vector<float> dst(gemm.totalSize(), 0.0f);

  for (int b=0; b<t._num_images; b++)
    for (int c=0; c<t._channels; c++)
      for (size_t p=0; p<pixels; p++)
        dst[ c*ld + b*slot + p ] = src[ (b*t._channels + c)*pixels + p ];

  cudaMemcpy(gemm._dev_data, dst.data(), dst.size()*sizeof(float), cudaMemcpyHostToDevice);
}

bool CompareValues(const char* label, const float* a, const float* b, size_t size) {
  float max_ref = 0.0f, max_diff = 0.0f;
  for (size_t i=0; i<size; i++) {
    max_ref  = std::max(max_ref,  std::fabs(b[i]));
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  const bool match = max_diff <= rel_tol * max_ref;
  std::cout << label << ": " << (match ? "PASS" : "FAIL")
            << "  (max |diff| " << max_diff << ", max |ref| " << max_ref << ")\n";
  return match;
}

// TensorGEMM vs unpadded Tensor holding the same logical data. Only the element order
// matters, so a flattened reference tensor compares fine against a multi-channel one
bool CompareTensors(const char* label, TensorGEMM& gemm, Tensor& regular) {
  Tensor converted = ToReference(gemm);
  assert(converted.totalSize() == regular.totalSize());
  std::vector<float> a = ToHost(converted._dev_data, converted.totalSize());
  std::vector<float> b = ToHost(regular._dev_data,   regular.totalSize());
  converted.Clear();
  return CompareValues(label, a.data(), b.data(), a.size());
}

// every padded slot of a TensorGEMM (padded channel rows, and pixels past width^2) must be zero
bool PaddingIsZero(const char* label, TensorGEMM& gemm) {
  std::vector<float> h = ToHost(gemm._dev_data, gemm.totalSize());

  const size_t slot   = gemm.imageSize();
  const size_t pixels = gemm._width * gemm._width;
  const size_t ld     = slot * gemm._num_images;
  const size_t rows   = gemm.totalSize() / ld;

  size_t bad = 0;
  for (size_t c=0; c<rows; c++)
    for (size_t b=0; b<gemm._num_images; b++)
      for (size_t p=0; p<slot; p++) {
        const bool real = c < gemm._channels and p < pixels;
        if (!real and h[ c*ld + b*slot + p ] != 0.0f) bad++;
      }

  std::cout << label << ": " << (bad == 0 ? "PASS" : "FAIL")
            << "  (" << bad << " non-zero padded values)\n";
  return bad == 0;
}

// gemm_grad is M x _K (padded), ref_grad is out x (in * size^2), packed.
// Also checks that every padded row/col of the GEMM gradient is exactly zero.
bool CompareGradient(const char* label, Convolution2DGEMM& conv, float* gemm_grad, Tensor& ref_grad) {
  const int N  = conv._in_channels * conv._size * conv._size;
  const int ld = conv._K;

  std::vector<float> g = ToHost(gemm_grad,          conv.totalSize());
  std::vector<float> r = ToHost(ref_grad._dev_data, ref_grad.totalSize());

  // pull the real block out of the padded layout
  std::vector<float> g_real(conv._out_channels * N);
  bool padding_zero = true;
  for (int m=0; m<conv._M; m++) {
    for (int n=0; n<ld; n++) {
      const float v = g[ m*ld + n ];
      if (m < conv._out_channels and n < N) g_real[ m*N + n ] = v;
      else padding_zero &= (v == 0.0f);
    }
  }

  bool match = CompareValues(label, g_real.data(), r.data(), g_real.size());
  if (!padding_zero) std::cout << label << ": FAIL  (non-zero values in the padding)\n";
  return match and padding_zero;
}

int main() {
  // the forward GEMM kernels only handle these cases so far
  static_assert(mid_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(out_channels % 128 == 0, "M must be a whole number of block tiles");
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert(filter_size * filter_size <= 32, "reference gradient kernel runs 32 threads");

  // the linear GEMM path walks the padded K (channel * imageSize + pixel) and its weights
  // are not padded, so K only matches the reference linear layer if no pixel padding exists
  static_assert((conv2_width * conv2_width) % 4 == 0, "conv2 output images must need no float4 padding");
  static_assert(linear_in  % 8   == 0, "multi-channel linear kernel needs whole BK tiles");
  static_assert(linear_out % 128 == 0, "multi-channel linear kernel's A loader has no row bounds check yet");
  static_assert(linear_out % 4   == 0, "linear output TensorGEMM must need no padding");

  // reference convolutions. with_relu MUST be false - the GEMM kernels have no relu
  Convolution2D conv1(in_channels,  mid_channels, filter_size, false, stride1, true, padding1);
  Convolution2D conv2(mid_channels, out_channels, filter_size, false, stride2, true, padding2);
  conv1.RandomFill();
  conv2.RandomFill();

  // the GEMM versions, sharing the same weights
  Convolution2DGEMM conv1_gemm(filter_size, stride1, padding1, tensor_size, in_channels,  mid_channels);
  Convolution2DGEMM conv2_gemm(filter_size, stride2, padding2, conv1_width, mid_channels, out_channels);
  conv1_gemm.ConvertFromConvolution2D(conv1);
  conv2_gemm.ConvertFromConvolution2D(conv2);

  // one linear layer, shared by both paths. no relu, no bias
  Linear2D linear(linear_in, linear_out, false);
  linear.RandomFill();

  // ---- random input and target, generated once and shared ----
  TensorGEMM input_gemm(batch_size, tensor_size, in_channels);
  Utils::RandomFill(input_gemm._dev_data, input_gemm.totalSize());
  Tensor input = ToReference(input_gemm);

  // fill only channel 0 (the first num_images * imageSize floats) so the target's padded
  // channel rows stay zero, otherwise the loss kernel writes garbage into dy's padding
  TensorGEMM target_gemm(batch_size, output_width, 1);
  Utils::RandomFill(target_gemm._dev_data, batch_size * target_gemm.imageSize());
  Tensor target = ToReference(target_gemm);
  target.Resize(linear_out, 1, 1);

  // ---- forward ----
  TensorGEMM out1_gemm = conv1_gemm(input_gemm);
  TensorGEMM out2_gemm = conv2_gemm(out1_gemm);
  TensorGEMM y_gemm    = linear(out2_gemm);        // 128 channels -> LinearGEMM kernel

  Tensor out1 = conv1(input);
  Tensor out2 = conv2(out1);
  out2.Resize(linear_in, 1, 1);                    // flatten: the reference linear backward wants it
  Tensor y    = linear(out2);

  // ---- loss ----
  TensorGEMM dy_gemm = MSELossDeriv(y_gemm, target_gemm);
  Tensor     dy      = MSELossDeriv(y,      target);

  // ---- backward through the linear layer. Gradients accumulate, so zero between paths ----
  linear.ZeroGrad();
  TensorGEMM dY2_gemm(batch_size, conv2_width, out_channels);   // shaped like out2_gemm
  linear.Backward(out2_gemm, dy_gemm, dY2_gemm);                // 128 channels -> strided batched
  cudaDeviceSynchronize();
  std::vector<float> linear_grad_gemm = ToHost(linear._gradient, linear.totalSize());

  linear.ZeroGrad();
  Tensor dY2(batch_size, linear_in, 1, 1, true, false);
  linear.Backward(out2, dy, dY2);
  cudaDeviceSynchronize();
  std::vector<float> linear_grad_ref = ToHost(linear._gradient, linear.totalSize());

  // back to image shape for the conv layers
  out2.Resize(conv2_width, conv2_width, out_channels);
  dY2.Resize (conv2_width, conv2_width, out_channels);

  // ---- backward through the convolutions, reference ----
  Tensor grad2(out_channels, filter_size, filter_size, mid_channels, true, false);
  Tensor grad1(mid_channels, filter_size, filter_size, in_channels,  true, false);

  Tensor dY1 = conv2.Backward(out1, dY2, grad2);    // dY1 is the passback into layer 1
  Tensor dX  = conv1.Backward(input, dY1, grad1);

  // ---- backward through the convolutions, GEMM ----
  TensorGEMM dY1_gemm(batch_size, conv1_width, mid_channels);
  ToGEMM(dY1, dY1_gemm);

  float* grad2_gemm = Utils::GetDeviceArray<float>( conv2_gemm.totalSize() );
  float* grad1_gemm = Utils::GetDeviceArray<float>( conv1_gemm.totalSize() );

  // fill with junk first, so the padding check proves the kernel writes the zeros
  Utils::RandomFill(grad2_gemm, conv2_gemm.totalSize());
  Utils::RandomFill(grad1_gemm, conv1_gemm.totalSize());

  conv2_gemm.WeightGradient(out1_gemm,  dY2_gemm, grad2_gemm);
  conv1_gemm.WeightGradient(input_gemm, dY1_gemm, grad1_gemm);

  // ---- compare, in the order things were computed, so a failure says where it started ----
  bool match = true;
  match &= CompareTensors ("forward layer 1",          out1_gemm, out1);
  match &= CompareTensors ("forward layer 2",          out2_gemm, out2);
  match &= CompareTensors ("forward linear",           y_gemm,    y);
  match &= CompareTensors ("loss derivative",          dy_gemm,   dy);
  match &= PaddingIsZero  ("loss derivative padding",  dy_gemm);
  match &= CompareValues  ("gradient linear",          linear_grad_gemm.data(), linear_grad_ref.data(), linear_grad_ref.size());
  match &= CompareTensors ("linear passback",          dY2_gemm,  dY2);
  match &= PaddingIsZero  ("linear passback padding",  dY2_gemm);
  match &= CompareGradient("gradient layer 2",         conv2_gemm, grad2_gemm, grad2);
  match &= CompareGradient("gradient layer 1",         conv1_gemm, grad1_gemm, grad1);
  std::cout << (match ? "PASS" : "FAIL") << "\n";

  conv1.Clear();
  conv2.Clear();
  conv1_gemm.Clear();
  conv2_gemm.Clear();
  linear.Clear();
  input_gemm.Clear();
  input.Clear();
  target_gemm.Clear();
  target.Clear();
  out1_gemm.Clear();
  out2_gemm.Clear();
  y_gemm.Clear();
  out1.Clear();
  out2.Clear();
  y.Clear();
  dy_gemm.Clear();
  dy.Clear();
  dY2_gemm.Clear();
  dY2.Clear();
  grad1.Clear();
  grad2.Clear();
  dY1.Clear();
  dX.Clear();
  dY1_gemm.Clear();
  cudaFree(grad1_gemm);
  cudaFree(grad2_gemm);

  return match ? 0 : 1;
}
