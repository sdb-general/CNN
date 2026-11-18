#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Tensor.h"
#include "TensorGEMM.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

/*
  Weight gradient test: two convolutions, no relu, no pooling.

  Both paths start from the same random input and use the same weights. Layer 2's
  output gradient is a random tensor, and layer 1's output gradient is the reference
  passback from layer 2 (the GEMM path has no dX kernel yet), converted into a
  TensorGEMM. So each dW comparison sees identical inputs on both sides, and a
  mismatch can only come from the weight gradient kernels themselves.
*/

const int tensor_size  = 76;
const int filter_size  = 5;   // the reference gradient kernel launches 32 threads, so size^2 <= 32
const int in_channels  = 6;   // 6*5*5 = 150 taps -> padded to 152, exercises the partial last block in N
const int mid_channels = 128; // layer 1 out == layer 2 in
const int out_channels = 128;
const int batch_size   = 32;
const int stride1 = 1, padding1 = 2;   // 76 -> 76
const int stride2 = 2, padding2 = 1;   // 76 -> 37

constexpr int ConvWidth(int w, int s, int p) { return 1 + (w + 2*p - filter_size) / s; }

const int conv1_width = ConvWidth(tensor_size, stride1, padding1);
const int conv2_width = ConvWidth(conv1_width, stride2, padding2);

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

bool CompareForward(const char* label, TensorGEMM& gemm, Tensor& regular) {
  Tensor converted = ToReference(gemm);
  std::vector<float> a = ToHost(converted._dev_data, converted.totalSize());
  std::vector<float> b = ToHost(regular._dev_data,   regular.totalSize());
  converted.Clear();
  return CompareValues(label, a.data(), b.data(), a.size());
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

  // ---- random input and output gradient, generated once and shared ----
  TensorGEMM input_gemm(batch_size, tensor_size, in_channels);
  Utils::RandomFill(input_gemm._dev_data, input_gemm.totalSize());
  Tensor input = ToReference(input_gemm);

  TensorGEMM dY2_gemm(batch_size, conv2_width, out_channels);
  Utils::RandomFill(dY2_gemm._dev_data, dY2_gemm.totalSize());
  Tensor dY2 = ToReference(dY2_gemm);

  // ---- forward ----
  TensorGEMM out1_gemm = conv1_gemm(input_gemm);
  TensorGEMM out2_gemm = conv2_gemm(out1_gemm);

  Tensor out1 = conv1(input);
  Tensor out2 = conv2(out1);

  // ---- backward, reference ----
  Tensor grad2(out_channels, filter_size, filter_size, mid_channels, true, false);
  Tensor grad1(mid_channels, filter_size, filter_size, in_channels,  true, false);

  Tensor dY1 = conv2.Backward(out1, dY2, grad2);    // dY1 is the passback into layer 1
  Tensor dX  = conv1.Backward(input, dY1, grad1);

  // ---- backward, GEMM ----
  TensorGEMM dY1_gemm(batch_size, conv1_width, mid_channels);
  ToGEMM(dY1, dY1_gemm);

  float* grad2_gemm = Utils::GetDeviceArray<float>( conv2_gemm.totalSize() );
  float* grad1_gemm = Utils::GetDeviceArray<float>( conv1_gemm.totalSize() );

  // fill with junk first, so the padding check proves the kernel writes the zeros
  Utils::RandomFill(grad2_gemm, conv2_gemm.totalSize());
  Utils::RandomFill(grad1_gemm, conv1_gemm.totalSize());

  conv2_gemm.WeightGradient(out1_gemm,  dY2_gemm, grad2_gemm);
  conv1_gemm.WeightGradient(input_gemm, dY1_gemm, grad1_gemm);

  // ---- compare. forward first, so a failure says whether the inputs already differed ----
  bool match = true;
  match &= CompareForward ("forward layer 1",  out1_gemm, out1);
  match &= CompareForward ("forward layer 2",  out2_gemm, out2);
  match &= CompareGradient("gradient layer 2", conv2_gemm, grad2_gemm, grad2);
  match &= CompareGradient("gradient layer 1", conv1_gemm, grad1_gemm, grad1);
  std::cout << (match ? "PASS" : "FAIL") << "\n";

  conv1.Clear();
  conv2.Clear();
  conv1_gemm.Clear();
  conv2_gemm.Clear();
  input_gemm.Clear();
  input.Clear();
  dY2_gemm.Clear();
  dY2.Clear();
  out1_gemm.Clear();
  out2_gemm.Clear();
  out1.Clear();
  out2.Clear();
  grad1.Clear();
  grad2.Clear();
  dY1.Clear();
  dX.Clear();
  dY1_gemm.Clear();
  cudaFree(grad1_gemm);
  cudaFree(grad2_gemm);

  return match ? 0 : 1;
}
