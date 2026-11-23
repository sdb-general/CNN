#include "Convolution.h"
#include "ConvolutionGEMM.h"
#include "Tensor.h"
#include "TensorGEMM.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

/*
  Full backpropagation through two convolutions, no relu, no pooling.

  Reference: Convolution2D::Backward on unpadded Tensors.
  GEMM:      Convolution2DGEMM::WeightGradient + InputGradient on TensorGEMMs.

  Both paths share the input, the weights and the random output gradient. Unlike
  test_gemm_backward, the GEMM path makes its own passback between the layers,
  so layer 1's weight gradient also depends on the GEMM input gradient being right.
*/

const int tensor_size  = 76;
const int filter_size  = 5;   // the reference gradient kernel launches 32 threads, so size^2 <= 32
const int in_channels  = 6;   // 150 taps -> padded to 152; dX rows padded 6 -> 128
const int mid_channels = 128; // layer 1 out == layer 2 in
const int out_channels = 128;
const int batch_size   = 32;
const int stride1 = 1, padding1 = 2;   // 76 -> 76
const int stride2 = 2, padding2 = 1;   // 76 -> 37

constexpr int ConvWidth(int w, int s, int p) { return 1 + (w + 2*p - filter_size) / s; }

const int conv1_width = ConvWidth(tensor_size, stride1, padding1);
const int conv2_width = ConvWidth(conv1_width, stride2, padding2);

// summation order differs between the two paths, so compare relative to the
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

bool CompareTensor(const char* label, TensorGEMM& gemm, Tensor& regular) {
  Tensor converted = ToReference(gemm);
  std::vector<float> a = ToHost(converted._dev_data, converted.totalSize());
  std::vector<float> b = ToHost(regular._dev_data,   regular.totalSize());
  converted.Clear();
  return CompareValues(label, a.data(), b.data(), a.size());
}

// every padded row (channel >= _channels) and padded pixel slot (pixel >= width^2)
// of a TensorGEMM must be exactly zero
bool CheckPadding(const char* label, TensorGEMM& gemm) {
  std::vector<float> h = ToHost(gemm._dev_data, gemm.totalSize());

  const size_t slot   = gemm.imageSize();
  const size_t pixels = gemm._width * gemm._width;
  const size_t ld     = slot * gemm._num_images;
  const size_t rows   = gemm.totalSize() / ld;

  bool zero = true;
  for (size_t r=0; r<rows; r++)
    for (size_t col=0; col<ld; col++) {
      const bool real = r < (size_t)gemm._channels and (col % slot) < pixels;
      if (!real) zero &= (h[ r*ld + col ] == 0.0f);
    }

  std::cout << label << ": " << (zero ? "PASS" : "FAIL") << "\n";
  return zero;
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

  Tensor dY1 = conv2.Backward(out1,  dY2, grad2);   // passback from layer 2 into layer 1
  Tensor dX  = conv1.Backward(input, dY1, grad1);   // passback out of layer 1

  // ---- backward, GEMM ----
  float* grad2_gemm = Utils::GetDeviceArray<float>( conv2_gemm.totalSize() );
  float* grad1_gemm = Utils::GetDeviceArray<float>( conv1_gemm.totalSize() );

  // pre-allocate the passbacks so they can be filled with junk: the padding
  // checks then prove the kernels write the zeros, rather than inheriting them
  TensorGEMM dY1_gemm(batch_size, conv1_width, mid_channels);
  TensorGEMM dX_gemm (batch_size, tensor_size, in_channels);

  Utils::RandomFill(grad2_gemm,         conv2_gemm.totalSize());
  Utils::RandomFill(grad1_gemm,         conv1_gemm.totalSize());
  Utils::RandomFill(dY1_gemm._dev_data, dY1_gemm.totalSize());
  Utils::RandomFill(dX_gemm._dev_data,  dX_gemm.totalSize());

  conv2_gemm.WeightGradient(out1_gemm,  dY2_gemm, grad2_gemm);
  conv2_gemm.InputGradient (dY2_gemm,   dY1_gemm);              // passback from layer 2 into layer 1
  conv1_gemm.WeightGradient(input_gemm, dY1_gemm, grad1_gemm);
  conv1_gemm.InputGradient (dY1_gemm,   dX_gemm);               // passback out of layer 1

  // ---- compare, in data-flow order, so the first FAIL is the first broken step ----
  bool match = true;
  match &= CompareTensor  ("forward  layer 1",          out1_gemm, out1);
  match &= CompareTensor  ("forward  layer 2",          out2_gemm, out2);
  match &= CompareGradient("weights  layer 2",          conv2_gemm, grad2_gemm, grad2);
  match &= CompareTensor  ("passback layer 2 -> 1",     dY1_gemm, dY1);
  match &= CheckPadding   ("passback layer 2 padding",  dY1_gemm);
  match &= CompareGradient("weights  layer 1",          conv1_gemm, grad1_gemm, grad1);
  match &= CompareTensor  ("passback layer 1",          dX_gemm, dX);
  match &= CheckPadding   ("passback layer 1 padding",  dX_gemm);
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
  dX_gemm.Clear();
  cudaFree(grad1_gemm);
  cudaFree(grad2_gemm);

  return match ? 0 : 1;
}
