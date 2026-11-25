#include "ConvolutionGEMM.h"
#include "TensorGEMM.h"
#include "Utils.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

/*
  Checks the GEMM convolutions against a PyTorch reference dumped by scripts/conv_reference.py:

      x -> conv1 (+bias) -> relu -> y1 -> conv2 (+bias) -> relu -> y2,  backward from a random dY2

  Generate the data first, from the repo root:
      python scripts/conv_reference.py
  then run this test from the repo root, or pass the data directory as the first argument.

  Each backward step is fed the reference's own activations and gradients rather than the ones
  computed here. A pre-relu value within rounding distance of 0 can land on opposite sides of 0
  in fp32 and fp64, which flips that element's relu mask and changes the gradient by far more
  than the tolerance. Feeding the reference values keeps the masks identical, and means a
  failure points at exactly one step.
*/

// must match the constants at the top of scripts/conv_reference.py
const int batch_size   = 32;
const int tensor_size  = 40;
const int filter_size  = 5;
const int in_channels  = 6;
const int mid_channels = 128;
const int out_channels = 128;
const int stride1 = 1, padding1 = 2;   // 40 -> 40
const int stride2 = 2, padding2 = 1;   // 40 -> 19

constexpr int ConvWidth(int w, int s, int p) { return 1 + (w + 2*p - filter_size) / s; }

const int conv1_width = ConvWidth(tensor_size, stride1, padding1);
const int conv2_width = ConvWidth(conv1_width, stride2, padding2);

// the reference is float64, so this measures only our own fp32 rounding. The K sums run
// to ~50k terms, so a few 1e-5 of the largest value is expected
const float rel_tol = 1e-4f;

// reads exactly `count` float32s, and fails loudly on a size mismatch
std::vector<float> LoadBin(const std::string& dir, const std::string& name, size_t count) {
  const std::string path = dir + "/" + name + ".bin";
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::cerr << "can't open " << path << " (run scripts/conv_reference.py first)\n";
    std::exit(1);
  }
  if ((size_t)f.tellg() != count * sizeof(float)) {
    std::cerr << path << ": expected " << count << " floats, file holds "
              << f.tellg() / sizeof(float) << " (stale data, or the constants don't match the script)\n";
    std::exit(1);
  }
  f.seekg(0);
  std::vector<float> v(count);
  f.read(reinterpret_cast<char*>(v.data()), count * sizeof(float));
  return v;
}

// [N, C, H, W] host data -> TensorGEMM (rows = channels, images side by side, padding zero)
void UploadNCHW(const std::vector<float>& nchw, TensorGEMM& g) {
  const size_t N = g._num_images, C = g._channels;
  const size_t P = (size_t)g._width * g._width, S = g.imageSize();
  assert(nchw.size() == N * C * P);

  std::vector<float> h(g.totalSize(), 0.0f);
  for (size_t b=0; b<N; b++)
    for (size_t c=0; c<C; c++)
      for (size_t p=0; p<P; p++)
        h[ c*S*N + b*S + p ] = nchw[ (b*C + c)*P + p ];

  cudaMemcpy(g._dev_data, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice);
}

// TensorGEMM -> [N, C, H, W] host data (real pixels only)
std::vector<float> DownloadNCHW(TensorGEMM& g) {
  const size_t N = g._num_images, C = g._channels;
  const size_t P = (size_t)g._width * g._width, S = g.imageSize();

  std::vector<float> h(g.totalSize());
  cudaMemcpy(h.data(), g._dev_data, h.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> nchw(N * C * P);
  for (size_t b=0; b<N; b++)
    for (size_t c=0; c<C; c++)
      for (size_t p=0; p<P; p++)
        nchw[ (b*C + c)*P + p ] = h[ c*S*N + b*S + p ];
  return nchw;
}

// [out, in, kH, kW] host weights -> the GEMM layout (out rows of _K, padding left at zero)
void UploadWeights(Convolution2DGEMM& conv, const std::vector<float>& w) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;
  assert(w.size() == conv._out_channels * row);
  cudaMemcpy2D(
    conv._dev_data, conv._K * sizeof(float),
    w.data(),       row     * sizeof(float),
    row * sizeof(float), conv._out_channels,
    cudaMemcpyHostToDevice);
}

bool CompareValues(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float max_ref = 0.0f, max_diff = 0.0f;
  for (size_t i=0; i<a.size(); i++) {
    max_ref  = std::max(max_ref,  std::fabs(b[i]));
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  const bool match = max_diff <= rel_tol * max_ref;
  std::cout << label << ": " << (match ? "PASS" : "FAIL")
            << "  (max |diff| " << max_diff << ", max |ref| " << max_ref << ")\n";
  return match;
}

bool CompareTensor(const char* label, TensorGEMM& gemm, const std::vector<float>& ref) {
  return CompareValues(label, DownloadNCHW(gemm), ref);
}

// gradient is the padded GEMM layout (_M rows of _K), ref is [out, in, kH, kW].
// Also checks that every padded row/col came out exactly zero
bool CompareWeightGradient(const char* label, Convolution2DGEMM& conv, float* gradient, const std::vector<float>& ref) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;

  std::vector<float> g(conv.totalSize());
  cudaMemcpy(g.data(), gradient, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> real(conv._out_channels * row);
  bool padding_zero = true;
  for (size_t m=0; m<(size_t)conv._M; m++)
    for (size_t n=0; n<(size_t)conv._K; n++) {
      const float v = g[ m*conv._K + n ];
      if (m < (size_t)conv._out_channels and n < row) real[ m*row + n ] = v;
      else padding_zero &= (v == 0.0f);
    }

  const bool match = CompareValues(label, real, ref);
  if (!padding_zero) std::cout << label << ": FAIL  (non-zero values in the padding)\n";
  return match and padding_zero;
}

// _bias_gradient holds _M floats: the first _out_channels are real, ref is [out].
// Also checks that the padded entries came out exactly zero
bool CompareBiasGradient(const char* label, Convolution2DGEMM& conv, const std::vector<float>& ref) {
  std::vector<float> g(conv.biasSize());
  cudaMemcpy(g.data(), conv._bias_gradient, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  const std::vector<float> real(g.begin(), g.begin() + conv._out_channels);

  bool padding_zero = true;
  for (size_t m=conv._out_channels; m<g.size(); m++) padding_zero &= (g[m] == 0.0f);

  const bool match = CompareValues(label, real, ref);
  if (!padding_zero) std::cout << label << ": FAIL  (non-zero values in the padding)\n";
  return match and padding_zero;
}

int main(int argc, char** argv) {
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");
  static_assert(mid_channels % 128 == 0 and out_channels % 128 == 0, "M must be a whole number of block tiles");

  const std::string dir = (argc > 1) ? argv[1] : "data/reference/conv";

  const size_t F2      = filter_size * filter_size;
  const size_t pixels0 = tensor_size * tensor_size;
  const size_t pixels1 = conv1_width * conv1_width;
  const size_t pixels2 = conv2_width * conv2_width;

  // ---- layers, loaded with the reference weights and biases ----
  Convolution2DGEMM conv1(filter_size, stride1, padding1, tensor_size, in_channels,  mid_channels, true);
  Convolution2DGEMM conv2(filter_size, stride2, padding2, conv1_width, mid_channels, out_channels, true);

  UploadWeights(conv1, LoadBin(dir, "w1", mid_channels * in_channels  * F2));
  UploadWeights(conv2, LoadBin(dir, "w2", out_channels * mid_channels * F2));
  conv1.CopyBiasToDevice(LoadBin(dir, "b1", mid_channels).data());
  conv2.CopyBiasToDevice(LoadBin(dir, "b2", out_channels).data());

  // ---- forward ----
  TensorGEMM x(batch_size, tensor_size, in_channels);
  UploadNCHW(LoadBin(dir, "x", batch_size * in_channels * pixels0), x);

  TensorGEMM y1 = conv1(x);
  TensorGEMM y2 = conv2(y1);

  const std::vector<float> y1_ref = LoadBin(dir, "y1", batch_size * mid_channels * pixels1);
  const std::vector<float> y2_ref = LoadBin(dir, "y2", batch_size * out_channels * pixels2);

  bool match = true;
  match &= CompareTensor("forward  layer 1 (conv + bias + relu)", y1, y1_ref);
  match &= CompareTensor("forward  layer 2 (conv + bias + relu)", y2, y2_ref);

  // ---- backward, layer 2: fed the reference y1, y2 and dY2 ----
  TensorGEMM y1_in(batch_size, conv1_width, mid_channels);
  TensorGEMM y2_in(batch_size, conv2_width, out_channels);
  TensorGEMM dY2  (batch_size, conv2_width, out_channels);
  UploadNCHW(y1_ref, y1_in);
  UploadNCHW(y2_ref, y2_in);
  UploadNCHW(LoadBin(dir, "dY2", batch_size * out_channels * pixels2), dY2);

  TensorGEMM dY1(batch_size, conv1_width, mid_channels);
  float* dw2 = Utils::GetDeviceArray<float>( conv2.totalSize() );

  // junk in the bias gradient, so the padding check proves the kernel writes the zeros
  Utils::RandomFill(conv2._bias_gradient, conv2.biasSize());

  conv2.Backward(y1_in, y2_in, dY2, dw2, dY1);   // masks dY2 with y2, then dW, db and the passback

  const std::vector<float> dY1_ref = LoadBin(dir, "dY1", batch_size * mid_channels * pixels1);
  match &= CompareWeightGradient("weights  layer 2", conv2, dw2, LoadBin(dir, "dw2", out_channels * mid_channels * F2));
  match &= CompareBiasGradient  ("bias     layer 2", conv2,      LoadBin(dir, "db2", out_channels));
  match &= CompareTensor        ("passback layer 2 -> 1", dY1, dY1_ref);

  // ---- backward, layer 1: fed the reference passback, not the one computed above ----
  TensorGEMM dY1_in(batch_size, conv1_width, mid_channels);
  UploadNCHW(dY1_ref, dY1_in);

  TensorGEMM dX(batch_size, tensor_size, in_channels);
  float* dw1 = Utils::GetDeviceArray<float>( conv1.totalSize() );

  Utils::RandomFill(conv1._bias_gradient, conv1.biasSize());

  conv1.Backward(x, y1_in, dY1_in, dw1, dX);      // masks dY1 with y1, then dW, db and the passback

  match &= CompareWeightGradient("weights  layer 1", conv1, dw1, LoadBin(dir, "dw1", mid_channels * in_channels * F2));
  match &= CompareBiasGradient  ("bias     layer 1", conv1,      LoadBin(dir, "db1", mid_channels));
  match &= CompareTensor        ("passback layer 1", dX, LoadBin(dir, "dX", batch_size * in_channels * pixels0));

  std::cout << (match ? "PASS" : "FAIL") << "\n";

  conv1.Clear();
  conv2.Clear();
  x.Clear();
  y1.Clear();
  y2.Clear();
  y1_in.Clear();
  y2_in.Clear();
  dY2.Clear();
  dY1.Clear();
  dY1_in.Clear();
  dX.Clear();
  cudaFree(dw1);
  cudaFree(dw2);

  return match ? 0 : 1;
}
