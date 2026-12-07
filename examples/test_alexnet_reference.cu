#include "AlexNet.h"
#include "ConvolutionGEMM.h"
#include "Linear.h"
#include "TensorGEMM.h"
#include "Utils.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

/*
  Checks one full AlexNet training step (Forward, Loss, Backward) against a PyTorch
  reference dumped by scripts/alexnet.py: the logits, the loss, and the weight and bias
  gradients of all 8 layers.

  Generate the data first, from the repo root:
      python scripts/alexnet.py
  then run this test from the repo root, or pass the data directory as the first argument.

  Unlike the per-layer tests, this can't feed each layer the reference activations: the
  network runs end to end on its own values. A pre-relu value within rounding distance of 0
  can then land on opposite sides of 0 in fp32 and fp64 and flip that element's relu mask,
  and a max-pool window whose top two values are within rounding of each other can pick a
  different winner, sending that window's gradient one pixel over. That only happens behind
  a pool, so only the conv gradients get the loose tolerance. A real wiring bug (wrong
  buffer, wrong mask, wrong argmax) gives errors of order 1 relative to the gradient, far
  above either tolerance.
*/

// must match the constants at the top of scripts/alexnet.py
const unsigned batch_size  = 32;
const int      num_classes = 1000;

// logits, loss and the fc layers: no pool upstream of them, so they match to ~1e-6
const float rel_tol_exact = 1e-4f;
// conv layers: sit behind max pools, whose fp32/fp64 argmax near-ties move a few gradients
// by a pixel. Worst seen: conv2 dW at 1.1e-2
const float rel_tol_conv  = 2e-2f;

// Reaches into AlexNet's private layers and buffers. Declared a friend in AlexNet.h
struct AlexNetInspector {
  static Convolution2DGEMM& Conv(AlexNet& net, int i) {
    Convolution2DGEMM* convs[] = { &net._conv1, &net._conv2, &net._conv3, &net._conv4, &net._conv5 };
    return *convs[i - 1];
  }
  static Linear2D& FC(AlexNet& net, int i) {
    Linear2D* fcs[] = { &net._fc6, &net._fc7, &net._fc8 };
    return *fcs[i - 6];
  }
  static TensorGEMM& Input (AlexNet& net) { return net._x;  }
  static TensorGEMM& Logits(AlexNet& net) { return net._y8; }
};

// reads exactly `count` values, and fails loudly on a size mismatch
template<typename T>
std::vector<T> LoadBin(const std::string& dir, const std::string& name, size_t count) {
  const std::string path = dir + "/" + name + ".bin";
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::cerr << "can't open " << path << " (run scripts/alexnet.py first)\n";
    std::exit(1);
  }
  if ((size_t)f.tellg() != count * sizeof(T)) {
    std::cerr << path << ": expected " << count << " values, file holds "
              << f.tellg() / sizeof(T) << " (stale data, or the constants don't match the script)\n";
    std::exit(1);
  }
  f.seekg(0);
  std::vector<T> v(count);
  f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T));
  return v;
}

// [N, C, H, W] host data -> TensorGEMM (rows = channels, images side by side, padding zero)
void UploadNCHW(const std::vector<float>& nchw, TensorGEMM& g) {
  const size_t N = g._num_images, C = g._channels;
  const size_t P = (size_t)g._width * g._width, S = g._image_size;
  assert(nchw.size() == N * C * P);

  std::vector<float> h(g.totalSize(), 0.0f);
  for (size_t b=0; b<N; b++)
    for (size_t c=0; c<C; c++)
      for (size_t p=0; p<P; p++)
        h[ c*S*N + b*S + p ] = nchw[ (b*C + c)*P + p ];

  cudaMemcpy(g._dev_data, h.data(), h.size()*sizeof(float), cudaMemcpyHostToDevice);
}

// ---- loading the reference parameters ----

// [out, in, kH, kW] -> the GEMM layout (out rows of _K, padding left at zero), then rebuild
// the shuffled copy InputGradient reads
void LoadConv(Convolution2DGEMM& conv, const std::string& dir, const std::string& name) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;
  const std::vector<float> w = LoadBin<float>(dir, name + "_w", conv._out_channels * row);
  cudaMemcpy2D(
    conv._dev_data, conv._K * sizeof(float),
    w.data(),       row     * sizeof(float),
    row * sizeof(float), conv._out_channels,
    cudaMemcpyHostToDevice);
  conv.ShuffleWeights();

  conv.CopyBiasToDevice(LoadBin<float>(dir, name + "_b", conv._out_channels).data());
}

// [real_out, in] -> padded Linear layout. real_out < _out_size for fc8 (1000 of 1024): the
// missing rows are padded with zeros on the host, so the extra outputs stay exactly zero
void LoadLinear(Linear2D& fc, int real_out, const std::string& dir, const std::string& name) {
  std::vector<float> w = LoadBin<float>(dir, name + "_w", (size_t)real_out * fc._in_size);
  std::vector<float> b = LoadBin<float>(dir, name + "_b", real_out);
  w.resize((size_t)fc._out_size * fc._in_size, 0.0f);
  b.resize(fc._out_size, 0.0f);

  fc.CopyToDevice(w.data());        // scatters packed rows into the per-channel padded layout
  fc.CopyBiasToDevice(b.data());
}

// ---- comparisons ----

bool CompareValues(const std::string& label, const std::vector<float>& a, const std::vector<float>& b, float tol) {
  assert(a.size() == b.size());
  float max_ref = 0.0f, max_diff = 0.0f;
  size_t worst = 0;
  for (size_t i=0; i<a.size(); i++) {
    max_ref = std::max(max_ref, std::fabs(b[i]));
    const float d = std::fabs(a[i] - b[i]);
    if (d > max_diff) { max_diff = d; worst = i; }
  }
  const bool match = max_diff <= tol * max_ref;
  std::cout << label << ": " << (match ? "PASS" : "FAIL")
            << "  (max |diff| " << max_diff << " at " << worst << ", max |ref| " << max_ref << ")\n";
  return match;
}

bool PaddingZero(const std::string& label, bool zero) {
  if (!zero) std::cout << label << ": FAIL  (non-zero values in the padding)\n";
  return zero;
}

// _gradient is _M rows of _K; the real block is _out_channels x (in * F^2)
bool CompareConv(const std::string& name, Convolution2DGEMM& conv, const std::string& dir) {
  const size_t row = (size_t)conv._in_channels * conv._size * conv._size;

  std::vector<float> g(conv.totalSize());
  cudaMemcpy(g.data(), conv._gradient, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> real(conv._out_channels * row);
  bool zero = true;
  for (size_t m=0; m<(size_t)conv._M; m++)
    for (size_t n=0; n<(size_t)conv._K; n++) {
      const float v = g[ m*conv._K + n ];
      if (m < (size_t)conv._out_channels and n < row) real[ m*row + n ] = v;
      else zero &= (v == 0.0f);
    }

  std::vector<float> db(conv.biasSize());
  cudaMemcpy(db.data(), conv._bias_gradient, db.size()*sizeof(float), cudaMemcpyDeviceToHost);
  bool db_zero = true;
  for (size_t m=conv._out_channels; m<db.size(); m++) db_zero &= (db[m] == 0.0f);
  db.resize(conv._out_channels);

  bool match = true;
  match &= CompareValues(name + " dW", real, LoadBin<float>(dir, name + "_dw", conv._out_channels * row), rel_tol_conv);
  match &= PaddingZero  (name + " dW", zero);
  match &= CompareValues(name + " db", db,   LoadBin<float>(dir, name + "_db", conv._out_channels), rel_tol_conv);
  match &= PaddingZero  (name + " db", db_zero);
  return match;
}

// _gradient is _out_size rows of _ld (_in_channels blocks of _in_stride, the first _in_pixels
// real). Only the first real_out rows are real; for fc8 the other 24 must be exactly zero
bool CompareLinear(const std::string& name, Linear2D& fc, int real_out, const std::string& dir) {
  std::vector<float> g(fc.totalSizePadded());
  cudaMemcpy(g.data(), fc._gradient, g.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> real((size_t)real_out * fc._in_size);
  bool zero = true;
  for (size_t o=0; o<(size_t)fc._out_size; o++)
    for (size_t c=0; c<(size_t)fc._in_channels; c++)
      for (size_t p=0; p<(size_t)fc._in_stride; p++) {
        const float v = g[ o*fc._ld + c*fc._in_stride + p ];
        if (o < (size_t)real_out and p < (size_t)fc._in_pixels) real[ o*fc._in_size + c*fc._in_pixels + p ] = v;
        else zero &= (v == 0.0f);
      }

  std::vector<float> db(fc.biasSize());
  cudaMemcpy(db.data(), fc._bias_gradient, db.size()*sizeof(float), cudaMemcpyDeviceToHost);
  bool db_zero = true;
  for (size_t m=real_out; m<db.size(); m++) db_zero &= (db[m] == 0.0f);
  db.resize(real_out);

  bool match = true;
  match &= CompareValues(name + " dW", real, LoadBin<float>(dir, name + "_dw", (size_t)real_out * fc._in_size), rel_tol_exact);
  match &= PaddingZero  (name + " dW", zero);
  match &= CompareValues(name + " db", db,   LoadBin<float>(dir, name + "_db", real_out), rel_tol_exact);
  match &= PaddingZero  (name + " db", db_zero);
  return match;
}

// _y8 is one image per row of _image_size (1024); the first num_classes are the real logits
bool CompareLogits(TensorGEMM& y, const std::string& dir) {
  const size_t ld = y._image_size;
  std::vector<float> h(y.totalSize());
  cudaMemcpy(h.data(), y._dev_data, h.size()*sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> real(batch_size * num_classes);
  bool zero = true;
  for (size_t n=0; n<batch_size; n++)
    for (size_t c=0; c<ld; c++) {
      if (c < (size_t)num_classes) real[ n*num_classes + c ] = h[ n*ld + c ];
      else zero &= (h[ n*ld + c ] == 0.0f);
    }

  bool match = CompareValues("forward  logits", real, LoadBin<float>(dir, "logits", batch_size * num_classes), rel_tol_exact);
  match &= PaddingZero("forward  logits", zero);
  return match;
}

int main(int argc, char** argv) {
  static_assert(batch_size % 32 == 0, "TensorGEMM requires this");

  const std::string dir = (argc > 1) ? argv[1] : "data/reference/alexnet";

  AlexNet net(batch_size);

  // ---- reference parameters and input ----
  for (int i=1; i<=5; i++) LoadConv(AlexNetInspector::Conv(net, i), dir, "conv" + std::to_string(i));
  LoadLinear(AlexNetInspector::FC(net, 6), 4096,        dir, "fc6");
  LoadLinear(AlexNetInspector::FC(net, 7), 4096,        dir, "fc7");
  LoadLinear(AlexNetInspector::FC(net, 8), num_classes, dir, "fc8");

  UploadNCHW(LoadBin<float>(dir, "x", (size_t)batch_size * 3 * 227 * 227), AlexNetInspector::Input(net));
  const std::vector<int> labels = LoadBin<int>(dir, "labels", batch_size);

  // ---- one step, minus the update ----
  net.ZeroGrad();
  net.Forward();
  const float loss = net.Loss(labels.data());
  net.Backward();

  // ---- compare, in data-flow order, so the first FAIL is the first broken step ----
  bool match = true;
  match &= CompareLogits(AlexNetInspector::Logits(net), dir);

  const float loss_ref = LoadBin<float>(dir, "loss", 1)[0];
  const bool  loss_ok  = std::fabs(loss - loss_ref) <= rel_tol_exact * std::fabs(loss_ref);
  std::cout << "loss: " << (loss_ok ? "PASS" : "FAIL") << "  (" << loss << " vs " << loss_ref << ")\n";
  match &= loss_ok;

  match &= CompareLinear("fc8",  AlexNetInspector::FC(net, 8), num_classes, dir);
  match &= CompareLinear("fc7",  AlexNetInspector::FC(net, 7), 4096,        dir);
  match &= CompareLinear("fc6",  AlexNetInspector::FC(net, 6), 4096,        dir);
  for (int i=5; i>=1; i--)
    match &= CompareConv("conv" + std::to_string(i), AlexNetInspector::Conv(net, i), dir);

  std::cout << (match ? "PASS" : "FAIL") << "\n";
  return match ? 0 : 1;
}
