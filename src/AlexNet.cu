#include "AlexNet.h"
#include "Utils.h"
#include "Pool.h"
#include "ReLU.h"
#include "Loss.h"
#include "Utils.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

// He normal over the real block of the GEMM weights, everything else zeroed
void InitConv(Convolution2DGEMM& conv, unsigned long long seed) {
  const unsigned fan_in = conv._in_channels * conv._size * conv._size;

  cudaMemset(conv._dev_data, 0, conv.totalSize() * sizeof(float));   // padding stays exactly zero
  Utils::RandomNormal2D(conv._dev_data, conv._out_channels, fan_in, conv._K,
                        std::sqrt(2.0f / fan_in), seed);

  conv.ZeroBias();
  conv.ZeroGrad();
  cudaMemset(conv._velocity,      0, conv.totalSize() * sizeof(float));
  cudaMemset(conv._bias_velocity, 0, conv.biasSize()  * sizeof(float));

  conv.ShuffleWeights();   // InputGradient reads the shuffled copy
}

// real_out: output rows to fill. fc8 passes kClasses, so its 24 padded rows stay zero.
// gain 2 (He) for layers followed by a relu, 1 (LeCun) for the logits
void InitLinear(Linear2D& fc, unsigned real_out, float gain, unsigned long long seed) {
  cudaMemset(fc._dev_data, 0, fc.totalSizePadded() * sizeof(float));
  Utils::RandomNormal2D(fc._dev_data, real_out * fc._in_channels, fc._in_pixels, fc._in_stride,
                        std::sqrt(gain / fc._in_size), seed);

  fc.ZeroBias();
  fc.ZeroGrad();
  cudaMemset(fc._velocity,      0, fc.totalSizePadded() * sizeof(float));
  cudaMemset(fc._bias_velocity, 0, fc.biasSize()        * sizeof(float));
}

constexpr char     kMagic[8] = {'A','L','E','X','N','E','T','\0'};
constexpr uint32_t kVersion  = 1;

// real rows x cols block (row stride ld on the device) <-> packed host rows x cols
std::vector<float> Gather(const float* dev, size_t rows, size_t cols, size_t ld) {
  std::vector<float> h(rows * cols);
  cudaMemcpy2D(h.data(), cols * sizeof(float), dev, ld * sizeof(float),
               cols * sizeof(float), rows, cudaMemcpyDeviceToHost);
  return h;
}

void Scatter(float* dev, const std::vector<float>& h, size_t rows, size_t cols, size_t ld) {
  cudaMemcpy2D(dev, ld * sizeof(float), h.data(), cols * sizeof(float),
               cols * sizeof(float), rows, cudaMemcpyHostToDevice);
}

// each block is a uint64 count followed by that many floats
void WriteBlock(std::ofstream& f, const std::vector<float>& v) {
  const uint64_t n = v.size();
  f.write(reinterpret_cast<const char*>(&n), sizeof n);
  f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
}

std::vector<float> ReadBlock(std::ifstream& f, size_t expected, const std::string& path) {
  uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), sizeof n);
  if (!f || n != expected)
    throw std::runtime_error(path + ": parameter block holds " + std::to_string(n) +
                             " floats, expected " + std::to_string(expected));
  std::vector<float> v(n);
  f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
  if (!f) throw std::runtime_error(path + ": file ends early");
  return v;
}

} // anonymous namespace

AlexNet::AlexNet(unsigned batch_size, float momentum, float weight_decay)
: _batch_size(batch_size),
  _momentum(momentum),
  _weight_decay(weight_decay),
  _dev_labels(nullptr),
  _dev_losses(nullptr),

  // ---- layers ----   (kernel, stride, padding, input width, in, out, relu)
  _conv1(11, 4, 0, kInputWidth, kInChannels,  96, true),
  _conv2( 5, 1, 2, kPool1Width,  96, 256, true),
  _conv3( 3, 1, 1, kPool2Width, 256, 384, true),
  _conv4( 3, 1, 1, kConv3Width, 384, 384, true),
  _conv5( 3, 1, 1, kConv4Width, 384, 256, true),

  _fc6(256, kPool5Width, 4096, true),     // (in_channels, in_width, out, relu): 256 x 6 x 6 = 9216 in
  _fc7(4096, 4096, true),                 // (in_size, out, relu)
  _fc8(4096, kFC8Out, false),             // logits, no relu

  // ---- activations ----   (images, width, channels[, row_pad])
  _x (batch_size, kInputWidth, kInChannels, 1),   // only read, never written in 128-row tiles
  _y1(batch_size, kConv1Width,  96),
  _p1(batch_size, kPool1Width,  96),
  _a1(batch_size, kPool1Width,  96),
  _y2(batch_size, kConv2Width, 256),
  _p2(batch_size, kPool2Width, 256),
  _a2(batch_size, kPool2Width, 256),
  _y3(batch_size, kConv3Width, 384),
  _y4(batch_size, kConv4Width, 384),
  _y5(batch_size, kConv5Width, 256),
  _p5(batch_size, kPool5Width, 256),
  _a5(batch_size, kPool5Width, 256),
  _y6(batch_size, 64, 1, 1),              // 64^2 = 4096 features
  _y7(batch_size, 64, 1, 1),
  _y8(batch_size, 32, 1, 1),              // 32^2 = 1024 logits, first kClasses real

  // ---- gradients ----
  _dy8(batch_size, 32, 1, 1),
  _dy7(batch_size, 64, 1, 1),
  _dy6(batch_size, 64, 1, 1),
  _dp5(batch_size, kPool5Width, 256),
  _dy5(batch_size, kConv5Width, 256),
  _dy4(batch_size, kConv4Width, 384),
  _dy3(batch_size, kConv3Width, 384),
  _dp2(batch_size, kPool2Width, 256),
  _dy2(batch_size, kConv2Width, 256),
  _dp1(batch_size, kPool1Width,  96),     // default 128-row padding: InputGradient writes _M_backprop rows
  _dy1(batch_size, kConv1Width,  96)
{
  assert(batch_size % 32 == 0 && "TensorGEMM needs a multiple of 32 images");

  _dev_labels = Utils::GetDeviceArray<int>( batch_size );
  _dev_losses = Utils::GetDeviceArray<float>( batch_size );
}

// _x -> _y8. Every activation and argmax buffer that Backward() needs is filled on the way.
// Conv and fc6/fc7 have their relu fused in, so each _y is post-relu
const TensorGEMM& AlexNet::Forward() {
  // ---- features ----
  _conv1(_x,  _y1);                  // 227 x 227 x   3 -> 55 x 55 x  96
  MaxPool2D(_y1, _p1, _a1);          //                  -> 27 x 27 x  96

  _conv2(_p1, _y2);                  //                  -> 27 x 27 x 256
  MaxPool2D(_y2, _p2, _a2);          //                  -> 13 x 13 x 256

  _conv3(_p2, _y3);                  //                  -> 13 x 13 x 384
  _conv4(_y3, _y4);                  //                  -> 13 x 13 x 384
  _conv5(_y4, _y5);                  //                  -> 13 x 13 x 256
  MaxPool2D(_y5, _p5, _a5);          //                  ->  6 x  6 x 256

  // ---- classifier ----
  _fc6(_p5, _y6);                    // 256 channels -> LinearGEMM kernel, 9216 -> 4096
  _fc7(_y6, _y7);                    // 1 channel    -> cuBLAS + BiasReLU, 4096 -> 4096
  _fc8(_y7, _y8);                    // 1 channel    -> cuBLAS + BiasReLU<false>, 4096 -> 1024

  return _y8;
}

// _dy8 -> every layer's _gradient / _bias_gradient (accumulated: ZeroGrad() between steps).
// _dy8 must already hold d(loss)/d(logits), with the 24 padded logits zeroed (Loss() does this).
// Each layer's Backward masks its incoming gradient in place with its own post-relu output,
// so the activations from the last Forward() must still be intact
void AlexNet::Backward() {
  // ---- classifier ----
  _fc8.Backward(_y7, _y8, _dy8, _dy7);      // no relu, so _y8 isn't read
  _fc7.Backward(_y6, _y7, _dy7, _dy6);      // masks _dy7 with _y7
  _fc6.Backward(_p5, _y6, _dy6, _dp5);      // masks _dy6 with _y6; 256-channel passback

  // ---- features ----
  MaxPool2DLoss(_dp5, _a5, _dy5);           // 6x6 -> 13x13: scatter to the argmaxes (clears _dy5 first)
  _conv5.Backward(_y4, _y5, _dy5, _dy4);    // masks _dy5 with _y5
  _conv4.Backward(_y3, _y4, _dy4, _dy3);
  _conv3.Backward(_p2, _y3, _dy3, _dp2);

  MaxPool2DLoss(_dp2, _a2, _dy2);           // 13x13 -> 27x27
  _conv2.Backward(_p1, _y2, _dy2, _dp1);    // _dp1 has 128 rows: InputGradient writes _M_backprop

  MaxPool2DLoss(_dp1, _a1, _dy1);           // 27x27 -> 55x55

  // conv1: nothing consumes d(loss)/d(image), so skip InputGradient (one of the bigger
  // backward GEMMs) and do the mask + parameter gradients by hand
  ReLUBackward(_y1, _dy1);
  _conv1.WeightGradient(_x, _dy1);
  _conv1.BiasGradient(_dy1);
}

// host_batch holds _x.totalSize() floats, already in TensorGEMM layout: 3 channel rows, each
// holding every image's 227x227 pixels back to back, each image padded to pad4(227^2) = 51532
// floats with zeros. One copy, no reshuffle
void AlexNet::SetInput(const float* host_batch) {
  assert(host_batch != nullptr);
  cudaMemcpy(_x._dev_data, host_batch, _x.totalSize() * sizeof(float), cudaMemcpyHostToDevice);
}

// Number of images in the last Forward() whose highest logit, over the first kClasses, is
// the label. The 24 padded logits are ignored. Ties go to the lowest class index
int AlexNet::Correct(const int* host_labels) {
  const size_t ld = _y8._image_size;   // 1024: one image per row
  std::vector<float> logits(_y8.totalSize());
  cudaMemcpy(logits.data(), _y8._dev_data, logits.size() * sizeof(float), cudaMemcpyDeviceToHost);

  int correct = 0;
  for (unsigned n = 0; n < _batch_size; n++) {
    const float* row  = logits.data() + n * ld;
    const int    pred = (int)(std::max_element(row, row + kClasses) - row);
    correct += (pred == host_labels[n]);
  }
  return correct;
}

void AlexNet::Save(const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("can't open " + path + " for writing");

  f.write(kMagic, sizeof kMagic);
  f.write(reinterpret_cast<const char*>(&kVersion), sizeof kVersion);

  for (const ParamView& p : Params()) {
    WriteBlock(f, Gather(p.data,     p.rows, p.cols, p.ld));
    WriteBlock(f, Gather(p.velocity, p.rows, p.cols, p.ld));
  }
  if (!f) throw std::runtime_error("error writing " + path);
}

void AlexNet::Load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("can't open " + path);

  char     magic[8];
  uint32_t version = 0;
  f.read(magic, sizeof magic);
  f.read(reinterpret_cast<char*>(&version), sizeof version);
  if (!f || std::memcmp(magic, kMagic, sizeof kMagic) != 0 || version != kVersion)
    throw std::runtime_error(path + ": not an AlexNet checkpoint (or a different version)");

  for (const ParamView& p : Params()) {
    const size_t n = p.rows * p.cols;
    const std::vector<float> w = ReadBlock(f, n, path);
    const std::vector<float> v = ReadBlock(f, n, path);

    // zero the whole buffer first, so the padding is exactly zero whatever was there before
    cudaMemset(p.data,     0, p.total * sizeof(float));
    cudaMemset(p.velocity, 0, p.total * sizeof(float));
    Scatter(p.data,     w, p.rows, p.cols, p.ld);
    Scatter(p.velocity, v, p.rows, p.cols, p.ld);
  }

  // gradients don't belong to the checkpoint, and the convs' shuffled copies are now stale
  ZeroGrad();
  for (Convolution2DGEMM* c : { &_conv1, &_conv2, &_conv3, &_conv4, &_conv5 }) c->ShuffleWeights();
}


// every parameter buffer, in a fixed order: conv1..conv5 then fc6..fc8, weights before bias
std::vector<AlexNet::ParamView> AlexNet::Params() {
  std::vector<ParamView> p;

  for (Convolution2DGEMM* c : { &_conv1, &_conv2, &_conv3, &_conv4, &_conv5 }) {
    const size_t fan_in = (size_t)c->_in_channels * c->_size * c->_size;
    p.push_back({ c->_dev_data, c->_velocity,      (size_t)c->_out_channels, fan_in, (size_t)c->_K, c->totalSize() });
    p.push_back({ c->_bias,     c->_bias_velocity, 1, (size_t)c->_out_channels, (size_t)c->_out_channels, c->biasSize() });
  }

  // fc8 has 1024 outputs but only kClasses are real; the other 24 rows are never saved or loaded
  const int real_out[] = { 4096, 4096, kClasses };
  Linear2D* fcs[]      = { &_fc6, &_fc7, &_fc8 };
  for (int i = 0; i < 3; i++) {
    Linear2D& fc = *fcs[i];
    // [out, C*P] packed <-> (out * C) rows of P inside rows of _in_stride: same view as CopyToDevice
    p.push_back({ fc._dev_data, fc._velocity,      (size_t)real_out[i] * fc._in_channels, (size_t)fc._in_pixels,
                  (size_t)fc._in_stride, fc.totalSizePadded() });
    p.push_back({ fc._bias,     fc._bias_velocity, 1, (size_t)real_out[i], (size_t)real_out[i], fc.biasSize() });
  }
  return p;
}


float AlexNet::Loss(const int* host_labels) {
  // an out-of-range label would read past the real logits
  for (unsigned i = 0; i < _batch_size; i++)
    assert(host_labels[i] >= 0 && host_labels[i] < kClasses);

  cudaMemcpy(_dev_labels, host_labels, _batch_size * sizeof(int), cudaMemcpyHostToDevice);

  SoftmaxCrossEntropy(_y8, _dev_labels, kClasses, _dy8, _dev_losses);

  // B floats back to the host: summed in double, so the mean doesn't depend on the order
  std::vector<float> losses(_batch_size);
  cudaMemcpy(losses.data(), _dev_losses, _batch_size * sizeof(float), cudaMemcpyDeviceToHost);

  double total = 0.0;
  for (float l : losses) total += l;
  return (float)(total / _batch_size);
}

void AlexNet::Initialise(unsigned long long seed) {
  // a different seed per layer, so no two layers draw the same numbers
  InitConv(_conv1, seed + 1);
  InitConv(_conv2, seed + 2);
  InitConv(_conv3, seed + 3);
  InitConv(_conv4, seed + 4);
  InitConv(_conv5, seed + 5);

  InitLinear(_fc6, 4096,     2.0f, seed + 6);
  InitLinear(_fc7, 4096,     2.0f, seed + 7);
  InitLinear(_fc8, kClasses, 1.0f, seed + 8);   // no relu after fc8
}

// One SGD-with-momentum update of every parameter, from the gradients accumulated since the
// last ZeroGrad(). Each conv's Step also rebuilds its shuffled backprop weights
void AlexNet::Step(float lr) {
  _conv1.Step(lr, _momentum, _weight_decay);
  _conv2.Step(lr, _momentum, _weight_decay);
  _conv3.Step(lr, _momentum, _weight_decay);
  _conv4.Step(lr, _momentum, _weight_decay);
  _conv5.Step(lr, _momentum, _weight_decay);

  _fc6.Step(lr, _momentum, _weight_decay);
  _fc7.Step(lr, _momentum, _weight_decay);
  _fc8.Step(lr, _momentum, _weight_decay);
}

// gradients accumulate across Backward() calls: clear them before each step's backward pass
void AlexNet::ZeroGrad() {
  _conv1.ZeroGrad();
  _conv2.ZeroGrad();
  _conv3.ZeroGrad();
  _conv4.ZeroGrad();
  _conv5.ZeroGrad();

  _fc6.ZeroGrad();
  _fc7.ZeroGrad();
  _fc8.ZeroGrad();
}

// None of the layer or buffer types free their memory in a destructor, so do it here
AlexNet::~AlexNet() {
  // ---- gradients ----
  _dy1.Clear();
  _dp1.Clear();
  _dy2.Clear();
  _dp2.Clear();
  _dy3.Clear();
  _dy4.Clear();
  _dy5.Clear();
  _dp5.Clear();
  _dy6.Clear();
  _dy7.Clear();
  _dy8.Clear();

  // ---- activations ----
  _y8.Clear();
  _y7.Clear();
  _y6.Clear();
  _a5.Clear();
  _p5.Clear();
  _y5.Clear();
  _y4.Clear();
  _y3.Clear();
  _a2.Clear();
  _p2.Clear();
  _y2.Clear();
  _a1.Clear();
  _p1.Clear();
  _y1.Clear();
  _x.Clear();

  // ---- layers ----
  _fc8.Clear();
  _fc7.Clear();
  _fc6.Clear();
  _conv5.Clear();
  _conv4.Clear();
  _conv3.Clear();
  _conv2.Clear();
  _conv1.Clear();

  if (_dev_labels) cudaFree(_dev_labels);
  if (_dev_losses) cudaFree(_dev_losses);
}
