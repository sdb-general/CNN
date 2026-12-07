#pragma once
#include "ConvolutionGEMM.h"
#include "TensorGEMM.h"
#include "Linear.h"
#include <string>
#include <vector>

/*
  AlexNet class file

  x (227 x 227 x 3)
    conv1 11x11/4  + relu  ->  55 x 55 x  96  -> pool ->  27 x 27 x  96
    conv2  5x5/1 p2 + relu ->  27 x 27 x 256  -> pool ->  13 x 13 x 256
    conv3  3x3/1 p1 + relu ->  13 x 13 x 384
    conv4  3x3/1 p1 + relu ->  13 x 13 x 384
    conv5  3x3/1 p1 + relu ->  13 x 13 x 256  -> pool ->   6 x  6 x 256
    fc6   9216 -> 4096 + relu
    fc7   4096 -> 4096 + relu
    fc8   4096 -> 1024        (1000 classes, rounded up to 32^2; the loss ignores the last 24)
*/
namespace AlexNetShape {
constexpr int ConvWidth(int in_w, int filter_size, int stride, int padding) {
  return 1 + ( in_w + 2*padding - filter_size ) / stride;
}
constexpr int PoolWidth(int in_w) {
  return 1 + ( in_w - 3 ) / 2;
}
} // namespace AlexNetShape


class AlexNet {
public:
  explicit AlexNet(unsigned batch_size, float momentum=0.9f, float weight_decay=5e-4f);
  ~AlexNet(); // call Clear() on all the buffers

  AlexNet(const AlexNet&)            = delete; // raw device pointers owned in this class; no copies
  AlexNet& operator=(const AlexNet&) = delete;

  void Initialise(unsigned long long seed = 0);

  // weights, biases and momentum of all 8 layers, in PyTorch layouts (fc8: the real 1000 rows)
  void Save(const std::string& path);
  // the reverse, into an already constructed net (batch size isn't part of the file). Clears
  // the gradients and rebuilds the convs' shuffled weights. Use instead of Initialise()
  void Load(const std::string& path);

  // memcpy from the host into device to be pushed through the network
  // The dataloader must ensure that it's already in tensorgemm formats
  void SetInput(const float* host_batch);

  // take _x through the network, and return const reference to _y8;
  // Fills every activation buffer and the argmax buffer for backwards passes
  const TensorGEMM& Forward();

  // Perform softmax + cross_entropy over the kClasses of _y8, and mean over the batch
  // Writes the loss wrt logits into _dy8 and returns the loss as a float
  float Loss(const int* host_labels);

  // push _dy8 backwards through every layer. Parameter gradienst accumulate.
  void Backward();

  void ZeroGrad();       // zero the _gradient and _bias_gradient of each layer
  void Step(float lr);   // SGD + momentum + weight decay, then ShuffleWeights() on the conv layers

  // Number of images in the final Forward() whose argmax over the first kClasses logits matches
  int Correct(const int* host_labels);

  // examples/test_alexnet_reference.cu reads and loads the private layers and buffers
  friend struct AlexNetInspector;

private:
  unsigned _batch_size;
  float    _momentum;
  float    _weight_decay;
  int*     _dev_labels;
  float*   _dev_losses;

private:
  // one parameter buffer: a real rows x cols block inside rows of stride ld; `total` floats
  // allocated, the rest padding
  struct ParamView {
    float* data;
    float* velocity;
    size_t rows, cols, ld, total;
  };
  std::vector<ParamView> Params();

  static constexpr int kInputWidth = 227;
  static constexpr int kInChannels = 3;
  static constexpr int kClasses    = 1000; // output classifications; true number of outputs for the fc8 layer
  static constexpr int kFC8Out     = 1024; // actual size of the fc8 layer; we just ignore final 24 elements

  static constexpr int kConv1Width = AlexNetShape::ConvWidth(kInputWidth, 11, 4, 0);   // 55
  static constexpr int kPool1Width = AlexNetShape::PoolWidth(kConv1Width);             // 27
  static constexpr int kConv2Width = AlexNetShape::ConvWidth(kPool1Width,  5, 1, 2);   // 27
  static constexpr int kPool2Width = AlexNetShape::PoolWidth(kConv2Width);             // 13
  static constexpr int kConv3Width = AlexNetShape::ConvWidth(kPool2Width,  3, 1, 1);   // 13
  static constexpr int kConv4Width = AlexNetShape::ConvWidth(kConv3Width,  3, 1, 1);   // 13
  static constexpr int kConv5Width = AlexNetShape::ConvWidth(kConv4Width,  3, 1, 1);   // 13
  static constexpr int kPool5Width = AlexNetShape::PoolWidth(kConv5Width);             //  6

  // ---- layers. All need the init list: no default constructors ----
  //                  (kernel, stride, padding, input width, in, out, relu)
  Convolution2DGEMM _conv1;   // (11, 4, 0, kInputWidth,   3,  96, true)
  Convolution2DGEMM _conv2;   // ( 5, 1, 2, kPool1Width,  96, 256, true)
  Convolution2DGEMM _conv3;   // ( 3, 1, 1, kPool2Width, 256, 384, true)
  Convolution2DGEMM _conv4;   // ( 3, 1, 1, kConv3Width, 384, 384, true)
  Convolution2DGEMM _conv5;   // ( 3, 1, 1, kConv4Width, 384, 256, true)

  Linear2D _fc6;              // (256, kPool5Width, 4096, true)   multi-channel input -> LinearGEMM kernel
  Linear2D _fc7;              // (4096, 4096,    true)            1-channel input     -> cuBLAS
  Linear2D _fc8;              // (4096, kFC8Out, false)           no relu: logits

  // activation buffers:
  TensorGEMM _x;       // (B, 227,   3, 1)   input. Nothing writes it in 128-row tiles, so 3 rows
  TensorGEMM _y1;      // (B,  55,  96)      conv1 out (post-relu)
  TensorGEMM _p1;      // (B,  27,  96)      pool1 out = conv2 in
  TensorGEMM _a1;      // (B,  27,  96)      pool1 argmax
  TensorGEMM _y2;      // (B,  27, 256)
  TensorGEMM _p2;      // (B,  13, 256)      = conv3 in
  TensorGEMM _a2;      // (B,  13, 256)
  TensorGEMM _y3;      // (B,  13, 384)
  TensorGEMM _y4;      // (B,  13, 384)
  TensorGEMM _y5;      // (B,  13, 256)
  TensorGEMM _p5;      // (B,   6, 256)      = fc6 in
  TensorGEMM _a5;      // (B,   6, 256)
  TensorGEMM _y6;      // (B,  64,   1, 1)   4096 features
  TensorGEMM _y7;      // (B,  64,   1, 1)
  TensorGEMM _y8;      // (B,  32,   1, 1)   1024 logits, first 1000 real

  // gradient buffers:
  TensorGEMM _dy8;     // (B,  32,   1, 1)   from the loss, last 24 zeroed
  TensorGEMM _dy7;     // (B,  64,   1, 1)
  TensorGEMM _dy6;     // (B,  64,   1, 1)
  TensorGEMM _dp5;     // (B,   6, 256)      fc6 passback
  TensorGEMM _dy5;     // (B,  13, 256)      pool5 backward
  TensorGEMM _dy4;     // (B,  13, 384)
  TensorGEMM _dy3;     // (B,  13, 384)
  TensorGEMM _dp2;     // (B,  13, 256)      conv3 passback
  TensorGEMM _dy2;     // (B,  27, 256)      pool2 backward
  TensorGEMM _dp1;     // (B,  27,  96)      conv2 passback: InputGradient writes _M_backprop = 128 rows
  TensorGEMM _dy1;     // (B,  55,  96)      pool1 backward
};
