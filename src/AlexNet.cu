#include "AlexNet.h"
#include "Utils.h"
#include "Pool.h"

AlexNet::AlexNet(unsigned batch_size, float momentum, float weight_decay)
: _batch_size(batch_size),
  _momentum(momentum),
  _weight_decay(weight_decay),
  _dev_labels(nullptr),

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
}
