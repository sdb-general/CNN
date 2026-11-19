#include "Tensor.h"
#include "Convolution.h"
#include "Pool.h"
#include "Loss.h"

int main () {
  Convolution2D k1(3,8,5,true,1,true,2);
  k1.RandomFill();

  // gradients
  Tensor k1_grad(8,5,5,3, true, false);

  Convolution2D k2(8,16,5,true,3,true,2);
  k2.RandomFill();
  Tensor k2_grad(16,5,5,8, true, false);

  Tensor input(64,32,32,3, true, false);
  input.RandomFill();

  // "desired" output
  // 32 -> conv1 -> 32 -> pool -> 15 -> conv2 -> 5 -> pool -> 2
  Tensor y(64,2,2,16, true, false);
  y.RandomFill();

  // Now convolute
  Tensor out1    = k1(input);
  // argmaxes are output-shaped: one index per pooled pixel
  Tensor argmax1(out1._num_images, MaxPool2DOutSize(out1._width), MaxPool2DOutSize(out1._height), out1._channels, true, false);
  Tensor out2     = MaxPool2D(out1, argmax1);
  Tensor out3     = k2(out2);
  Tensor argmax3(out3._num_images, MaxPool2DOutSize(out3._width), MaxPool2DOutSize(out3._height), out3._channels, true, false);
  Tensor out4     = MaxPool2D(out3, argmax3);

  // calculate loss
  Tensor loss_tensor1 = MSELossDeriv(out4, y);
  Tensor loss_tensor2 = MaxPool2DLoss(out3, loss_tensor1, argmax3);
  ReLULoss(out3, loss_tensor2);
  Tensor loss_tensor3 = k2.Backward(out2, loss_tensor2, k2_grad);
  Tensor loss_tensor4 = MaxPool2DLoss(out1, loss_tensor3, argmax1);
  Tensor loss_tensor5 = k1.Backward(input, loss_tensor4, k1_grad);

  k1.Clear();
  k2.Clear();
  input.Clear();
  y.Clear();
  out1.Clear();
  out2.Clear();
  k1_grad.Clear();
  k2_grad.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  loss_tensor3.Clear();
  argmax1.Clear();
  argmax3.Clear();
  return 0;
}