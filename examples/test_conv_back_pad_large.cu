#include "Tensor.h"
#include "Convolution.h"
#include "Pool.h"
#include "Loss.h"

int main () {
  Convolution2D<float> k1(3,8,5,true,1,true,2);
  k1.RandomFill();

  // gradients
  Tensor<float> k1_grad(8,5,5,3, true, false);

  Convolution2D<float> k2(8,16,5,true,3,true,2);
  k2.RandomFill();
  Tensor<float> k2_grad(16,5,5,8, true, false);

  Tensor<float> input(64,32,32,3, true, false);
  input.RandomFill();

  // "desired" output
  Tensor<float> y(64,3,3,16, true, false);
  y.RandomFill();

  // Now convolute
  Tensor<float> out1    = k1(input);
  Tensor<float> argmax1 = out1.Like();
  Tensor<float> out2     = MaxPool2D(out1, argmax1);
  Tensor<float> out3     = k2(out2);
  Tensor<float> argmax3 = out3.Like();
  Tensor<float> out4     = MaxPool2D(out3, argmax3);

  // calculate loss
  Tensor<float> loss_tensor1 = MSELossDeriv(out4, y);
  Tensor<float> loss_tensor2 = MaxPool2DLoss(out3, loss_tensor1, argmax3);
  ReLULoss(out3, loss_tensor2);
  Tensor<float> loss_tensor3 = k2.Backward(out2, loss_tensor2, k2_grad);
  Tensor<float> loss_tensor4 = MaxPool2DLoss(out1, loss_tensor3, argmax1);
  Tensor<float> loss_tensor5 = k1.Backward(input, loss_tensor4, k1_grad);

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