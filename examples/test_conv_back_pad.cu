#include "Tensor.h"
#include "Convolution.h"
#include "Pool.h"
#include "Loss.h"
#include "Conv_back_with_pad.h"

int main () {
  Convolution2D<float> k1(3,4,5,true,1,true,2);
  k1.CopyToDevice(conv1.get());

  // gradients
  Tensor<float> k1_grad(4,5,5,3, true, false);
  Tensor<float> k1_grad_actual(4,5,5,3, true, false); k1_grad_actual.CopyToDevice(conv1_grad.get());

  Convolution2D<float> k2(4,6,5,true,3,true,2);
  k2.CopyToDevice(conv2.get());
  Tensor<float> k2_grad(6,5,5,4, true, false);
  Tensor<float> k2_grad_actual(6,5,5,4, true, false); k2_grad_actual.CopyToDevice(conv2_grad.get());

  Tensor<float> input(2, 32,32,3, true, false);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> correct_output(2,11,11,6, true, false);
  correct_output.CopyToDevice(output_tensor.get());

  // "desired" output
  Tensor<float> y(2,11,11,6, true, false);
  y.CopyToDevice(y_correct.get());

  // Now convolute
  Tensor<float> out1 = k1(input);
  Tensor<float> out2 = k2(out1);

  // is the output correct?
  assert(out2 == correct_output);

  // calculate loss
  Tensor<float> loss_tensor1 = MSELossDeriv(out2, y);
  ReLULoss(out2, loss_tensor1);
  Tensor<float> loss_tensor2 = k2.Backward(out1, loss_tensor1, k2_grad);
  ReLULoss(out1, loss_tensor2);
  Tensor<float> loss_tensor3 = k1.Backward(input, loss_tensor2, k1_grad);

  assert(k2_grad == k2_grad_actual);
  assert(k1_grad == k1_grad_actual);

  k1.Clear();
  k2.Clear();
  input.Clear();
  correct_output.Clear();
  y.Clear();
  out1.Clear();
  out2.Clear();
  k1_grad.Clear();
  k1_grad_actual.Clear();
  k2_grad.Clear();
  k2_grad_actual.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  loss_tensor3.Clear();
  return 0;
}