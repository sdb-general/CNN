#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "Conv_large.h"

int main() {
  Convolution2D<float> k1(2,3,5, false);
  k1.CopyToDevice(conv1.get());
  Tensor<float> k1_grad(3,5,5,2, true, false);
  Tensor<float> k1_grad_actual(3,5,5,2, true, false); k1_grad_actual.CopyToDevice(conv1_grad.get());

  Convolution2D<float> k2(3,4,5,false,2);
  k2.CopyToDevice(conv2.get());
  Tensor<float> k2_grad(4,5,5,3, true, false);
  Tensor<float> k2_grad_actual(4,5,5,3, true, false); k2_grad_actual.CopyToDevice(conv2_grad.get());

  Tensor<float> input(2,76,76,2, true, false);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> out1 = k1(input);
  Tensor<float> out2 = k2(out1);

  Tensor<float> expected_output(2,34,34,4, true, false);
  expected_output.CopyToDevice(output_tensor.get());

  assert(expected_output == out2);

  // now it's time for the loss
  Tensor<float> y = expected_output.Like();
  y.CopyToDevice(y_correct.get());
  
  Tensor<float> loss_tensor1 = MSELossDeriv(out2, y);
  Tensor<float> loss_tensor2 = k2.Backward(out1, loss_tensor1, k2_grad);
  Tensor<float> loss_tensor3 = k1.Backward(input, loss_tensor2, k1_grad);

  assert(k2_grad == k2_grad_actual);
  assert(k1_grad == k1_grad_actual);

  out1.Clear();
  out2.Clear();
  k1.Clear();
  k2.Clear();
  input.Clear();
  expected_output.Clear();
  k1_grad.Clear();
  k1_grad_actual.Clear();
  k2_grad.Clear();
  k2_grad_actual.Clear();

  return 0;
}