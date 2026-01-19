#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "Pool.h"
#include "Conv_Backwards.h"

int main() {
  Convolution2D<float> k1(3,6,5, true);
  k1.CopyToDevice(conv1.get());
  Tensor<float> k1_grad(6, 5, 5, 3, true, false);
  Tensor<float> k1_grad_actual(6, 5, 5, 3, true, false); k1_grad_actual.CopyToDevice(conv1_grad.get());


  Convolution2D<float> k2(6,8,5,true);
  k2.CopyToDevice(conv2.get());
  Tensor<float> k2_grad(8, 5, 5, 6, true, false);
  Tensor<float> k2_grad_actual(8, 5, 5, 6, true, false); k2_grad_actual.CopyToDevice(conv2_grad.get());

  Tensor<float> input(2, 32,32,3, true, false);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> out1    = k1(input);
  Tensor<float> argmax1 = out1.Like();
  Tensor<float> out2    = MaxPool2D(out1, argmax1);
  Tensor<float> out3    = k2(out2);
  Tensor<float> argmax3 = out3.Like();
  Tensor<float> out4    = MaxPool2D(out3, argmax3);

  Tensor<float> expected_output(2,5,5,8, true, false);
  expected_output.CopyToDevice(output_tensor.get());

  Tensor<float> y(2,5,5,8, true, false);
  y.CopyToDevice(y_correct.get());

  Tensor<float> t_grad_after_k2(2,14,14,6, true, false);
  t_grad_after_k2.CopyToDevice(grad_after_k2.get());
  
  Tensor<float> t_grad_before_k2(2,10,10,8, true, false);
  t_grad_before_k2.CopyToDevice(grad_before_k2.get()); t_grad_before_k2.CopyToHost();
  
  Tensor<float> t_grad_before_pool(2,5,5,8, true, false);
  t_grad_before_pool.CopyToDevice(grad_before_pool.get());

  assert(expected_output == out4);

  float loss = MSELoss(out4, y);
  std::cout << "loss= " << loss << "\n";

  // now time to backpropagate
  Tensor<float> loss_tensor1 = MSELossDeriv(out4, y);

  assert(t_grad_before_pool==loss_tensor1);

  Tensor<float> loss_tensor2 = MaxPool2DLoss(out3, loss_tensor1, argmax3);
  ReLULoss(out3, loss_tensor2); out3.CopyToHost(); loss_tensor2.CopyToHost();
  
  assert(t_grad_before_k2==loss_tensor2);
  Tensor<float> loss_tensor3 = k2.Backward(out2, loss_tensor2, k2_grad);
  assert(loss_tensor3==t_grad_after_k2);

  Tensor<float> loss_tensor4 = MaxPool2DLoss(out1, loss_tensor3, argmax1);
  ReLULoss(out1, loss_tensor4);
  Tensor<float> loss_tensor5 = k1.Backward(input, loss_tensor4, k1_grad);

  // most important test. are the gradients the same?
  assert(k1_grad == k1_grad_actual);
  assert(k2_grad == k2_grad_actual);

  k1.Clear();
  k2.Clear();
  k1_grad.Clear();
  k2_grad.Clear();
  k1_grad_actual.Clear();
  k2_grad_actual.Clear();
  input.Clear();
  y.Clear();
  expected_output.Clear();
  out1.Clear();
  out2.Clear();
  out3.Clear();
  out4.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  loss_tensor3.Clear();
  loss_tensor4.Clear();
  loss_tensor5.Clear();
  argmax1.Clear();
  argmax3.Clear();
  t_grad_after_k2.Clear();
  t_grad_before_k2.Clear();
  t_grad_before_pool.Clear();
  return 0;
}
