#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"

int main() {
  Convolution2D k1(3,6,5,false,4);
  k1.RandomFill();
  Tensor k1_grad(6,5,5,3, true, false);

  Convolution2D k2(6,16,5,false,2);
  k2.RandomFill();
  Tensor k2_grad(16,5,5,6, true, false);

  Tensor input(32, 256, 256, 3, true, false);
  input.RandomFill();

  Tensor out1 = k1(input);

  Tensor out2 = k2(out1);

  // push it backwards
  Tensor y = out2.Like();
  y.RandomFill();

  Tensor loss_tensor1 = MSELossDeriv(out2, y);
  Tensor loss_tensor2 = k2.Backward(out1, loss_tensor1, k2_grad);
  Tensor loss_tensor3 = k1.Backward(input, loss_tensor2, k1_grad);

  k1.Clear();
  k2.Clear();
  k1_grad.Clear();
  k2_grad.Clear();
  input.Clear();
  out1.Clear();
  out2.Clear();
  y.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  loss_tensor3.Clear();
}