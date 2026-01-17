#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"

// hijacking this test for verification (for now);

int main() {
  Convolution2D<float> k1(3,6,5,false,2);
  k1.RandomFill();
  // Tensor<float> k1_grad(6,5,5,3);

  // Convolution2D<float> k2(6,16,5,false,2);
  // k2.RandomFill();
  // Tensor<float> k2_grad(16,5,5,6);

  // let's be kind and make sure the output is divisible by 32!!
  int stride = 2; int size = 5;
  int out_size   = 32;
  int input_size = size + (out_size-1)*stride;
  Tensor<float> input(1, input_size, input_size, 3);
  input.RandomFill();

  Tensor<float> out1 = k1(input);
  // try again with the other version
  Tensor<float> out_alt        = out1.Like();
  Tensor<float> out_alt_take_2 = out1.Like();

  k1.FastConv(input, out_alt);
  k1.FastConvTake2(input, out_alt_take_2);

  assert(out_alt        == out1);
  assert(out_alt_take_2 == out1);

  // push it backwards
  // Tensor<float> y = out2.Like();
  // y.RandomFill();

  // Tensor<float> loss_tensor1 = MSELossDeriv(out2, y);
  // Tensor<float> loss_tensor2 = k2.Backward(out1, loss_tensor1, k2_grad);
  // Tensor<float> loss_tensor3 = k1.Backward(input, loss_tensor2, k1_grad);

  k1.Clear();
  // k2.Clear();
  // k1_grad.Clear();
  // k2_grad.Clear();
  input.Clear();
  out1.Clear();
  // out2.Clear();
  // y.Clear();
  // loss_tensor1.Clear();
  // loss_tensor2.Clear();
  // loss_tensor3.Clear();

  out_alt.Clear();
}