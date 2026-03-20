#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"

/*
  Hijack this test for verification.

  Convolute a tensor, then pad it out to the cache line, and then
  do the faster version with it...
*/

int main() {
  Convolution2D k1(6,16,5,false,1, true);
  k1.RandomFill();
  // Tensor k1_grad(6,5,5,3);

  // Convolution2D k2(6,16,5,false,2);
  // k2.RandomFill();
  // Tensor k2_grad(16,5,5,6);

  Tensor input(64, 67, 67, 6, true, false, 1);
  input.RandomFill();

  Tensor out1 = k1(input);
  // try again with the other version
  Tensor out_alt = out1.Like(true);
  input.Pad();

  k1.FastConv(input, out_alt);
  out_alt.Unpad();

  assert(out_alt == out1);

  // push it backwards
  // Tensor y = out2.Like();
  // y.RandomFill();

  // Tensor loss_tensor1 = MSELossDeriv(out2, y);
  // Tensor loss_tensor2 = k2.Backward(out1, loss_tensor1, k2_grad);
  // Tensor loss_tensor3 = k1.Backward(input, loss_tensor2, k1_grad);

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
} 