#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "Conv_Backwards.h"

int main() {
  Convolution2D<float> k1(3,6,5, true);
  k1.CopyToDevice(conv1.get());

  Tensor<float> input(2, 32,32,3);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> out1 = k1(input);
  out1.CopyToHost();

  Tensor<float> expected_output(2,28,28,6);
  expected_output.CopyToDevice(output_tensor.get());

  Tensor<float> y(2,28,28,6);
  y.CopyToDevice(y_correct.get());

  // assert(expected_output == out1);

  float loss = MSELoss(out1, y);
  std::cout << "loss= " << loss << "\n";

  Tensor<float> loss_tensor = MSELossDeriv(out1, y, true);
  loss_tensor.CopyToHost();

  /*Tensor<float> grad_k1 =*/ k1.Backward(input, loss_tensor);

  k1.Clear();
  input.Clear();
  out1.Clear();
  expected_output.Clear();
  loss_tensor.Clear();
  // grad_k1.Clear();
  return 0;
}
