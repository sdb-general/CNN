#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "Conv_large.h"

int main() {
  Convolution2D<float> k1(2,3,5, false);
  k1.CopyToDevice(conv1.get());

  Tensor<float> input(1,64,64,2);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> out = k1(input);

  Tensor<float> expected_output(1,60,60,3);
  expected_output.CopyToDevice(output_tensor.get());

  assert(expected_output == out);

  out.Clear();
  k1.Clear();
  input.Clear();
  expected_output.Clear();

  return 0;
}