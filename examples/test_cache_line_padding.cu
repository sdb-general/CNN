#include "Convolution.h"
#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "Tensor.h"
#include "Conv_large.h"

// Test whether test_conv_large works with padding enabled on the input tensor
int main() {
  Convolution2D k1(2,3,5, false);
  k1.CopyToDevice(conv1.get());

  Convolution2D k2(3,4,5,false,2);
  k2.CopyToDevice(conv2.get());

  Tensor input(2,76,76,2, true, false);
  input.CopyToDevice(input_tensor.get());
  input.Pad();

  Tensor expected_output(2,34,34,4, true, false);
  expected_output.CopyToDevice(output_tensor.get());

  Tensor expected_output_padded(2,34,34,4, true, false);
  expected_output_padded.CopyToDevice(output_tensor.get());
  expected_output_padded.Pad();

  // convolute the input
  Tensor out1 = k1(input);
  Tensor out2 = k2(out1);

  assert(expected_output_padded == out2);

  // test the de-pad as well
  out2.Unpad();

  assert(expected_output == out2);

  k1.Clear();
  k2.Clear();
  input.Clear();
  expected_output.Clear();
  expected_output_padded.Clear();
  out1.Clear();
  out2.Clear();
}
