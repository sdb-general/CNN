#include "Tensor.h"
#include "Convolution.h"
#include "Linear.h"
#include "ReLU.h"
#include "Pool.h"
#include "KernelTest.h"

#include <iostream>

int main() {
  Convolution2D<float> k1(3,6,5, true);
  k1.CopyToDevice(conv1.get());

  Convolution2D<float> k2(6,16,5, true);
  k2.CopyToDevice(conv2.get());

  Tensor<float> input(8, 32,32,3);
  input.CopyToDevice(input_tensor.get());

  // bigger number first
  Linear2D<float> linear1(400, 120);
  linear1.CopyToDevice(fc1.get());

  Linear2D<float> linear2(120, 84);
  linear2.CopyToDevice(fc2.get());

  Tensor<float> correct_output(8, 84,1,1);
  correct_output.CopyToDevice(output_tensor.get());

  Tensor<float> output = k1(input);
  output = MaxPool2D(output);
  output = k2(output);
  output = MaxPool2D(output);
  output = linear1(output);
  ReLU(output);
  output = linear2(output);

  bool b = ( output == correct_output );
  std::cout << "they are the same? " << std::boolalpha << b << "\n";

  k1.Clear();
  input.Clear();
  linear1.Clear();
  linear2.Clear();
  correct_output.Clear();
  output.Clear();

  return 0;
}

 