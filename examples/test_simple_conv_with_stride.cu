#include "Tensor.h"
#include "Convolution.h"
#include "Linear.h"
#include "ReLU.h"
#include "Pool.h"
#include "KernelTestWithStride.h"

int main() {
  Convolution2D<float> k1(3,6,5, true, 2);
  k1.CopyToDevice(conv1.get());

  Convolution2D<float> k2(6,16,5, true, 2);
  k2.CopyToDevice(conv2.get());

  Tensor<float> input(8, 32,32,3);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> correct_output(8, 1,1,16);
  correct_output.CopyToDevice(output_tensor.get());
  
  Tensor<float> output = k1(input);
  output = MaxPool2D(output);
  output = k2(output);
  output = MaxPool2D(output);
  bool b = ( output == correct_output );
  std::cout << "they are the same? " << std::boolalpha << b << "\n";

  k1.Clear();
  k2.Clear();
  input.Clear();
  correct_output.Clear();
  output.Clear();

  return 0;
}
