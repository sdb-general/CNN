#include "Tensor.h"
#include "Convolution.h"
#include "KernelTest.h"


#include <iostream>

int main() {

  Convolution2D<float> k(3,6,5, false);
  k.CopyToChannel(kernel.get());

  Tensor<float> input(8, 32,32,3);
  Tensor<float> correct_output(8, 28,28,6);
  Tensor<float> correct_maxpool(8,14,14,6);

  input.CopyToChannel(input_tensor.get());
  correct_output.CopyToChannel(output_tensor.get());
  correct_maxpool.CopyToChannel(maxpooled.get());

  Tensor<float> output = k(input);
  Tensor<float> maxPooled = MaxPool2D(output);

  bool b = ( maxPooled == correct_maxpool );
  std::cout << "they are the same? " << std::boolalpha << b << "\n";


  k.Clear();
  input.Clear();
  correct_output.Clear();
  output.Clear();
  maxPooled.Clear();

  return 0;
}

 