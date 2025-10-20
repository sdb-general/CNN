#include "Tensor.h"
#include "Kernel.h"
#include "KernelTest.h"


#include <iostream>

int main() {

  Kernel2D<float> k(3,6,5);
  k.CopyToChannel(kernel.get());

  Tensor<float> input(8, 32,32,3);
  // Tensor<float> output(8, 32,32,6);
  Tensor<float> correct_output(8, 28,28,6);

  input.CopyToChannel(input_tensor.get());
  correct_output.CopyToChannel(output_tensor.get());

  Tensor<float> output = k(input);

  bool b = ( output == correct_output );

  std::cout << "they are the same? " << std::boolalpha << b << "\n";

  k.Clear();
  input.Clear();
  correct_output.Clear();
  output.Clear();

  return 0;
}

 