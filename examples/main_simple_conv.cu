#include "Tensor.h"
#include "Convolution.h"
#include "Linear.h"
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
  Tensor<float> maxPooled  = MaxPool2D(output);
  Tensor<float> maxPooled2 = MaxPool2D(maxPooled);

  // linear trafo
  Linear2D<float> linearTransform( maxPooled2._width*maxPooled2._height*maxPooled2._channels, 150 );
  linearTransform.CopyToChannel(linear.get());
  auto final_output = linearTransform(maxPooled2);

  Tensor<float> correct_final_output(8, 150, 1, 1);
  correct_final_output.CopyToChannel(linearOutput.get());

  bool b = ( final_output == correct_final_output );
  std::cout << "they are the same? " << std::boolalpha << b << "\n";


  k.Clear();
  input.Clear();
  correct_output.Clear();
  output.Clear();
  maxPooled.Clear();
  maxPooled2.Clear();
  correct_final_output.Clear();

  return 0;
}

 