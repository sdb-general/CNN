#include "Tensor.cuh"
#include <iostream>

int main() {
  float array[36] = 
  {
    5, 0, 8, 7, 8, 1,
    1, 9, 5, 0, 7, 7,
    6, 0, 2, 4, 6, 6,
    9, 7, 6, 6, 8, 4,
    8, 3, 8, 5, 1, 3,
    7, 2, 7, 0, 1, 0
  };

  float* long_array = new float[36 * 128];

  for (int i=0; i<128; i++) {
    for (int j=0; j<36; j++) {
      long_array[i*36 + j] = array[j];
    }
  }

  Tensor<float> t(128,6,6,1);

  t.CopyToChannel(long_array);
  t.Pad(1);

  t.ConvoluteSingleChannel();

  delete long_array;
  return 0;
}

