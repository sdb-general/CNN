#include "CIFARImage.h"
#include "Tensor.cuh"
#include <iostream>

/*
  We have begun with writing each image one after another, r then g then b

  We need to copy over to device. 

  Best if we had each channel in one massive array first

*/

int main() {
  // assumes top level
  CIFAR::Image images(10000);
  bool success = CIFAR::ReadFromFile( (char*)"./cifar-10-binary/cifar-10-batches-bin/data_batch_1.bin", images );

  Tensor<char> t(10000, 32, 32, 3);

  t.CopyToChannel(0, images.r);
  t.CopyToChannel(1, images.g);
  t.CopyToChannel(2, images.b);

  t.Pad(2);

  Tensor<float> t_float = t.ConvertType<float>();

  return 0;
}
