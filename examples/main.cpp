#include "CIFARImage.h"
#include <iostream>

int main() {
  // assumes top level
  std::vector<CIFAR::Image> images;
  images.reserve(10000);

  bool success = CIFAR::ReadFromFile( "./cifar-10-binary/cifar-10-batches-bin/data_batch_1.bin", images );

  std::cout << "We read " << images.size() << " images\n";
  return 0;
}
