
// For now, the random fill needs to just use the whole array. So it won't be padded with
// zeroes, but rather with junk.

// So for the correctness tests, make sure width and height are multiples of 32
#include "Tensor.h"
#include "Linear.h"
#include "Utils.h"

int main() {
  Tensor<float> input(15, 12*32, 1, 1, true, false);
  Utils::RandomFill( input._dev_data, input.totalSize() );

  Linear2D<float> linear(12*32, 5*32);
  linear.RandomFill();

  auto slow = linear(input);
  auto fast = linear.FastMatVec(input);

  bool same = (fast==slow);

  slow.CopyToHost();
  fast.CopyToHost();

  std::cout << "they are the same? " << std::boolalpha << same << "\n";
  
}