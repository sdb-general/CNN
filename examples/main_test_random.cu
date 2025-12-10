#include "Tensor.h"
#include "Utils.h"
#include <sstream>

int main() {
  Tensor<float> ten(8, 9, 56, 5);
  Utils::RandomFill( ten._dev_data, ten.totalSize(), 1 );
  ten.CopyToHost();

  std::ostringstream output;
  output << "First 400 values from the host array:\n";

  for (int i=0;i<4;i++) {
    for (int j=0;j<100; j++) {
      output << ten._host_data[i*100 + j] << " ";
    }
    output << "\n";
  }

  std::cout << output.str();

  ten.Clear();
}
