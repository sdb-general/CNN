#include "Tensor.h"
#include "Utils.h"
#include <sstream>

int main() {
  Tensor<float> ten(8, 56, 56, 5);
  ten.RandomFill();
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

  // try again with padded version
  Tensor<float> ten_pad(8, 56, 56, 5, true, true);
  ten_pad.RandomFill();
  ten_pad.CopyToHost();
  std::ostringstream output_pad;
  output_pad << "First 5 rows from the host array:\n";

  for (int i=0;i<5;i++) {
    for (int j=0;j<PadToBoundary(56); j++) {
      output_pad << ten_pad._host_data[i*PadToBoundary(56) + j] << " ";
    }
    output_pad << "\n";
  }
  std::cout << output_pad.str();
  ten_pad.Clear();
}
