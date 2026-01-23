#include "Tensor.h"
#include "Utils.h"
#include <sstream>

static void Print(Tensor<float>& tensor, int row_width) {
  tensor.CopyToHost();
  std::ostringstream output;
  output << "First few rows from the host array:\n";

  for (int i=0;i<5;i++) {
    for (int j=0;j<row_width; j++) {
      output << tensor._host_data[i*row_width + j] << " ";
    }
    output << "\n";
  }

  output << "Last few rows from the host array:\n";
  float* data = tensor._host_data + (tensor._num_images-1)*tensor.channelSize();

  int i = tensor._height - 6;
  int I = tensor._height;
  for (;i<I;i++) {
    for (int j=0;j<row_width; j++) {
      output << data[i*row_width + j] << " ";
    }
    output << "\n";
  }
  std::cout << output.str();
}

int main() {
  Tensor<float> ten(8, 33, 33, 5, true, false, 16);
  ten.RandomFill();
  ten.CopyToHost();

  Print(ten, ten._width);
  // pad it now
  ten.Pad();

  Print(ten, ten._width_padding);

  // finally, unpad it
  ten.Unpad();
  Print(ten, ten._width);

  ten.Clear();

  // try it again
  Tensor<float> ten2(8, 33, 33, 5, true, true, 16);
  ten2.RandomFill();
  Print(ten2, ten2._width_padding);
  ten2.Clear();
}
