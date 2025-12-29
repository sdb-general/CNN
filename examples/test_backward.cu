// // here let's put in a test for the backwards pass on the linear layer, then commit

#include "Linear.h"
#include "Tensor.h"

int main() {
  Tensor<float> t_out(3, 3, 1, 1);
  float* t_out_array = new float[9];
  for (int i=0; i<3; i++) {
    for (int j=0; j<3; j++) t_out_array[i*3 +j] = j+1;
  }
  t_out.CopyToDevice(t_out_array);
  
  Tensor<float> t_in(3, 10, 1, 1);
  float* t_in_array = new float[30];
  for (int i=0; i<3; i++) {
    for (int j=0; j<10; j++) t_in_array[i*10 + j] = j+1;
  } 
  t_in.CopyToDevice(t_in_array);

  float* linearArray = new float[30];
  for (int i=0; i<3; i++) {
    for (int j=0; j<10; j++) linearArray[i*10 + j] = j+1;
  }
  Linear2D<float> linear(10, 3);
  linear.CopyToDevice(linearArray);
  linear.Backward(t_in, t_out);

  t_in.Clear();
  t_out.Clear();
  linear.Clear();
  delete[] linearArray;
  delete[] t_in_array;
  delete[] t_out_array;
}