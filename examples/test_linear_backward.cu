#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "ReLU.h"
#include "Tensor.h"
#include "Linear_backwards.h"

int main() {
  Linear2D<float> linear1(80, 40);
  linear1.CopyToDevice(fc1.get());
  
  Linear2D<float> linear2(40, 10);
  linear2.CopyToDevice(fc2.get());

  Tensor<float> input(2,80,1,1);
  input.CopyToDevice(input_tensor.get());

  Tensor<float> expected_output(2,10,1,1);
  expected_output.CopyToDevice(output_tensor.get());

  Tensor<float> y(2,10,1,1);
  y.CopyToDevice(y_correct.get());

  // first, run through the network
  Tensor<float> out1 = linear1(input);
  ReLU(out1);
  Tensor<float> out2 = linear2(out1);
  ReLU(out2);
  assert(expected_output == out2);

  // next, propagate backwards
  Tensor<float> t_grad_out4(2,10,1,1); t_grad_out4.CopyToDevice(grad_out4.get());
  Tensor<float> t_grad_out3(2,10,1,1); t_grad_out3.CopyToDevice(grad_out3.get());
  Tensor<float> t_grad_out2(2,40,1,1); t_grad_out2.CopyToDevice(grad_out2.get());
  Tensor<float> t_grad_out1(2,40,1,1); t_grad_out1.CopyToDevice(grad_out1.get());

  Tensor<float> loss_tensor1 = MSELossDeriv(out2, y);
  assert(t_grad_out4 == loss_tensor1);
  
  ReLULoss(out2, loss_tensor1);
  assert(t_grad_out3 == loss_tensor1);

  Tensor<float> loss_tensor2 = linear2.Backward(out1, loss_tensor1);
  assert(t_grad_out2 == loss_tensor2);

  ReLULoss(out1, loss_tensor2);
  assert(t_grad_out1 == loss_tensor2);


  linear1.Clear();
  linear2.Clear();
  input.Clear();
  out1.Clear();
  out2.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  t_grad_out1.Clear();
  t_grad_out2.Clear();
  t_grad_out3.Clear();
  t_grad_out4.Clear();
}
