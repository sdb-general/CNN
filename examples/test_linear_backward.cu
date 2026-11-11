#include "Linear.h"
#include "Loss.h"
#include "Utils.h"
#include "ReLU.h"
#include "Tensor.h"
#include "Linear_backwards.h"

int main() {
  Linear2D linear1(80, 40);
  linear1.CopyToDevice(fc1.get());
  // non-owning view of the layer's gradient scratch space. freed by linear1.Clear(), never Clear() it
  Tensor l1_grad(1,80,40,1, false, false); l1_grad._dev_data = linear1._gradient;
  Tensor l1_grad_actual(1,80,40,1, true, false); l1_grad_actual.CopyToDevice(fc1_grad.get());
  
  Linear2D linear2(40, 10);
  linear2.CopyToDevice(fc2.get());
  Tensor l2_grad(1,40,10,1, false, false); l2_grad._dev_data = linear2._gradient;
  Tensor l2_grad_actual(1,40,10,1, true, false); l2_grad_actual.CopyToDevice(fc2_grad.get());

  Tensor input(2,80,1,1, true, false);
  input.CopyToDevice(input_tensor.get());

  Tensor expected_output(2,10,1,1, true, false);
  expected_output.CopyToDevice(output_tensor.get());

  Tensor y(2,10,1,1, true, false);
  y.CopyToDevice(y_correct.get());

  // first, run through the network
  Tensor out1 = linear1(input);
  ReLU(out1);
  Tensor out2 = linear2(out1);
  ReLU(out2);
  assert(expected_output == out2);

  // next, propagate backwards
  Tensor t_grad_out4(2,10,1,1, true, false); t_grad_out4.CopyToDevice(grad_out4.get());
  Tensor t_grad_out3(2,10,1,1, true, false); t_grad_out3.CopyToDevice(grad_out3.get());
  Tensor t_grad_out2(2,40,1,1, true, false); t_grad_out2.CopyToDevice(grad_out2.get());
  Tensor t_grad_out1(2,40,1,1, true, false); t_grad_out1.CopyToDevice(grad_out1.get());

  Tensor loss_tensor1 = MSELossDeriv(out2, y);
  assert(t_grad_out4 == loss_tensor1);
  
  ReLULoss(out2, loss_tensor1);
  assert(t_grad_out3 == loss_tensor1);

  // caller sizes the backward tensor like the layer's input
  Tensor loss_tensor2(2,40,1,1, true, false);
  linear2.Backward(out1, loss_tensor1, loss_tensor2);
  assert(t_grad_out2 == loss_tensor2);

  ReLULoss(out1, loss_tensor2);
  assert(t_grad_out1 == loss_tensor2);

  Tensor loss_tensor3(2,80,1,1, true, false);
  linear1.Backward(input, loss_tensor2, loss_tensor3);

  // final test. are the gradients correct?
  assert(l1_grad==l1_grad_actual);
  assert(l2_grad==l2_grad_actual);

  // l1_grad / l2_grad are views: their memory goes with linear1/linear2
  linear1.Clear();
  linear2.Clear();
  input.Clear();
  out1.Clear();
  out2.Clear();
  loss_tensor1.Clear();
  loss_tensor2.Clear();
  loss_tensor3.Clear();
  t_grad_out1.Clear();
  t_grad_out2.Clear();
  t_grad_out3.Clear();
  t_grad_out4.Clear();
  l1_grad_actual.Clear();
  l2_grad_actual.Clear();
}
