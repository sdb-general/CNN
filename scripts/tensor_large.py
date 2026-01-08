import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

'''
This was the generator for the main unit test, but it's since been deleted
'''

grad_out1 = None
grad_out2 = None
grad_out3 = None

def hook1(grad):
  global grad_out1
  grad_out1 = grad

def hook2(grad):
  global grad_out2
  grad_out2 = grad

def hook3(grad):
  global grad_out3
  grad_out3 = grad


class Net(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv1 = nn.Conv2d(2, 3, 5, stride=1, bias=False)
    self.conv2 = nn.Conv2d(3, 4, 5, stride=2, bias=False)

  def forward(self, x):
    return x

def printTensor(tensor, name):
  # return
  total_size = len(tensor.flatten().tolist())
  print(f"{name}. Shape {tensor.shape}, total size {total_size}")
  formatted = "static std::unique_ptr<float[], CustomDeleter>" + name + "(new float[" + str(total_size) + "]{" + ", ".join(map(str, tensor.flatten().tolist())) + "});\n"
  print(formatted)

def main():
  net = Net()

  # print out two convolutions and two linear layers
  printTensor(net.conv1.weight, "conv1")
  printTensor(net.conv2.weight, "conv2")

  # 8 images, 3 channels, 32 * 32
  x = torch.randn([2,2,76,76])
  printTensor(x, "input_tensor")

  y = torch.randn([2,4,34,34])
  printTensor(y, "y_correct")

  # final_output = net(x)
  out1 = net.conv1(x)
  out2 = net.conv2(out1)

  printTensor(out2, "output_tensor")

  out1.register_hook(hook1)
  out2.register_hook(hook2)

  # loss
  loss_fcn = nn.MSELoss()
  loss_tensor = loss_fcn(out2, y)
  loss_tensor.backward()

  printTensor(net.conv1.weight.grad, "conv1_grad")
  printTensor(net.conv2.weight.grad, "conv2_grad")

if __name__ == "__main__":
  main()
